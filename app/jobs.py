from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from app.backends.blender import BackendResult, BlenderBackend
from app.backends.comfyui import ComfyUIBackend
from app.config import Settings
from app.db import Database, JobRecord, QuotaResetResult, parse_iso, utc_now_iso
from app.errors import GatewayError
from app.gpu import GpuArbiter, recheck_key_for_execution
from app.models import TERMINAL_JOB_STATUSES, TRAINING_JOB_KINDS
from app.security import safe_rmtree_no_follow

logger = logging.getLogger("gpu_gateway")


class JobManager:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        arbiter: GpuArbiter,
        blender_backend: BlenderBackend,
        comfyui_backend: ComfyUIBackend,
        video_backend: Any | None = None,
        training_backend: Any | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.arbiter = arbiter
        self.blender_backend = blender_backend
        self.comfyui_backend = comfyui_backend
        self.video_backend = video_backend
        self.training_backend = training_backend
        self._now_fn: Callable[[], datetime] = now_fn or (lambda: datetime.now(timezone.utc))

        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._artifact_cleanup_task: asyncio.Task[None] | None = None
        self._quota_reset_task: asyncio.Task[None] | None = None
        self._active_cancel_events: dict[str, asyncio.Event] = {}
        self._active_done_events: dict[str, asyncio.Event] = {}
        self._stopping = False

    def start(self) -> None:
        self._stopping = False
        self.settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.db.init_schema(
            seed_quota_anchor=(self.settings.quota_reset_interval_days > 0),
            now=self._now_fn(),
        )
        self.db.ensure_traffic_period(now=self._now_fn())
        self.check_quota_reset()
        queued = self.db.recover_interrupted_jobs()
        for job in queued:
            self._queue.put_nowait(job.id)
        self.cleanup_expired_jobs()
        self.cleanup_expired_artifacts()
        self._worker_task = asyncio.create_task(self._worker_loop(), name="gpu-gateway-job-worker")
        self._cleanup_task = asyncio.create_task(self._cleanup_loop(), name="gpu-gateway-retention")
        if self.settings.artifact_retention_hours > 0:
            self._artifact_cleanup_task = asyncio.create_task(
                self._artifact_cleanup_loop(),
                name="gpu-gateway-artifact-retention",
            )
        if self.settings.quota_reset_interval_days > 0:
            self._quota_reset_task = asyncio.create_task(
                self._quota_reset_loop(),
                name="gpu-gateway-quota-reset",
            )

    async def stop(self) -> None:
        self._stopping = True
        for ev in self._active_cancel_events.values():
            ev.set()
        for task in (self._worker_task, self._cleanup_task, self._artifact_cleanup_task, self._quota_reset_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._worker_task = None
        self._cleanup_task = None
        self._artifact_cleanup_task = None
        self._quota_reset_task = None

    def enqueue_job(
        self,
        *,
        job_id: str,
        key_id: str,
        kind: str,
        timeout_seconds: int,
        params_summary: dict[str, Any],
        work_dir: Path,
        on_created: Callable[[JobRecord], None] | None = None,
    ) -> JobRecord:
        job = self.db.create_job(
            job_id=job_id,
            key_id=key_id,
            kind=kind,
            timeout_seconds=timeout_seconds,
            params_summary=params_summary,
            work_dir=str(work_dir),
        )
        if on_created is not None:
            on_created(job)
        self._queue.put_nowait(job.id)
        return job

    def queue_size(self) -> int:
        return self._queue.qsize()

    async def cancel_job(self, job_id: str) -> JobRecord:
        job = self.db.get_job(job_id)
        if job is None:
            raise GatewayError(404, "not_found", "任务不存在")
        if job.status in TERMINAL_JOB_STATUSES:
            raise GatewayError(409, "conflict", f"任务已处于终态 ({job.status})，无法取消")

        if job.status == "queued":
            if self.db.cancel_queued_job(job_id):
                updated = self.db.get_job(job_id)
                assert updated is not None
                return updated
            job = self.db.get_job(job_id)
            assert job is not None
            if job.status in TERMINAL_JOB_STATUSES:
                raise GatewayError(409, "conflict", f"任务已处于终态 ({job.status})，无法取消")

        cancel_ev = self._active_cancel_events.get(job_id)
        if cancel_ev is not None:
            cancel_ev.set()

        done_ev = self._active_done_events.get(job_id)
        if done_ev is not None:
            try:
                await asyncio.wait_for(done_ev.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

        updated = self.db.get_job(job_id)
        assert updated is not None
        return updated

    async def _worker_loop(self) -> None:
        while not self._stopping:
            job_id = await self._queue.get()
            try:
                await self._process_job(job_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Worker 处理任务 %s 时发生未捕获异常", job_id)
            finally:
                self._queue.task_done()

    async def _process_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if job is None or job.status != "queued":
            return

        lease = await self.arbiter.acquire(
            kind=job.kind,
            key_id=job.key_id,
            job_id=job.id,
            wait_timeout=None,
        )

        released = False
        cancel_event = asyncio.Event()
        done_event = asyncio.Event()
        self._active_cancel_events[job_id] = cancel_event
        self._active_done_events[job_id] = done_event
        try:
            fresh_job = self.db.get_job(job_id)
            if fresh_job is None or fresh_job.status != "queued":
                lease.release(status="canceled", bill=False)
                released = True
                return

            requested_timeout = fresh_job.params_summary.get("timeout_seconds")
            try:
                _, effective_timeout = recheck_key_for_execution(
                    self.db,
                    fresh_job.key_id,
                    requested_timeout if isinstance(requested_timeout, int) else None,
                )
            except GatewayError as exc:
                lease.release(status="canceled", bill=False)
                released = True
                target_status = "timed_out" if exc.code == "quota_exceeded" else "canceled"
                self.db.update_job(
                    job_id,
                    status=target_status,
                    finished_at=utc_now_iso(),
                    error_code=exc.code,
                    error_message=exc.message,
                )
                return

            created_dt = parse_iso(fresh_job.created_at)
            now_dt = self._now_fn()
            queued_seconds = (
                round(max(0.0, (now_dt - created_dt).total_seconds()), 3)
                if created_dt is not None
                else 0.0
            )
            if not self.db.mark_job_running_if_queued(
                job_id,
                started_at=utc_now_iso(now_dt),
                queued_seconds=queued_seconds,
                timeout_seconds=effective_timeout,
            ):
                lease.release(status="canceled", bill=False)
                released = True
                return
            work_dir = Path(fresh_job.work_dir)

            if fresh_job.kind == "blender":
                params_dict = fresh_job.params_summary.get("params", {})
                result = await self.blender_backend.run_job(
                    job_id=job_id,
                    work_dir=work_dir,
                    params_dict=params_dict,
                    timeout_seconds=effective_timeout,
                    cancel_event=cancel_event,
                )
            elif fresh_job.kind == "comfyui":
                workflow = self._load_comfyui_workflow(work_dir)
                result = await self.comfyui_backend.run_job(
                    job_id=job_id,
                    work_dir=work_dir,
                    workflow=workflow,
                    timeout_seconds=effective_timeout,
                    cancel_event=cancel_event,
                    on_prompt_id=lambda pid: self.db.update_job(job_id, prompt_id=pid),
                )
            elif fresh_job.kind == "video":
                if self.video_backend is None:
                    result = BackendResult(
                        status="failed",
                        error_code="misconfigured",
                        error_message="视频后端未初始化",
                        artifacts=[],
                    )
                else:
                    params_dict = fresh_job.params_summary.get("params", {})
                    result = await self.video_backend.run_job(
                        job_id=job_id,
                        work_dir=work_dir,
                        params_dict=params_dict,
                        params_summary=fresh_job.params_summary,
                        timeout_seconds=effective_timeout,
                        cancel_event=cancel_event,
                    )
            elif fresh_job.kind in TRAINING_JOB_KINDS:
                if self.training_backend is None:
                    result = BackendResult(
                        status="failed",
                        error_code="misconfigured",
                        error_message="训练后端未初始化",
                        artifacts=[],
                    )
                else:
                    result = await self.training_backend.run_job(
                        job_id=job_id,
                        key_id=fresh_job.key_id,
                        work_dir=work_dir,
                        timeout_seconds=effective_timeout,
                        cancel_event=cancel_event,
                    )
            else:
                result = BackendResult(
                    status="failed",
                    error_code="invalid_request",
                    error_message=f"未知任务类型: {fresh_job.kind}",
                    artifacts=[],
                )

            gpu_seconds = lease.release(status=result.status, bill=True)
            released = True
            self.db.update_job(
                job_id,
                status=result.status,
                finished_at=utc_now_iso(),
                gpu_seconds=gpu_seconds,
                error_code=result.error_code,
                error_message=result.error_message,
                prompt_id=result.prompt_id,
                artifacts=result.artifacts if result.artifacts is not None else [],
            )
        except asyncio.CancelledError:
            if not released:
                gpu_seconds = lease.release(status="failed", bill=True)
                released = True
                self.db.update_job(
                    job_id,
                    status="failed",
                    finished_at=utc_now_iso(),
                    gpu_seconds=gpu_seconds,
                    error_code="gateway_restarted",
                    error_message="网关停止导致任务中断",
                )
            raise
        except Exception as exc:
            logger.exception("执行任务 %s 失败", job_id)
            if not released:
                gpu_seconds = lease.release(status="failed", bill=True)
                released = True
            else:
                gpu_seconds = 0
            self.db.update_job(
                job_id,
                status="failed",
                finished_at=utc_now_iso(),
                gpu_seconds=gpu_seconds,
                error_code="internal_error",
                error_message="任务执行内部异常",
            )
        finally:
            if not released:
                lease.release(status="failed", bill=False)
            self._active_cancel_events.pop(job_id, None)
            self._active_done_events.pop(job_id, None)
            done_event.set()

    def _load_comfyui_workflow(self, work_dir: Path) -> dict[str, Any]:
        import json

        wf_path = work_dir / "workflow.json"
        return json.loads(wf_path.read_text(encoding="utf-8"))

    def cleanup_expired_jobs(self) -> int:
        days = self.settings.job_retention_days
        if days <= 0:
            return 0
        cutoff = (self._now_fn() - timedelta(days=days)).isoformat(timespec="seconds")
        expired = self.db.list_expired_jobs(cutoff)
        removed = 0
        for job in expired:
            job_dir = self.settings.jobs_dir / job.id
            try:
                if job_dir.exists() or job_dir.is_symlink():
                    safe_rmtree_no_follow(job_dir, self.settings.jobs_dir)
                self.db.delete_job_record(job.id)
                removed += 1
            except Exception as exc:
                logger.warning("清理过期任务 %s 失败: %s", job.id, exc)
        return removed

    def cleanup_expired_artifacts(self, now: datetime | None = None) -> int:
        hours = self.settings.artifact_retention_hours
        if hours <= 0:
            return 0
        effective_now = now if now is not None else self._now_fn()
        cutoff = utc_now_iso(effective_now - timedelta(hours=hours))
        expired = self.db.list_jobs_pending_artifact_cleanup(cutoff)
        removed = 0
        for job in expired:
            output_dir = self.settings.jobs_dir / job.id / "work" / "output"
            try:
                if output_dir.exists() or output_dir.is_symlink():
                    safe_rmtree_no_follow(output_dir, self.settings.jobs_dir)
                self.db.mark_job_artifacts_cleaned(job.id, utc_now_iso(effective_now))
                removed += 1
            except Exception as exc:
                logger.warning("清理过期产物 %s 失败: %s", job.id, exc)
        if removed:
            logger.info("已自动清理 %d 个任务的过期产物（保留 %d 小时）", removed, hours)
        return removed

    async def _artifact_cleanup_loop(self) -> None:
        interval = max(30, self.settings.artifact_cleanup_interval_seconds)
        while not self._stopping:
            await asyncio.sleep(interval)
            try:
                self.cleanup_expired_artifacts()
            except Exception:
                logger.exception("定期清理过期产物失败")

    async def _cleanup_loop(self) -> None:
        interval = max(60, self.settings.retention_cleanup_interval_seconds)
        while not self._stopping:
            await asyncio.sleep(interval)
            try:
                self.cleanup_expired_jobs()
            except Exception:
                logger.exception("定期清理过期任务失败")

    def check_quota_reset(self, now: datetime | None = None) -> QuotaResetResult:
        effective_now = now if now is not None else self._now_fn()
        result = self.db.try_auto_reset_quotas(
            interval_days=self.settings.quota_reset_interval_days,
            is_busy_fn=lambda: self.arbiter.is_busy,
            now=effective_now,
        )
        if result.reset_performed:
            logger.info(
                "已执行周期性 GPU 配额重置: 清零 %d 个 Key，last=%s，next=%s",
                result.reset_keys_count,
                result.last_quota_reset_at,
                result.next_quota_reset_at,
            )
        elif result.pending:
            logger.info("GPU 配额重置已到期但当前 GPU 占用中，延后至空闲后执行")
        return result

    async def _quota_reset_loop(self) -> None:
        interval = self.settings.quota_reset_check_interval_seconds
        while not self._stopping:
            await asyncio.sleep(interval)
            try:
                self.check_quota_reset()
            except Exception:
                logger.exception("周期性检查 GPU 配额重置失败")
