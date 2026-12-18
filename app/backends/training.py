from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from app.backends.artifacts import collect_artifacts
from app.backends.blender import BackendResult
from app.config import Settings
from app.containers import measure_directory_bytes_no_follow
from app.db import Database
from app.security import safe_resolve_under
from app.training import iter_metrics_events, sha256_file

logger = logging.getLogger("gpu_gateway")

_CHECKPOINT_FILENAME_RE = re.compile(r"^checkpoint-\d+\.pt$")


@dataclass(frozen=True)
class TrainingRunnerResult:
    returncode: int | None
    guard_reason: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class TrainingRunRequest:
    job_id: str
    kind: str
    work_dir: Path
    output_dir: Path
    state_dir: Path
    project_dir: Path
    model_dir: Path | None
    data_dir: Path | None
    probe_dir: Path | None
    resume_checkpoint: Path | None
    recipe: dict[str, Any]
    device: str
    runtime_profile: str
    script_dir: Path | None = None
    entrypoint: str | None = None
    script_args: tuple[str, ...] = ()
    script_sha256: str | None = None


class TrainingRunner(Protocol):
    async def run(
        self,
        request: TrainingRunRequest,
        *,
        timeout_seconds: int,
        cancel_event: asyncio.Event,
    ) -> TrainingRunnerResult: ...

    async def cleanup_orphans(self) -> None: ...


def _fmt_bool_arg(argv: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        argv.append(flag)


def build_training_cli_args(
    request: TrainingRunRequest,
    *,
    output_path: str = "/training/output",
    model_path: str = "/training/model",
    data_path: str = "/training/data",
    probe_path: str = "/training/probe",
    resume_path: str = "/training/resume.pt",
) -> list[str]:
    kind = request.kind
    recipe = request.recipe
    device = request.device
    argv: list[str] = []

    if kind == "custom":
        if not request.entrypoint:
            raise ValueError("custom training requires entrypoint")
        argv.append(request.entrypoint)
        argv.extend(str(arg) for arg in request.script_args)
        return argv

    if kind == "assoc_train":
        argv.extend(["scripts/train.py", "--device", device, "--output", output_path])
        if not recipe.get("tiny"):
            argv.extend(["--model-dir", model_path])
        argv.extend(["--data", data_path])
        argv.extend(["--steps", str(int(recipe["steps"]))])
        argv.extend(["--warmup-steps", str(int(recipe["warmup_steps"]))])
        argv.extend(["--batch-size", str(int(recipe["batch_size"]))])
        argv.extend(["--max-length", str(int(recipe["max_length"]))])
        argv.extend(["--eval-every", str(int(recipe["eval_every"]))])
        argv.extend(["--eval-size", str(int(recipe["eval_size"]))])
        argv.extend(["--calibration-size", str(int(recipe["calibration_size"]))])
        argv.extend(["--seed", str(int(recipe["seed"]))])
        argv.extend(["--router-supervision", str(recipe["router_supervision"])])
        argv.extend(["--oracle-mode", str(recipe["oracle_mode"])])
        argv.extend(["--oracle-weight", str(float(recipe["oracle_weight"]))])
        argv.extend(["--policy-weight", str(float(recipe["policy_weight"]))])
        argv.extend(["--oracle-min-gain", str(float(recipe["oracle_min_gain"]))])
        argv.extend(["--oracle-refresh-every", str(int(recipe["oracle_refresh_every"]))])
        argv.extend(["--router-lr", str(float(recipe["router_lr"]))])
        argv.extend(["--film-lr", str(float(recipe["film_lr"]))])
        argv.extend(["--clip", str(float(recipe["clip"]))])
        argv.extend(["--backbone-lr", str(float(recipe["backbone_lr"]))])
        argv.extend(["--max-skip-mlp", str(int(recipe["max_skip_mlp"]))])
        argv.extend(["--assoc-stride", str(int(recipe["assoc_stride"]))])
        max_trigger = recipe.get("max_trigger_tokens")
        if max_trigger is not None:
            argv.extend([
                "--max-trigger-tokens",
                json.dumps(max_trigger, separators=(",", ":"), ensure_ascii=False),
            ])
        _fmt_bool_arg(argv, "--tiny", bool(recipe.get("tiny")))
        _fmt_bool_arg(argv, "--train-backbone", bool(recipe.get("train_backbone")))
        _fmt_bool_arg(argv, "--no-routing", bool(recipe.get("no_routing")))
        if request.resume_checkpoint is not None:
            argv.extend(["--resume", resume_path])
        return argv

    if kind == "assoc_retriever":
        argv.extend([
            "scripts/train_retriever.py",
            "--probe", probe_path,
            "--output", output_path,
            "--device", device,
            "--mode", str(recipe["mode"]),
            "--hidden", str(int(recipe["hidden"])),
            "--temperature", str(float(recipe["temperature"])),
            "--epochs", str(int(recipe["epochs"])),
            "--batch-size", str(int(recipe["batch_size"])),
            "--lr", str(float(recipe["lr"])),
            "--seed", str(int(recipe["seed"])),
        ])
        if request.resume_checkpoint is not None:
            argv.extend(["--resume", resume_path])
        return argv

    if kind == "assoc_probe":
        argv.extend(["scripts/probe.py", "--device", device, "--output", output_path])
        if not recipe.get("tiny"):
            argv.extend(["--model-dir", model_path])
        argv.extend(["--data", data_path])
        argv.extend(["--sequences", str(int(recipe["sequences"]))])
        argv.extend(["--tokens-per-sequence", str(int(recipe["tokens_per_sequence"]))])
        argv.extend(["--batch-size", str(int(recipe["batch_size"]))])
        argv.extend(["--max-length", str(int(recipe["max_length"]))])
        argv.extend(["--window", str(int(recipe["window"]))])
        argv.extend(["--radius", str(int(recipe["radius"]))])
        if recipe.get("blocks") is not None:
            argv.append("--blocks")
            argv.extend(str(int(b)) for b in recipe["blocks"])
        else:
            argv.append("--strides")
            argv.extend(str(int(s)) for s in (recipe.get("strides") or [3]))
        argv.extend(["--bootstrap", str(int(recipe["bootstrap"]))])
        argv.extend(["--min-gain", str(float(recipe["min_gain"]))])
        argv.extend(["--seed", str(int(recipe["seed"]))])
        _fmt_bool_arg(argv, "--tiny", bool(recipe.get("tiny")))
        _fmt_bool_arg(argv, "--natural", bool(recipe.get("natural")))
        return argv

    raise ValueError(f"unsupported training kind: {kind}")


def _read_log_tail(log_path: Path, max_chars: int = 400) -> str:
    if log_path.is_symlink() or not log_path.is_file():
        return ""
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 16384))
            data = fh.read().decode("utf-8", errors="replace")
    except Exception:
        return ""
    lines = [line.strip() for line in data.splitlines() if line.strip()]
    if not lines:
        return ""
    tail = lines[-1]
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


class DockerTrainingRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_docker_command(self, request: TrainingRunRequest) -> list[str]:
        settings = self.settings
        container_name = f"gpugw-train-{request.job_id}"
        cli_args = build_training_cli_args(request)
        cmd: list[str] = [
            settings.training_docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--label",
            "managed_by=gpu-gateway-training",
            "--label",
            f"gw_job_id={request.job_id}",
            "--gpus",
            settings.training_gpus,
            "--network",
            "none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
            settings.effective_training_user,
            "--cpus",
            f"{settings.training_cpu_cores:g}",
            "--memory",
            f"{settings.training_memory_mib}m",
            "--memory-swap",
            f"{settings.training_memory_mib}m",
            "--pids-limit",
            str(settings.training_pids_limit),
            "--shm-size",
            f"{settings.training_shm_size_mib}m",
            "-v",
            f"{request.project_dir.resolve()}:/training/project:ro",
            "-v",
            f"{request.output_dir.resolve()}:/training/output:rw",
            "-v",
            f"{request.state_dir.resolve()}:/training/state:rw",
            "-w",
            "/training/custom" if request.kind == "custom" else "/training/project",
            "-e",
            "HOME=/training/state/home",
            "-e",
            "TMPDIR=/training/state/tmp",
            "-e",
            (
                "PYTHONPATH=/training/custom:/training/project/src"
                if request.kind == "custom"
                else "PYTHONPATH=/training/project/src"
            ),
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
            "-e",
            "USE_HUB_KERNELS=NO",
            "-e",
            "TOKENIZERS_PARALLELISM=false",
        ]
        if request.kind == "custom":
            if request.script_dir is None:
                raise ValueError("custom training requires script_dir")
            cmd.extend(["-v", f"{request.script_dir.resolve()}:/training/custom:ro"])
            cmd.extend([
                "-e",
                "TRAINING_KIND=custom",
                "-e",
                "TRAINING_OUTPUT_DIR=/training/output",
                "-e",
                "PYTHONUNBUFFERED=1",
                "-e",
                f"TRAINING_RECIPE_JSON={json.dumps(request.recipe, ensure_ascii=False, separators=(',', ':'))}",
            ])
            if request.model_dir is not None:
                cmd.extend(["-e", "TRAINING_MODEL_DIR=/training/model"])
            if request.data_dir is not None:
                cmd.extend(["-e", "TRAINING_DATA_DIR=/training/data"])
        if request.model_dir is not None:
            cmd.extend(["-v", f"{request.model_dir.resolve()}:/training/model:ro"])
        if request.data_dir is not None:
            cmd.extend(["-v", f"{request.data_dir.resolve()}:/training/data:ro"])
        if request.probe_dir is not None:
            cmd.extend(["-v", f"{request.probe_dir.resolve()}:/training/probe:ro"])
        if request.resume_checkpoint is not None:
            cmd.extend(["-v", f"{request.resume_checkpoint.resolve()}:/training/resume.pt:ro"])
        cmd.append(settings.training_image)
        cmd.extend(["python", "-u", *cli_args] if request.kind == "custom" else ["python", *cli_args])
        return cmd

    async def _force_remove_container(self, container_name: str) -> None:
        try:
            proc = await asyncio.create_subprocess_exec(
                self.settings.training_docker_bin,
                "rm",
                "-f",
                container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=10.0)
        except Exception as exc:
            logger.warning("清理训练容器 %s 失败: %s", container_name, exc)

    async def _terminate_process(
        self,
        proc: asyncio.subprocess.Process,
        container_name: str,
    ) -> None:
        await self._force_remove_container(container_name)
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                pass

    async def run(
        self,
        request: TrainingRunRequest,
        *,
        timeout_seconds: int,
        cancel_event: asyncio.Event,
    ) -> TrainingRunnerResult:
        settings = self.settings
        if not settings.training_image:
            return TrainingRunnerResult(
                returncode=None,
                guard_reason="misconfigured",
                message="未配置 TRAINING_IMAGE，无法启动训练容器",
            )
        if request.kind == "custom":
            if request.script_dir is None or not request.entrypoint:
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="misconfigured",
                    message="自定义训练任务缺少脚本快照或入口文件",
                )
            script_root = request.script_dir
            if script_root.is_symlink() or not script_root.is_dir():
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="misconfigured",
                    message="自定义训练脚本目录不存在",
                )
            try:
                script_path = safe_resolve_under(script_root, request.entrypoint)
            except Exception:
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="misconfigured",
                    message="自定义训练脚本入口路径非法",
                )
            if script_path.is_symlink() or not script_path.is_file():
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="misconfigured",
                    message=f"自定义训练脚本缺少入口文件: {request.entrypoint}",
                )
            if request.script_sha256 and sha256_file(script_path) != request.script_sha256:
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="misconfigured",
                    message="自定义训练脚本哈希不一致",
                )
        else:
            script_rel = {
                "assoc_train": "scripts/train.py",
                "assoc_retriever": "scripts/train_retriever.py",
                "assoc_probe": "scripts/probe.py",
            }.get(request.kind)
            if script_rel is None:
                return TrainingRunnerResult(returncode=None, guard_reason="misconfigured", message="未知训练任务类型")
            project_root = request.project_dir
            if project_root.is_symlink() or not project_root.is_dir():
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="misconfigured",
                    message="训练项目目录不存在，请检查 TRAINING_PROJECT_DIR",
                )
            script_path = project_root / script_rel
            if script_path.is_symlink() or not script_path.is_file():
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="misconfigured",
                    message=f"训练项目缺少 {script_rel}",
                )

        container_name = f"gpugw-train-{request.job_id}"
        log_path = request.work_dir / "train.log"
        docker_cmd = self.build_docker_command(request)
        deadline_mono = time.monotonic() + timeout_seconds
        proc: asyncio.subprocess.Process | None = None
        with log_path.open("wb") as log_fh:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *docker_cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            except OSError as exc:
                return TrainingRunnerResult(
                    returncode=None,
                    guard_reason="runner_error",
                    message=f"启动训练容器失败: {type(exc).__name__}",
                )
            wait_task = asyncio.create_task(proc.wait())
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                while True:
                    if wait_task.done():
                        return TrainingRunnerResult(returncode=wait_task.result())
                    if cancel_event.is_set():
                        await self._terminate_process(proc, container_name)
                        return TrainingRunnerResult(returncode=None, guard_reason="canceled")
                    remaining = deadline_mono - time.monotonic()
                    if remaining <= 0:
                        await self._terminate_process(proc, container_name)
                        return TrainingRunnerResult(returncode=None, guard_reason="timed_out")
                    try:
                        output_bytes = measure_directory_bytes_no_follow(request.output_dir)
                    except Exception:
                        output_bytes = 0
                    if output_bytes > settings.training_max_output_bytes:
                        await self._terminate_process(proc, container_name)
                        return TrainingRunnerResult(
                            returncode=None,
                            guard_reason="output_limit_exceeded",
                            message=(
                                f"训练输出超过大小上限 ({settings.training_max_output_bytes} bytes)"
                            ),
                        )
                    done, _pending = await asyncio.wait(
                        [wait_task, cancel_task],
                        timeout=min(1.0, max(0.05, remaining)),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if wait_task in done:
                        return TrainingRunnerResult(returncode=wait_task.result())
                    if cancel_task in done and cancel_event.is_set():
                        if wait_task.done():
                            return TrainingRunnerResult(returncode=wait_task.result())
                        await self._terminate_process(proc, container_name)
                        return TrainingRunnerResult(returncode=None, guard_reason="canceled")
            except asyncio.CancelledError:
                await self._terminate_process(proc, container_name)
                raise
            finally:
                if not wait_task.done():
                    wait_task.cancel()
                if not cancel_task.done():
                    cancel_task.cancel()
                for task in (wait_task, cancel_task):
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass

    async def cleanup_orphans(self) -> None:
        settings = self.settings
        try:
            proc = await asyncio.create_subprocess_exec(
                settings.training_docker_bin,
                "ps",
                "-aq",
                "--filter",
                "label=managed_by=gpu-gateway-training",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=10.0)
            ids = [line.strip() for line in stdout.decode("utf-8", errors="replace").splitlines() if line.strip()]
            for cid in ids:
                await self._force_remove_container(cid)
            if ids:
                logger.info("已清理 %d 个遗留训练容器", len(ids))
        except Exception as exc:
            logger.warning("清理遗留训练容器失败: %s", exc)


class TrainingBackend:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        runner: TrainingRunner | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.runner: TrainingRunner = runner or DockerTrainingRunner(settings)

    async def cleanup_orphans(self) -> None:
        try:
            await self.runner.cleanup_orphans()
        except Exception as exc:
            logger.warning("训练遗留容器清理失败: %s", exc)

    def _build_request(self, detail_spec: dict[str, Any], work_dir: Path) -> TrainingRunRequest:
        settings = self.settings
        kind = detail_spec["kind"]
        output_dir = work_dir / "output"
        state_dir = work_dir / "state"
        model_dir: Path | None = None
        data_dir: Path | None = None
        probe_dir: Path | None = None
        if detail_spec.get("base_model"):
            model_dir = settings.resolved_training_models_dir / detail_spec["base_model"]
        if detail_spec.get("dataset"):
            data_dir = settings.resolved_training_datasets_dir / detail_spec["dataset"]
        if detail_spec.get("probe_job_id"):
            probe_dir = settings.jobs_dir / detail_spec["probe_job_id"] / "work" / "output"
        resume_checkpoint: Path | None = None
        resume = detail_spec.get("resume")
        if isinstance(resume, dict) and resume:
            resume_checkpoint = (
                settings.jobs_dir
                / str(resume["job_id"])
                / "work"
                / "output"
                / str(resume["filename"])
            )
        return TrainingRunRequest(
            job_id="",
            kind=kind,
            work_dir=work_dir,
            output_dir=output_dir,
            state_dir=state_dir,
            project_dir=settings.resolved_training_project_dir,
            model_dir=model_dir,
            data_dir=data_dir,
            probe_dir=probe_dir,
            resume_checkpoint=resume_checkpoint,
            recipe=dict(detail_spec.get("recipe") or {}),
            device=str(detail_spec.get("device") or settings.training_device),
            runtime_profile=settings.training_runtime_profile,
            script_dir=(work_dir / "custom") if kind == "custom" else None,
            entrypoint=detail_spec.get("entrypoint") if kind == "custom" else None,
            script_args=tuple(detail_spec.get("script_args") or []) if kind == "custom" else (),
            script_sha256=detail_spec.get("script_sha256") if kind == "custom" else None,
        )

    def _register_checkpoints(
        self,
        *,
        job_id: str,
        key_id: str,
        kind: str,
        output_dir: Path,
    ) -> None:
        if kind not in ("assoc_train", "assoc_retriever"):
            return
        latest: dict[str, int] = {}
        for event in iter_metrics_events(output_dir, from_tail=True):
            if event.get("event") != "checkpoint":
                continue
            filename = event.get("filename")
            if not isinstance(filename, str) or not _CHECKPOINT_FILENAME_RE.match(filename):
                continue
            value = event.get("step") if kind == "assoc_train" else event.get("epoch")
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                continue
            latest[filename] = value
        for filename, step_or_epoch in latest.items():
            try:
                target = safe_resolve_under(output_dir, filename)
            except Exception:
                continue
            if target.is_symlink() or not target.is_file():
                continue
            size = target.stat().st_size
            if size > self.settings.training_max_checkpoint_bytes:
                logger.warning("跳过过大的训练 checkpoint %s (%d bytes)", filename, size)
                continue
            try:
                digest = sha256_file(target)
            except Exception as exc:
                logger.warning("计算训练 checkpoint 哈希失败 %s: %s", filename, exc)
                continue
            try:
                self.db.register_training_checkpoint(
                    job_id=job_id,
                    key_id=key_id,
                    kind=kind,
                    filename=filename,
                    step_or_epoch=step_or_epoch,
                    sha256=digest,
                    size_bytes=size,
                    schema_version=1,
                )
            except Exception as exc:
                logger.warning("登记训练 checkpoint 失败 %s: %s", filename, exc)

    async def run_job(
        self,
        *,
        job_id: str,
        key_id: str,
        work_dir: Path,
        timeout_seconds: int,
        cancel_event: asyncio.Event,
    ) -> BackendResult:
        detail = self.db.get_training_job(job_id)
        if detail is None:
            return BackendResult(
                status="failed",
                error_code="invalid_request",
                error_message="训练任务元数据缺失",
                artifacts=[],
            )
        output_dir = work_dir / "output"
        state_dir = work_dir / "state"
        for directory in (output_dir, state_dir, state_dir / "home", state_dir / "tmp"):
            directory.mkdir(parents=True, exist_ok=True)
        request = self._build_request(detail.spec, work_dir)
        request = replace(request, job_id=job_id)
        if request.resume_checkpoint is not None:
            if request.resume_checkpoint.is_symlink() or not request.resume_checkpoint.is_file():
                return BackendResult(
                    status="failed",
                    error_code="checkpoint_integrity_error",
                    error_message="待恢复 checkpoint 文件缺失",
                    artifacts=collect_artifacts(output_dir),
                )

        runner_result: TrainingRunnerResult
        try:
            runner_result = await self.runner.run(
                request,
                timeout_seconds=timeout_seconds,
                cancel_event=cancel_event,
            )
        except asyncio.CancelledError:
            self._register_checkpoints(
                job_id=job_id,
                key_id=key_id,
                kind=detail.kind,
                output_dir=output_dir,
            )
            raise
        except Exception as exc:
            logger.exception("训练任务 %s 执行异常", job_id)
            runner_result = TrainingRunnerResult(
                returncode=None,
                guard_reason="runner_error",
                message=f"训练执行异常: {type(exc).__name__}",
            )

        try:
            (work_dir / "runner_result.json").write_text(
                json.dumps(
                    {
                        "returncode": runner_result.returncode,
                        "exit_code": runner_result.returncode,
                        "guard_reason": runner_result.guard_reason,
                        "message": runner_result.message,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
        artifacts = collect_artifacts(output_dir)
        self._register_checkpoints(
            job_id=job_id,
            key_id=key_id,
            kind=detail.kind,
            output_dir=output_dir,
        )
        log_path = work_dir / "train.log"

        guard = runner_result.guard_reason
        if guard == "canceled":
            return BackendResult(status="canceled", error_code="canceled", error_message="任务已取消", artifacts=artifacts)
        if guard == "timed_out":
            return BackendResult(status="timed_out", error_code="timed_out", error_message="训练任务执行超时", artifacts=artifacts)
        if guard == "output_limit_exceeded":
            return BackendResult(
                status="failed",
                error_code="output_limit_exceeded",
                error_message=runner_result.message or "训练输出超过大小上限",
                artifacts=artifacts,
            )
        if guard == "misconfigured":
            return BackendResult(
                status="failed",
                error_code="misconfigured",
                error_message=runner_result.message or "训练运行环境未正确配置",
                artifacts=artifacts,
            )
        if guard is not None:
            return BackendResult(
                status="failed",
                error_code=guard,
                error_message=runner_result.message or "训练执行器错误",
                artifacts=artifacts,
            )
        if runner_result.returncode != 0:
            tail = _read_log_tail(log_path)
            message = f"训练脚本退出码非零 ({runner_result.returncode})"
            if tail:
                message = f"{message}: {tail}"
            return BackendResult(
                status="failed",
                error_code="training_failed",
                error_message=message[:500],
                artifacts=artifacts,
            )

        summary_path = output_dir / "summary.json"
        if detail.kind == "custom":
            # 自定义训练脚本只需正常退出；如写了 summary.json 则由结果接口原样返回。
            return BackendResult(status="succeeded", artifacts=artifacts)
        if summary_path.is_symlink() or not summary_path.is_file():
            return BackendResult(
                status="failed",
                error_code="training_incomplete",
                error_message="训练脚本正常退出但缺少 summary.json",
                artifacts=artifacts,
            )
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return BackendResult(
                status="failed",
                error_code="training_incomplete",
                error_message="训练 summary.json 无法解析",
                artifacts=artifacts,
            )
        if not isinstance(summary, dict) or summary.get("status") != "ok":
            err = summary.get("error") if isinstance(summary, dict) else None
            message = f"训练未成功: {str(err)[:300]}" if err else "训练未成功（summary.status 非 ok）"
            return BackendResult(
                status="failed",
                error_code="training_failed",
                error_message=message,
                artifacts=artifacts,
            )
        return BackendResult(status="succeeded", artifacts=artifacts)
