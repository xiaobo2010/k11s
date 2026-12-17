from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from app.backends.artifacts import collect_artifacts
from app.backends.blender import BackendResult
from app.backends.systemd import SystemdController
from app.config import Settings
from app.security import safe_resolve_under, sanitize_filename

logger = logging.getLogger("gpu_gateway")


class ComfyUIBackend:
    def __init__(
        self,
        settings: Settings,
        systemd: SystemdController,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.systemd = systemd
        self.transport = transport

    def _make_client(self, timeout: float = 30.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.settings.comfyui_url,
            timeout=timeout,
            transport=self.transport,
        )

    async def _sleep_with_cancel(self, delay: float, cancel_event: asyncio.Event) -> bool:
        try:
            await asyncio.wait_for(cancel_event.wait(), timeout=delay)
            return True
        except asyncio.TimeoutError:
            return False

    async def _ensure_ready(
        self,
        client: httpx.AsyncClient,
        deadline_mono: float,
        cancel_event: asyncio.Event,
    ) -> str | None:
        async def _probe() -> bool:
            try:
                resp = await client.get("/system_stats", timeout=3.0)
                return resp.status_code == 200
            except Exception:
                return False

        if await _probe():
            return None

        if not self.settings.comfyui_auto_start:
            return "ComfyUI 服务未运行且未开启自动启动"

        await self.systemd.start_service("comfyui.service")
        start_deadline = min(
            deadline_mono,
            time.monotonic() + self.settings.service_start_timeout_seconds,
        )
        while time.monotonic() < start_deadline:
            if cancel_event.is_set():
                return "canceled"
            if await _probe():
                return None
            remaining = start_deadline - time.monotonic()
            if remaining <= 0:
                break
            canceled = await self._sleep_with_cancel(min(0.5, remaining), cancel_event)
            if canceled:
                return "canceled"

        if time.monotonic() >= deadline_mono:
            return "timed_out"
        return "ComfyUI 服务启动超时"

    async def _upload_inputs(self, client: httpx.AsyncClient, input_dir: Path) -> None:
        if not input_dir.is_dir():
            return
        for file_path in sorted(input_dir.iterdir()):
            if file_path.is_symlink() or not file_path.is_file():
                continue
            ctype, _ = mimetypes.guess_type(file_path.name)
            with open(file_path, "rb") as fh:
                resp = await client.post(
                    "/upload/image",
                    files={"image": (file_path.name, fh, ctype or "application/octet-stream")},
                    data={"overwrite": "true"},
                    timeout=60.0,
                )
            if resp.status_code >= 400:
                raise RuntimeError(f"上传输入文件 {file_path.name} 到 ComfyUI 失败 ({resp.status_code})")

    async def _interrupt_best_effort(self, client: httpx.AsyncClient) -> None:
        try:
            await client.post("/interrupt", timeout=5.0)
        except Exception as exc:
            logger.warning("ComfyUI interrupt 调用失败: %s", exc)

    async def _cleanup_after_job(self) -> None:
        try:
            async with self._make_client(timeout=10.0) as client:
                await client.post(
                    "/free",
                    json={"unload_models": True, "free_memory": True},
                    timeout=10.0,
                )
        except Exception as exc:
            logger.warning("ComfyUI /free 释放显存失败: %s", exc)

        if self.settings.comfyui_stop_after_job:
            try:
                await self.systemd.stop_service("comfyui.service")
            except Exception as exc:
                logger.warning("停止 comfyui.service 失败: %s", exc)

    async def run_job(
        self,
        *,
        job_id: str,
        work_dir: Path,
        workflow: dict[str, Any],
        timeout_seconds: int,
        cancel_event: asyncio.Event,
        on_prompt_id: Callable[[str], None] | None = None,
    ) -> BackendResult:
        input_dir = work_dir / "input"
        output_dir = work_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        deadline_mono = time.monotonic() + timeout_seconds
        prompt_id: str | None = None

        try:
            async with self._make_client(timeout=30.0) as client:
                ready_err = await self._ensure_ready(client, deadline_mono, cancel_event)
                if ready_err == "canceled":
                    return BackendResult(status="canceled", error_code="canceled", error_message="任务已取消", artifacts=[])
                if ready_err == "timed_out":
                    return BackendResult(status="timed_out", error_code="timed_out", error_message="ComfyUI 启动等待超时", artifacts=[])
                if ready_err is not None:
                    return BackendResult(status="failed", error_code="backend_unavailable", error_message=ready_err, artifacts=[])

                if cancel_event.is_set():
                    return BackendResult(status="canceled", error_code="canceled", error_message="任务已取消", artifacts=[])

                await self._upload_inputs(client, input_dir)

                resp = await client.post(
                    "/prompt",
                    json={"prompt": workflow, "client_id": f"gpu-gateway-{job_id}"},
                    timeout=30.0,
                )
                try:
                    prompt_data = resp.json()
                except Exception:
                    prompt_data = {}

                if resp.status_code >= 400:
                    err_detail = prompt_data.get("error") or resp.text[:300]
                    return BackendResult(
                        status="failed",
                        error_code="comfyui_prompt_rejected",
                        error_message=f"ComfyUI 拒绝提交工作流 ({resp.status_code}): {err_detail}",
                        artifacts=[],
                    )

                node_errors = prompt_data.get("node_errors")
                if node_errors:
                    summary = json.dumps(node_errors, ensure_ascii=False)[:400]
                    return BackendResult(
                        status="failed",
                        error_code="comfyui_node_error",
                        error_message=f"ComfyUI 节点校验失败: {summary}",
                        artifacts=[],
                    )

                prompt_id_raw = prompt_data.get("prompt_id")
                if not isinstance(prompt_id_raw, str) or not prompt_id_raw:
                    return BackendResult(
                        status="failed",
                        error_code="comfyui_invalid_response",
                        error_message="ComfyUI 未返回有效 prompt_id",
                        artifacts=[],
                    )
                prompt_id = prompt_id_raw
                if on_prompt_id is not None:
                    on_prompt_id(prompt_id)

                entry: dict[str, Any] | None = None
                while True:
                    if cancel_event.is_set():
                        await self._interrupt_best_effort(client)
                        return BackendResult(
                            status="canceled",
                            error_code="canceled",
                            error_message="任务已取消",
                            prompt_id=prompt_id,
                            artifacts=[],
                        )
                    remaining = deadline_mono - time.monotonic()
                    if remaining <= 0:
                        await self._interrupt_best_effort(client)
                        return BackendResult(
                            status="timed_out",
                            error_code="timed_out",
                            error_message="ComfyUI 任务执行超时",
                            prompt_id=prompt_id,
                            artifacts=[],
                        )

                    hist_resp = await client.get(f"/history/{prompt_id}", timeout=min(15.0, max(1.0, remaining)))
                    if hist_resp.status_code == 200:
                        hist_data = hist_resp.json()
                        if isinstance(hist_data, dict) and prompt_id in hist_data:
                            candidate = hist_data[prompt_id]
                            if isinstance(candidate, dict):
                                status_info = candidate.get("status") or {}
                                status_str = status_info.get("status_str")
                                completed = status_info.get("completed")
                                if status_str == "error":
                                    msgs = status_info.get("messages") or []
                                    summary = json.dumps(msgs, ensure_ascii=False)[:400]
                                    return BackendResult(
                                        status="failed",
                                        error_code="comfyui_execution_error",
                                        error_message=f"ComfyUI 执行错误: {summary}",
                                        prompt_id=prompt_id,
                                        artifacts=[],
                                    )
                                if completed is True or status_str == "success" or (candidate.get("outputs") and not status_info):
                                    entry = candidate
                                    break

                    canceled = await self._sleep_with_cancel(
                        min(self.settings.comfyui_poll_interval_seconds, max(0.05, deadline_mono - time.monotonic())),
                        cancel_event,
                    )
                    if canceled:
                        await self._interrupt_best_effort(client)
                        return BackendResult(
                            status="canceled",
                            error_code="canceled",
                            error_message="任务已取消",
                            prompt_id=prompt_id,
                            artifacts=[],
                        )

                await self._download_outputs(client, entry, output_dir, deadline_mono)
                artifacts = collect_artifacts(output_dir)
                return BackendResult(
                    status="succeeded",
                    prompt_id=prompt_id,
                    artifacts=artifacts,
                )
        except asyncio.TimeoutError:
            return BackendResult(
                status="timed_out",
                error_code="timed_out",
                error_message="ComfyUI 下载输出文件超时",
                prompt_id=prompt_id,
                artifacts=collect_artifacts(output_dir),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("ComfyUI 任务 %s 执行异常", job_id)
            return BackendResult(
                status="failed",
                error_code="comfyui_error",
                error_message="ComfyUI 执行失败",
                prompt_id=prompt_id,
                artifacts=collect_artifacts(output_dir),
            )
        finally:
            await self._cleanup_after_job()

    async def _download_outputs(
        self,
        client: httpx.AsyncClient,
        entry: dict[str, Any],
        output_dir: Path,
        deadline_mono: float,
    ) -> None:
        outputs = entry.get("outputs") or {}
        if not isinstance(outputs, dict):
            return
        max_output_bytes = self.settings.max_output_bytes
        total_bytes = 0
        idx = 0
        for node_id, node_out in outputs.items():
            if not isinstance(node_out, dict):
                continue
            for items in node_out.values():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict) or "filename" not in item:
                        continue
                    raw_filename = str(item["filename"])
                    if not raw_filename or not raw_filename.strip():
                        raise RuntimeError("ComfyUI 输出文件名为空")
                    subfolder = str(item.get("subfolder", ""))
                    item_type = str(item.get("type", "output"))
                    safe_name = sanitize_filename(raw_filename)
                    target = safe_resolve_under(output_dir, safe_name)
                    if target.exists():
                        safe_prefix = sanitize_filename(str(node_id), default=str(idx))
                        target = safe_resolve_under(output_dir, f"{safe_prefix}_{safe_name}")
                        if target.exists():
                            target = safe_resolve_under(output_dir, f"{idx}_{safe_prefix}_{safe_name}")
                    idx += 1

                    remaining = deadline_mono - time.monotonic()
                    if remaining <= 0:
                        raise asyncio.TimeoutError("下载 ComfyUI 输出文件超时")

                    try:
                        async with client.stream(
                            "GET",
                            "/view",
                            params={"filename": raw_filename, "subfolder": subfolder, "type": item_type},
                            timeout=remaining,
                        ) as resp:
                            if resp.status_code >= 400:
                                raise RuntimeError(f"下载 ComfyUI 输出文件 {raw_filename} 失败 ({resp.status_code})")
                            with open(target, "wb") as out_fh:
                                async for chunk in resp.aiter_bytes(chunk_size=262144):
                                    if time.monotonic() >= deadline_mono:
                                        raise asyncio.TimeoutError("下载 ComfyUI 输出文件超时")
                                    total_bytes += len(chunk)
                                    if total_bytes > max_output_bytes:
                                        raise RuntimeError(
                                            f"ComfyUI 输出超过大小上限 ({max_output_bytes} bytes)"
                                        )
                                    out_fh.write(chunk)
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
