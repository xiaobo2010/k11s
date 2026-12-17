from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import Any

from fastapi import Request, Response

from app.config import Settings
from app.db import ApiKeyRecord, Database
from app.errors import GatewayError
from app.gpu import GpuArbiter, compute_effective_timeout, recheck_key_for_execution

logger = logging.getLogger("gpu_gateway")

_MAX_TOKEN_ID = 2147483647
_REQUEST_FIELDS = {"ids", "generate"}
_RESPONSE_FIELDS = {"ids", "generated", "trace", "path"}
_TERM_WAIT_SECONDS = 2.0
_KILL_WAIT_SECONDS = 5.0
_FINAL_WAIT_SECONDS = 2.0


class LlamaAssocStartupError(Exception):
    pass


class LlamaAssocProtocolError(Exception):
    pass


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


class LlamaAssocBackend:
    def __init__(self, settings: Settings, db: Database, arbiter: GpuArbiter) -> None:
        self.settings = settings
        self.db = db
        self.arbiter = arbiter
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    def _build_command(self) -> list[str]:
        cfg = self.settings
        cmd = [str(cfg.llama_assoc_binary)]
        if cfg.llama_assoc_threads > 0:
            cmd.extend(["--threads", str(cfg.llama_assoc_threads)])
        if cfg.llama_assoc_backbone is None:
            raise LlamaAssocStartupError("未配置 LLAMA_ASSOC_BACKBONE")
        cmd.extend(["--server", str(cfg.llama_assoc_backbone), cfg.llama_assoc_sidecar])
        return cmd

    def _validate_launch_inputs(self) -> None:
        cfg = self.settings
        binary = cfg.llama_assoc_binary
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise LlamaAssocStartupError("llama-assoc 可执行文件不可用")
        if cfg.llama_assoc_backbone is None or not cfg.llama_assoc_backbone.is_file():
            raise LlamaAssocStartupError("llama-assoc backbone 文件不可用")
        if cfg.llama_assoc_sidecar != "-":
            sidecar = Path(cfg.llama_assoc_sidecar)
            if not sidecar.is_file():
                raise LlamaAssocStartupError("llama-assoc sidecar 文件不可用")

    @staticmethod
    def _signal_group(proc: asyncio.subprocess.Process, sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            proc.send_signal(sig)

    async def _stop_process(
        self,
        proc: asyncio.subprocess.Process | None,
        *,
        graceful: bool,
    ) -> None:
        if proc is None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()

        if graceful and proc.returncode is None:
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(proc.wait(), timeout=_TERM_WAIT_SECONDS)

        if not graceful:
            self._signal_group(proc, signal.SIGKILL)
        elif proc.returncode is None:
            self._signal_group(proc, signal.SIGTERM)
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(proc.wait(), timeout=_TERM_WAIT_SECONDS)

        if proc.returncode is None:
            self._signal_group(proc, signal.SIGKILL)
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(proc.wait(), timeout=_KILL_WAIT_SECONDS)

        if proc.returncode is None:
            with contextlib.suppress(Exception):
                proc.kill()
        if proc.returncode is None:
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(proc.wait(), timeout=_FINAL_WAIT_SECONDS)

    async def _discard_process(self, proc: asyncio.subprocess.Process | None) -> None:
        if proc is not None and self._proc is proc:
            self._proc = None
        await self._stop_process(proc, graceful=False)

    async def _read_line(
        self,
        proc: asyncio.subprocess.Process,
        deadline_mono: float,
    ) -> bytes:
        if proc.stdout is None:
            raise LlamaAssocProtocolError("llama-assoc stdout 不可用")
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError()

        read_task = asyncio.create_task(proc.stdout.readline())
        try:
            while True:
                remaining = deadline_mono - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                done, _ = await asyncio.wait(
                    {read_task},
                    timeout=min(remaining, 0.05),
                )
                if read_task in done:
                    break
                if proc.returncode is not None:
                    try:
                        await asyncio.wait_for(asyncio.shield(read_task), timeout=0.05)
                        break
                    except asyncio.TimeoutError:
                        raise LlamaAssocProtocolError("llama-assoc 进程已退出")
            try:
                line = read_task.result()
            except (ValueError, asyncio.LimitOverrunError) as exc:
                raise LlamaAssocProtocolError("llama-assoc 响应超出大小限制") from exc
        finally:
            if not read_task.done():
                read_task.cancel()
            await asyncio.gather(read_task, return_exceptions=True)

        if not line:
            raise LlamaAssocProtocolError("llama-assoc 进程已退出")
        if len(line) > self.settings.llama_assoc_max_response_bytes:
            raise LlamaAssocProtocolError("llama-assoc 响应超出大小限制")
        return line

    async def _exchange(
        self,
        proc: asyncio.subprocess.Process,
        payload: dict[str, Any],
        deadline_mono: float,
    ) -> dict[str, Any]:
        if proc.stdin is None:
            raise LlamaAssocProtocolError("llama-assoc stdin 不可用")
        line = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError()
        try:
            proc.stdin.write(line)
            await asyncio.wait_for(proc.stdin.drain(), timeout=remaining)
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise LlamaAssocProtocolError("llama-assoc 写入失败") from exc

        raw_line = await self._read_line(proc, deadline_mono)
        try:
            response = json.loads(
                raw_line.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise LlamaAssocProtocolError("llama-assoc 返回非法 JSON") from exc
        if not isinstance(response, dict):
            raise LlamaAssocProtocolError("llama-assoc 返回非 JSON 对象")
        return response

    async def _ensure_ready_locked(
        self,
        deadline_mono: float,
    ) -> asyncio.subprocess.Process:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            return proc
        if proc is not None:
            await self._discard_process(proc)

        self._validate_launch_inputs()
        command = self._build_command()
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
                limit=self.settings.llama_assoc_max_response_bytes + 1,
            )
        except (OSError, ValueError) as exc:
            raise LlamaAssocStartupError("启动 llama-assoc 子进程失败") from exc

        self._proc = proc
        try:
            response = await self._exchange(proc, {"ping": True}, deadline_mono)
            if response != {"pong": True}:
                raise LlamaAssocStartupError("llama-assoc 启动握手失败")
        except asyncio.TimeoutError:
            await self._discard_process(proc)
            raise
        except LlamaAssocProtocolError as exc:
            await self._discard_process(proc)
            raise LlamaAssocStartupError("llama-assoc 启动握手失败") from exc
        except BaseException:
            await self._discard_process(proc)
            raise
        return proc

    async def _read_bounded_body(self, request: Request) -> bytes:
        max_bytes = self.settings.llama_assoc_max_body_bytes
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > max_bytes:
                    raise GatewayError(413, "payload_too_large", "请求体超出大小限制")
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes:
                raise GatewayError(413, "payload_too_large", "请求体超出大小限制")
            chunks.append(chunk)
        return b"".join(chunks)

    def _parse_requested_timeout(self, request: Request) -> int | None:
        raw = request.headers.get("x-timeout-seconds") or request.query_params.get("timeout_seconds")
        if raw is None or not raw.strip():
            return None
        try:
            value = int(raw.strip())
        except ValueError:
            raise GatewayError(400, "invalid_timeout", "timeout_seconds 必须是整数")
        if value <= 0:
            raise GatewayError(400, "invalid_timeout", "timeout_seconds 必须大于 0")
        return value

    def _parse_payload(self, raw_body: bytes) -> dict[str, Any]:
        try:
            payload = json.loads(
                raw_body.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
            raise GatewayError(400, "invalid_request", "请求体必须是合法 JSON")
        if not isinstance(payload, dict):
            raise GatewayError(400, "invalid_request", "请求体必须是 JSON 对象")
        unknown = sorted(set(payload) - _REQUEST_FIELDS)
        if unknown:
            raise GatewayError(
                400,
                "invalid_request",
                "仅支持 ids 与 generate 字段（仅 token ID，不接受文本或流式参数）",
            )
        if "ids" not in payload:
            raise GatewayError(400, "invalid_request", "缺少 ids 字段（token ID 数组）")
        ids = payload["ids"]
        if not isinstance(ids, list) or not ids:
            raise GatewayError(400, "invalid_request", "ids 必须是非空整数数组")
        if len(ids) > self.settings.llama_assoc_max_prompt_tokens:
            raise GatewayError(
                400,
                "invalid_request",
                f"ids 数量超过上限 {self.settings.llama_assoc_max_prompt_tokens}",
            )
        cleaned_ids: list[int] = []
        for item in ids:
            if type(item) is not int:
                raise GatewayError(400, "invalid_request", "ids 元素必须是整数 token ID")
            if item < 0 or item > _MAX_TOKEN_ID:
                raise GatewayError(400, "invalid_request", "token ID 超出允许范围")
            cleaned_ids.append(item)

        generate = payload.get("generate", 2)
        if type(generate) is not int:
            raise GatewayError(400, "invalid_request", "generate 必须是整数")
        if generate < 1 or generate > self.settings.llama_assoc_max_generate_tokens:
            raise GatewayError(
                400,
                "invalid_request",
                f"generate 必须在 1..{self.settings.llama_assoc_max_generate_tokens} 之间",
            )
        if len(cleaned_ids) + generate > self.settings.llama_assoc_max_total_tokens:
            raise GatewayError(
                400,
                "invalid_request",
                f"输入与生成 token 总数超过上限 {self.settings.llama_assoc_max_total_tokens}",
            )
        return {"ids": cleaned_ids, "generate": generate}

    @staticmethod
    def _valid_int_list(value: Any) -> bool:
        return isinstance(value, list) and all(type(item) is int for item in value)

    def _validate_response(
        self,
        response: dict[str, Any],
        *,
        expected_generate: int,
    ) -> dict[str, Any]:
        if set(response) == {"error"}:
            error = response["error"]
            if isinstance(error, str):
                raise _ChildError("backend_error", error)
            if isinstance(error, dict):
                code = error.get("code")
                message = error.get("message")
                if not isinstance(code, str) or not isinstance(message, str):
                    raise LlamaAssocProtocolError("llama-assoc 响应 error 字段非法")
                if code == "invalid_request":
                    raise _ChildError("invalid_request", message)
                if code == "backend_error":
                    raise _ChildError("backend_error", message)
                raise LlamaAssocProtocolError("llama-assoc 响应 error code 未知")
            raise LlamaAssocProtocolError("llama-assoc 响应 error 字段非法")
        if not _RESPONSE_FIELDS.issubset(response):
            raise LlamaAssocProtocolError("llama-assoc 响应缺少必要字段")
        ids = response["ids"]
        generated = response["generated"]
        trace = response["trace"]
        path = response["path"]
        if not self._valid_int_list(ids):
            raise LlamaAssocProtocolError("llama-assoc 响应 ids 非法")
        if not self._valid_int_list(generated) or len(generated) != expected_generate:
            raise LlamaAssocProtocolError("llama-assoc 响应 generated 非法")
        if not isinstance(trace, list) or not isinstance(path, list):
            raise LlamaAssocProtocolError("llama-assoc 响应 trace/path 非法")
        return {"ids": ids, "generated": generated, "trace": trace, "path": path}

    async def infer(self, request: Request, key: ApiKeyRecord) -> Response:
        if not self.settings.llama_assoc_enabled:
            raise GatewayError(503, "llama_assoc_disabled", "llama-assoc API 未启用")

        raw_body = await self._read_bounded_body(request)
        payload = self._parse_payload(raw_body)
        requested_timeout = self._parse_requested_timeout(request)
        compute_effective_timeout(
            requested_timeout=requested_timeout,
            max_call_seconds=key.max_call_seconds,
            remaining_gpu_seconds=key.remaining_gpu_seconds(),
        )

        lease = await self.arbiter.acquire(
            kind="llama_assoc",
            key_id=key.id,
            wait_timeout=float(key.max_queue_wait_seconds),
        )
        try:
            _, effective_timeout = recheck_key_for_execution(self.db, key.id, requested_timeout)
        except BaseException:
            lease.release(status="canceled", bill=False)
            raise

        deadline_mono = time.monotonic() + effective_timeout
        try:
            async with self._lock:
                try:
                    proc = await self._ensure_ready_locked(deadline_mono)
                except asyncio.TimeoutError:
                    lease.release(status="timed_out", bill=True)
                    raise GatewayError(504, "backend_timeout", "llama-assoc 启动超时")
                except LlamaAssocStartupError as exc:
                    lease.release(status="failed", bill=False)
                    raise GatewayError(503, "backend_unavailable", f"启动 llama-assoc 失败: {exc}")
                except BaseException as exc:
                    lease.release(
                        status="canceled" if isinstance(exc, asyncio.CancelledError) else "failed",
                        bill=False,
                    )
                    raise

                try:
                    response = await self._exchange(proc, payload, deadline_mono)
                except asyncio.TimeoutError:
                    await self._discard_process(proc)
                    lease.release(status="timed_out", bill=True)
                    raise GatewayError(504, "backend_timeout", "llama-assoc 推理超时")
                except LlamaAssocProtocolError:
                    await self._discard_process(proc)
                    lease.release(status="failed", bill=True)
                    raise GatewayError(502, "backend_unavailable", "llama-assoc 推理后端异常")
                except asyncio.CancelledError:
                    await self._discard_process(proc)
                    lease.release(status="canceled", bill=True)
                    raise
                except BaseException:
                    await self._discard_process(proc)
                    lease.release(status="failed", bill=True)
                    raise

                try:
                    result = self._validate_response(
                        response,
                        expected_generate=payload["generate"],
                    )
                except _ChildError as exc:
                    message = exc.message.strip()[:200] or "请求被拒绝"
                    lease.release(status="failed", bill=True)
                    if exc.code == "invalid_request":
                        raise GatewayError(400, "invalid_request", f"llama-assoc 拒绝请求: {message}")
                    raise GatewayError(502, "backend_unavailable", f"llama-assoc 推理失败: {message}")
                except LlamaAssocProtocolError:
                    await self._discard_process(proc)
                    lease.release(status="failed", bill=True)
                    raise GatewayError(502, "backend_unavailable", "llama-assoc 推理后端异常")

                lease.release(status="succeeded", bill=True)
                body = json.dumps(
                    result,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
                return Response(content=body, media_type="application/json")
        except BaseException:
            lease.release(status="failed", bill=True)
            raise

    async def close(self) -> None:
        async with self._lock:
            await self._discard_process(self._proc)


class _ChildError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
