from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from typing import Any, AsyncIterator

import httpx
from fastapi import Request, Response
from fastapi.responses import StreamingResponse

from app.backends.systemd import SystemdController
from app.config import Settings
from app.db import ApiKeyRecord, Database
from app.errors import GatewayError
from app.gpu import GpuArbiter, compute_effective_timeout, recheck_key_for_execution

logger = logging.getLogger("gpu_gateway")

READONLY_GET_PATHS = {
    "/v1/models",
    "/api/tags",
    "/api/ps",
    "/api/version",
}

INFERENCE_POST_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/completion",
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
}

OLLAMA_OPTIONS_PATHS = {
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
}

_RESERVED_INFERENCE_KEYS = {
    "model",
    "messages",
    "prompt",
    "input",
    "stream",
    "keep_alive",
    "options",
}

_OPENAI_TOP_LEVEL_ALIASES = {
    "num_predict": "max_tokens",
}

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


def _validate_inference_value(key: str, value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        if isinstance(value, str) and len(value) > 4096:
            raise GatewayError(400, "invalid_inference_params", f"推理参数 {key} 字符串过长")
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise GatewayError(400, "invalid_inference_params", f"推理参数 {key} 必须是有限数字")
        return value
    if isinstance(value, list):
        if len(value) > 256:
            raise GatewayError(400, "invalid_inference_params", f"推理参数 {key} 数组过长")
        cleaned: list[Any] = []
        for item in value:
            if item is None or isinstance(item, (bool, str, int)):
                cleaned.append(item)
            elif isinstance(item, float) and math.isfinite(item):
                cleaned.append(item)
            else:
                raise GatewayError(
                    400,
                    "invalid_inference_params",
                    f"推理参数 {key} 的数组元素必须是字符串、数字或布尔值",
                )
        return cleaned
    raise GatewayError(
        400,
        "invalid_inference_params",
        f"推理参数 {key} 仅支持字符串、数字、布尔值、null 或标量数组",
    )


def _normalize_inference_params(raw: Any, *, max_keys: int, source: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise GatewayError(400, "invalid_inference_params", f"{source} 必须是 JSON 对象")
    if len(raw) > max_keys:
        raise GatewayError(
            400,
            "invalid_inference_params",
            f"{source} 参数数量超过上限 {max_keys}",
        )
    cleaned: dict[str, Any] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise GatewayError(400, "invalid_inference_params", f"{source} 参数名必须是非空字符串")
        if key in _RESERVED_INFERENCE_KEYS:
            raise GatewayError(400, "invalid_inference_params", f"{source} 不允许覆盖保留字段: {key}")
        cleaned[key] = _validate_inference_value(key, value)
    return cleaned


def filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    result: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in HOP_BY_HOP_HEADERS:
            continue
        result[k] = v
    return result


class OllamaBackend:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        arbiter: GpuArbiter,
        systemd: SystemdController,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.arbiter = arbiter
        self.systemd = systemd
        self.transport = transport
        self._default_options = _normalize_inference_params(
            dict(settings.ollama_default_options),
            max_keys=settings.ollama_max_inference_params,
            source="OLLAMA_DEFAULT_OPTIONS",
        )

    def is_readonly_path(self, upstream_path: str) -> bool:
        if upstream_path in READONLY_GET_PATHS:
            return True
        return upstream_path in self.settings.ollama_extra_readonly_paths

    def _make_client(self, timeout: float | None = 60.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.settings.ollama_url,
            timeout=timeout,
            transport=self.transport,
        )

    async def _ensure_ready(self, deadline_mono: float) -> None:
        async def _probe() -> bool:
            try:
                async with self._make_client(timeout=3.0) as client:
                    for probe_path in ("/api/version", "/api/tags", "/v1/models"):
                        try:
                            resp = await client.get(probe_path)
                        except httpx.HTTPError:
                            continue
                        if resp.status_code == 200:
                            return True
                    return False
            except Exception:
                return False

        if await _probe():
            return

        if not self.settings.ollama_auto_start:
            raise GatewayError(503, "backend_unavailable", "Ollama 服务未运行且未开启自动启动")

        try:
            await self.systemd.start_service(self.settings.ollama_service_name)
        except Exception as exc:
            raise GatewayError(503, "backend_unavailable", f"启动 Ollama 服务失败: {exc}")

        start_deadline = min(
            deadline_mono,
            time.monotonic() + self.settings.service_start_timeout_seconds,
        )
        while time.monotonic() < start_deadline:
            if await _probe():
                return
            remaining = start_deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.5, remaining))

        if time.monotonic() >= deadline_mono:
            raise GatewayError(504, "backend_timeout", "Ollama 服务启动等待超时")
        raise GatewayError(503, "backend_unavailable", "Ollama 服务启动超时")

    async def _unload_model(self, model: str) -> None:
        try:
            async with self._make_client(timeout=5.0) as client:
                await client.post("/api/generate", json={"model": model, "keep_alive": 0})
        except Exception as exc:
            logger.warning("卸载 Ollama 模型 %s 失败: %s", model, exc)

    async def list_models_best_effort(self) -> list[str]:
        try:
            async with self._make_client(timeout=2.0) as client:
                resp = await client.get("/api/tags")
                if resp.status_code != 200:
                    return []
                data = resp.json()
                models = data.get("models") or []
                return [str(m.get("name")) for m in models if isinstance(m, dict) and m.get("name")]
        except Exception:
            return []

    async def proxy_readonly(self, upstream_path: str, query_string: bytes) -> Response:
        target = upstream_path
        if query_string:
            target = f"{upstream_path}?{query_string.decode('latin-1')}"

        async def _send_get() -> Response:
            async with self._make_client(timeout=15.0) as client:
                resp = await client.get(target)
                headers = filter_response_headers(resp.headers)
                return Response(content=resp.content, status_code=resp.status_code, headers=headers)

        try:
            return await _send_get()
        except httpx.ConnectError:
            deadline_mono = time.monotonic() + float(self.settings.service_start_timeout_seconds)
            await self._ensure_ready(deadline_mono)
            try:
                return await _send_get()
            except httpx.TimeoutException:
                raise GatewayError(504, "backend_timeout", "Ollama 只读接口请求超时")
            except httpx.HTTPError:
                raise GatewayError(503, "backend_unavailable", "连接 Ollama 失败")
        except httpx.TimeoutException:
            raise GatewayError(504, "backend_timeout", "Ollama 只读接口请求超时")
        except httpx.HTTPError:
            raise GatewayError(503, "backend_unavailable", "连接 Ollama 失败")

    async def _read_bounded_body(self, request: Request) -> bytes:
        max_bytes = self.settings.ollama_max_body_bytes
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
            val = int(raw.strip())
        except ValueError:
            raise GatewayError(400, "invalid_timeout", "timeout_seconds 必须是整数")
        if val <= 0:
            raise GatewayError(400, "invalid_timeout", "timeout_seconds 必须大于 0")
        return val

    def _apply_inference_params(
        self,
        payload: dict[str, Any],
        upstream_path: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        if upstream_path in OLLAMA_OPTIONS_PATHS:
            existing_options = payload.get("options")
            if existing_options is not None and not isinstance(existing_options, dict):
                raise GatewayError(400, "invalid_request", "options 必须是 JSON 对象")
            merged_options: dict[str, Any] = {}
            merged_options.update(self._default_options)
            if isinstance(existing_options, dict):
                merged_options.update(existing_options)
            merged_options.update(params)
            payload["options"] = merged_options
            return payload

        if upstream_path.startswith("/v1/"):
            for key, value in self._default_options.items():
                target_key = _OPENAI_TOP_LEVEL_ALIASES.get(key, key)
                if target_key not in payload:
                    payload[target_key] = value
            for key, value in params.items():
                target_key = _OPENAI_TOP_LEVEL_ALIASES.get(key, key)
                payload[target_key] = value
            return payload

        for key, value in self._default_options.items():
            if key not in payload:
                payload[key] = value
        for key, value in params.items():
            payload[key] = value
        return payload

    async def proxy_inference(
        self,
        request: Request,
        key: ApiKeyRecord,
        upstream_path: str,
    ) -> Response:
        raw_body = await self._read_bounded_body(request)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            raise GatewayError(400, "invalid_request", "请求体必须是合法 JSON")
        if not isinstance(payload, dict):
            raise GatewayError(400, "invalid_request", "请求体必须是 JSON 对象")

        forward_body = raw_body
        raw_header_params = request.headers.get("x-inference-params")
        has_body_params = "inference_params" in payload
        if not self.settings.ollama_param_injection_enabled:
            if has_body_params or (raw_header_params is not None and raw_header_params.strip()):
                raise GatewayError(
                    400,
                    "inference_params_disabled",
                    "推理参数注入功能未启用（OLLAMA_PARAM_INJECTION_ENABLED=false）",
                )
        else:
            header_params: dict[str, Any] = {}
            if raw_header_params is not None and raw_header_params.strip():
                try:
                    parsed_header = json.loads(raw_header_params)
                except json.JSONDecodeError as exc:
                    raise GatewayError(
                        400, "invalid_inference_params", "X-Inference-Params 必须是合法 JSON 对象"
                    ) from exc
                header_params = _normalize_inference_params(
                    parsed_header,
                    max_keys=self.settings.ollama_max_inference_params,
                    source="X-Inference-Params",
                )
            body_params_raw = payload.pop("inference_params", None)
            body_params: dict[str, Any] = {}
            if has_body_params:
                body_params = _normalize_inference_params(
                    body_params_raw,
                    max_keys=self.settings.ollama_max_inference_params,
                    source="inference_params",
                )
            merged_params = {**header_params, **body_params}
            if merged_params or self._default_options or has_body_params:
                payload = self._apply_inference_params(payload, upstream_path, merged_params)
                forward_body = json.dumps(
                    payload, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")

        requested_timeout = self._parse_requested_timeout(request)
        compute_effective_timeout(
            requested_timeout=requested_timeout,
            max_call_seconds=key.max_call_seconds,
            remaining_gpu_seconds=key.remaining_gpu_seconds(),
        )

        model = payload.get("model") if isinstance(payload.get("model"), str) else None

        lease = await self.arbiter.acquire(
            kind="ollama",
            key_id=key.id,
            model=model,
            wait_timeout=float(key.max_queue_wait_seconds),
        )

        try:
            _, effective_timeout = recheck_key_for_execution(self.db, key.id, requested_timeout)
        except Exception:
            lease.release(status="canceled", bill=False)
            raise

        deadline_mono = time.monotonic() + effective_timeout

        try:
            await self._ensure_ready(deadline_mono)
        except BaseException as exc:
            if isinstance(exc, GatewayError):
                status = "timed_out" if exc.status_code == 504 else "failed"
                lease.release(status=status, bill=(exc.status_code == 504))
            elif isinstance(exc, asyncio.CancelledError):
                lease.release(status="canceled", bill=False)
            else:
                lease.release(status="failed", bill=False)
            raise

        target = upstream_path
        if request.url.query:
            target = f"{upstream_path}?{request.url.query}"

        client = self._make_client(timeout=None)
        upstream_resp: httpx.Response | None = None
        try:
            remaining = max(0.1, deadline_mono - time.monotonic())
            req = client.build_request(
                "POST",
                target,
                content=forward_body,
                headers={"Content-Type": "application/json"},
            )
            upstream_resp = await asyncio.wait_for(client.send(req, stream=True), timeout=remaining)
        except asyncio.TimeoutError:
            await client.aclose()
            if model and self.settings.ollama_unload_after_request:
                await self._unload_model(model)
            lease.release(status="timed_out", bill=True)
            raise GatewayError(504, "backend_timeout", "Ollama 推理超时")
        except httpx.HTTPError:
            with contextlib.suppress(BaseException):
                await client.aclose()
            lease.release(status="failed", bill=True)
            raise GatewayError(502, "backend_unavailable", "连接 Ollama 失败")
        except BaseException as exc:
            with contextlib.suppress(BaseException):
                await client.aclose()
            lease.release(
                status="canceled" if isinstance(exc, asyncio.CancelledError) else "failed",
                bill=True,
            )
            raise

        resp_headers = filter_response_headers(upstream_resp.headers)
        ctype = upstream_resp.headers.get("content-type", "").lower()
        stream_flag = payload.get("stream")
        is_streaming = (
            "text/event-stream" in ctype
            or "ndjson" in ctype
            or stream_flag is True
            or (upstream_path in ("/api/chat", "/api/generate") and stream_flag is not False)
        )

        if not is_streaming:
            final_status = "succeeded"
            try:
                remaining = max(0.05, deadline_mono - time.monotonic())
                body_bytes = await asyncio.wait_for(upstream_resp.aread(), timeout=remaining)
                if upstream_resp.status_code >= 400:
                    final_status = "failed"
                status_code = upstream_resp.status_code
            except asyncio.TimeoutError:
                final_status = "timed_out"
                await upstream_resp.aclose()
                await client.aclose()
                if model and self.settings.ollama_unload_after_request:
                    await self._unload_model(model)
                lease.release(status="timed_out", bill=True)
                raise GatewayError(504, "backend_timeout", "Ollama 推理超时")
            except BaseException as exc:
                final_status = "canceled" if isinstance(exc, asyncio.CancelledError) else "failed"
                with contextlib.suppress(BaseException):
                    await upstream_resp.aclose()
                with contextlib.suppress(BaseException):
                    await client.aclose()
                lease.release(status=final_status, bill=True)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                if not isinstance(exc, Exception):
                    raise
                raise GatewayError(502, "backend_unavailable", "读取 Ollama 响应失败") from None

            await upstream_resp.aclose()
            await client.aclose()
            if model and self.settings.ollama_unload_after_request:
                await self._unload_model(model)
            lease.release(status=final_status, bill=True)
            return Response(content=body_bytes, status_code=status_code, headers=resp_headers)

        async def _stream_generator() -> AsyncIterator[bytes]:
            final_status = "succeeded"
            assert upstream_resp is not None
            raw_iter = upstream_resp.aiter_raw()
            try:
                while True:
                    if await request.is_disconnected():
                        final_status = "canceled"
                        break
                    remaining = deadline_mono - time.monotonic()
                    if remaining <= 0:
                        final_status = "timed_out"
                        break
                    try:
                        chunk = await asyncio.wait_for(raw_iter.__anext__(), timeout=remaining)
                    except StopAsyncIteration:
                        if upstream_resp.status_code >= 400:
                            final_status = "failed"
                        break
                    except asyncio.TimeoutError:
                        final_status = "timed_out"
                        break
                    except asyncio.CancelledError:
                        final_status = "canceled"
                        raise
                    except Exception:
                        final_status = "failed"
                        break
                    yield chunk
            except GeneratorExit:
                final_status = "canceled"
                raise
            finally:
                try:
                    try:
                        await upstream_resp.aclose()
                    finally:
                        await client.aclose()
                    if model and self.settings.ollama_unload_after_request:
                        await self._unload_model(model)
                except BaseException:
                    pass
                finally:
                    lease.release(status=final_status, bill=True)

        return StreamingResponse(
            _stream_generator(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
        )
