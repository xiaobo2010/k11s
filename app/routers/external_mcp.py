from __future__ import annotations

import json
import logging
import math
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.auth import require_scope
from app.config import Settings
from app.db import ApiKeyRecord
from app.errors import GatewayError
from app.memory_relay import (
    DEFAULT_PROTOCOL_VERSION,
    RELAY_TOOLS,
    SUPPORTED_PROTOCOL_VERSIONS,
    MemoryRelay,
    RelayBusy,
    RelayDataError,
    RelayOffline,
    RelayReplyRejected,
    RelayTimeout,
    ToolArgumentError,
    sanitize_relay_data,
    validate_tool_arguments,
)

logger = logging.getLogger("gpu_gateway")

router = APIRouter(tags=["external-mcp"])

_FORWARD_REQUEST_HEADERS = (
    "accept",
    "content-type",
    "mcp-session-id",
    "mcp-protocol-version",
    "last-event-id",
)
_FORWARD_RESPONSE_HEADERS = (
    "content-type",
    "mcp-session-id",
    "cache-control",
    "www-authenticate",
)
_STREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0)
_PLAIN_TIMEOUT = httpx.Timeout(15.0)


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


async def _stream_upstream(
    request: Request,
    *,
    upstream_url: str,
    token: str,
    body: bytes | None,
) -> StreamingResponse:
    headers: dict[str, str] = {}
    for name in _FORWARD_REQUEST_HEADERS:
        value = request.headers.get(name)
        if value:
            headers[name] = value
    if token:
        headers["authorization"] = f"Bearer {token}"
    transport = getattr(request.app.state, "mcp_proxy_transport", None)
    client = httpx.AsyncClient(transport=transport, timeout=_STREAM_TIMEOUT)
    upstream_request = client.build_request(
        request.method,
        upstream_url,
        headers=headers,
        content=body if body else None,
    )
    try:
        upstream_response = await client.send(upstream_request, stream=True)
    except httpx.TimeoutException as exc:
        await client.aclose()
        raise GatewayError(504, "upstream_timeout", "上游 MCP 服务响应超时") from exc
    except httpx.HTTPError as exc:
        await client.aclose()
        raise GatewayError(502, "upstream_unavailable", f"无法连接上游 MCP 服务: {type(exc).__name__}") from exc

    response_headers = {}
    for name in _FORWARD_RESPONSE_HEADERS:
        value = upstream_response.headers.get(name)
        if value:
            response_headers[name] = value

    async def iter_body() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream_response.aiter_raw():
                if chunk:
                    yield chunk
        except httpx.HTTPError as exc:
            logger.warning("upstream MCP stream interrupted: %s", type(exc).__name__)
        finally:
            await upstream_response.aclose()
            await client.aclose()

    return StreamingResponse(
        iter_body(),
        status_code=upstream_response.status_code,
        headers=response_headers,
    )


async def _proxy(
    request: Request,
    *,
    upstream_url: str,
    token: str,
    body: bytes | None = None,
) -> StreamingResponse:
    if body is None and request.method in ("POST", "PUT", "PATCH"):
        body = await request.body()
    return await _stream_upstream(request, upstream_url=upstream_url, token=token, body=body)


@router.api_route("/v1/agy/mcp", methods=["GET", "POST", "DELETE"])
async def agy_mcp_proxy(
    request: Request,
    _key: ApiKeyRecord = Depends(require_scope("agy")),
) -> StreamingResponse:
    cfg = _get_settings(request)
    if getattr(cfg, "agy_dispatch_paused", False):
        raise GatewayError(503, "agy_dispatch_paused", "远端 AGY 调度暂停")
    return await _proxy(request, upstream_url=cfg.agy_mcp_url, token=cfg.agy_mcp_token)


_RELAY_TOOLS_SCHEMA = [
    {
        "name": "memory_search",
        "description": "只读搜索当前项目记忆。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "搜索关键词或问题（必填）"},
                "page": {"type": "integer", "minimum": 1, "default": 1, "description": "页码"},
                "pageSize": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 10,
                    "description": "每页条数",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_list",
        "description": "只读列出当前项目记忆（不含提示词）；结果经敏感信息过滤并受 UTF-8 字节上限裁剪。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "page": {"type": "integer", "minimum": 1, "default": 1, "description": "页码"},
                "pageSize": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 20,
                    "description": "每页条数",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_profile",
        "description": "只读获取本机用户全局精简画像（非项目专属），仅在已配置的单项目权限下读取；仅返回 preferences/patterns/workflows 精简条目并剔除敏感文本。",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


def _is_memory_profile_call(payload: Any) -> bool:
    if isinstance(payload, list):
        return any(_is_memory_profile_call(item) for item in payload)
    if not isinstance(payload, dict):
        return False
    params = payload.get("params")
    return (
        payload.get("method") == "tools/call"
        and isinstance(params, dict)
        and params.get("name") == "memory_profile"
    )


def _rpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _relay_tag(request: Request) -> str:
    cfg = _get_settings(request)
    raw = getattr(cfg, "memory_relay_tag", "") or ""
    return raw.strip() if isinstance(raw, str) else ""


def _relay(request: Request) -> MemoryRelay:
    relay = getattr(request.app.state, "memory_relay", None)
    if not isinstance(relay, MemoryRelay):
        raise GatewayError(503, "memory_relay_unavailable", "记忆中继未初始化")
    return relay


def _validate_relay_reply(payload: Any, tag: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise GatewayError(400, "invalid_reply", "中继回复必须为 JSON 对象")
    job_id = payload.get("id")
    if not isinstance(job_id, str) or not job_id or len(job_id) > 128:
        raise GatewayError(400, "invalid_reply", "中继回复缺少有效 id")
    ok = payload.get("ok")
    if not isinstance(ok, bool):
        raise GatewayError(400, "invalid_reply", "中继回复缺少有效 ok")
    if ok:
        if set(payload) != {"id", "ok", "data"} or not isinstance(payload.get("data"), dict):
            raise GatewayError(400, "invalid_reply", "中继成功回复格式错误")
        try:
            data = sanitize_relay_data(payload["data"], tag)
        except RelayDataError as exc:
            raise GatewayError(400, "invalid_relay_data", str(exc)) from exc
        return {"id": job_id, "ok": True, "data": data}
    if set(payload) - {"id", "ok", "error"}:
        raise GatewayError(400, "invalid_reply", "中继失败回复包含未知字段")
    message = payload.get("error")
    if not isinstance(message, str) or not message.strip() or len(message) > 500:
        raise GatewayError(400, "invalid_reply", "中继失败回复缺少错误信息")
    return {"id": job_id, "ok": False, "error": message.strip()}


async def _handle_relay_mcp(request: Request) -> Response:
    relay = _relay(request)
    tag = _relay_tag(request)
    raw = await request.body()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JSONResponse(_rpc_error(None, -32700, "Parse error"))
    if not isinstance(payload, dict):
        return JSONResponse(_rpc_error(None, -32600, "Invalid Request"))
    has_id = "id" in payload
    req_id = payload.get("id")
    if has_id and not (
        req_id is None
        or isinstance(req_id, str)
        or (isinstance(req_id, int) and not isinstance(req_id, bool))
    ):
        return JSONResponse(_rpc_error(None, -32600, "Invalid Request: bad id"))
    if payload.get("jsonrpc") != "2.0":
        return JSONResponse(_rpc_error(req_id if has_id else None, -32600, "Invalid Request: jsonrpc must be 2.0"))
    method = payload.get("method")
    if not isinstance(method, str) or not method:
        return JSONResponse(_rpc_error(req_id if has_id else None, -32600, "Invalid Request: missing method"))
    params = payload.get("params")
    if params is None:
        params = {}
    if not has_id:
        return Response(status_code=202)
    if method == "initialize":
        if not isinstance(params, dict):
            return JSONResponse(_rpc_error(req_id, -32602, "Invalid params"))
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        result = {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "gpu-gateway-memory-relay", "version": "1"},
            "instructions": "只读项目记忆中继，仅提供 memory_search / memory_list / memory_profile；画像为本机用户全局精简画像（非项目专属），仅限指定项目权限读取，只返回 preferences/patterns/workflows 精简条目并过滤敏感文本。",
        }
        return JSONResponse(_rpc_result(req_id, result))
    if method == "ping":
        return JSONResponse(_rpc_result(req_id, {}))
    if method == "tools/list":
        return JSONResponse(_rpc_result(req_id, {"tools": _RELAY_TOOLS_SCHEMA}))
    if method == "tools/call":
        if not isinstance(params, dict):
            return JSONResponse(_rpc_error(req_id, -32602, "Invalid params: params must be an object"))
        tool_name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(tool_name, str) or not tool_name:
            return JSONResponse(_rpc_error(req_id, -32602, "Invalid params: missing tool name"))
        if tool_name not in RELAY_TOOLS:
            return JSONResponse(_rpc_error(req_id, -32602, "不允许的工具：仅支持 memory_search / memory_list / memory_profile"))
        try:
            normalized = validate_tool_arguments(tool_name, arguments, tag)
        except ToolArgumentError as exc:
            return JSONResponse(_rpc_error(req_id, -32602, f"Invalid params: {exc}"))
        try:
            reply = await relay.enqueue(tool_name, normalized)
        except RelayOffline as exc:
            raise GatewayError(503, "memory_relay_offline", "本机记忆中继离线") from exc
        except RelayBusy as exc:
            raise GatewayError(503, "memory_relay_busy", "本机记忆中继队列已满") from exc
        except RelayTimeout as exc:
            raise GatewayError(504, "memory_relay_timeout", "本机记忆中继响应超时") from exc
        if reply.get("ok") is True:
            text = json.dumps(reply.get("data"), ensure_ascii=False, separators=(",", ":"))
            return JSONResponse(_rpc_result(req_id, {"content": [{"type": "text", "text": text}]}))
        message = reply.get("error")
        if not isinstance(message, str) or not message:
            message = "本机记忆服务调用失败"
        return JSONResponse(
            _rpc_result(req_id, {"content": [{"type": "text", "text": message}], "isError": True})
        )
    return JSONResponse(_rpc_error(req_id, -32601, f"Method not found: {method[:64]}"))


@router.api_route("/v1/memory/mcp", methods=["GET", "POST", "DELETE"])
async def memory_mcp_proxy(
    request: Request,
    _key: ApiKeyRecord = Depends(require_scope("memory")),
):
    if _relay_tag(request):
        if request.method == "GET":
            return JSONResponse(
                _rpc_error(None, -32000, "SSE not supported; use POST /mcp"),
                status_code=405,
                headers={"Allow": "POST, DELETE"},
            )
        if request.method == "DELETE":
            return Response(status_code=204, headers={"Allow": "POST, DELETE"})
        return await _handle_relay_mcp(request)
    cfg = _get_settings(request)
    if request.method == "POST":
        body = await request.body()
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
        if _is_memory_profile_call(parsed):
            req_id = parsed.get("id") if isinstance(parsed, dict) else None
            return JSONResponse(
                _rpc_error(
                    req_id,
                    -32602,
                    "memory_profile 仅在已配置的单项目 relay 下开放：画像为本机用户全局画像，不提供跨用户或跨库选择",
                )
            )
        return await _proxy(request, upstream_url=cfg.memory_mcp_url, token=cfg.memory_mcp_token, body=body)
    return await _proxy(request, upstream_url=cfg.memory_mcp_url, token=cfg.memory_mcp_token)


@router.api_route("/v1/memory/relay/next", methods=["GET", "POST"])
async def memory_relay_next(
    request: Request,
    _key: ApiKeyRecord = Depends(require_scope("memory_relay")),
):
    relay = _relay(request)
    if not relay.enabled:
        raise GatewayError(503, "memory_relay_disabled", "记忆中继未启用")
    raw_wait: Any = request.query_params.get("wait")
    if raw_wait is None and request.method == "POST":
        body = await request.body()
        if body:
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GatewayError(400, "invalid_request", "请求体必须为 JSON") from exc
            if not isinstance(parsed, dict):
                raise GatewayError(400, "invalid_request", "请求体必须为 JSON 对象")
            raw_wait = parsed.get("wait")
    wait = relay.long_poll_wait
    if raw_wait is not None:
        if isinstance(raw_wait, bool):
            raise GatewayError(400, "invalid_request", "wait 必须为非负数字")
        try:
            wait = float(raw_wait)
        except (TypeError, ValueError) as exc:
            raise GatewayError(400, "invalid_request", "wait 必须为非负数字") from exc
        if not math.isfinite(wait) or wait < 0:
            raise GatewayError(400, "invalid_request", "wait 必须为非负数字")
    try:
        job = await relay.next(wait)
    except RelayBusy as exc:
        raise GatewayError(503, "memory_relay_busy", "本机记忆中继等待队列已满") from exc
    if job is None:
        return Response(status_code=204)
    return JSONResponse(job)


@router.post("/v1/memory/relay/reply")
async def memory_relay_reply(
    request: Request,
    _key: ApiKeyRecord = Depends(require_scope("memory_relay")),
):
    relay = _relay(request)
    if not relay.enabled:
        raise GatewayError(503, "memory_relay_disabled", "记忆中继未启用")
    raw = await request.body()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GatewayError(400, "invalid_request", "中继回复必须为 JSON") from exc
    validated = _validate_relay_reply(payload, relay.tag)
    try:
        await relay.reply(validated["id"], validated)
    except RelayReplyRejected as exc:
        raise GatewayError(409, "relay_reply_rejected", "中继任务不存在、已超时或已回复") from exc
    return JSONResponse({"ok": True})


@router.get("/v1/memory/status")
async def memory_status_proxy(
    request: Request,
    _key: ApiKeyRecord = Depends(require_scope("memory")),
):
    cfg = _get_settings(request)
    if _relay_tag(request):
        relay = _relay(request)
        metrics = await relay.status()
        return {"status": "ok", "relay": metrics}
    url = cfg.memory_mcp_url
    if url.endswith("/mcp"):
        url = url[: -len("/mcp")] + "/status"
    headers: dict[str, str] = {}
    if cfg.memory_mcp_token:
        headers["authorization"] = f"Bearer {cfg.memory_mcp_token}"
    transport = getattr(request.app.state, "mcp_proxy_transport", None)
    try:
        async with httpx.AsyncClient(transport=transport, timeout=_PLAIN_TIMEOUT) as client:
            response = await client.get(url, headers=headers)
    except httpx.TimeoutException as exc:
        raise GatewayError(504, "upstream_timeout", "上游记忆服务响应超时") from exc
    except httpx.HTTPError as exc:
        raise GatewayError(502, "upstream_unavailable", f"无法连接上游记忆服务: {type(exc).__name__}") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise GatewayError(502, "upstream_invalid_response", "上游记忆服务返回非 JSON") from exc
    if response.status_code >= 400:
        raise GatewayError(response.status_code, "upstream_error", "上游记忆服务请求失败")
    return payload
