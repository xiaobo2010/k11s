from __future__ import annotations

import hashlib
import json
import re
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx
from fastapi import APIRouter, Body, Depends, Header, Path, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.auth import get_db, require_scope
from app.containers import ContainerManager
from app.db import ApiKeyRecord, ContainerRecord, Database
from app.errors import GatewayError
from app.models import (
    CONTAINER_ACTUAL_STATES,
    ContainerBatchRequest,
    ContainerBatchResponse,
    ContainerCreateRequest,
    ContainerDestroyRequest,
    ContainerLogsOut,
    ContainerOut,
    ContainerPatchRequest,
    ContainerQuotaOut,
)

_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def require_containers_enabled(request: Request) -> ContainerManager:
    settings = request.app.state.settings
    if not settings.container_enabled:
        raise GatewayError(503, "containers_disabled", "容器托管功能未启用")
    return request.app.state.container_manager


_PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
_HOP_BY_HOP_HEADERS = {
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
_PROXY_STRIP_REQUEST_HEADERS = _HOP_BY_HOP_HEADERS | {
    "authorization",
    "cookie",
    "host",
    "x-gateway-sso-secret",
}


def _connection_header_tokens(headers: Any) -> set[str]:
    tokens: set[str] = set()
    raw = headers.get("connection")
    if raw:
        for item in raw.split(","):
            name = item.strip().lower()
            if name:
                tokens.add(name)
    return tokens


async def proxy_container_http(
    request: Request,
    rec: ContainerRecord,
    container_port: int,
    sub_path: str = "",
) -> StreamingResponse:
    if rec.actual_state != "running":
        raise GatewayError(409, "container_not_running", "容器未运行，无法代理访问")

    host_port: int | None = None
    for item in rec.assigned_ports:
        if int(item.get("container_port", -1)) == int(container_port):
            host_port = int(item["host_port"])
            break
    if host_port is None:
        raise GatewayError(404, "port_not_published", f"容器端口 {container_port} 未发布")

    settings = request.app.state.settings
    secret_header = (settings.sso_proxy_secret_header or "x-gateway-sso-secret").strip().lower()
    conn_tokens = _connection_header_tokens(request.headers)
    forward_headers: list[tuple[str, str]] = []
    for k, v in request.headers.raw:
        lk = k.decode("latin-1").lower()
        if (
            lk in _PROXY_STRIP_REQUEST_HEADERS
            or lk in conn_tokens
            or lk == secret_header
            or lk.startswith("x-authentik-")
        ):
            continue
        forward_headers.append((k.decode("latin-1"), v.decode("latin-1")))

    manager = getattr(request.app.state, "container_manager", None)
    if manager is not None:
        manager.mark_active_best_effort(rec.id)

    clean_sub = sub_path.lstrip("/")
    forward_path = f"/{clean_sub}" if clean_sub else "/"
    query = request.url.query
    target_url = f"http://127.0.0.1:{host_port}{forward_path}" + (f"?{query}" if query else "")

    transport = getattr(request.app.state, "container_proxy_transport", None)
    client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(30.0), "follow_redirects": False}
    if transport is not None:
        client_kwargs["transport"] = transport

    client = httpx.AsyncClient(**client_kwargs)
    try:
        req_body = await request.body()
        upstream_req = client.build_request(
            method=request.method,
            url=target_url,
            headers=forward_headers,
            content=req_body if req_body else None,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise GatewayError(502, "container_proxy_error", "容器代理连接失败") from exc

    resp_conn_tokens = _connection_header_tokens(upstream_resp.headers)
    resp_headers: dict[str, str] = {}
    for k, v in upstream_resp.headers.items():
        lk = k.lower()
        if lk in _HOP_BY_HOP_HEADERS or lk in resp_conn_tokens:
            continue
        resp_headers[k] = v

    async def _stream_body() -> AsyncIterator[bytes]:
        try:
            if upstream_resp.is_stream_consumed:
                if upstream_resp.content:
                    yield upstream_resp.content
            else:
                async for chunk in upstream_resp.aiter_raw():
                    yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        _stream_body(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


async def _compute_request_hash(request: Request) -> str:
    raw = await request.body()
    if not raw or not raw.strip():
        parsed: Any = {}
    else:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GatewayError(400, "invalid_request", "请求体不是有效 JSON") from exc
    canonical = json.dumps(
        {"method": request.method.upper(), "path": request.url.path, "body": parsed},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _execute_with_idempotency(
    *,
    request: Request,
    response: Response,
    key: ApiKeyRecord,
    db: Database,
    idempotency_key: str | None,
    success_status_code: int,
    fn: Callable[[], Awaitable[BaseModel]],
) -> Any:
    if idempotency_key is None:
        return await fn()

    if not _IDEMPOTENCY_KEY_RE.match(idempotency_key):
        raise GatewayError(400, "invalid_request", "Idempotency-Key 格式非法")

    settings = request.app.state.settings
    now = request.app.state.now_fn()
    req_hash = await _compute_request_hash(request)
    outcome, cached = db.begin_idempotency(
        key_id=key.id,
        idempotency_key=idempotency_key,
        method=request.method.upper(),
        path=request.url.path,
        request_hash=req_hash,
        ttl_seconds=settings.container_idempotency_ttl_seconds,
        now=now,
    )
    if outcome == "conflict":
        raise GatewayError(409, "idempotency_key_conflict", "Idempotency-Key 已被用于不同的请求参数")
    if outcome == "in_progress":
        raise GatewayError(
            409,
            "idempotency_in_progress",
            "相同 Idempotency-Key 的请求正在处理中",
            headers={"Retry-After": "1"},
        )
    if outcome == "replay":
        assert cached is not None
        status_code, payload = cached
        response.status_code = status_code
        response.headers["Idempotent-Replayed"] = "true"
        return payload

    try:
        model_result = await fn()
    except BaseException:
        db.abort_idempotency(key_id=key.id, idempotency_key=idempotency_key, request_hash=req_hash)
        raise

    payload = model_result.model_dump(mode="json")
    db.complete_idempotency(
        key_id=key.id,
        idempotency_key=idempotency_key,
        status_code=success_status_code,
        response_payload=payload,
        ttl_seconds=settings.container_idempotency_ttl_seconds,
        now=request.app.state.now_fn(),
    )
    response.status_code = success_status_code
    return model_result


router = APIRouter(
    prefix="/v1/containers",
    tags=["containers"],
    dependencies=[Depends(require_containers_enabled)],
)


@router.post("", status_code=201, response_model=ContainerOut)
async def register_container(
    body: ContainerCreateRequest,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> Any:
    async def _run() -> ContainerOut:
        return manager.register_container(body, key).to_container_out()

    return await _execute_with_idempotency(
        request=request,
        response=response,
        key=key,
        db=db,
        idempotency_key=idempotency_key,
        success_status_code=201,
        fn=_run,
    )


@router.get("")
async def list_containers(
    actual_state: str | None = Query(default=None),
    include_destroyed: bool = Query(default=False),
    all: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if actual_state is not None and actual_state not in CONTAINER_ACTUAL_STATES:
        raise GatewayError(400, "invalid_request", f"不支持的容器状态: {actual_state}")
    if all and not key.has_scope("admin"):
        raise GatewayError(403, "insufficient_scope", "仅管理员允许查看全部容器")

    effective_key_id = None if (all and key.has_scope("admin")) else key.id
    items, total = db.list_containers(
        key_id=effective_key_id,
        actual_state=actual_state,
        include_destroyed=include_destroyed,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [c.to_container_out().model_dump() for c in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.post("/batch", response_model=ContainerBatchResponse)
async def batch_containers(
    body: ContainerBatchRequest,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> Any:
    async def _run() -> ContainerBatchResponse:
        return await manager.batch_action(body, key)

    return await _execute_with_idempotency(
        request=request,
        response=response,
        key=key,
        db=db,
        idempotency_key=idempotency_key,
        success_status_code=200,
        fn=_run,
    )


@router.get("/quota", response_model=ContainerQuotaOut)
async def get_container_quota(
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> dict[str, Any]:
    return manager.get_quota_summary(key)


@router.post("/{container_id}/heartbeat", response_model=ContainerOut)
async def heartbeat_container(
    container_id: str,
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> ContainerOut:
    rec = await manager.heartbeat_container(container_id, key)
    return rec.to_container_out()


@router.get("/{container_id}", response_model=ContainerOut)
async def get_container(
    container_id: str,
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> ContainerOut:
    rec = manager.ensure_access(container_id, key, action="container.get")
    return rec.to_container_out()


@router.patch("/{container_id}", response_model=ContainerOut)
async def patch_container(
    container_id: str,
    body: ContainerPatchRequest,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> Any:
    async def _run() -> ContainerOut:
        rec = await manager.update_container(container_id, body, key)
        return rec.to_container_out()

    return await _execute_with_idempotency(
        request=request,
        response=response,
        key=key,
        db=db,
        idempotency_key=idempotency_key,
        success_status_code=200,
        fn=_run,
    )


@router.post("/{container_id}/start", response_model=ContainerOut)
async def start_container(
    container_id: str,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> Any:
    async def _run() -> ContainerOut:
        rec = await manager.start_container(container_id, key)
        return rec.to_container_out()

    return await _execute_with_idempotency(
        request=request,
        response=response,
        key=key,
        db=db,
        idempotency_key=idempotency_key,
        success_status_code=200,
        fn=_run,
    )


@router.post("/{container_id}/stop", response_model=ContainerOut)
async def stop_container(
    container_id: str,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> Any:
    async def _run() -> ContainerOut:
        rec = await manager.stop_container(container_id, key)
        return rec.to_container_out()

    return await _execute_with_idempotency(
        request=request,
        response=response,
        key=key,
        db=db,
        idempotency_key=idempotency_key,
        success_status_code=200,
        fn=_run,
    )


@router.post("/{container_id}/destroy", response_model=ContainerOut)
async def destroy_container(
    container_id: str,
    request: Request,
    response: Response,
    body: ContainerDestroyRequest | None = Body(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> Any:
    remove_volumes = body.remove_volumes if body is not None else False

    async def _run() -> ContainerOut:
        rec = await manager.destroy_container(container_id, key, remove_volumes=remove_volumes)
        return rec.to_container_out()

    return await _execute_with_idempotency(
        request=request,
        response=response,
        key=key,
        db=db,
        idempotency_key=idempotency_key,
        success_status_code=200,
        fn=_run,
    )


@router.get("/{container_id}/logs", response_model=ContainerLogsOut)
async def get_container_logs(
    container_id: str,
    tail: int = Query(default=200, ge=1, le=2000),
    timestamps: bool = Query(default=False),
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> ContainerLogsOut:
    rec = manager.ensure_access(container_id, key, action="container.logs")
    return await manager.get_logs_for_record(rec, tail=tail, timestamps=timestamps)


async def proxy_container(
    request: Request,
    container_id: str,
    container_port: int = Path(..., ge=1, le=65535),
    sub_path: str = "",
    key: ApiKeyRecord = Depends(require_scope("containers")),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> StreamingResponse:
    rec = manager.ensure_access(container_id, key, action="container.proxy")
    return await proxy_container_http(request, rec, container_port, sub_path)


def _register_proxy_routes() -> None:
    for method in _PROXY_METHODS:
        router.add_api_route(
            "/{container_id}/proxy/{container_port}",
            proxy_container,
            methods=[method],
        )
        router.add_api_route(
            "/{container_id}/proxy/{container_port}/{sub_path:path}",
            proxy_container,
            methods=[method],
        )


_register_proxy_routes()
