from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from app.auth import get_db, require_admin
from app.backends.systemd import get_gpu_stats_best_effort, probe_backends_health
from app.config import Settings
from app.containers import ContainerManager
from app.db import ApiKeyRecord, Database
from app.errors import GatewayError
from app.models import (
    CONTAINER_ACTUAL_STATES,
    ContainerImagePullRequest,
    JOB_STATUSES,
    KeyCreateRequest,
    KeyCreateResponse,
    KeyOut,
    KeyPatchRequest,
)
from app.routers.containers import require_containers_enabled
from app.security import generate_api_key

router = APIRouter(prefix="/v1/admin", tags=["admin"])


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


@router.get("/keys", response_model=list[KeyOut])
async def list_keys(
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> list[KeyOut]:
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return [
        k.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)
        for k in db.list_keys()
    ]


@router.post("/keys", status_code=201, response_model=KeyCreateResponse)
async def create_key(
    body: KeyCreateRequest,
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> KeyCreateResponse:
    settings = _get_settings(request)
    plaintext, prefix, key_hash = generate_api_key()
    rec = db.create_key(
        name=body.name,
        key_prefix=prefix,
        key_hash=key_hash,
        scopes=list(body.scopes),
        gpu_seconds_limit=body.gpu_seconds_limit,
        traffic_bytes_limit=body.traffic_bytes_limit,
        traffic_bytes_bonus=body.traffic_bytes_bonus or 0,
        max_call_seconds=body.max_call_seconds or settings.default_max_call_seconds,
        max_queue_wait_seconds=body.max_queue_wait_seconds or settings.default_max_queue_wait_seconds,
        max_upload_bytes=body.max_upload_bytes or settings.default_max_upload_bytes,
        container_max_running=body.container_max_running,
        container_max_total=body.container_max_total,
        container_max_cpu_cores=body.container_max_cpu_cores,
        container_max_memory_mib=body.container_max_memory_mib,
        notes=body.notes,
    )
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    out = rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)
    return KeyCreateResponse(**out.model_dump(), api_key=plaintext)


@router.get("/keys/{key_id}", response_model=KeyOut)
async def get_key(
    key_id: str,
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    rec = db.get_key_by_id(key_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.patch("/keys/{key_id}", response_model=KeyOut)
async def patch_key(
    key_id: str,
    body: KeyPatchRequest,
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    rec = db.update_key(
        key_id,
        name=body.name,
        scopes=list(body.scopes) if body.scopes is not None else None,
        gpu_seconds_limit=body.gpu_seconds_limit,
        clear_gpu_seconds_limit=body.clear_gpu_seconds_limit,
        traffic_bytes_limit=body.traffic_bytes_limit,
        traffic_bytes_bonus=body.traffic_bytes_bonus,
        clear_traffic_bytes_limit=body.clear_traffic_bytes_limit,
        max_call_seconds=body.max_call_seconds,
        max_queue_wait_seconds=body.max_queue_wait_seconds,
        max_upload_bytes=body.max_upload_bytes,
        enabled=body.enabled,
        notes=body.notes,
        container_max_running=body.container_max_running,
        container_max_total=body.container_max_total,
        container_max_cpu_cores=body.container_max_cpu_cores,
        container_max_memory_mib=body.container_max_memory_mib,
        clear_container_quota=body.clear_container_quota,
    )
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.post("/keys/{key_id}/revoke")
async def revoke_key(
    key_id: str,
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    rec, canceled_queued_jobs = db.revoke_key(key_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return {
        "key": rec.to_key_out(
            next_quota_reset_at=next_reset,
            next_traffic_reset_at=next_traffic_reset,
        ).model_dump(),
        "canceled_queued_jobs": canceled_queued_jobs,
    }


@router.post("/keys/{key_id}/reset-usage", response_model=KeyOut)
async def reset_key_usage(
    key_id: str,
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    rec = db.reset_key_usage(key_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.get("/jobs")
async def admin_list_jobs(
    status: str | None = Query(default=None),
    key_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if status is not None and status not in JOB_STATUSES:
        raise GatewayError(400, "invalid_request", f"不支持的任务状态: {status}")
    items, total = db.list_jobs(key_id=key_id, status=status, limit=limit, offset=offset)
    return {
        "items": [j.to_job_out().model_dump() for j in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.post("/jobs/{job_id}/cancel")
async def admin_cancel_job(
    job_id: str,
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
) -> dict[str, Any]:
    job_manager = request.app.state.job_manager
    job = await job_manager.cancel_job(job_id)
    return job.to_job_out().model_dump()


@router.get("/status")
async def admin_status(
    request: Request,
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    settings = _get_settings(request)
    arbiter = request.app.state.arbiter
    job_manager = request.app.state.job_manager

    gpu_stats, backends_health = await asyncio.gather(
        get_gpu_stats_best_effort(),
        probe_backends_health(settings),
    )
    usage_summary = db.get_usage_summary()
    quota_reset = db.get_quota_reset_status(
        interval_days=settings.quota_reset_interval_days,
        is_busy=arbiter.is_busy,
        now=request.app.state.now_fn(),
    )

    return {
        "arbiter": arbiter.snapshot_status(),
        "job_queue_size": job_manager.queue_size(),
        "backends": backends_health,
        "gpus": gpu_stats,
        "usage": usage_summary,
        "quota_reset": quota_reset,
        "traffic_quota_reset": db.get_traffic_reset_status(now=request.app.state.now_fn()),
    }


@router.get("/containers/images")
async def admin_list_container_images(
    manager: ContainerManager = Depends(require_containers_enabled),
    _admin: ApiKeyRecord = Depends(require_admin),
) -> dict[str, Any]:
    items = await manager.list_images()
    return {"items": [item.model_dump() for item in items]}


@router.post("/containers/images/pull")
async def admin_pull_container_image(
    body: ContainerImagePullRequest,
    manager: ContainerManager = Depends(require_containers_enabled),
    admin: ApiKeyRecord = Depends(require_admin),
) -> dict[str, Any]:
    image = await manager.pull_image(body.image, actor_type="api_key", actor_id=admin.id)
    return {"ok": True, "image": image}


@router.get("/containers")
async def admin_list_containers(
    key_id: str | None = Query(default=None),
    actual_state: str | None = Query(default=None),
    include_destroyed: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _enabled=Depends(require_containers_enabled),
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if actual_state is not None and actual_state not in CONTAINER_ACTUAL_STATES:
        raise GatewayError(400, "invalid_request", f"不支持的容器状态: {actual_state}")
    items, total = db.list_containers(
        key_id=key_id,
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


@router.get("/audit")
async def admin_list_audit_events(
    target_type: str | None = Query(default=None),
    target_id: str | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _enabled=Depends(require_containers_enabled),
    _admin: ApiKeyRecord = Depends(require_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    items, total = db.list_audit_events(
        target_type=target_type,
        target_id=target_id,
        action=action,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [e.to_audit_out().model_dump() for e in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }
