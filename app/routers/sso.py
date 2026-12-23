from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Body, Depends, Path, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from app.auth import get_db
from app.backends.systemd import get_gpu_stats_best_effort, probe_backends_health
from app.config import Settings
from app.containers import ContainerManager
from app.db import ApiKeyRecord, Database, JobRecord, SsoUserRecord
from app.errors import GatewayError
from app.host import get_host_metrics_best_effort
from app.models import (
    CONTAINER_ACTUAL_STATES,
    ContainerBatchRequest,
    ContainerBatchResponse,
    ContainerCreateRequest,
    ContainerDestroyRequest,
    ContainerImagePullRequest,
    ContainerLogsOut,
    ContainerOut,
    ContainerPatchRequest,
    JOB_STATUSES,
    KeyCreateResponse,
    KeyOut,
    SsoAdminUserOut,
    SsoBindKeyRequest,
    SsoKeyBindOwnerRequest,
    SsoKeyCreateRequest,
    SsoKeyPatchRequest,
)
from app.routers.containers import _PROXY_METHODS, proxy_container_http, require_containers_enabled
from app.routers.jobs import build_artifact_bundle_response, resolve_job_artifact_file
from app.security import generate_api_key, parse_api_key_token, verify_api_key_hash
from app.sso import get_current_sso_user, require_sso_admin

router = APIRouter(prefix="/v1/sso", tags=["sso"])

SELF_SERVICE_ALLOWED_SCOPES = ("blender", "comfyui", "ollama")
_ADMIN_ONLY_CREATE_FIELDS = {
    "gpu_seconds_limit",
    "traffic_bytes_limit",
    "traffic_bytes_bonus",
    "max_call_seconds",
    "max_queue_wait_seconds",
    "max_upload_bytes",
    "container_max_running",
    "container_max_total",
    "container_max_cpu_cores",
    "container_max_memory_mib",
    "notes",
    "owner_id",
}
_USER_PATCH_ALLOWED_FIELDS = {"name", "enabled"}


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_accessible_key(db: Database, key_id: str, user: SsoUserRecord) -> ApiKeyRecord:
    rec = db.get_key_by_id(key_id)
    if rec is None or (not user.is_admin and rec.owner_id != user.id):
        raise GatewayError(404, "not_found", "API Key 不存在")
    return rec


def _ensure_sso_job_access(db: Database, job_id: str, user: SsoUserRecord) -> JobRecord:
    job = db.get_job(job_id)
    if job is None:
        raise GatewayError(404, "not_found", "任务不存在")
    if not user.is_admin:
        key = db.get_key_by_id(job.key_id)
        if key is None or key.owner_id != user.id:
            raise GatewayError(404, "not_found", "任务不存在")
    return job


def _validate_target_owner(db: Database, owner_id: str | None) -> None:
    if owner_id is not None and db.get_sso_user(owner_id) is None:
        raise GatewayError(404, "not_found", "目标 SSO 用户不存在")


def _apply_admin_key_patch(db: Database, key_id: str, body: SsoKeyPatchRequest) -> ApiKeyRecord:
    set_owner = False
    target_owner_id: str | None = None
    if body.clear_owner:
        set_owner = True
        target_owner_id = None
    elif "owner_id" in body.model_fields_set:
        _validate_target_owner(db, body.owner_id)
        set_owner = True
        target_owner_id = body.owner_id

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
        owner_id=target_owner_id,
        set_owner=set_owner,
        container_max_running=body.container_max_running,
        container_max_total=body.container_max_total,
        container_max_cpu_cores=body.container_max_cpu_cores,
        container_max_memory_mib=body.container_max_memory_mib,
        clear_container_quota=body.clear_container_quota,
    )
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    return rec


def _build_quota_summary(keys: list[ApiKeyRecord]) -> dict[str, Any]:
    non_revoked = [k for k in keys if not k.is_revoked]
    active = [k for k in non_revoked if k.enabled]
    has_unlimited = any(k.gpu_seconds_limit is None for k in non_revoked)
    used_total = sum(k.gpu_seconds_used for k in non_revoked)
    if has_unlimited:
        limit_total: int | None = None
        remaining_total: int | None = None
    else:
        limit_total = sum(k.gpu_seconds_limit or 0 for k in non_revoked)
        remaining_total = sum(k.remaining_gpu_seconds() or 0 for k in non_revoked)
    traffic_has_unlimited = any(k.traffic_bytes_limit is None for k in non_revoked)
    traffic_used_total = sum(k.traffic_bytes_used for k in non_revoked)
    if traffic_has_unlimited:
        traffic_limit_total: int | None = None
        traffic_remaining_total: int | None = None
    else:
        traffic_limit_total = sum(
            (k.traffic_bytes_limit or 0) + max(0, k.traffic_bytes_bonus) for k in non_revoked
        )
        traffic_remaining_total = sum(k.remaining_traffic_bytes() or 0 for k in non_revoked)
    return {
        "key_count": len(keys),
        "non_revoked_key_count": len(non_revoked),
        "active_key_count": len(active),
        "gpu_seconds_limit_total": limit_total,
        "gpu_seconds_used_total": used_total,
        "gpu_seconds_remaining_total": remaining_total,
        "has_unlimited_key": has_unlimited,
        "traffic_bytes_limit_total": traffic_limit_total,
        "traffic_bytes_used_total": traffic_used_total,
        "traffic_bytes_remaining_total": traffic_remaining_total,
        "has_unlimited_traffic_key": traffic_has_unlimited,
    }


def _sanitize_arbiter_snapshot(
    snapshot: dict[str, Any],
    *,
    db: Database,
    user: SsoUserRecord,
) -> dict[str, Any]:
    if user.is_admin:
        return snapshot
    out = dict(snapshot)
    lease = snapshot.get("current_lease")
    if isinstance(lease, dict):
        lease_key_id = lease.get("key_id")
        key = db.get_key_by_id(lease_key_id) if isinstance(lease_key_id, str) else None
        if key is None or key.owner_id != user.id:
            out["current_lease"] = {
                "kind": lease.get("kind"),
                "started_at": lease.get("started_at"),
                "elapsed_seconds": lease.get("elapsed_seconds"),
            }
    shared_raw = snapshot.get("shared_leases")
    if isinstance(shared_raw, list):
        sanitized_shared: list[dict[str, Any]] = []
        for item in shared_raw:
            if not isinstance(item, dict):
                continue
            item_key_id = item.get("key_id")
            item_key = db.get_key_by_id(item_key_id) if isinstance(item_key_id, str) else None
            if item_key is not None and item_key.owner_id == user.id:
                sanitized_shared.append(item)
            else:
                sanitized_shared.append(
                    {
                        "kind": item.get("kind"),
                        "vram_budget_mib": item.get("vram_budget_mib"),
                        "started_at": item.get("started_at"),
                        "elapsed_seconds": item.get("elapsed_seconds"),
                    }
                )
        out["shared_leases"] = sanitized_shared
    return out


def _resolve_sso_create_key(
    db: Database,
    user: SsoUserRecord,
    key_id: str | None,
) -> ApiKeyRecord:
    if key_id is not None:
        rec = db.get_key_by_id(key_id)
        if rec is None or (not user.is_admin and rec.owner_id != user.id):
            raise GatewayError(404, "not_found", "API Key 不存在")
        if rec.is_revoked:
            raise GatewayError(403, "key_revoked", "所选 API Key 已被吊销")
        if not rec.enabled:
            raise GatewayError(403, "key_disabled", "所选 API Key 已被禁用")
        if not (rec.has_scope("containers") or rec.has_scope("admin")):
            raise GatewayError(403, "insufficient_scope", "所选 API Key 缺少 containers 权限")
        return rec

    own_keys = db.list_keys(owner_id=user.id)
    eligible = [
        k
        for k in own_keys
        if not k.is_revoked and k.enabled and (k.has_scope("containers") or k.has_scope("admin"))
    ]
    if not eligible:
        raise GatewayError(403, "insufficient_scope", "名下没有启用且包含 containers 权限的 API Key")
    if len(eligible) > 1:
        raise GatewayError(409, "key_id_required", "名下存在多个可用 API Key，请通过 key_id 指定")
    return eligible[0]


def _resolve_sso_container_key(db: Database, key_id: str) -> ApiKeyRecord:
    key = db.get_key_by_id(key_id)
    if key is None:
        raise GatewayError(404, "not_found", "关联 API Key 不存在")
    return key


async def require_bound_sso_user(
    user: SsoUserRecord = Depends(get_current_sso_user),
    db: Database = Depends(get_db),
) -> SsoUserRecord:
    if user.is_admin:
        return user
    own_keys = db.list_keys(owner_id=user.id)
    bound_count = sum(1 for k in own_keys if not k.is_revoked)
    if bound_count == 0:
        raise GatewayError(403, "key_binding_required", "请先绑定至少一个有效 API Key 后再继续使用")
    return user


@router.get("/me")
async def sso_me(
    request: Request,
    user: SsoUserRecord = Depends(get_current_sso_user),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    settings = _get_settings(request)
    arbiter = request.app.state.arbiter
    own_keys = db.list_keys(owner_id=user.id)
    bound_key_count = sum(1 for k in own_keys if not k.is_revoked)
    quota_reset = db.get_quota_reset_status(
        interval_days=settings.quota_reset_interval_days,
        is_busy=arbiter.is_busy,
        now=request.app.state.now_fn(),
    )
    return {
        "user": user.to_user_out().model_dump(),
        "logout_url": "/outpost.goauthentik.io/sign_out",
        "binding_required": bound_key_count == 0,
        "bound_key_count": bound_key_count,
        "self_service_defaults": {
            "allowed_scopes": list(SELF_SERVICE_ALLOWED_SCOPES),
            "gpu_seconds_limit": settings.sso_self_service_default_gpu_seconds,
            "max_call_seconds": settings.sso_self_service_default_max_call_seconds,
            "max_queue_wait_seconds": settings.default_max_queue_wait_seconds,
            "max_upload_bytes": settings.default_max_upload_bytes,
        },
        "quota_summary": _build_quota_summary(own_keys),
        "quota_reset": quota_reset,
        "traffic_quota_reset": db.get_traffic_reset_status(now=request.app.state.now_fn()),
    }


@router.get("/overview")
async def sso_overview(
    request: Request,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    settings = _get_settings(request)
    arbiter = request.app.state.arbiter
    job_manager = request.app.state.job_manager

    gpu_stats, backends_health = await asyncio.gather(
        get_gpu_stats_best_effort(),
        probe_backends_health(settings),
    )
    host_metrics = get_host_metrics_best_effort()
    quota_reset = db.get_quota_reset_status(
        interval_days=settings.quota_reset_interval_days,
        is_busy=arbiter.is_busy,
        now=request.app.state.now_fn(),
    )
    arbiter_snapshot = _sanitize_arbiter_snapshot(arbiter.snapshot_status(), db=db, user=user)
    return {
        "arbiter": arbiter_snapshot,
        "job_queue_size": job_manager.queue_size(),
        "backends": backends_health,
        "gpus": gpu_stats,
        "host": host_metrics,
        "quota_reset": quota_reset,
    }


@router.get("/keys", response_model=list[KeyOut])
async def sso_list_keys(
    request: Request,
    mine: bool = Query(default=False),
    owner_id: str | None = Query(default=None),
    user: SsoUserRecord = Depends(get_current_sso_user),
    db: Database = Depends(get_db),
) -> list[KeyOut]:
    if not user.is_admin:
        if owner_id is not None and owner_id != user.id:
            raise GatewayError(403, "forbidden", "无权查看其他用户的 API Key")
        keys = db.list_keys(owner_id=user.id)
    elif mine:
        keys = db.list_keys(owner_id=user.id)
    elif owner_id is not None:
        keys = db.list_keys(owner_id=owner_id)
    else:
        keys = db.list_keys()

    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return [k.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset) for k in keys]


@router.post("/keys/bind", response_model=KeyOut)
async def sso_bind_existing_key(
    body: SsoBindKeyRequest,
    request: Request,
    user: SsoUserRecord = Depends(get_current_sso_user),
    db: Database = Depends(get_db),
) -> KeyOut:
    parsed = parse_api_key_token(body.api_key)
    if parsed is None:
        raise GatewayError(401, "unauthorized", "无效的 API Key 格式")

    prefix, candidate_token = parsed
    candidates = db.get_keys_by_prefix(prefix)
    matched: ApiKeyRecord | None = None
    for row in candidates:
        if verify_api_key_hash(candidate_token, row.key_hash):
            matched = row
            break

    if matched is None:
        raise GatewayError(401, "unauthorized", "无效的 API Key")
    if matched.owner_id is not None and matched.owner_id != user.id:
        raise GatewayError(409, "key_already_bound", "该 API Key 已绑定其他 SSO 账号")
    if matched.is_revoked:
        raise GatewayError(409, "key_revoked", "API Key 已被吊销，无法绑定")
    if not matched.enabled:
        raise GatewayError(403, "key_disabled", "API Key 已被禁用，无法绑定")

    if matched.owner_id != user.id:
        updated = db.set_key_owner(matched.id, user.id)
        if updated is None:
            raise GatewayError(404, "not_found", "API Key 不存在")
        matched = updated

    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return matched.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.post("/keys", status_code=201, response_model=KeyCreateResponse)
async def sso_create_key(
    body: SsoKeyCreateRequest,
    request: Request,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> KeyCreateResponse:
    settings = _get_settings(request)
    if not user.is_admin:
        if any(s not in SELF_SERVICE_ALLOWED_SCOPES for s in body.scopes):
            raise GatewayError(403, "forbidden", "非管理员仅允许申请 blender/comfyui/ollama 权限")
        if body.model_fields_set & _ADMIN_ONLY_CREATE_FIELDS:
            raise GatewayError(403, "forbidden", "非管理员不允许自定义配额、限额、备注或归属用户")
        target_owner_id: str | None = user.id
        gpu_seconds_limit: int | None = settings.sso_self_service_default_gpu_seconds
        max_call_seconds = settings.sso_self_service_default_max_call_seconds
        max_queue_wait_seconds = settings.default_max_queue_wait_seconds
        max_upload_bytes = settings.default_max_upload_bytes
        notes = ""
        container_max_running = None
        container_max_total = None
        container_max_cpu_cores = None
        container_max_memory_mib = None
        traffic_bytes_limit = None
        traffic_bytes_bonus = 0
    else:
        target_owner_id = body.owner_id if "owner_id" in body.model_fields_set else user.id
        _validate_target_owner(db, target_owner_id)
        gpu_seconds_limit = (
            body.gpu_seconds_limit
            if "gpu_seconds_limit" in body.model_fields_set
            else None
        )
        max_call_seconds = body.max_call_seconds or settings.default_max_call_seconds
        max_queue_wait_seconds = body.max_queue_wait_seconds or settings.default_max_queue_wait_seconds
        max_upload_bytes = body.max_upload_bytes or settings.default_max_upload_bytes
        notes = body.notes or ""
        container_max_running = body.container_max_running
        container_max_total = body.container_max_total
        container_max_cpu_cores = body.container_max_cpu_cores
        container_max_memory_mib = body.container_max_memory_mib
        traffic_bytes_limit = (
            body.traffic_bytes_limit
            if "traffic_bytes_limit" in body.model_fields_set
            else None
        )
        traffic_bytes_bonus = body.traffic_bytes_bonus or 0

    plaintext, prefix, key_hash = generate_api_key()
    rec = db.create_key(
        name=body.name,
        key_prefix=prefix,
        key_hash=key_hash,
        scopes=list(body.scopes),
        gpu_seconds_limit=gpu_seconds_limit,
        max_call_seconds=max_call_seconds,
        max_queue_wait_seconds=max_queue_wait_seconds,
        max_upload_bytes=max_upload_bytes,
        notes=notes,
        owner_id=target_owner_id,
        container_max_running=container_max_running,
        container_max_total=container_max_total,
        container_max_cpu_cores=container_max_cpu_cores,
        container_max_memory_mib=container_max_memory_mib,
        traffic_bytes_limit=traffic_bytes_limit,
        traffic_bytes_bonus=traffic_bytes_bonus,
    )
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    out = rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)
    return KeyCreateResponse(**out.model_dump(), api_key=plaintext)


@router.get("/keys/{key_id}", response_model=KeyOut)
async def sso_get_key(
    key_id: str,
    request: Request,
    user: SsoUserRecord = Depends(get_current_sso_user),
    db: Database = Depends(get_db),
) -> KeyOut:
    rec = _get_accessible_key(db, key_id, user)
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.patch("/keys/{key_id}", response_model=KeyOut)
async def sso_patch_key(
    key_id: str,
    body: SsoKeyPatchRequest,
    request: Request,
    user: SsoUserRecord = Depends(get_current_sso_user),
    db: Database = Depends(get_db),
) -> KeyOut:
    if not user.is_admin:
        if body.model_fields_set - _USER_PATCH_ALLOWED_FIELDS:
            raise GatewayError(403, "forbidden", "非管理员仅允许修改 Key 名称或启用状态")
        rec = _get_accessible_key(db, key_id, user)
        updated = db.update_key(rec.id, name=body.name, enabled=body.enabled)
        assert updated is not None
    else:
        _get_accessible_key(db, key_id, user)
        updated = _apply_admin_key_patch(db, key_id, body)

    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return updated.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.post("/keys/{key_id}/revoke")
async def sso_revoke_key(
    key_id: str,
    request: Request,
    user: SsoUserRecord = Depends(get_current_sso_user),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    _get_accessible_key(db, key_id, user)
    rec, canceled_queued_jobs = db.revoke_key(key_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return {
        "key": rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset).model_dump(),
        "canceled_queued_jobs": canceled_queued_jobs,
    }


@router.post("/keys/{key_id}/reset-usage", response_model=KeyOut)
async def sso_reset_key_usage(
    key_id: str,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    rec = db.reset_key_usage(key_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.post("/keys/{key_id}/owner", response_model=KeyOut)
async def sso_bind_key_owner(
    key_id: str,
    body: SsoKeyBindOwnerRequest,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    _validate_target_owner(db, body.owner_id)
    rec = db.set_key_owner(key_id, body.owner_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.get("/jobs")
async def sso_list_jobs(
    status: str | None = Query(default=None),
    key_id: str | None = Query(default=None),
    owner_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if status is not None and status not in JOB_STATUSES:
        raise GatewayError(400, "invalid_request", f"不支持的任务状态: {status}")
    if not user.is_admin and owner_id is not None and owner_id != user.id:
        raise GatewayError(403, "forbidden", "无权查看其他用户的任务")

    effective_owner = user.id if not user.is_admin else owner_id
    items, total = db.list_jobs(
        key_id=key_id,
        owner_id=effective_owner,
        status=status,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [j.to_job_out().model_dump() for j in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/jobs/{job_id}")
async def sso_get_job(
    job_id: str,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_sso_job_access(db, job_id, user)
    return job.to_job_out().model_dump()


@router.get("/jobs/{job_id}/artifacts")
async def sso_list_artifacts(
    job_id: str,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_sso_job_access(db, job_id, user)
    return {"job_id": job.id, "artifacts": list(job.artifacts)}


@router.get("/jobs/{job_id}/artifacts.zip")
async def sso_download_artifacts_bundle(
    job_id: str,
    request: Request,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> FileResponse:
    job = _ensure_sso_job_access(db, job_id, user)
    return await build_artifact_bundle_response(request, job)


@router.get("/jobs/{job_id}/artifacts/{name:path}")
async def sso_download_artifact(
    job_id: str,
    name: str,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> FileResponse:
    job = _ensure_sso_job_access(db, job_id, user)
    target = resolve_job_artifact_file(job, name)
    return FileResponse(path=target, filename=target.name)


@router.post("/jobs/{job_id}/cancel")
async def sso_cancel_job(
    job_id: str,
    request: Request,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    _ensure_sso_job_access(db, job_id, user)
    job_manager = request.app.state.job_manager
    updated = await job_manager.cancel_job(job_id)
    return updated.to_job_out().model_dump()


@router.get("/admin/users", response_model=list[SsoAdminUserOut])
async def sso_admin_list_users(
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> list[SsoAdminUserOut]:
    rows = db.list_sso_users_with_key_counts()
    return [SsoAdminUserOut(**u.to_user_out().model_dump(), key_count=cnt) for u, cnt in rows]


@router.get("/admin/status")
async def sso_admin_status(
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    settings = _get_settings(request)
    arbiter = request.app.state.arbiter
    job_manager = request.app.state.job_manager

    gpu_stats, backends_health = await asyncio.gather(
        get_gpu_stats_best_effort(),
        probe_backends_health(settings),
    )
    host_metrics = get_host_metrics_best_effort()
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
        "host": host_metrics,
        "usage": usage_summary,
        "quota_reset": quota_reset,
    }


@router.get("/admin/keys", response_model=list[KeyOut])
async def sso_admin_list_keys(
    request: Request,
    owner_id: str | None = Query(default=None),
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> list[KeyOut]:
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return [k.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset) for k in db.list_keys(owner_id=owner_id)]


@router.post("/admin/keys", status_code=201, response_model=KeyCreateResponse)
async def sso_admin_create_key(
    body: SsoKeyCreateRequest,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> KeyCreateResponse:
    settings = _get_settings(request)
    _validate_target_owner(db, body.owner_id)
    plaintext, prefix, key_hash = generate_api_key()
    rec = db.create_key(
        name=body.name,
        key_prefix=prefix,
        key_hash=key_hash,
        scopes=list(body.scopes),
        gpu_seconds_limit=body.gpu_seconds_limit,
        max_call_seconds=body.max_call_seconds or settings.default_max_call_seconds,
        max_queue_wait_seconds=body.max_queue_wait_seconds or settings.default_max_queue_wait_seconds,
        max_upload_bytes=body.max_upload_bytes or settings.default_max_upload_bytes,
        notes=body.notes or "",
        owner_id=body.owner_id,
    )
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    out = rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)
    return KeyCreateResponse(**out.model_dump(), api_key=plaintext)


@router.patch("/admin/keys/{key_id}", response_model=KeyOut)
async def sso_admin_patch_key(
    key_id: str,
    body: SsoKeyPatchRequest,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    rec = _apply_admin_key_patch(db, key_id, body)
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.post("/admin/keys/{key_id}/revoke")
async def sso_admin_revoke_key(
    key_id: str,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    rec, canceled_queued_jobs = db.revoke_key(key_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return {
        "key": rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset).model_dump(),
        "canceled_queued_jobs": canceled_queued_jobs,
    }


@router.post("/admin/keys/{key_id}/reset-usage", response_model=KeyOut)
async def sso_admin_reset_key_usage(
    key_id: str,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    rec = db.reset_key_usage(key_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.post("/admin/keys/{key_id}/owner", response_model=KeyOut)
async def sso_admin_bind_key_owner(
    key_id: str,
    body: SsoKeyBindOwnerRequest,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> KeyOut:
    _validate_target_owner(db, body.owner_id)
    rec = db.set_key_owner(key_id, body.owner_id)
    if rec is None:
        raise GatewayError(404, "not_found", "API Key 不存在")
    settings = _get_settings(request)
    next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
    next_traffic_reset = db.get_next_traffic_reset_at(request.app.state.now_fn())
    return rec.to_key_out(next_quota_reset_at=next_reset, next_traffic_reset_at=next_traffic_reset)


@router.get("/admin/jobs")
async def sso_admin_list_jobs(
    status: str | None = Query(default=None),
    key_id: str | None = Query(default=None),
    owner_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _admin: SsoUserRecord = Depends(require_sso_admin),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if status is not None and status not in JOB_STATUSES:
        raise GatewayError(400, "invalid_request", f"不支持的任务状态: {status}")
    items, total = db.list_jobs(
        key_id=key_id,
        owner_id=owner_id,
        status=status,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [j.to_job_out().model_dump() for j in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.post("/admin/jobs/{job_id}/cancel")
async def sso_admin_cancel_job(
    job_id: str,
    request: Request,
    _admin: SsoUserRecord = Depends(require_sso_admin),
) -> dict[str, Any]:
    job_manager = request.app.state.job_manager
    job = await job_manager.cancel_job(job_id)
    return job.to_job_out().model_dump()


@router.get("/admin/containers")
async def sso_admin_list_containers(
    key_id: str | None = Query(default=None),
    actual_state: str | None = Query(default=None),
    include_destroyed: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _enabled: ContainerManager = Depends(require_containers_enabled),
    _admin: SsoUserRecord = Depends(require_sso_admin),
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


@router.get("/admin/audit")
async def sso_admin_list_audit(
    target_type: str | None = Query(default=None),
    target_id: str | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _enabled: ContainerManager = Depends(require_containers_enabled),
    _admin: SsoUserRecord = Depends(require_sso_admin),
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


@router.get("/admin/containers/images")
async def sso_admin_list_container_images(
    manager: ContainerManager = Depends(require_containers_enabled),
    _admin: SsoUserRecord = Depends(require_sso_admin),
) -> dict[str, Any]:
    items = await manager.list_images()
    return {"items": [item.model_dump() for item in items]}


@router.post("/admin/containers/images/pull")
async def sso_admin_pull_container_image(
    body: ContainerImagePullRequest,
    manager: ContainerManager = Depends(require_containers_enabled),
    admin: SsoUserRecord = Depends(require_sso_admin),
) -> dict[str, Any]:
    image = await manager.pull_image(body.image, actor_type="sso", actor_id=admin.id)
    return {"ok": True, "image": image}


@router.get("/containers/quota")
async def sso_container_quota(
    key_id: str | None = Query(default=None),
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    key = _resolve_sso_create_key(db, user, key_id)
    return manager.get_quota_summary(key)


@router.get("/containers")
async def sso_list_containers(
    actual_state: str | None = Query(default=None),
    include_destroyed: bool = Query(default=False),
    all: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: SsoUserRecord = Depends(require_bound_sso_user),
    _enabled: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if actual_state is not None and actual_state not in CONTAINER_ACTUAL_STATES:
        raise GatewayError(400, "invalid_request", f"不支持的容器状态: {actual_state}")
    if all and not user.is_admin:
        raise GatewayError(403, "forbidden", "仅管理员允许查看全部容器")
    effective_owner = None if (all and user.is_admin) else user.id
    items, total = db.list_containers(
        owner_id=effective_owner,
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


@router.post("/containers", status_code=201, response_model=ContainerOut)
async def sso_register_container(
    body: ContainerCreateRequest,
    key_id: str | None = Query(default=None),
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> ContainerOut:
    key = _resolve_sso_create_key(db, user, key_id)
    rec = manager.register_container(body, key, audit_actor=("sso", user.id))
    return rec.to_container_out()


@router.post("/containers/batch", response_model=ContainerBatchResponse)
async def sso_batch_containers(
    body: ContainerBatchRequest,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> ContainerBatchResponse:
    return await manager.batch_action_sso(body, user)


@router.get("/containers/{container_id}", response_model=ContainerOut)
async def sso_get_container(
    container_id: str,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> ContainerOut:
    rec = manager.ensure_sso_access(container_id, user, action="container.get")
    return rec.to_container_out()


@router.patch("/containers/{container_id}", response_model=ContainerOut)
async def sso_patch_container(
    container_id: str,
    body: ContainerPatchRequest,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> ContainerOut:
    rec = manager.ensure_sso_access(container_id, user, action="container.update")
    owner_key = _resolve_sso_container_key(db, rec.key_id)
    updated = await manager.update_container(container_id, body, owner_key, audit_actor=("sso", user.id))
    return updated.to_container_out()


@router.post("/containers/{container_id}/start", response_model=ContainerOut)
async def sso_start_container(
    container_id: str,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> ContainerOut:
    rec = manager.ensure_sso_access(container_id, user, action="container.start")
    owner_key = _resolve_sso_container_key(db, rec.key_id)
    updated = await manager.start_container(container_id, owner_key, audit_actor=("sso", user.id))
    return updated.to_container_out()


@router.post("/containers/{container_id}/stop", response_model=ContainerOut)
async def sso_stop_container(
    container_id: str,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> ContainerOut:
    rec = manager.ensure_sso_access(container_id, user, action="container.stop")
    owner_key = _resolve_sso_container_key(db, rec.key_id)
    updated = await manager.stop_container(container_id, owner_key, audit_actor=("sso", user.id))
    return updated.to_container_out()


@router.post("/containers/{container_id}/destroy", response_model=ContainerOut)
async def sso_destroy_container(
    container_id: str,
    body: ContainerDestroyRequest | None = Body(default=None),
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> ContainerOut:
    rec = manager.ensure_sso_access(container_id, user, action="container.destroy")
    owner_key = _resolve_sso_container_key(db, rec.key_id)
    remove_volumes = body.remove_volumes if body is not None else False
    updated = await manager.destroy_container(
        container_id,
        owner_key,
        remove_volumes=remove_volumes,
        audit_actor=("sso", user.id),
    )
    return updated.to_container_out()


@router.post("/containers/{container_id}/heartbeat", response_model=ContainerOut)
async def sso_heartbeat_container(
    container_id: str,
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
    db: Database = Depends(get_db),
) -> ContainerOut:
    rec = manager.ensure_sso_access(container_id, user, action="container.heartbeat")
    owner_key = _resolve_sso_container_key(db, rec.key_id)
    updated = await manager.heartbeat_container(container_id, owner_key, audit_actor=("sso", user.id))
    return updated.to_container_out()


@router.get("/containers/{container_id}/logs", response_model=ContainerLogsOut)
async def sso_get_container_logs(
    container_id: str,
    tail: int = Query(default=200, ge=1, le=2000),
    timestamps: bool = Query(default=False),
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> ContainerLogsOut:
    rec = manager.ensure_sso_access(container_id, user, action="container.logs")
    return await manager.get_logs_for_record(rec, tail=tail, timestamps=timestamps)


async def sso_proxy_container(
    request: Request,
    container_id: str,
    container_port: int = Path(..., ge=1, le=65535),
    sub_path: str = "",
    user: SsoUserRecord = Depends(require_bound_sso_user),
    manager: ContainerManager = Depends(require_containers_enabled),
) -> StreamingResponse:
    rec = manager.ensure_sso_access(container_id, user, action="container.proxy")
    return await proxy_container_http(request, rec, container_port, sub_path)


def _register_sso_proxy_routes() -> None:
    for method in _PROXY_METHODS:
        router.add_api_route(
            "/containers/{container_id}/proxy/{container_port}",
            sso_proxy_container,
            methods=[method],
        )
        router.add_api_route(
            "/containers/{container_id}/proxy/{container_port}/{sub_path:path}",
            sso_proxy_container,
            methods=[method],
        )


_register_sso_proxy_routes()
