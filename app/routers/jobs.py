from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app.auth import get_current_key, get_db
from app.db import ApiKeyRecord, Database, JobRecord
from app.errors import GatewayError
from app.models import JOB_STATUSES
from app.security import safe_resolve_under

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])


def _ensure_job_access(job: JobRecord | None, key: ApiKeyRecord) -> JobRecord:
    if job is None:
        raise GatewayError(404, "not_found", "任务不存在")
    if not key.has_scope("admin") and job.key_id != key.id:
        raise GatewayError(403, "forbidden", "无权访问其他 Key 的任务")
    return job


@router.get("")
async def list_my_jobs(
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    key: ApiKeyRecord = Depends(get_current_key),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if status is not None and status not in JOB_STATUSES:
        raise GatewayError(400, "invalid_request", f"不支持的任务状态: {status}")
    items, total = db.list_jobs(key_id=key.id, status=status, limit=limit, offset=offset)
    return {
        "items": [j.to_job_out().model_dump() for j in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/{job_id}")
async def get_job(
    job_id: str,
    key: ApiKeyRecord = Depends(get_current_key),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_job_access(db.get_job(job_id), key)
    return job.to_job_out().model_dump()


@router.get("/{job_id}/artifacts")
async def list_artifacts(
    job_id: str,
    key: ApiKeyRecord = Depends(get_current_key),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_job_access(db.get_job(job_id), key)
    return {"job_id": job.id, "artifacts": list(job.artifacts)}


def resolve_job_artifact_file(job: JobRecord, name: str) -> Path:
    output_dir = Path(job.work_dir) / "output"
    target = safe_resolve_under(output_dir, name)
    if target.is_symlink():
        raise GatewayError(403, "forbidden", "禁止访问符号链接")
    if not target.is_file():
        raise GatewayError(404, "not_found", "产物文件不存在")
    return target


def collect_job_artifact_files(job: JobRecord) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for item in job.artifacts:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        try:
            target = resolve_job_artifact_file(job, name)
        except GatewayError:
            continue
        files.append((target, name))
    return files


async def build_artifact_bundle_response(request: Request, job: JobRecord) -> FileResponse:
    service = request.app.state.transfer_service
    if not service.enabled:
        raise GatewayError(503, "archive_disabled", "自动打包压缩功能未启用")
    files = collect_job_artifact_files(job)
    if not files:
        raise GatewayError(404, "not_found", "任务没有可下载的产物")
    bundle_path = await service.build_bundle(job.id, files)

    def _cleanup() -> None:
        bundle_path.unlink(missing_ok=True)

    return FileResponse(
        path=bundle_path,
        filename=f"{job.id}_artifacts.zip",
        media_type="application/zip",
        background=BackgroundTask(_cleanup),
    )


@router.get("/{job_id}/artifacts.zip")
async def download_artifacts_bundle(
    job_id: str,
    request: Request,
    key: ApiKeyRecord = Depends(get_current_key),
    db: Database = Depends(get_db),
) -> FileResponse:
    job = _ensure_job_access(db.get_job(job_id), key)
    return await build_artifact_bundle_response(request, job)


@router.get("/{job_id}/artifacts/{name:path}")
async def download_artifact(
    job_id: str,
    name: str,
    key: ApiKeyRecord = Depends(get_current_key),
    db: Database = Depends(get_db),
) -> FileResponse:
    job = _ensure_job_access(db.get_job(job_id), key)
    target = resolve_job_artifact_file(job, name)
    return FileResponse(
        path=target,
        filename=target.name,
    )


@router.post("/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    request: Request,
    key: ApiKeyRecord = Depends(get_current_key),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    _ensure_job_access(db.get_job(job_id), key)
    job_manager = request.app.state.job_manager
    updated = await job_manager.cancel_job(job_id)
    return updated.to_job_out().model_dump()
