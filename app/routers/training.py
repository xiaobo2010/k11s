from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse

from app.auth import get_db, require_admin, require_scope
from app.config import Settings
from app.db import ApiKeyRecord, Database, JobRecord
from app.errors import GatewayError
from app.gpu import compute_effective_timeout
from app.models import (
    JOB_STATUSES,
    TRAINING_JOB_KINDS,
    TrainingAssetOut,
    TrainingAssetRegisterRequest,
    TrainingJobCreateRequest,
    TrainingProbeRecipe,
    TrainingRetrieverRecipe,
    TrainingTrainRecipe,
)
from app.routers.jobs import build_artifact_bundle_response, resolve_job_artifact_file
from app.training import (
    build_training_metrics_summary_from_output,
    prepare_training_submission,
    read_metrics_events,
    register_training_asset,
)

router = APIRouter(prefix="/v1/training", tags=["training"])
admin_router = APIRouter(prefix="/v1/admin/training", tags=["admin"])


def require_training_enabled(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    if not settings.training_enabled:
        raise GatewayError(503, "training_disabled", "训练 API 未启用")
    return settings


def _ensure_training_job_access(job: JobRecord | None, key: ApiKeyRecord) -> JobRecord:
    if job is None or job.kind not in TRAINING_JOB_KINDS:
        raise GatewayError(404, "not_found", "训练任务不存在")
    if not key.has_scope("admin") and job.key_id != key.id:
        raise GatewayError(403, "forbidden", "无权访问其他 Key 的训练任务")
    return job


def _serialize_training_job(
    job: JobRecord,
    db: Database,
    *,
    include_progress: bool = True,
) -> dict[str, Any]:
    payload = job.to_job_out().model_dump()
    detail = db.get_training_job(job.id)
    spec = detail.spec if detail is not None else {}
    checkpoints = db.list_training_checkpoints(job.id)
    lineage = detail.lineage if detail is not None else {}
    training: dict[str, Any] = {
        "kind": job.kind,
        "runtime": detail.runtime if detail is not None else None,
        "recipe": spec.get("recipe"),
        "base_model": spec.get("base_model"),
        "dataset": spec.get("dataset"),
        "probe_job_id": spec.get("probe_job_id"),
        "lineage": lineage,
        "resume": (
            {
                "checkpoint_id": lineage.get("parent_checkpoint_id"),
                "parent_job_id": lineage.get("parent_job_id"),
                "parent_step_or_epoch": lineage.get("parent_step_or_epoch"),
            }
            if lineage.get("parent_checkpoint_id")
            else None
        ),
        "checkpoints": [ckpt.to_out() for ckpt in checkpoints],
        "last_checkpoint": (
            max(checkpoints, key=lambda c: (c.step_or_epoch, c.created_at)).to_out()
            if checkpoints
            else None
        ),
    }
    if include_progress:
        output_dir = Path(job.work_dir) / "output"
        training["progress"] = build_training_metrics_summary_from_output(output_dir)
    payload["training"] = training
    return payload


def _read_training_log(job: JobRecord, tail: int) -> dict[str, Any]:
    log_path = Path(job.work_dir) / "train.log"
    if log_path.is_symlink() or not log_path.is_file():
        return {"job_id": job.id, "tail": tail, "truncated": False, "text": ""}
    max_bytes = 512 * 1024
    try:
        file_size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if file_size > max_bytes:
                fh.seek(file_size - max_bytes)
            data = fh.read(max_bytes)
    except Exception:
        return {"job_id": job.id, "tail": tail, "truncated": False, "text": ""}
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    truncated = file_size > max_bytes or len(lines) > tail
    tail_lines = lines[-tail:]
    out_text = "\n".join(tail_lines)
    if tail_lines:
        out_text += "\n"
    return {"job_id": job.id, "tail": tail, "truncated": truncated, "text": out_text}


@router.get("/capabilities")
async def training_capabilities(
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("training")),
    settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    models = [a.to_out().model_dump() for a in db.list_training_assets(kind="model")]
    datasets = [a.to_out().model_dump() for a in db.list_training_assets(kind="dataset")]
    return {
        "enabled": True,
        "runtime": {
            "profile": settings.training_runtime_profile,
            "device": settings.training_device,
            "image_configured": bool(settings.training_image),
        },
        "limits": {
            "max_runtime_seconds": settings.training_max_runtime_seconds,
            "max_checkpoint_bytes": settings.training_max_checkpoint_bytes,
            "max_output_bytes": settings.training_max_output_bytes,
            "key_max_call_seconds": key.max_call_seconds,
            "key_remaining_gpu_seconds": key.remaining_gpu_seconds(),
        },
        "recipes": {
            "assoc_train": TrainingTrainRecipe.model_json_schema(),
            "assoc_retriever": TrainingRetrieverRecipe.model_json_schema(),
            "assoc_probe": TrainingProbeRecipe.model_json_schema(),
        },
        "base_models": models,
        "datasets": datasets,
        "resume_supported": ["assoc_train", "assoc_retriever"],
        "endpoints": {
            "submit": "POST /v1/training/jobs",
            "jobs": "GET /v1/training/jobs",
            "job": "GET /v1/training/jobs/{job_id}",
            "metrics": "GET /v1/training/jobs/{job_id}/metrics",
            "logs": "GET /v1/training/jobs/{job_id}/logs",
            "checkpoints": "GET /v1/training/jobs/{job_id}/checkpoints",
            "artifacts": "GET /v1/training/jobs/{job_id}/artifacts",
            "artifacts_zip": "GET /v1/training/jobs/{job_id}/artifacts.zip",
            "cancel": "POST /v1/training/jobs/{job_id}/cancel",
        },
    }


@router.post("/jobs", status_code=202)
async def submit_training_job(
    body: TrainingJobCreateRequest,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("training")),
    settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job_manager = request.app.state.job_manager
    prepared = prepare_training_submission(settings, db, key, body)
    effective_timeout = compute_effective_timeout(
        requested_timeout=prepared["requested_timeout"],
        max_call_seconds=key.max_call_seconds,
        remaining_gpu_seconds=key.remaining_gpu_seconds(),
    )
    job_prefix = {"assoc_train": "trn", "assoc_retriever": "rtr", "assoc_probe": "prb"}[prepared["kind"]]
    job_id = f"{job_prefix}_{uuid.uuid4().hex[:16]}"
    work_dir = settings.jobs_dir / job_id / "work"
    params_summary = dict(prepared["params_summary"])

    def _on_created(created_job: JobRecord) -> None:
        db.create_training_job(
            job_id=created_job.id,
            kind=prepared["kind"],
            runtime=prepared["runtime"],
            spec=prepared["spec"],
            settings=prepared["settings"],
            lineage=prepared["lineage"],
        )
        db.record_audit_event(
            actor_type="api_key",
            actor_id=key.id,
            action="training.submit",
            target_type="training_job",
            target_id=created_job.id,
            result="queued",
            detail={
                "kind": prepared["kind"],
                "resume_checkpoint_id": body.resume_checkpoint_id,
            },
        )

    job = job_manager.enqueue_job(
        job_id=job_id,
        key_id=key.id,
        kind=prepared["kind"],
        timeout_seconds=effective_timeout,
        params_summary=params_summary,
        work_dir=work_dir,
        on_created=_on_created,
    )
    return _serialize_training_job(job, db, include_progress=False)


@router.get("/jobs")
async def list_training_jobs(
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if status is not None and status not in JOB_STATUSES:
        raise GatewayError(400, "invalid_request", f"不支持的任务状态: {status}")
    items, total = db.list_jobs(
        key_id=key.id,
        status=status,
        kinds=TRAINING_JOB_KINDS,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [_serialize_training_job(j, db, include_progress=False) for j in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/jobs/{job_id}")
async def get_training_job(
    job_id: str,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    return _serialize_training_job(job, db, include_progress=True)


@router.get("/jobs/{job_id}/metrics")
async def get_training_job_metrics(
    job_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    result = read_metrics_events(Path(job.work_dir) / "output", offset=offset, limit=limit)
    result["job_id"] = job.id
    return result


@router.get("/jobs/{job_id}/logs")
async def get_training_job_logs(
    job_id: str,
    tail: int = Query(default=200, ge=1, le=2000),
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    return _read_training_log(job, tail)


@router.get("/jobs/{job_id}/checkpoints")
async def get_training_job_checkpoints(
    job_id: str,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    checkpoints = [ckpt.to_out() for ckpt in db.list_training_checkpoints(job.id)]
    return {"job_id": job.id, "checkpoints": checkpoints}


@router.get("/jobs/{job_id}/artifacts")
async def list_training_job_artifacts(
    job_id: str,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    return {
        "job_id": job.id,
        "artifacts": list(job.artifacts),
        "checkpoints": [ckpt.to_out() for ckpt in db.list_training_checkpoints(job.id)],
    }


@router.get("/jobs/{job_id}/artifacts.zip")
async def download_training_artifacts_bundle(
    job_id: str,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> FileResponse:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    return await build_artifact_bundle_response(request, job)


@router.get("/jobs/{job_id}/artifacts/{name:path}")
async def download_training_artifact(
    job_id: str,
    name: str,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> FileResponse:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    target = resolve_job_artifact_file(job, name)
    return FileResponse(path=target, filename=target.name)


@router.post("/jobs/{job_id}/cancel")
async def cancel_training_job(
    job_id: str,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    _ensure_training_job_access(db.get_job(job_id), key)
    job_manager = request.app.state.job_manager
    updated = await job_manager.cancel_job(job_id)
    return _serialize_training_job(updated, db, include_progress=False)


@admin_router.post("/assets", status_code=201, response_model=TrainingAssetOut)
async def admin_register_training_asset(
    body: TrainingAssetRegisterRequest,
    admin: ApiKeyRecord = Depends(require_admin),
    settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> TrainingAssetOut:
    record = register_training_asset(settings, db, body)
    db.record_audit_event(
        actor_type="api_key",
        actor_id=admin.id,
        action="training.asset.register",
        target_type="training_asset",
        target_id=record.id,
        result="ok",
        detail={"kind": record.kind, "name": record.name, "sha256": record.sha256},
    )
    return record.to_out()


@admin_router.get("/assets")
async def admin_list_training_assets(
    kind: str | None = Query(default=None),
    _admin: ApiKeyRecord = Depends(require_admin),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if kind is not None and kind not in ("model", "dataset"):
        raise GatewayError(400, "invalid_request", f"不支持的资源类型: {kind}")
    items = [a.to_out().model_dump() for a in db.list_training_assets(kind=kind)]
    return {"items": items}


@admin_router.get("/jobs")
async def admin_list_training_jobs(
    key_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _admin: ApiKeyRecord = Depends(require_admin),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    if status is not None and status not in JOB_STATUSES:
        raise GatewayError(400, "invalid_request", f"不支持的任务状态: {status}")
    items, total = db.list_jobs(
        key_id=key_id,
        status=status,
        kinds=TRAINING_JOB_KINDS,
        limit=limit,
        offset=offset,
    )
    return {
        "items": [_serialize_training_job(j, db, include_progress=False) for j in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }
