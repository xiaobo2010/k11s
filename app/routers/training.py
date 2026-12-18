from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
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
    TrainingScriptOut,
    TrainingTrainRecipe,
)
from app.routers.jobs import build_artifact_bundle_response, resolve_job_artifact_file
from app.security import safe_rmtree_no_follow, safe_resolve_under, sanitize_filename
from app.training import (
    build_training_metrics_summary_from_output,
    prepare_training_submission,
    read_metrics_events,
    register_training_asset,
    sha256_file,
    stage_training_script,
)
from app.transfer import archive_kind, is_supported_archive_name

router = APIRouter(prefix="/v1/training", tags=["training"])
admin_router = APIRouter(prefix="/v1/admin/training", tags=["admin"])

_UPLOAD_CHUNK_BYTES = 256 * 1024
_SCRIPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MAX_RESULT_SUMMARY_BYTES = 2 * 1024 * 1024


def _default_script_name(raw_filename: str) -> str:
    base = sanitize_filename(raw_filename, default="script")
    lower = base.lower()
    for suffix in (".tar.gz", ".tgz", ".zip", ".py"):
        if lower.endswith(suffix):
            base = base[: -len(suffix)]
            break
    candidate = re.sub(r"[^A-Za-z0-9_.-]+", "-", base).strip(".-_")
    if not candidate or not candidate[0].isalnum():
        candidate = "script"
    return candidate[:64]


def _validate_script_name(raw: str) -> str:
    name = raw.strip()
    if not _SCRIPT_NAME_RE.match(name):
        raise GatewayError(400, "invalid_request", "name 仅允许字母数字及 _.-，且首字符必须为字母或数字，长度 1..64")
    return name


def _read_json_regular(path: Path, max_bytes: int = _MAX_RESULT_SUMMARY_BYTES) -> Any:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        if path.stat().st_size > max_bytes:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_training_result_info(job: JobRecord, work_dir: Path) -> dict[str, Any]:
    runner = _read_json_regular(work_dir / "runner_result.json")
    if not isinstance(runner, dict):
        runner = {}
    summary = _read_json_regular(work_dir / "output" / "summary.json")
    return {
        "status": job.status,
        "exit_code": runner.get("exit_code", runner.get("returncode")),
        "returncode": runner.get("returncode"),
        "guard_reason": runner.get("guard_reason"),
        "summary": summary,
    }


def _ensure_script_access(script: Any, key: Any) -> None:
    if script is None or (not key.has_scope("admin") and script.key_id != key.id):
        raise GatewayError(404, "script_not_found", "训练脚本不存在或无权访问")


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
        "script_id": spec.get("script_id"),
        "entrypoint": spec.get("entrypoint"),
        "script_args": list(spec.get("script_args") or []),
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
        training["result"] = _build_training_result_info(job, Path(job.work_dir))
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
            "custom": {
                "type": "object",
                "description": "自定义训练任务：请求需提供 kind=custom 与 script_id，recipe 可为任意有限 JSON 对象（<=16 KiB），通过 TRAINING_RECIPE_JSON 环境变量传入。",
                "required": ["script_id"],
                "properties": {
                    "script_id": {"type": "string"},
                    "script_args": {"type": "array", "items": {"type": "string"}},
                    "recipe": {"type": "object"},
                },
            },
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
            "result": "GET /v1/training/jobs/{job_id}/result",
            "cancel": "POST /v1/training/jobs/{job_id}/cancel",
            "scripts_upload": "POST /v1/training/scripts",
            "scripts_list": "GET /v1/training/scripts",
            "script_get": "GET /v1/training/scripts/{script_id}",
            "script_delete": "DELETE /v1/training/scripts/{script_id}",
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
    job_prefix = {"assoc_train": "trn", "assoc_retriever": "rtr", "assoc_probe": "prb", "custom": "cus"}[
        prepared["kind"]
    ]
    job_id = f"{job_prefix}_{uuid.uuid4().hex[:16]}"
    work_dir = settings.jobs_dir / job_id / "work"
    params_summary = dict(prepared["params_summary"])
    if prepared["kind"] == "custom":
        script_source_dir = prepared.get("script_source_dir")
        script_record = db.get_training_script(prepared["spec"].get("script_id", ""))
        if script_source_dir is None or script_record is None:
            raise GatewayError(409, "script_integrity_error", "训练脚本记录或存储目录缺失")
        job_root = settings.jobs_dir / job_id
        try:
            stage_training_script(Path(script_source_dir), script_record, work_dir / "custom")
        except Exception:
            if job_root.exists() or job_root.is_symlink():
                safe_rmtree_no_follow(job_root, settings.jobs_dir)
            raise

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


@router.get("/jobs/{job_id}/result")
async def get_training_job_result(
    job_id: str,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    job = _ensure_training_job_access(db.get_job(job_id), key)
    payload = _serialize_training_job(job, db, include_progress=True)
    training = payload.get("training", {})
    result = dict(training.get("result") or {})
    result.update(
        {
            "job_id": job.id,
            "kind": job.kind,
            "status": job.status,
            "error": payload.get("error"),
            "metrics_summary": training.get("progress"),
            "artifacts": payload.get("artifacts", []),
            "checkpoints": training.get("checkpoints", []),
            "log_tail": _read_training_log(job, 100)["text"],
        }
    )
    return result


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


@router.post("/scripts", status_code=201, response_model=TrainingScriptOut)
async def upload_training_script(
    request: Request,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    entrypoint: str | None = Form(default=None),
    description: str | None = Form(default=None),
    key: ApiKeyRecord = Depends(require_scope("training")),
    settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> TrainingScriptOut:
    raw_filename = file.filename or ""
    if not raw_filename:
        await file.close()
        raise GatewayError(400, "invalid_request", "缺少上传文件名")
    is_archive = is_supported_archive_name(raw_filename)
    is_single_py = raw_filename.lower().endswith(".py")
    if not is_archive and not is_single_py:
        await file.close()
        raise GatewayError(400, "invalid_request", "训练脚本必须是 .py 文件或归档 (.zip/.tar.gz/.tgz)")
    try:
        safe_source_name = sanitize_filename(raw_filename, default="script.py")
        script_name = (
            _validate_script_name(name)
            if name is not None and name.strip()
            else _default_script_name(raw_filename)
        )
        desc = (description or "").strip()
        if len(desc) > 512 or any(ord(ch) < 32 and ch not in "\n\t" for ch in desc):
            raise GatewayError(400, "invalid_request", "description 长度不能超过 512 且不能包含控制字符")
        scripts_root = settings.resolved_training_scripts_dir
        scripts_root.mkdir(parents=True, exist_ok=True)
        script_id = f"scr_{uuid.uuid4().hex[:16]}"
        root = scripts_root / script_id
        files_dir = root / "files"
        files_dir.mkdir(parents=True, exist_ok=False)
        total_upload = 0
        try:
            if is_archive:
                if not settings.transfer_archive_enabled:
                    raise GatewayError(400, "archive_disabled", "自动打包压缩功能未启用")
                kind = archive_kind(raw_filename)
                suffix = ".zip" if kind == "zip" else ".tar.gz"
                archive_tmp = root / f"upload{suffix}"
                with open(archive_tmp, "wb") as out_fh:
                    while True:
                        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        total_upload += len(chunk)
                        if total_upload > key.max_upload_bytes:
                            raise GatewayError(
                                413,
                                "payload_too_large",
                                f"上传文件超出大小限制 ({key.max_upload_bytes} bytes)",
                            )
                        out_fh.write(chunk)
                if total_upload == 0:
                    raise GatewayError(400, "invalid_request", "上传的压缩包不能为空")
                transfer_service = request.app.state.transfer_service
                result = await transfer_service.extract_archive(
                    archive_tmp,
                    files_dir,
                    max_bytes=key.max_upload_bytes,
                    flat=False,
                    max_files=settings.transfer_archive_max_files,
                )
                archive_tmp.unlink(missing_ok=True)
                if not result.files:
                    raise GatewayError(400, "invalid_archive", "归档中未包含文件")
            else:
                dest = files_dir / safe_source_name
                with open(dest, "wb") as out_fh:
                    while True:
                        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        total_upload += len(chunk)
                        if total_upload > key.max_upload_bytes:
                            raise GatewayError(
                                413,
                                "payload_too_large",
                                f"上传文件超出大小限制 ({key.max_upload_bytes} bytes)",
                            )
                        out_fh.write(chunk)
                if total_upload == 0:
                    raise GatewayError(400, "invalid_request", "上传的训练脚本不能为空")

            files_meta: dict[str, dict[str, Any]] = {}
            total_size = 0
            base = files_dir.resolve()
            for current_root, dirs, filenames in os.walk(files_dir, followlinks=False):
                current_path = Path(current_root)
                for dirname in dirs:
                    if (current_path / dirname).is_symlink():
                        raise GatewayError(400, "invalid_archive", "脚本内容不允许包含符号链接")
                for fname in sorted(filenames):
                    item_path = current_path / fname
                    if item_path.is_symlink() or not item_path.is_file():
                        raise GatewayError(400, "invalid_archive", "脚本内容只能包含普通文件")
                    rel = item_path.resolve().relative_to(base).as_posix()
                    size = item_path.stat().st_size
                    total_size += size
                    files_meta[rel] = {"size": size, "sha256": sha256_file(item_path)}
            if not files_meta:
                raise GatewayError(400, "invalid_archive", "脚本内容为空")

            py_files = sorted(k for k in files_meta if k.lower().endswith(".py"))
            if entrypoint is not None and entrypoint.strip():
                try:
                    ep_path = safe_resolve_under(files_dir, entrypoint.strip())
                except GatewayError:
                    raise GatewayError(400, "invalid_request", "entrypoint 路径非法") from None
                if ep_path.is_symlink() or not ep_path.is_file():
                    raise GatewayError(400, "invalid_request", "entrypoint 指向的文件不存在")
                ep_rel = ep_path.resolve().relative_to(base).as_posix()
                if not ep_rel.lower().endswith(".py"):
                    raise GatewayError(400, "invalid_request", "entrypoint 必须是 .py 文件")
            elif is_single_py:
                ep_rel = safe_source_name
                if ep_rel not in files_meta:
                    raise GatewayError(400, "invalid_request", "训练脚本文件不存在")
            else:
                if len(py_files) == 1:
                    ep_rel = py_files[0]
                elif not py_files:
                    raise GatewayError(400, "invalid_request", "归档中未找到 .py 文件")
                else:
                    preview = ", ".join(py_files[:5])
                    raise GatewayError(
                        400,
                        "invalid_request",
                        f"归档包含多个 .py 文件，请通过 entrypoint 指定入口（例如: {preview}）",
                    )
            ep_info = files_meta[ep_rel]
            metadata = {"files": files_meta, "archive": is_archive, "source_bytes": total_size}
            record = db.create_training_script(
                script_id=script_id,
                key_id=key.id,
                name=script_name,
                description=desc,
                entrypoint=ep_rel,
                source_filename=safe_source_name,
                size_bytes=total_size,
                upload_bytes=total_upload,
                sha256=ep_info["sha256"],
                metadata=metadata,
            )
        except Exception:
            if root.exists() or root.is_symlink():
                safe_rmtree_no_follow(root, scripts_root)
            raise
    finally:
        await file.close()
    return record.to_out()


@router.get("/scripts")
async def list_training_scripts(
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    items = (
        db.list_training_scripts()
        if key.has_scope("admin")
        else db.list_training_scripts(key_id=key.id)
    )
    return {"items": [item.to_out().model_dump() for item in items], "total": len(items)}


@router.get("/scripts/{script_id}", response_model=TrainingScriptOut)
async def get_training_script(
    script_id: str,
    key: ApiKeyRecord = Depends(require_scope("training")),
    _settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> TrainingScriptOut:
    script = db.get_training_script(script_id)
    _ensure_script_access(script, key)
    assert script is not None
    return script.to_out()


@router.delete("/scripts/{script_id}")
async def delete_training_script(
    script_id: str,
    key: ApiKeyRecord = Depends(require_scope("training")),
    settings: Settings = Depends(require_training_enabled),
    db: Database = Depends(get_db),
) -> dict[str, Any]:
    script = db.get_training_script(script_id)
    _ensure_script_access(script, key)
    assert script is not None
    scripts_root = settings.resolved_training_scripts_dir
    root = scripts_root / script.id
    if root.exists() or root.is_symlink():
        safe_rmtree_no_follow(root, scripts_root)
    db.delete_training_script(script.id)
    return {"deleted": True, "id": script.id}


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
