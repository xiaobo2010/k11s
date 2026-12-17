from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.auth import require_scope
from app.config import Settings
from app.db import ApiKeyRecord
from app.errors import GatewayError
from app.gpu import compute_effective_timeout
from app.security import safe_rmtree_no_follow, sanitize_filename
from app.transfer import archive_kind, is_supported_archive_name

router = APIRouter(prefix="/v1/comfyui", tags=["comfyui"])

_UPLOAD_CHUNK_BYTES = 256 * 1024


@router.post("/jobs", status_code=202)
async def submit_comfyui_job(
    request: Request,
    workflow: str = Form(...),
    files: list[UploadFile] | None = File(default=None),
    timeout_seconds: int | None = Form(default=None),
    key: ApiKeyRecord = Depends(require_scope("comfyui")),
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    job_manager = request.app.state.job_manager

    upload_list = files or []

    async def _close_uploads() -> None:
        for f in upload_list:
            await f.close()

    try:
        wf_obj = json.loads(workflow)
    except Exception:
        await _close_uploads()
        raise GatewayError(400, "invalid_request", "workflow 必须是合法 JSON 字符串")

    if not isinstance(wf_obj, dict) or not wf_obj:
        await _close_uploads()
        raise GatewayError(400, "invalid_request", "workflow 必须是非空 JSON 对象")

    if timeout_seconds is not None and (timeout_seconds <= 0 or timeout_seconds > 86400):
        await _close_uploads()
        raise GatewayError(400, "invalid_timeout", "timeout_seconds 必须在 1..86400 之间")

    try:
        effective_timeout = compute_effective_timeout(
            requested_timeout=timeout_seconds,
            max_call_seconds=key.max_call_seconds,
            remaining_gpu_seconds=key.remaining_gpu_seconds(),
        )
    except Exception:
        await _close_uploads()
        raise

    job_id = f"cf_{uuid.uuid4().hex[:16]}"
    job_root = settings.jobs_dir / job_id
    work_dir = job_root / "work"
    input_dir = work_dir / "input"
    output_dir = work_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    uploaded_names: list[str] = []
    total_bytes = 0
    content_bytes = 0
    archives_extracted = 0
    seen_names: set[str] = set()
    transfer_service = request.app.state.transfer_service
    try:
        for idx, up in enumerate(upload_list):
            if not up.filename:
                continue
            if settings.transfer_archive_enabled and is_supported_archive_name(up.filename):
                kind = archive_kind(up.filename)
                suffix = ".zip" if kind == "zip" else ".tar.gz"
                archive_tmp = job_root / f"upload_archive_{idx}{suffix}"
                archive_bytes = 0
                with open(archive_tmp, "wb") as out_fh:
                    while True:
                        chunk = await up.read(_UPLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        archive_bytes += len(chunk)
                        if total_bytes > key.max_upload_bytes:
                            raise GatewayError(
                                413,
                                "payload_too_large",
                                f"上传文件总大小超出限制 ({key.max_upload_bytes} bytes)",
                            )
                        out_fh.write(chunk)
                if archive_bytes == 0:
                    raise GatewayError(400, "invalid_request", "上传的压缩包不能为空")
                remaining = key.max_upload_bytes - content_bytes
                if remaining <= 0:
                    raise GatewayError(
                        413,
                        "payload_too_large",
                        f"上传文件总大小超出限制 ({key.max_upload_bytes} bytes)",
                    )
                result = await transfer_service.extract_archive(
                    archive_tmp,
                    input_dir,
                    max_bytes=remaining,
                    flat=True,
                    reserved_names=seen_names,
                    max_files=settings.transfer_archive_max_files,
                )
                archive_tmp.unlink(missing_ok=True)
                if not result.files:
                    raise GatewayError(400, "invalid_archive", "归档中未包含文件")
                content_bytes += result.total_bytes
                for extracted_name in result.files:
                    seen_names.add(extracted_name)
                    uploaded_names.append(extracted_name)
                archives_extracted += 1
                continue

            safe_name = sanitize_filename(up.filename, default=f"input_{idx}")
            if safe_name in seen_names:
                safe_name = f"{idx}_{safe_name}"
            while safe_name in seen_names:
                safe_name = f"{idx}_{safe_name}"
            seen_names.add(safe_name)
            dest = input_dir / safe_name
            file_bytes = 0
            with open(dest, "wb") as out_fh:
                while True:
                    chunk = await up.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    file_bytes += len(chunk)
                    if total_bytes > key.max_upload_bytes:
                        raise GatewayError(
                            413,
                            "payload_too_large",
                            f"上传文件总大小超出限制 ({key.max_upload_bytes} bytes)",
                        )
                    out_fh.write(chunk)
            if file_bytes == 0:
                raise GatewayError(400, "invalid_request", f"上传文件 {safe_name} 不能为空")
            content_bytes += file_bytes
            uploaded_names.append(safe_name)

        (work_dir / "workflow.json").write_text(
            json.dumps(wf_obj, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        safe_rmtree_no_follow(job_root, settings.jobs_dir)
        raise
    finally:
        await _close_uploads()

    params_summary: dict[str, Any] = {
        "node_count": len(wf_obj),
        "input_files": uploaded_names,
        "upload_bytes": total_bytes,
        "timeout_seconds": timeout_seconds,
    }
    if archives_extracted:
        params_summary["archives_extracted"] = archives_extracted
        params_summary["content_bytes"] = content_bytes
    job = job_manager.enqueue_job(
        job_id=job_id,
        key_id=key.id,
        kind="comfyui",
        timeout_seconds=effective_timeout,
        params_summary=params_summary,
        work_dir=work_dir,
    )
    return job.to_job_out().model_dump()
