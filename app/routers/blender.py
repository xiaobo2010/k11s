from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from pydantic import ValidationError

from app.auth import require_scope
from app.config import Settings
from app.db import ApiKeyRecord
from app.errors import GatewayError
from app.gpu import compute_effective_timeout
from app.models import BlenderParams
from app.security import safe_rmtree_no_follow, sanitize_filename
from app.transfer import archive_kind, is_supported_archive_name

router = APIRouter(prefix="/v1/blender", tags=["blender"])

_UPLOAD_CHUNK_BYTES = 256 * 1024


def _promote_blend_file(input_dir: Path, rel_path: str) -> None:
    selected = input_dir.joinpath(*rel_path.split("/"))
    if selected.is_symlink() or not selected.is_file():
        raise GatewayError(400, "invalid_archive", "归档中 .blend 文件无效")
    parent = selected.parent
    if parent != input_dir:
        for child in sorted(parent.iterdir()):
            target = input_dir / child.name
            if target.exists() or target.is_symlink():
                raise GatewayError(400, "invalid_archive", "归档目录结构存在重名文件，无法整理 scene.blend")
            child.rename(target)
        current = parent
        while current != input_dir:
            try:
                current.rmdir()
            except OSError:
                break
            current = current.parent
        selected = input_dir / selected.name
    if selected.name != "scene.blend":
        dest = input_dir / "scene.blend"
        if dest.exists() or dest.is_symlink():
            raise GatewayError(400, "invalid_archive", "归档根目录已存在 scene.blend")
        selected.rename(dest)


@router.post("/jobs", status_code=202)
async def submit_blender_job(
    request: Request,
    blend: UploadFile = File(...),
    params: str | None = Form(default=None),
    key: ApiKeyRecord = Depends(require_scope("blender")),
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    job_manager = request.app.state.job_manager

    raw_filename = blend.filename or ""
    is_archive = is_supported_archive_name(raw_filename)
    if is_archive:
        if not settings.transfer_archive_enabled:
            await blend.close()
            raise GatewayError(400, "archive_disabled", "自动打包压缩功能未启用")
    elif not raw_filename.lower().endswith(".blend"):
        await blend.close()
        raise GatewayError(400, "invalid_request", "必须上传 .blend 或其压缩归档 (.zip/.tar.gz)")
    safe_blend_name = sanitize_filename(raw_filename, default="scene.blend")

    parsed_params_dict: dict[str, Any] = {}
    if params is not None and params.strip():
        try:
            loaded = json.loads(params)
        except Exception:
            await blend.close()
            raise GatewayError(400, "invalid_request", "params 必须是合法 JSON 字符串")
        if not isinstance(loaded, dict):
            await blend.close()
            raise GatewayError(400, "invalid_request", "params 必须是 JSON 对象")
        parsed_params_dict = loaded

    try:
        validated = BlenderParams.model_validate(parsed_params_dict)
    except ValidationError as exc:
        await blend.close()
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []))
        msg = first.get("msg", "参数校验失败")
        raise GatewayError(422, "validation_error", f"Blender 参数错误 ({loc}): {msg}" if loc else f"Blender 参数错误: {msg}")

    effective_timeout = compute_effective_timeout(
        requested_timeout=validated.timeout_seconds,
        max_call_seconds=key.max_call_seconds,
        remaining_gpu_seconds=key.remaining_gpu_seconds(),
    )

    job_id = f"bl_{uuid.uuid4().hex[:16]}"
    job_root = settings.jobs_dir / job_id
    work_dir = job_root / "work"
    input_dir = work_dir / "input"
    output_dir = work_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    extracted_files: list[str] = []
    selected_blend: str | None = None
    try:
        if is_archive:
            kind = archive_kind(raw_filename)
            archive_name = "upload_archive.zip" if kind == "zip" else "upload_archive.tar.gz"
            archive_tmp = job_root / archive_name
            with open(archive_tmp, "wb") as out_fh:
                while True:
                    chunk = await blend.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > key.max_upload_bytes:
                        raise GatewayError(
                            413,
                            "payload_too_large",
                            f"上传文件超出大小限制 ({key.max_upload_bytes} bytes)",
                        )
                    out_fh.write(chunk)
            if total_bytes == 0:
                raise GatewayError(400, "invalid_request", "上传的压缩包不能为空")
            transfer_service = request.app.state.transfer_service
            result = await transfer_service.extract_archive(
                archive_tmp,
                input_dir,
                max_bytes=key.max_upload_bytes,
                flat=False,
                max_files=settings.transfer_archive_max_files,
            )
            archive_tmp.unlink(missing_ok=True)
            extracted_files = result.files
            blend_candidates = [rel for rel in extracted_files if rel.lower().endswith(".blend")]
            if not blend_candidates:
                raise GatewayError(400, "invalid_archive", "归档中未找到 .blend 文件")
            min_depth = min(rel.count("/") for rel in blend_candidates)
            shallow = sorted(rel for rel in blend_candidates if rel.count("/") == min_depth)
            if len(shallow) > 1:
                raise GatewayError(400, "invalid_archive", "归档包含多个同级 .blend 文件，请只保留一个")
            selected_blend = shallow[0]
            _promote_blend_file(input_dir, selected_blend)
        else:
            blend_dest = input_dir / "scene.blend"
            with open(blend_dest, "wb") as out_fh:
                while True:
                    chunk = await blend.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > key.max_upload_bytes:
                        raise GatewayError(
                            413,
                            "payload_too_large",
                            f"上传文件超出大小限制 ({key.max_upload_bytes} bytes)",
                        )
                    out_fh.write(chunk)
            if total_bytes == 0:
                raise GatewayError(400, "invalid_request", "上传的 .blend 文件不能为空")
    except Exception:
        safe_rmtree_no_follow(job_root, settings.jobs_dir)
        raise
    finally:
        await blend.close()

    params_summary: dict[str, Any] = {
        "filename": safe_blend_name,
        "size_bytes": total_bytes,
        "params": validated.model_dump(exclude_none=True),
        "timeout_seconds": validated.timeout_seconds,
    }
    if is_archive:
        params_summary["archive_format"] = archive_kind(raw_filename)
        params_summary["blend_entry"] = selected_blend
        params_summary["extracted_files"] = len(extracted_files)
    job = job_manager.enqueue_job(
        job_id=job_id,
        key_id=key.id,
        kind="blender",
        timeout_seconds=effective_timeout,
        params_summary=params_summary,
        work_dir=work_dir,
    )
    return job.to_job_out().model_dump()
