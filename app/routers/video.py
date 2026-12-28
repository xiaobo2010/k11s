from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from pydantic import ValidationError

from app.auth import require_scope
from app.backends.video import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from app.config import Settings
from app.db import ApiKeyRecord
from app.errors import GatewayError
from app.gpu import compute_effective_timeout
from app.models import VideoParams
from app.security import safe_resolve_under, safe_rmtree_no_follow, sanitize_filename
from app.transfer import archive_kind, is_supported_archive_name

router = APIRouter(prefix="/v1/video", tags=["video"])

_UPLOAD_CHUNK_BYTES = 256 * 1024
_ALLOWED_OVERLAY_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS


async def _write_upload_limited(
    upload: UploadFile,
    dest: Path,
    *,
    max_total_bytes: int,
    already_bytes: int,
    empty_message: str,
) -> int:
    written = 0
    with open(dest, "wb") as out_fh:
        while True:
            chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            written += len(chunk)
            if already_bytes + written > max_total_bytes:
                raise GatewayError(
                    413,
                    "payload_too_large",
                    f"上传文件超出大小限制 ({max_total_bytes} bytes)",
                )
            out_fh.write(chunk)
    if written == 0:
        raise GatewayError(400, "invalid_request", empty_message)
    return written


def _resolve_archive_file(input_dir: Path, rel_path: str, error_message: str) -> Path:
    target = safe_resolve_under(input_dir, rel_path)
    if target.is_symlink() or not target.is_file():
        raise GatewayError(400, "invalid_archive", error_message)
    return target


@router.get("/capabilities")
async def get_video_capabilities(
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("video")),
) -> dict[str, Any]:
    video_backend = request.app.state.video_backend
    return await video_backend.get_capabilities(key=key)


@router.post("/jobs", status_code=202)
async def submit_video_job(
    request: Request,
    input: UploadFile = File(...),
    overlay: UploadFile | None = File(default=None),
    params: str = Form(...),
    key: ApiKeyRecord = Depends(require_scope("video")),
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    job_manager = request.app.state.job_manager

    try:
        try:
            loaded = json.loads(params)
        except Exception:
            raise GatewayError(400, "invalid_request", "params 必须是合法 JSON 字符串")
        if not isinstance(loaded, dict):
            raise GatewayError(400, "invalid_request", "params 必须是 JSON 对象")

        try:
            validated = VideoParams.model_validate(loaded)
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {}
            loc = ".".join(str(x) for x in first.get("loc", []))
            msg = first.get("msg", "参数校验失败")
            raise GatewayError(
                422,
                "validation_error",
                f"Video 参数错误 ({loc}): {msg}" if loc else f"Video 参数错误: {msg}",
            )

        raw_filename = input.filename or ""
        safe_input_name = sanitize_filename(raw_filename, default="input")
        is_archive = is_supported_archive_name(raw_filename)
        input_ext = Path(safe_input_name).suffix.lower()

        if validated.op == "concat":
            if overlay is not None:
                raise GatewayError(400, "invalid_request", "仅 op=overlay 支持上传 overlay 文件")
            if not is_archive:
                raise GatewayError(400, "invalid_request", "op=concat 必须上传 .zip/.tar.gz/.tgz 归档")
            if not settings.transfer_archive_enabled:
                raise GatewayError(400, "archive_disabled", "自动打包压缩功能未启用")
        elif validated.op == "overlay":
            if overlay is None:
                if not validated.overlay_name:
                    raise GatewayError(400, "invalid_request", "op=overlay 必须上传 overlay 或提供 params.overlay_name")
                if not is_archive:
                    raise GatewayError(400, "invalid_request", "使用 params.overlay_name 时必须上传归档作为 input")
                if not settings.transfer_archive_enabled:
                    raise GatewayError(400, "archive_disabled", "自动打包压缩功能未启用")
            else:
                if is_archive:
                    if not settings.transfer_archive_enabled:
                        raise GatewayError(400, "archive_disabled", "自动打包压缩功能未启用")
                elif input_ext not in VIDEO_EXTENSIONS:
                    raise GatewayError(400, "invalid_request", "input 必须是受支持的视频文件")
        else:
            if overlay is not None:
                raise GatewayError(400, "invalid_request", "仅 op=overlay 支持上传 overlay 文件")
            if is_archive or input_ext not in VIDEO_EXTENSIONS:
                raise GatewayError(400, "invalid_request", "input 必须是受支持的视频文件")

        safe_overlay_name: str | None = None
        overlay_ext = ""
        if overlay is not None:
            raw_ov_name = overlay.filename or ""
            safe_overlay_name = sanitize_filename(raw_ov_name, default="overlay")
            overlay_ext = Path(safe_overlay_name).suffix.lower()
            if overlay_ext not in _ALLOWED_OVERLAY_EXTENSIONS:
                raise GatewayError(400, "invalid_request", "overlay 必须是受支持的图片或视频文件")

        effective_timeout = compute_effective_timeout(
            requested_timeout=validated.timeout_seconds,
            max_call_seconds=key.max_call_seconds,
            remaining_gpu_seconds=key.remaining_gpu_seconds(),
        )
    except Exception:
        await input.close()
        if overlay is not None:
            await overlay.close()
        raise

    job_id = f"vid_{uuid.uuid4().hex[:16]}"
    job_root = settings.jobs_dir / job_id
    work_dir = job_root / "work"
    input_dir = work_dir / "input"
    output_dir = work_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    extracted_files: list[str] = []
    input_file_rel: str | None = None
    overlay_file_rel: str | None = None
    try:
        if is_archive:
            kind = archive_kind(raw_filename)
            archive_name = "upload_archive.zip" if kind == "zip" else "upload_archive.tar.gz"
            archive_tmp = job_root / archive_name
            total_bytes += await _write_upload_limited(
                input,
                archive_tmp,
                max_total_bytes=key.max_upload_bytes,
                already_bytes=total_bytes,
                empty_message="上传的压缩包不能为空",
            )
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

            if validated.op == "concat":
                assert validated.inputs is not None
                for rel in validated.inputs:
                    _resolve_archive_file(input_dir, rel, f"归档中未找到或无效的输入文件: {rel}")
            else:
                if overlay is None:
                    assert validated.overlay_name is not None
                    ov_target = _resolve_archive_file(
                        input_dir,
                        validated.overlay_name,
                        f"归档中未找到或无效的叠加文件: {validated.overlay_name}",
                    )
                    overlay_file_rel = validated.overlay_name
                    main_candidates = [
                        rel
                        for rel in extracted_files
                        if safe_resolve_under(input_dir, rel) != ov_target
                        and Path(rel).suffix.lower() in VIDEO_EXTENSIONS
                    ]
                else:
                    main_candidates = [
                        rel for rel in extracted_files if Path(rel).suffix.lower() in VIDEO_EXTENSIONS
                    ]
                if len(main_candidates) != 1:
                    raise GatewayError(400, "invalid_archive", "归档中必须包含且仅包含一个主视频文件")
                input_file_rel = main_candidates[0]
                _resolve_archive_file(input_dir, input_file_rel, "归档中主视频文件无效")
        else:
            input_file_rel = f"input{input_ext}"
            input_dest = input_dir / input_file_rel
            total_bytes += await _write_upload_limited(
                input,
                input_dest,
                max_total_bytes=key.max_upload_bytes,
                already_bytes=total_bytes,
                empty_message="上传的视频文件不能为空",
            )

        if overlay is not None:
            overlay_file_rel = f"overlay{overlay_ext}"
            overlay_dest = input_dir / overlay_file_rel
            total_bytes += await _write_upload_limited(
                overlay,
                overlay_dest,
                max_total_bytes=key.max_upload_bytes,
                already_bytes=total_bytes,
                empty_message="上传的 overlay 文件不能为空",
            )
    except Exception:
        safe_rmtree_no_follow(job_root, settings.jobs_dir)
        raise
    finally:
        await input.close()
        if overlay is not None:
            await overlay.close()

    params_summary: dict[str, Any] = {
        "filename": safe_input_name,
        "size_bytes": total_bytes,
        "params": validated.model_dump(exclude_none=True, by_alias=True),
        "timeout_seconds": validated.timeout_seconds,
    }
    if input_file_rel is not None:
        params_summary["input_file"] = input_file_rel
    if overlay_file_rel is not None:
        params_summary["overlay_file"] = overlay_file_rel
    if safe_overlay_name is not None:
        params_summary["overlay_filename"] = safe_overlay_name
    if is_archive:
        params_summary["archive_format"] = archive_kind(raw_filename)
        params_summary["extracted_files"] = len(extracted_files)

    job = job_manager.enqueue_job(
        job_id=job_id,
        key_id=key.id,
        kind="video",
        timeout_seconds=effective_timeout,
        params_summary=params_summary,
        work_dir=work_dir,
    )
    return job.to_job_out().model_dump()
