from __future__ import annotations

import asyncio
import errno
import logging
import os
import re
import stat
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from app.config import Settings
from app.errors import GatewayError

logger = logging.getLogger("gpu_gateway")

_READ_CHUNK_BYTES = 256 * 1024
_DRIVE_RE = re.compile(r"^[A-Za-z]:")

ARCHIVE_SUFFIXES = (".zip", ".tar.gz", ".tgz")

_STORED_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".avif",
        ".heic",
        ".jp2",
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
        ".m4v",
        ".mp3",
        ".aac",
        ".ogg",
        ".opus",
        ".flac",
        ".m4a",
        ".zip",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".zst",
        ".exr",
        ".jxl",
    }
)


@dataclass(frozen=True)
class ExtractResult:
    files: list[str]
    total_bytes: int


def archive_kind(name: str) -> str | None:
    lower = (name or "").lower()
    if lower.endswith(".zip"):
        return "zip"
    if lower.endswith(".tar.gz") or lower.endswith(".tgz"):
        return "tar.gz"
    return None


def is_supported_archive_name(name: str) -> bool:
    return archive_kind(name) is not None


def _normalize_member_path(raw: str) -> str:
    if not raw or "\x00" in raw:
        raise GatewayError(400, "invalid_archive", "归档包含非法文件路径")
    name = raw.replace("\\", "/")
    if name.startswith("/") or _DRIVE_RE.match(name):
        raise GatewayError(400, "invalid_archive", "归档包含绝对路径")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise GatewayError(400, "invalid_archive", "归档包含越界路径")
    if any(len(p) > 255 for p in parts):
        raise GatewayError(400, "invalid_archive", "归档包含过长的文件名")
    normalized = "/".join(parts)
    if len(normalized) > 1024:
        raise GatewayError(400, "invalid_archive", "归档包含过长的文件路径")
    return normalized


def _prepare_target(
    dest_root: Path,
    rel_path: str,
    *,
    flat: bool,
    used_names: set[str],
) -> tuple[Path, str]:
    if flat:
        base = rel_path.rsplit("/", 1)[-1]
        candidate = base
        counter = 1
        while candidate in used_names:
            candidate = f"{counter}_{base}"
            counter += 1
        used_names.add(candidate)
        return dest_root / candidate, candidate

    if rel_path in used_names:
        raise GatewayError(400, "invalid_archive", "归档包含重复文件")
    used_names.add(rel_path)
    dest = dest_root.joinpath(*rel_path.split("/"))
    resolved = dest.resolve(strict=False)
    if not resolved.is_relative_to(dest_root):
        raise GatewayError(400, "invalid_archive", "归档包含越界路径")
    return dest, rel_path


def _copy_stream_limited(src: object, dest: Path, *, remaining: int) -> int:
    if dest.is_symlink():
        raise GatewayError(403, "forbidden", "禁止写入符号链接")
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(dest, "wb") as out_fh:
        while True:
            chunk = src.read(_READ_CHUNK_BYTES)  # type: ignore[attr-defined]
            if not chunk:
                break
            written += len(chunk)
            if written > remaining:
                raise GatewayError(413, "payload_too_large", "归档解压后大小超出限制")
            out_fh.write(chunk)
    return written


def _translate_os_error(exc: OSError) -> GatewayError:
    if exc.errno == errno.ENOSPC:
        return GatewayError(507, "insufficient_storage", "磁盘空间不足")
    return GatewayError(400, "invalid_archive", "压缩包无效或已损坏")


def _extract_zip(
    archive_path: Path,
    dest_root: Path,
    *,
    max_bytes: int,
    max_files: int,
    flat: bool,
    reserved_names: Iterable[str],
) -> ExtractResult:
    total = 0
    file_count = 0
    files: list[str] = []
    used_names = set(reserved_names)
    try:
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if info.flag_bits & 0x1:
                    raise GatewayError(400, "invalid_archive", "不支持加密的压缩包")
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise GatewayError(400, "invalid_archive", "归档不允许包含符号链接")
                if mode not in (0, stat.S_IFREG):
                    raise GatewayError(400, "invalid_archive", "归档包含不支持的条目类型")
                file_count += 1
                if file_count > max_files:
                    raise GatewayError(400, "invalid_archive", f"归档文件数量超过限制 ({max_files})")
                rel_path = _normalize_member_path(info.filename)
                dest, record_name = _prepare_target(dest_root, rel_path, flat=flat, used_names=used_names)
                if info.file_size > max_bytes - total:
                    raise GatewayError(413, "payload_too_large", "归档解压后大小超出限制")
                with zf.open(info, "r") as src:
                    written = _copy_stream_limited(src, dest, remaining=max_bytes - total)
                total += written
                files.append(record_name)
    except GatewayError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError) as exc:
        raise GatewayError(400, "invalid_archive", "压缩包无效或已损坏") from exc
    except (RuntimeError, NotImplementedError, ValueError) as exc:
        raise GatewayError(400, "invalid_archive", "压缩包无效或格式不受支持") from exc
    except OSError as exc:
        raise _translate_os_error(exc) from exc
    return ExtractResult(files=files, total_bytes=total)


def _extract_tar_gz(
    archive_path: Path,
    dest_root: Path,
    *,
    max_bytes: int,
    max_files: int,
    flat: bool,
    reserved_names: Iterable[str],
) -> ExtractResult:
    total = 0
    file_count = 0
    files: list[str] = []
    used_names = set(reserved_names)
    try:
        with tarfile.open(archive_path, mode="r:gz") as tf:
            for member in tf:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise GatewayError(400, "invalid_archive", "归档不允许包含符号链接或特殊文件")
                file_count += 1
                if file_count > max_files:
                    raise GatewayError(400, "invalid_archive", f"归档文件数量超过限制 ({max_files})")
                rel_path = _normalize_member_path(member.name)
                dest, record_name = _prepare_target(dest_root, rel_path, flat=flat, used_names=used_names)
                if member.size > max_bytes - total:
                    raise GatewayError(413, "payload_too_large", "归档解压后大小超出限制")
                src = tf.extractfile(member)
                if src is None:
                    raise GatewayError(400, "invalid_archive", "压缩包内文件无法读取")
                with src:
                    written = _copy_stream_limited(src, dest, remaining=max_bytes - total)
                total += written
                files.append(record_name)
    except GatewayError:
        raise
    except (tarfile.TarError, EOFError) as exc:
        raise GatewayError(400, "invalid_archive", "压缩包无效或已损坏") from exc
    except OSError as exc:
        raise _translate_os_error(exc) from exc
    return ExtractResult(files=files, total_bytes=total)


def extract_archive_sync(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_bytes: int,
    max_files: int,
    flat: bool = False,
    reserved_names: Iterable[str] | None = None,
) -> ExtractResult:
    kind = archive_kind(archive_path.name)
    if kind is None:
        raise GatewayError(400, "invalid_archive", "不支持的压缩包格式")
    if max_bytes <= 0:
        raise GatewayError(413, "payload_too_large", "归档解压后大小超出限制")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    if kind == "zip":
        return _extract_zip(
            archive_path,
            dest_root,
            max_bytes=max_bytes,
            max_files=max_files,
            flat=flat,
            reserved_names=reserved_names or (),
        )
    return _extract_tar_gz(
        archive_path,
        dest_root,
        max_bytes=max_bytes,
        max_files=max_files,
        flat=flat,
        reserved_names=reserved_names or (),
    )


def _compression_for_artifact(name: str, compress_level: int) -> tuple[int, int | None]:
    suffix = Path(name).suffix.lower()
    if suffix in _STORED_EXTENSIONS:
        return zipfile.ZIP_STORED, None
    return zipfile.ZIP_DEFLATED, compress_level


def build_zip_bundle_sync(
    files: list[tuple[Path, str]],
    dest_path: Path,
    *,
    compress_level: int,
) -> None:
    with zipfile.ZipFile(dest_path, "w", allowZip64=True) as zf:
        for src_path, arcname in files:
            if src_path.is_symlink() or not src_path.is_file():
                continue
            compress_type, level = _compression_for_artifact(arcname, compress_level)
            kwargs: dict[str, object] = {"arcname": arcname, "compress_type": compress_type}
            if level is not None:
                kwargs["compresslevel"] = level
            zf.write(src_path, **kwargs)


class TransferService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._semaphore = asyncio.Semaphore(max(1, settings.transfer_compress_max_concurrency))

    @property
    def enabled(self) -> bool:
        return self.settings.transfer_archive_enabled

    async def extract_archive(
        self,
        archive_path: Path,
        dest_dir: Path,
        *,
        max_bytes: int,
        flat: bool = False,
        reserved_names: Iterable[str] | None = None,
        max_files: int | None = None,
    ) -> ExtractResult:
        if not self.settings.transfer_archive_enabled:
            raise GatewayError(400, "archive_disabled", "自动打包压缩功能未启用")
        resolved_max_files = max_files or self.settings.transfer_archive_max_files
        async with self._semaphore:
            return await asyncio.to_thread(
                extract_archive_sync,
                archive_path,
                dest_dir,
                max_bytes=max_bytes,
                max_files=resolved_max_files,
                flat=flat,
                reserved_names=reserved_names,
            )

    async def build_bundle(self, job_id: str, files: list[tuple[Path, str]]) -> Path:
        if not self.settings.transfer_archive_enabled:
            raise GatewayError(503, "archive_disabled", "自动打包压缩功能未启用")
        tmp_dir = self.settings.data_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f"{job_id}-", suffix=".zip", dir=str(tmp_dir))
        os.close(fd)
        dest_path = Path(tmp_name)
        try:
            async with self._semaphore:
                await asyncio.to_thread(
                    build_zip_bundle_sync,
                    files,
                    dest_path,
                    compress_level=self.settings.transfer_compress_level,
                )
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise
        return dest_path

    def cleanup_stale_temp(self, max_age_seconds: int = 86400) -> None:
        tmp_dir = self.settings.data_dir / "tmp"
        if not tmp_dir.is_dir():
            return
        cutoff = time.time() - max_age_seconds
        try:
            for entry in tmp_dir.iterdir():
                if entry.is_symlink() or not entry.is_file():
                    continue
                try:
                    if entry.stat().st_mtime < cutoff:
                        entry.unlink(missing_ok=True)
                except OSError:
                    continue
        except OSError:
            logger.warning("清理传输临时归档失败", exc_info=True)
