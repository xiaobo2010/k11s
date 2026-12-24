from __future__ import annotations

import base64
import binascii
import contextlib
import difflib
import fcntl
import hashlib
import json
import os
import re
import stat
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, StrictBool

from app.auth import require_scope
from app.db import ApiKeyRecord
from app.errors import GatewayError

router = APIRouter(prefix="/v1/agy/workspaces", tags=["agy-workspaces"])

MAX_DECODED_BYTES = 2 * 1024 * 1024
MAX_FILES = 256
MAX_WORKSPACES = 32
MAX_WORKSPACE_BYTES = 10 * 1024 * 1024 * 1024
MAX_WORKSPACE_FILES = 2048
MAX_CHUNK_BYTES = 2 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024
MAX_PATH_BYTES = 1024
MAX_DIFF_FILE_BYTES = 64 * 1024
MAX_DIFF_FILE_CHARS = 4000
MAX_DIFF_TOTAL_CHARS = 20000
MANIFEST_MAX_BYTES = 4 * 1024 * 1024
UPLOAD_META_MAX_BYTES = 4 * 1024 * 1024
MANIFEST_PAGE_SIZE = 128
DOWNLOAD_SESSION_TTL = 300.0
MAX_DOWNLOAD_SESSIONS = 64
MAX_DOWNLOAD_SESSIONS_PER_WORKSPACE = 4
IO_CHUNK_BYTES = 1024 * 1024
EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()
_MAX_B64_CHARS = ((MAX_DECODED_BYTES + 2) // 3) * 4 + 8
_MAX_CHUNK_B64_CHARS = ((MAX_CHUNK_BYTES + 2) // 3) * 4 + 8
_WORKSPACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SESSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_META_DIR = ".meta"
_RESERVED_COMPONENTS = {
    ".git",
    ".ssh",
    ".aws",
    ".gnupg",
    ".gemini",
    ".kube",
    ".azure",
    ".docker",
    ".password-store",
    "credentials",
}
_SENSITIVE_NAMES = {
    ".env",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".htpasswd",
    "credentials.json",
    "service.json",
    "authorized_keys",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
}
_SENSITIVE_PREFIXES = ("id_rsa.", "id_dsa.", "id_ecdsa.", "id_ed25519.")
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".kdbx", ".jks")


class _SyncFile(BaseModel):
    path: str
    data: str


class _SyncBody(BaseModel):
    files: list[_SyncFile] = Field(default_factory=list)


class _SyncInitFile(BaseModel):
    path: str
    size: int
    sha256: str


class _SyncInitBody(BaseModel):
    files: list[_SyncInitFile] = Field(default_factory=list)
    digest: str


class _SyncChunkBody(BaseModel):
    upload_id: str
    path: str
    offset: int
    data: str
    sha256: str


class _SyncCommitBody(BaseModel):
    upload_id: str
    digest: str


class _SyncAbortBody(BaseModel):
    upload_id: str


class _DownloadBody(BaseModel):
    digest: str


class _DownloadInitBody(BaseModel):
    digest: str


class _DownloadManifestBody(BaseModel):
    session_id: str
    page: int = 0


class _DownloadChunkBody(BaseModel):
    session_id: str
    path: str
    offset: int


class _DownloadFinishBody(BaseModel):
    session_id: str


class _CleanupBody(BaseModel):
    confirm: StrictBool = False
    digest: str


def _is_sensitive_name(low: str) -> bool:
    if low in _SENSITIVE_NAMES or low.startswith(".env"):
        return True
    if low.startswith(_SENSITIVE_PREFIXES):
        return True
    return low.endswith(_SENSITIVE_SUFFIXES)


def _validate_rel_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw:
        raise GatewayError(400, "invalid_path", "文件路径不能为空")
    try:
        encoded = raw.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise GatewayError(400, "invalid_path", "文件路径编码非法") from exc
    if len(encoded) > MAX_PATH_BYTES:
        raise GatewayError(400, "invalid_path", "文件路径过长")
    if raw.startswith("/") or "\\" in raw or "\x00" in raw:
        raise GatewayError(400, "invalid_path", f"非法文件路径: {raw}")
    for part in raw.split("/"):
        if part in ("", ".", ".."):
            raise GatewayError(400, "invalid_path", f"非法文件路径: {raw}")
        if any(ord(ch) < 32 for ch in part):
            raise GatewayError(400, "invalid_path", f"非法文件路径: {raw}")
        low = part.lower()
        if low in _RESERVED_COMPONENTS:
            raise GatewayError(400, "reserved_path", f"禁止同步保留目录: {raw}")
        if _is_sensitive_name(low):
            raise GatewayError(400, "sensitive_file", f"禁止同步敏感文件: {raw}")
    return raw


def _check_digest_string(raw: Any, code: str = "invalid_digest") -> str:
    if not isinstance(raw, str) or not _HEX64_RE.match(raw):
        raise GatewayError(400, code, "摘要必须是 64 位小写十六进制")
    return raw


def _workspace_root(request: Request) -> Path:
    settings = request.app.state.settings
    root = getattr(settings, "agy_workspace_root", None)
    if root is None:
        raise GatewayError(503, "agy_workspaces_disabled", "AGY 工作区快照功能未启用")
    return Path(root)


def _open_root(path: Path) -> int:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise GatewayError(503, "agy_workspace_root_unavailable", f"AGY 工作区根目录不可用: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise GatewayError(503, "agy_workspace_root_unavailable", "AGY 工作区根目录必须是目录")
        if st.st_uid != os.geteuid():
            raise GatewayError(503, "agy_workspace_root_unavailable", "AGY 工作区根目录必须归当前运行用户所有")
        if not (st.st_mode & stat.S_ISGID):
            raise GatewayError(503, "agy_workspace_root_unavailable", "AGY 工作区根目录必须设置 setgid")
        if (st.st_mode & 0o022) or (st.st_mode & 0o007) or (st.st_mode & 0o700) != 0o700:
            raise GatewayError(503, "agy_workspace_root_unavailable", "AGY 工作区根目录权限必须为 owner rwx / group 只读可遍历 / other 无权限")
        return fd
    except Exception:
        os.close(fd)
        raise


@contextlib.contextmanager
def _locked_root(request: Request) -> Iterator[tuple[Path, int]]:
    path = _workspace_root(request)
    fd = _open_root(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield path, fd
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _lock_name(key: ApiKeyRecord, wid: str) -> str:
    raw = f"{key.id}\x00{wid}".encode("utf-8")
    return f"{wid}-{hashlib.sha256(raw).hexdigest()[:16]}.lock"


def _set_owner_mode(fd: int, gid: int, mode: int) -> None:
    st = os.fstat(fd)
    if st.st_gid != gid:
        os.fchown(fd, -1, gid)
    os.fchmod(fd, mode)


def _ensure_meta_dir(root_fd: int) -> int:
    root_gid = os.fstat(root_fd).st_gid
    try:
        os.mkdir(_META_DIR, 0o700, dir_fd=root_fd)
    except FileExistsError:
        pass
    except OSError as exc:
        raise GatewayError(503, "agy_workspace_root_unavailable", f"无法初始化工作区元数据目录: {exc}") from exc
    try:
        fd = os.open(_META_DIR, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
    except OSError as exc:
        raise GatewayError(503, "agy_workspace_root_unavailable", f"无法打开工作区元数据目录: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
            raise GatewayError(503, "agy_workspace_root_unavailable", "工作区元数据路径异常")
        _set_owner_mode(fd, root_gid, 0o700)
    except Exception:
        os.close(fd)
        raise
    return fd


def _open_private_subdir(parent_fd: int, name: str) -> int:
    gid = os.fstat(parent_fd).st_gid
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        pass
    except OSError as exc:
        raise GatewayError(503, "agy_workspace_root_unavailable", f"无法初始化私有目录 {name}: {exc}") from exc
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as exc:
        raise GatewayError(503, "agy_workspace_root_unavailable", f"无法打开私有目录 {name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
            raise GatewayError(503, "agy_workspace_root_unavailable", f"私有目录 {name} 异常")
        _set_owner_mode(fd, gid, 0o700)
    except Exception:
        os.close(fd)
        raise
    return fd


def _open_workspace_lock(meta_fd: int, key: ApiKeyRecord, wid: str) -> int:
    locks_fd = _open_private_subdir(meta_fd, "locks")
    try:
        gid = os.fstat(locks_fd).st_gid
        name = _lock_name(key, wid)
        try:
            fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=locks_fd)
        except OSError as exc:
            raise GatewayError(503, "agy_workspace_root_unavailable", f"无法打开工作区锁: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise GatewayError(503, "agy_workspace_root_unavailable", "工作区锁文件异常")
            _set_owner_mode(fd, gid, 0o600)
        except Exception:
            os.close(fd)
            raise
        return fd
    finally:
        os.close(locks_fd)


def _unlink_workspace_lock(meta_fd: int, key: ApiKeyRecord, wid: str) -> None:
    try:
        locks_fd = os.open("locks", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=meta_fd)
    except FileNotFoundError:
        return
    try:
        try:
            os.unlink(_lock_name(key, wid), dir_fd=locks_fd)
        except FileNotFoundError:
            pass
    finally:
        os.close(locks_fd)


def _open_staging_dir(meta_fd: int) -> int:
    return _open_private_subdir(meta_fd, "staging")


@contextlib.contextmanager
def _locked_workspace(request: Request, workspace_id: str, key: ApiKeyRecord) -> Iterator[tuple[Path, int]]:
    root_path = _workspace_root(request)
    root_fd = _open_root(root_path)
    lock_fd = -1
    try:
        _require_workspace(root_fd, workspace_id, key)
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            lock_fd = _open_workspace_lock(meta_fd, key, workspace_id)
        finally:
            os.close(meta_fd)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            _require_workspace(root_fd, workspace_id, key)
            yield root_path, root_fd
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
            lock_fd = -1
    finally:
        if lock_fd >= 0:
            os.close(lock_fd)
        os.close(root_fd)


def _read_fd(fd: int, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise GatewayError(413, "payload_too_large", "工作区内容超出大小限制")
        chunks.append(chunk)
    return b"".join(chunks)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def _remove_entry_at(parent_fd: int, name: str) -> None:
    try:
        st = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
        child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            for child in os.listdir(child_fd):
                _remove_entry_at(child_fd, child)
        finally:
            os.close(child_fd)
        os.rmdir(name, dir_fd=parent_fd)
    else:
        os.unlink(name, dir_fd=parent_fd)


def _remove_staging_for_wid(staging_fd: int, wid: str) -> None:
    prefix = f"{wid}."
    for name in os.listdir(staging_fd):
        if name.startswith(prefix):
            _remove_entry_at(staging_fd, name)


def _meta_file_name(wid: str) -> str:
    return f"{wid}.json"


def _write_meta(meta_fd: int, wid: str, key: ApiKeyRecord) -> None:
    payload = json.dumps(
        {"workspace_id": wid, "owner_key_id": str(key.id)},
        ensure_ascii=False,
    ).encode("utf-8")
    tmp_name = f".{wid}.tmp"
    try:
        fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=meta_fd)
    except OSError as exc:
        raise GatewayError(503, "agy_workspace_root_unavailable", f"无法写入工作区元数据: {exc}") from exc
    try:
        _set_owner_mode(fd, os.fstat(meta_fd).st_gid, 0o600)
        _write_all(fd, payload)
    finally:
        os.close(fd)
    os.rename(tmp_name, _meta_file_name(wid), src_dir_fd=meta_fd, dst_dir_fd=meta_fd)


def _load_meta(root_fd: int, wid: str) -> dict[str, Any] | None:
    try:
        meta_fd = os.open(_META_DIR, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise GatewayError(409, "workspace_corrupt", "工作区元数据目录异常") from exc
    try:
        try:
            fd = os.open(_meta_file_name(wid), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=meta_fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise GatewayError(409, "workspace_corrupt", "工作区元数据异常") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > 65536:
                raise GatewayError(409, "workspace_corrupt", "工作区元数据异常")
            raw = _read_fd(fd, 65536)
        finally:
            os.close(fd)
    finally:
        os.close(meta_fd)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GatewayError(409, "workspace_corrupt", "工作区元数据无法解析") from exc
    if not isinstance(data, dict):
        raise GatewayError(409, "workspace_corrupt", "工作区元数据格式异常")
    return data


def _require_workspace(root_fd: int, wid: str, key: ApiKeyRecord) -> dict[str, Any]:
    if not isinstance(wid, str) or not _WORKSPACE_ID_RE.match(wid):
        raise GatewayError(404, "workspace_not_found", "工作区不存在")
    meta = _load_meta(root_fd, wid)
    if meta is None or str(meta.get("owner_key_id")) != str(key.id):
        raise GatewayError(404, "workspace_not_found", "工作区不存在")
    return meta


def _manifest_bytes(entries: dict[str, tuple[int, str]], digest: str) -> bytes:
    files = [
        {"path": path, "size": entries[path][0], "sha256": entries[path][1]}
        for path in sorted(entries)
    ]
    return json.dumps({"version": 1, "files": files, "digest": digest}, ensure_ascii=False).encode("utf-8")


def _manifest_digest(entries: dict[str, tuple[int, str]]) -> str:
    digest = hashlib.sha256()
    for path in sorted(entries):
        size, sha = entries[path]
        digest.update(path.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\x00")
        digest.update(sha.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _open_workspace_dir(root_fd: int, wid: str, name: str | None = None) -> int:
    try:
        wid_fd = os.open(wid, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
    except FileNotFoundError as exc:
        raise GatewayError(409, "workspace_corrupt", "工作区目录缺失") from exc
    except OSError as exc:
        raise GatewayError(409, "workspace_corrupt", "工作区目录异常") from exc
    if name is None:
        return wid_fd
    try:
        try:
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=wid_fd)
        except FileNotFoundError as exc:
            raise GatewayError(409, "workspace_corrupt", f"工作区 {name} 目录缺失") from exc
        except OSError as exc:
            raise GatewayError(409, "workspace_corrupt", f"工作区 {name} 目录异常") from exc
        return fd
    finally:
        os.close(wid_fd)


def _load_manifest(root_fd: int, wid: str) -> dict[str, Any] | None:
    try:
        wid_fd = os.open(wid, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise GatewayError(409, "workspace_corrupt", "工作区目录异常") from exc
    try:
        try:
            fd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=wid_fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise GatewayError(409, "workspace_corrupt", "工作区清单异常") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > MANIFEST_MAX_BYTES:
                raise GatewayError(409, "workspace_corrupt", "工作区清单异常")
            raw = _read_fd(fd, MANIFEST_MAX_BYTES)
        finally:
            os.close(fd)
    finally:
        os.close(wid_fd)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GatewayError(409, "workspace_corrupt", "工作区清单无法解析") from exc
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("files"), list):
        raise GatewayError(409, "workspace_corrupt", "工作区清单格式异常")
    if len(data["files"]) > MAX_WORKSPACE_FILES:
        raise GatewayError(409, "workspace_corrupt", "工作区清单文件数量异常")
    entries: dict[str, tuple[int, str]] = {}
    total_bytes = 0
    for item in data["files"]:
        if not isinstance(item, dict):
            raise GatewayError(409, "workspace_corrupt", "工作区清单格式异常")
        path = _validate_rel_path(item.get("path"))
        size = item.get("size")
        sha = item.get("sha256")
        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
            or not isinstance(sha, str)
            or not _HEX64_RE.match(sha)
        ):
            raise GatewayError(409, "workspace_corrupt", "工作区清单格式异常")
        total_bytes += size
        if total_bytes > MAX_WORKSPACE_BYTES:
            raise GatewayError(409, "workspace_corrupt", "工作区清单大小异常")
        if path in entries:
            raise GatewayError(409, "workspace_corrupt", "工作区清单包含重复路径")
        entries[path] = (size, sha)
    digest = _manifest_digest(entries)
    if data.get("digest") != digest:
        raise GatewayError(409, "workspace_corrupt", "工作区清单摘要不一致")
    return {"entries": entries, "digest": digest}


def _workspace_empty_or_missing(root_fd: int, wid: str) -> bool:
    try:
        st = os.lstat(wid, dir_fd=root_fd)
    except FileNotFoundError:
        return True
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise GatewayError(409, "workspace_corrupt", "工作区目录异常")
    try:
        wid_fd = os.open(wid, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
    except OSError as exc:
        raise GatewayError(409, "workspace_corrupt", "工作区目录异常") from exc
    try:
        return len(os.listdir(wid_fd)) == 0
    finally:
        os.close(wid_fd)


def _open_or_create_subdir(parent_fd: int, name: str, mode: int) -> int:
    gid = os.fstat(parent_fd).st_gid
    try:
        os.mkdir(name, mode, dir_fd=parent_fd)
    except FileExistsError:
        pass
    except OSError as exc:
        raise GatewayError(409, "workspace_write_failed", f"无法创建目录 {name}") from exc
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as exc:
        raise GatewayError(409, "workspace_write_failed", f"无法打开目录 {name}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise GatewayError(409, "workspace_write_failed", f"目录类型异常: {name}")
        _set_owner_mode(fd, gid, mode)
    except Exception:
        os.close(fd)
        raise
    return fd


def _write_file_at(parent_fd: int, name: str, data: bytes, mode: int) -> None:
    gid = os.fstat(parent_fd).st_gid
    try:
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise GatewayError(409, "workspace_write_failed", f"无法写入文件 {name}") from exc
    try:
        _set_owner_mode(fd, gid, mode)
        _write_all(fd, data)
    finally:
        os.close(fd)


def _write_rel_file(base_fd: int, rel: str, data: bytes, file_mode: int, dir_mode: int) -> None:
    parts = rel.split("/")
    current_fd = os.dup(base_fd)
    try:
        for part in parts[:-1]:
            next_fd = _open_or_create_subdir(current_fd, part, dir_mode)
            os.close(current_fd)
            current_fd = next_fd
        _write_file_at(current_fd, parts[-1], data, file_mode)
    finally:
        os.close(current_fd)


def _open_rel_file(base_fd: int, rel: str, flags: int = os.O_RDONLY) -> tuple[int, os.stat_result]:
    parts = rel.split("/")
    current_fd = os.dup(base_fd)
    try:
        for part in parts[:-1]:
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current_fd)
            except OSError as exc:
                raise GatewayError(409, "workspace_changed", f"工作区路径状态变化: {rel}") from exc
            os.close(current_fd)
            current_fd = next_fd
        try:
            fd = os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=current_fd)
        except OSError as exc:
            raise GatewayError(409, "workspace_changed", f"工作区文件状态变化: {rel}") from exc
    finally:
        os.close(current_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise GatewayError(400, "unsafe_workspace_entry", f"工作区文件类型不安全: {rel}")
    except Exception:
        os.close(fd)
        raise
    return fd, st


def _read_work_file(base_fd: int, rel: str, limit: int) -> bytes:
    fd, _ = _open_rel_file(base_fd, rel)
    try:
        return _read_fd(fd, limit)
    finally:
        os.close(fd)


def _read_verified(base_fd: int, rel: str, expected: tuple[int, str]) -> bytes:
    limit = expected[0] + 1
    try:
        data = _read_work_file(base_fd, rel, limit)
    except GatewayError as exc:
        if exc.status_code == 413:
            raise GatewayError(409, "workspace_changed", f"工作区文件在扫描后发生变化: {rel}") from exc
        raise
    if len(data) != expected[0] or hashlib.sha256(data).hexdigest() != expected[1]:
        raise GatewayError(409, "workspace_changed", f"工作区文件在扫描后发生变化: {rel}")
    return data


def _scan_tree(base_fd: int) -> dict[str, tuple[int, str]]:
    entries: dict[str, tuple[int, str]] = {}
    total_bytes = 0

    def walk(dir_fd: int, prefix: str) -> None:
        nonlocal total_bytes
        for name in sorted(os.listdir(dir_fd)):
            rel = f"{prefix}/{name}" if prefix else name
            _validate_rel_path(rel)
            try:
                st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except OSError as exc:
                raise GatewayError(409, "workspace_changed", f"工作区状态变化: {rel}") from exc
            if stat.S_ISLNK(st.st_mode):
                raise GatewayError(400, "unsafe_workspace_entry", f"工作区不允许符号链接: {rel}")
            if stat.S_ISDIR(st.st_mode):
                try:
                    child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
                except OSError as exc:
                    raise GatewayError(400, "unsafe_workspace_entry", f"无法安全进入工作区目录: {rel}") from exc
                try:
                    fst = os.fstat(child_fd)
                    if not stat.S_ISDIR(fst.st_mode) or fst.st_ino != st.st_ino:
                        raise GatewayError(409, "workspace_changed", f"工作区目录状态变化: {rel}")
                    walk(child_fd, rel)
                finally:
                    os.close(child_fd)
                continue
            if not stat.S_ISREG(st.st_mode):
                raise GatewayError(400, "unsafe_workspace_entry", f"工作区不允许非普通文件: {rel}")
            if st.st_nlink != 1:
                raise GatewayError(400, "unsafe_workspace_entry", f"工作区不允许硬链接: {rel}")
            if len(entries) >= MAX_WORKSPACE_FILES:
                raise GatewayError(413, "too_many_files", f"工作区文件数量超过限制 {MAX_WORKSPACE_FILES}")
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
            except OSError as exc:
                raise GatewayError(400, "unsafe_workspace_entry", f"无法安全打开工作区文件: {rel}") from exc
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode) or fst.st_nlink != 1:
                    raise GatewayError(400, "unsafe_workspace_entry", f"工作区文件类型不安全: {rel}")
                hasher = hashlib.sha256()
                size = 0
                while True:
                    chunk = os.read(fd, IO_CHUNK_BYTES)
                    if not chunk:
                        break
                    size += len(chunk)
                    total_bytes += len(chunk)
                    if total_bytes > MAX_WORKSPACE_BYTES:
                        raise GatewayError(413, "payload_too_large", "工作区内容超出大小限制")
                    hasher.update(chunk)
                entries[rel] = (size, hasher.hexdigest())
            finally:
                os.close(fd)

    walk(base_fd, "")
    return entries


def _current_state(root_fd: int, wid: str, manifest: dict[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        if not _workspace_empty_or_missing(root_fd, wid):
            raise GatewayError(409, "workspace_corrupt", "工作区存在未登记内容")
        return {"entries": {}, "digest": EMPTY_DIGEST}
    work_fd = _open_workspace_dir(root_fd, wid, "work")
    try:
        entries = _scan_tree(work_fd)
    finally:
        os.close(work_fd)
    return {"entries": entries, "digest": _manifest_digest(entries)}


def _diff_text(path: str, old: bytes, new: bytes, budget: int) -> str:
    if budget <= 0:
        return "... [diff budget exhausted]"
    if b"\x00" in old or b"\x00" in new:
        text = f"binary files differ ({len(old)} -> {len(new)} bytes)"
    else:
        try:
            old_text = old.decode("utf-8")
            new_text = new.decode("utf-8")
        except UnicodeDecodeError:
            text = f"binary files differ ({len(old)} -> {len(new)} bytes)"
        else:
            lines = difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=2,
            )
            text = "".join(lines) or "(content changed)"
    limit = min(MAX_DIFF_FILE_CHARS, budget)
    if len(text) > limit:
        return text[:limit] + "\n... [truncated]"
    return text


def _decode_sync_files(body: _SyncBody) -> list[tuple[str, bytes]]:
    if len(body.files) > MAX_FILES:
        raise GatewayError(413, "too_many_files", f"文件数量超过限制 {MAX_FILES}")
    decoded: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    total = 0
    for item in body.files:
        path = _validate_rel_path(item.path)
        if path in seen:
            raise GatewayError(400, "duplicate_path", f"重复文件路径: {path}")
        seen.add(path)
        encoded = item.data
        if not isinstance(encoded, str):
            raise GatewayError(400, "invalid_base64", f"文件内容必须是 base64 字符串: {path}")
        if len(encoded) > _MAX_B64_CHARS:
            raise GatewayError(413, "payload_too_large", "请求快照超出大小限制")
        try:
            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError, ValueError) as exc:
            raise GatewayError(400, "invalid_base64", f"文件 base64 无效: {path}") from exc
        total += len(raw)
        if total > MAX_DECODED_BYTES:
            raise GatewayError(413, "payload_too_large", "请求快照超出大小限制")
        decoded.append((path, raw))
    decoded.sort(key=lambda pair: pair[0])
    for path, _ in decoded:
        parts = path.split("/")
        for index in range(1, len(parts)):
            if "/".join(parts[:index]) in seen:
                raise GatewayError(400, "invalid_path", f"文件路径与目录冲突: {path}")
    return decoded


def _build_stage(
    staging_fd: int,
    stage_name: str,
    decoded: list[tuple[str, bytes]],
) -> str:
    try:
        os.mkdir(stage_name, 0o700, dir_fd=staging_fd)
    except OSError as exc:
        raise GatewayError(503, "agy_workspace_root_unavailable", f"无法创建工作区暂存目录: {exc}") from exc
    try:
        stage_fd = os.open(stage_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=staging_fd)
        try:
            gid = os.fstat(staging_fd).st_gid
            _set_owner_mode(stage_fd, gid, 0o700)
            work_fd = _open_or_create_subdir(stage_fd, "work", 0o2770)
            baseline_fd = _open_or_create_subdir(stage_fd, "baseline", 0o700)
            try:
                entries: dict[str, tuple[int, str]] = {}
                for path, data in decoded:
                    _write_rel_file(baseline_fd, path, data, 0o600, 0o700)
                    _write_rel_file(work_fd, path, data, 0o660, 0o2770)
                    entries[path] = (len(data), hashlib.sha256(data).hexdigest())
                digest = _manifest_digest(entries)
                _write_file_at(stage_fd, "manifest.json", _manifest_bytes(entries, digest), 0o600)
            finally:
                os.close(baseline_fd)
                os.close(work_fd)
            _set_owner_mode(stage_fd, gid, 0o2710)
        finally:
            os.close(stage_fd)
        return digest
    except Exception:
        _remove_entry_at(staging_fd, stage_name)
        raise


def _normalize_entry_specs(raw_files: list[Any], *, corrupt: bool = False) -> tuple[dict[str, tuple[int, str]], int]:
    def fail(status: int, code: str, message: str) -> GatewayError:
        if corrupt:
            return GatewayError(409, "workspace_corrupt", message)
        return GatewayError(status, code, message)

    if len(raw_files) > MAX_WORKSPACE_FILES:
        raise fail(413, "too_many_files", f"文件数量超过限制 {MAX_WORKSPACE_FILES}")
    entries: dict[str, tuple[int, str]] = {}
    total = 0
    for raw in raw_files:
        if isinstance(raw, dict):
            path = raw.get("path")
            size = raw.get("size")
            sha = raw.get("sha256")
        else:
            path = raw.path
            size = raw.size
            sha = raw.sha256
        path = _validate_rel_path(path)
        if path in entries:
            raise fail(400, "duplicate_path", f"重复文件路径: {path}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise fail(400, "invalid_file", f"文件大小无效: {path}")
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise fail(400, "invalid_digest", f"文件摘要无效: {path}")
        total += size
        if total > MAX_WORKSPACE_BYTES:
            raise fail(413, "payload_too_large", "工作区逻辑总量超过 10 GiB 限制")
        entries[path] = (size, sha)
    for path in entries:
        parts = path.split("/")
        for index in range(1, len(parts)):
            if "/".join(parts[:index]) in entries:
                raise fail(400, "invalid_path", f"文件路径与目录冲突: {path}")
    return entries, total


def _verify_file_fd(fd: int, expected_size: int, expected_sha: str) -> bool:
    os.lseek(fd, 0, os.SEEK_SET)
    hasher = hashlib.sha256()
    size = 0
    while True:
        chunk = os.read(fd, IO_CHUNK_BYTES)
        if not chunk:
            break
        size += len(chunk)
        if size > expected_size:
            return False
        hasher.update(chunk)
    return size == expected_size and hasher.hexdigest() == expected_sha


def _chmod_tree(fd: int, dir_mode: int, file_mode: int) -> None:
    gid = os.fstat(fd).st_gid
    for name in os.listdir(fd):
        st = os.lstat(name, dir_fd=fd)
        if stat.S_ISLNK(st.st_mode):
            raise GatewayError(409, "workspace_corrupt", "暂存目录包含符号链接")
        if stat.S_ISDIR(st.st_mode):
            child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            try:
                _set_owner_mode(child_fd, gid, dir_mode)
                _chmod_tree(child_fd, dir_mode, file_mode)
            finally:
                os.close(child_fd)
        elif stat.S_ISREG(st.st_mode):
            file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
            try:
                _set_owner_mode(file_fd, gid, file_mode)
            finally:
                os.close(file_fd)
        else:
            raise GatewayError(409, "workspace_corrupt", "暂存目录包含非普通文件")


def _copy_to_baseline(
    work_fd: int,
    baseline_fd: int,
    rel: str,
    expected_size: int,
    expected_sha: str,
) -> None:
    parts = rel.split("/")
    current_fd = os.dup(baseline_fd)
    try:
        for part in parts[:-1]:
            next_fd = _open_or_create_subdir(current_fd, part, 0o700)
            os.close(current_fd)
            current_fd = next_fd
        try:
            dst_fd = os.open(
                parts[-1],
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=current_fd,
            )
        except OSError as exc:
            raise GatewayError(409, "workspace_write_failed", f"无法写入基线文件: {rel}") from exc
        try:
            _set_owner_mode(dst_fd, os.fstat(current_fd).st_gid, 0o600)
            src_fd, st = _open_rel_file(work_fd, rel)
            try:
                if st.st_size != expected_size:
                    raise GatewayError(409, "digest_mismatch", f"上传文件长度不一致: {rel}")
                hasher = hashlib.sha256()
                total = 0
                while True:
                    chunk = os.read(src_fd, IO_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > expected_size:
                        raise GatewayError(409, "digest_mismatch", f"上传文件长度不一致: {rel}")
                    hasher.update(chunk)
                    _write_all(dst_fd, chunk)
                if total != expected_size or hasher.hexdigest() != expected_sha:
                    raise GatewayError(409, "digest_mismatch", f"上传文件摘要不一致: {rel}")
            finally:
                os.close(src_fd)
        finally:
            os.close(dst_fd)
    finally:
        os.close(current_fd)


def _load_upload(
    staging_fd: int,
    wid: str,
    upload_id: str,
    key: ApiKeyRecord,
) -> tuple[int, dict[str, tuple[int, str]], str, str]:
    if not _UPLOAD_ID_RE.match(upload_id):
        raise GatewayError(400, "invalid_upload_id", "上传会话 ID 无效")
    stage_name = f"{wid}.{upload_id}"
    try:
        stage_fd = os.open(stage_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=staging_fd)
    except FileNotFoundError as exc:
        raise GatewayError(409, "upload_not_found", "上传会话不存在或已清理") from exc
    except OSError as exc:
        raise GatewayError(409, "workspace_corrupt", "上传暂存目录异常") from exc
    try:
        try:
            fd = os.open("upload.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=stage_fd)
        except OSError as exc:
            raise GatewayError(409, "upload_not_found", "上传元数据缺失") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > UPLOAD_META_MAX_BYTES:
                raise GatewayError(409, "workspace_corrupt", "上传元数据异常")
            raw = _read_fd(fd, UPLOAD_META_MAX_BYTES)
        finally:
            os.close(fd)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GatewayError(409, "workspace_corrupt", "上传元数据无法解析") from exc
        if not isinstance(data, dict):
            raise GatewayError(409, "workspace_corrupt", "上传元数据格式异常")
        if (
            data.get("upload_id") != upload_id
            or data.get("workspace_id") != wid
            or str(data.get("owner_key_id")) != str(key.id)
        ):
            raise GatewayError(409, "workspace_corrupt", "上传元数据归属异常")
        files = data.get("files")
        digest = data.get("digest")
        if not isinstance(files, list) or not isinstance(digest, str):
            raise GatewayError(409, "workspace_corrupt", "上传元数据格式异常")
        entries, _ = _normalize_entry_specs(files, corrupt=True)
        if _manifest_digest(entries) != digest:
            raise GatewayError(409, "workspace_corrupt", "上传元数据摘要异常")
        return stage_fd, entries, digest, stage_name
    except Exception:
        os.close(stage_fd)
        raise


def _abort_upload(staging_fd: int, wid: str, upload_id: str) -> bool:
    if not _UPLOAD_ID_RE.match(upload_id):
        return False
    stage_name = f"{wid}.{upload_id}"
    try:
        os.lstat(stage_name, dir_fd=staging_fd)
    except FileNotFoundError:
        return False
    _remove_entry_at(staging_fd, stage_name)
    return True


_STORE_INIT_LOCK = threading.Lock()


def _session_store(request: Request) -> tuple[threading.Lock, dict[str, dict[str, Any]]]:
    state = request.app.state
    lock = getattr(state, "agy_download_lock", None)
    sessions = getattr(state, "agy_download_sessions", None)
    if lock is None or sessions is None:
        with _STORE_INIT_LOCK:
            lock = getattr(state, "agy_download_lock", None)
            sessions = getattr(state, "agy_download_sessions", None)
            if lock is None or sessions is None:
                lock = threading.Lock()
                sessions = {}
                state.agy_download_lock = lock
                state.agy_download_sessions = sessions
    return lock, sessions


def _prune_sessions_locked(sessions: dict[str, dict[str, Any]], now: float) -> None:
    expired = [
        sid for sid, session in sessions.items()
        if now - session.get("last_access", session.get("created", 0.0)) > DOWNLOAD_SESSION_TTL
    ]
    for sid in expired:
        sessions.pop(sid, None)


def _get_download_session(
    request: Request,
    key: ApiKeyRecord,
    wid: str,
    session_id: str,
) -> dict[str, Any]:
    if not _SESSION_ID_RE.match(session_id):
        raise GatewayError(404, "download_session_not_found", "下载会话不存在或已过期")
    lock, sessions = _session_store(request)
    now = time.monotonic()
    with lock:
        _prune_sessions_locked(sessions, now)
        session = sessions.get(session_id)
        if (
            session is None
            or session.get("workspace_id") != wid
            or str(session.get("owner_key_id")) != str(key.id)
        ):
            raise GatewayError(404, "download_session_not_found", "下载会话不存在或已过期")
        session["last_access"] = now
        return session


def _purge_workspace_sessions(request: Request, wid: str) -> None:
    lock, sessions = _session_store(request)
    with lock:
        for sid in [sid for sid, session in sessions.items() if session.get("workspace_id") == wid]:
            sessions.pop(sid, None)


def _manifest_page(entries: dict[str, tuple[int, str]], page: int) -> tuple[list[dict[str, Any]], int | None]:
    if page < 0:
        raise GatewayError(400, "invalid_page", "分页参数无效")
    paths = sorted(entries)
    start = page * MANIFEST_PAGE_SIZE
    end = start + MANIFEST_PAGE_SIZE
    files = [
        {"path": path, "size": entries[path][0], "sha256": entries[path][1]}
        for path in paths[start:end]
    ]
    next_page = page + 1 if end < len(paths) else None
    return files, next_page


@router.post("")
def create_workspace(
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    with _locked_root(request) as (_root_path, root_fd):
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            active = sum(1 for name in os.listdir(meta_fd) if name.endswith(".json"))
            if active >= MAX_WORKSPACES:
                raise GatewayError(409, "workspace_limit_reached", f"工作区数量已达上限 {MAX_WORKSPACES}")
            wid = uuid.uuid4().hex
            root_gid = os.fstat(root_fd).st_gid
            _write_meta(meta_fd, wid, key)
            try:
                os.mkdir(wid, 0o2710, dir_fd=root_fd)
                wid_fd = os.open(wid, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
                try:
                    _set_owner_mode(wid_fd, root_gid, 0o2710)
                finally:
                    os.close(wid_fd)
            except OSError as exc:
                _remove_entry_at(root_fd, wid)
                try:
                    os.unlink(_meta_file_name(wid), dir_fd=meta_fd)
                except OSError:
                    pass
                raise GatewayError(503, "agy_workspace_root_unavailable", f"无法创建工作区: {exc}") from exc
        finally:
            os.close(meta_fd)
    return {"workspace_id": wid}


@router.post("/{workspace_id}/sync")
def sync_workspace(
    workspace_id: str,
    body: _SyncBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    decoded = _decode_sync_files(body)
    with _locked_workspace(request, workspace_id, key) as (root_path, root_fd):
        if _load_manifest(root_fd, workspace_id) is not None:
            raise GatewayError(409, "workspace_already_synced", "工作区快照已存在，禁止覆盖")
        if not _workspace_empty_or_missing(root_fd, workspace_id):
            raise GatewayError(409, "workspace_already_synced", "工作区快照已存在，禁止覆盖")
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            staging_fd = _open_staging_dir(meta_fd)
        finally:
            os.close(meta_fd)
        stage_name = f"{workspace_id}.{uuid.uuid4().hex}"
        stage_built = False
        try:
            _remove_staging_for_wid(staging_fd, workspace_id)
            digest = _build_stage(staging_fd, stage_name, decoded)
            stage_built = True
            os.rename(stage_name, workspace_id, src_dir_fd=staging_fd, dst_dir_fd=root_fd)
            stage_built = False
        finally:
            if stage_built:
                _remove_entry_at(staging_fd, stage_name)
            os.close(staging_fd)
    cwd = str(root_path / workspace_id / "work")
    return {
        "workspace_id": workspace_id,
        "cwd": cwd,
        "digest": digest,
        "files": len(decoded),
    }


@router.post("/{workspace_id}/sync/init")
def sync_init(
    workspace_id: str,
    body: _SyncInitBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    entries, total = _normalize_entry_specs(body.files)
    claimed_digest = _check_digest_string(body.digest)
    digest = _manifest_digest(entries)
    if claimed_digest != digest:
        raise GatewayError(409, "digest_mismatch", "文件清单摘要不一致")
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        if _load_manifest(root_fd, workspace_id) is not None:
            raise GatewayError(409, "workspace_already_synced", "工作区快照已存在，禁止覆盖")
        if not _workspace_empty_or_missing(root_fd, workspace_id):
            raise GatewayError(409, "workspace_already_synced", "工作区快照已存在，禁止覆盖")
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            staging_fd = _open_staging_dir(meta_fd)
        finally:
            os.close(meta_fd)
        upload_id = uuid.uuid4().hex
        stage_name = f"{workspace_id}.{upload_id}"
        try:
            _remove_staging_for_wid(staging_fd, workspace_id)
            os.mkdir(stage_name, 0o700, dir_fd=staging_fd)
            stage_fd = os.open(stage_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=staging_fd)
            try:
                _set_owner_mode(stage_fd, os.fstat(staging_fd).st_gid, 0o700)
                work_fd = _open_or_create_subdir(stage_fd, "work", 0o700)
                try:
                    for path in sorted(entries):
                        _write_rel_file(work_fd, path, b"", 0o600, 0o700)
                finally:
                    os.close(work_fd)
                upload_meta = {
                    "upload_id": upload_id,
                    "workspace_id": workspace_id,
                    "owner_key_id": str(key.id),
                    "digest": digest,
                    "files": [
                        {"path": path, "size": entries[path][0], "sha256": entries[path][1]}
                        for path in sorted(entries)
                    ],
                }
                payload = json.dumps(upload_meta, ensure_ascii=False).encode("utf-8")
                _write_file_at(stage_fd, "upload.json", payload, 0o600)
            finally:
                os.close(stage_fd)
        except Exception:
            _remove_entry_at(staging_fd, stage_name)
            os.close(staging_fd)
            raise
        os.close(staging_fd)
    return {
        "workspace_id": workspace_id,
        "upload_id": upload_id,
        "digest": digest,
        "files": len(entries),
        "total_bytes": total,
        "chunk_bytes": MAX_CHUNK_BYTES,
    }


@router.post("/{workspace_id}/sync/chunk")
def sync_chunk(
    workspace_id: str,
    body: _SyncChunkBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    parse_error: GatewayError | None = None
    path = ""
    try:
        path = _validate_rel_path(body.path)
    except GatewayError as exc:
        parse_error = exc
    if parse_error is None and (
        not isinstance(body.offset, int) or isinstance(body.offset, bool) or body.offset < 0
    ):
        parse_error = GatewayError(400, "invalid_offset", "分块偏移无效")
    raw = b""
    if parse_error is None:
        if len(body.data) > _MAX_CHUNK_B64_CHARS:
            parse_error = GatewayError(413, "payload_too_large", "分块超出大小限制")
        else:
            try:
                raw = base64.b64decode(body.data.encode("ascii"), validate=True)
            except (binascii.Error, UnicodeEncodeError, ValueError):
                parse_error = GatewayError(400, "invalid_base64", "分块 base64 无效")
            else:
                if not raw:
                    parse_error = GatewayError(400, "invalid_chunk", "分块不能为空")
                elif len(raw) > MAX_CHUNK_BYTES:
                    parse_error = GatewayError(413, "payload_too_large", "分块超出大小限制")
                elif not _HEX64_RE.match(body.sha256) or hashlib.sha256(raw).hexdigest() != body.sha256:
                    parse_error = GatewayError(409, "chunk_digest_mismatch", "分块摘要不一致")
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            staging_fd = _open_staging_dir(meta_fd)
        finally:
            os.close(meta_fd)
        try:
            if parse_error is not None:
                _abort_upload(staging_fd, workspace_id, body.upload_id)
                raise parse_error
            try:
                stage_fd, entries, _digest, _stage_name = _load_upload(staging_fd, workspace_id, body.upload_id, key)
            except Exception:
                _abort_upload(staging_fd, workspace_id, body.upload_id)
                raise
            try:
                if path not in entries:
                    _abort_upload(staging_fd, workspace_id, body.upload_id)
                    raise GatewayError(404, "file_not_found", f"上传清单不包含文件: {path}")
                expected_size, expected_sha = entries[path]
                work_fd = _open_workspace_dir(stage_fd, ".", "work")
                try:
                    fd, st = _open_rel_file(work_fd, path, os.O_RDWR)
                    try:
                        current = st.st_size
                        if body.offset > expected_size or body.offset > current:
                            _abort_upload(staging_fd, workspace_id, body.upload_id)
                            raise GatewayError(409, "chunk_offset_mismatch", "分块偏移与已上传内容不连续")
                        if body.offset == current:
                            if current + len(raw) > expected_size:
                                _abort_upload(staging_fd, workspace_id, body.upload_id)
                                raise GatewayError(409, "chunk_size_mismatch", "分块超出声明文件大小")
                            os.lseek(fd, 0, os.SEEK_END)
                            _write_all(fd, raw)
                            new_offset = current + len(raw)
                            if new_offset == expected_size and not _verify_file_fd(fd, expected_size, expected_sha):
                                _abort_upload(staging_fd, workspace_id, body.upload_id)
                                raise GatewayError(409, "digest_mismatch", f"上传文件摘要不一致: {path}")
                        else:
                            if body.offset + len(raw) > current:
                                _abort_upload(staging_fd, workspace_id, body.upload_id)
                                raise GatewayError(409, "chunk_offset_mismatch", "分块与已上传内容重叠")
                            existing = os.pread(fd, len(raw), body.offset)
                            if existing != raw:
                                _abort_upload(staging_fd, workspace_id, body.upload_id)
                                raise GatewayError(409, "chunk_offset_mismatch", "分块重试内容不一致")
                            new_offset = current
                    finally:
                        os.close(fd)
                finally:
                    os.close(work_fd)
            except Exception:
                _abort_upload(staging_fd, workspace_id, body.upload_id)
                raise
            finally:
                os.close(stage_fd)
        finally:
            os.close(staging_fd)
    return {
        "workspace_id": workspace_id,
        "upload_id": body.upload_id,
        "path": path,
        "offset": new_offset,
        "size": expected_size,
        "complete": new_offset == expected_size,
    }


@router.post("/{workspace_id}/sync/commit")
def sync_commit(
    workspace_id: str,
    body: _SyncCommitBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    claimed_digest = _check_digest_string(body.digest)
    with _locked_workspace(request, workspace_id, key) as (root_path, root_fd):
        if _load_manifest(root_fd, workspace_id) is not None:
            raise GatewayError(409, "workspace_already_synced", "工作区快照已存在，禁止覆盖")
        if not _workspace_empty_or_missing(root_fd, workspace_id):
            raise GatewayError(409, "workspace_already_synced", "工作区快照已存在，禁止覆盖")
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            staging_fd = _open_staging_dir(meta_fd)
        finally:
            os.close(meta_fd)
        stage_fd = -1
        stage_name = f"{workspace_id}.{body.upload_id}"
        published = False
        try:
            stage_fd, entries, digest, stage_name = _load_upload(staging_fd, workspace_id, body.upload_id, key)
            if claimed_digest != digest:
                raise GatewayError(409, "digest_mismatch", "提交摘要与上传清单不一致")
            work_fd = _open_workspace_dir(stage_fd, ".", "work")
            try:
                for path in sorted(entries):
                    expected_size, expected_sha = entries[path]
                    fd, st = _open_rel_file(work_fd, path)
                    try:
                        if st.st_size != expected_size or not _verify_file_fd(fd, expected_size, expected_sha):
                            raise GatewayError(409, "digest_mismatch", f"上传文件校验失败: {path}")
                    finally:
                        os.close(fd)
                baseline_fd = _open_or_create_subdir(stage_fd, "baseline", 0o700)
                try:
                    for path in sorted(entries):
                        expected_size, expected_sha = entries[path]
                        _copy_to_baseline(work_fd, baseline_fd, path, expected_size, expected_sha)
                    _chmod_tree(baseline_fd, 0o700, 0o600)
                finally:
                    os.close(baseline_fd)
                _write_file_at(stage_fd, "manifest.json", _manifest_bytes(entries, digest), 0o600)
                try:
                    os.unlink("upload.json", dir_fd=stage_fd)
                except FileNotFoundError:
                    pass
                gid = os.fstat(stage_fd).st_gid
                _set_owner_mode(work_fd, gid, 0o2770)
                _chmod_tree(work_fd, 0o2770, 0o660)
            finally:
                os.close(work_fd)
            _set_owner_mode(stage_fd, os.fstat(staging_fd).st_gid, 0o2710)
            os.close(stage_fd)
            stage_fd = -1
            os.rename(stage_name, workspace_id, src_dir_fd=staging_fd, dst_dir_fd=root_fd)
            published = True
        finally:
            if stage_fd >= 0:
                os.close(stage_fd)
            if not published:
                _abort_upload(staging_fd, workspace_id, body.upload_id)
            os.close(staging_fd)
    cwd = str(root_path / workspace_id / "work")
    return {
        "workspace_id": workspace_id,
        "cwd": cwd,
        "digest": digest,
        "files": len(entries),
    }


@router.post("/{workspace_id}/sync/abort")
def sync_abort(
    workspace_id: str,
    body: _SyncAbortBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    if not _UPLOAD_ID_RE.match(body.upload_id):
        raise GatewayError(400, "invalid_upload_id", "上传会话 ID 无效")
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            staging_fd = _open_staging_dir(meta_fd)
        finally:
            os.close(meta_fd)
        try:
            removed = _abort_upload(staging_fd, workspace_id, body.upload_id)
        finally:
            os.close(staging_fd)
    return {"workspace_id": workspace_id, "upload_id": body.upload_id, "removed": removed}


@router.get("/{workspace_id}/diff")
def diff_workspace(
    workspace_id: str,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        manifest = _load_manifest(root_fd, workspace_id)
        if manifest is None:
            current = _current_state(root_fd, workspace_id, None)
            return {
                "workspace_id": workspace_id,
                "synced": False,
                "baseline_digest": None,
                "digest": current["digest"],
                "added": [],
                "modified": [],
                "deleted": [],
            }
        current = _current_state(root_fd, workspace_id, manifest)
        baseline_entries: dict[str, tuple[int, str]] = manifest["entries"]
        current_entries: dict[str, tuple[int, str]] = current["entries"]
        added = [
            {"path": path, "size": current_entries[path][0]}
            for path in sorted(current_entries)
            if path not in baseline_entries
        ]
        deleted = [
            {"path": path, "size": baseline_entries[path][0]}
            for path in sorted(baseline_entries)
            if path not in current_entries
        ]
        modified_paths = [
            path
            for path in sorted(baseline_entries)
            if path in current_entries and baseline_entries[path][1] != current_entries[path][1]
        ]
        modified: list[dict[str, Any]] = []
        budget = MAX_DIFF_TOTAL_CHARS
        baseline_fd = _open_workspace_dir(root_fd, workspace_id, "baseline")
        work_fd = _open_workspace_dir(root_fd, workspace_id, "work")
        try:
            for path in modified_paths:
                old_size = baseline_entries[path][0]
                new_size = current_entries[path][0]
                if old_size > MAX_DIFF_FILE_BYTES or new_size > MAX_DIFF_FILE_BYTES:
                    text = f"[text diff skipped for large file ({old_size} -> {new_size} bytes)]"
                    if len(text) > min(MAX_DIFF_FILE_CHARS, max(budget, 0)):
                        text = text[: max(budget, 0)]
                else:
                    old_data = _read_verified(baseline_fd, path, baseline_entries[path])
                    new_data = _read_verified(work_fd, path, current_entries[path])
                    text = _diff_text(path, old_data, new_data, budget)
                budget -= len(text)
                modified.append(
                    {
                        "path": path,
                        "old_size": old_size,
                        "new_size": new_size,
                        "diff": text,
                    }
                )
        finally:
            os.close(baseline_fd)
            os.close(work_fd)
        return {
            "workspace_id": workspace_id,
            "synced": True,
            "baseline_digest": manifest["digest"],
            "digest": current["digest"],
            "added": added,
            "modified": modified,
            "deleted": deleted,
        }


@router.post("/{workspace_id}/download")
def download_workspace(
    workspace_id: str,
    body: _DownloadBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        manifest = _load_manifest(root_fd, workspace_id)
        current = _current_state(root_fd, workspace_id, manifest)
        if body.digest != current["digest"]:
            raise GatewayError(409, "digest_mismatch", "当前快照 digest 与复核值不一致，请重新 diff")
        total = sum(entry[0] for entry in current["entries"].values())
        if total > MAX_DECODED_BYTES or len(current["entries"]) > MAX_FILES:
            raise GatewayError(413, "payload_too_large", "快照过大，请使用分块下载")
        files: list[dict[str, str]] = []
        if manifest is not None:
            work_fd = _open_workspace_dir(root_fd, workspace_id, "work")
            try:
                for path in sorted(current["entries"]):
                    data = _read_verified(work_fd, path, current["entries"][path])
                    files.append({"path": path, "data": base64.b64encode(data).decode("ascii")})
            finally:
                os.close(work_fd)
        return {
            "workspace_id": workspace_id,
            "digest": current["digest"],
            "files": files,
        }


@router.post("/{workspace_id}/download/init")
def download_init(
    workspace_id: str,
    body: _DownloadInitBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    requested_digest = _check_digest_string(body.digest)
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        manifest = _load_manifest(root_fd, workspace_id)
        current = _current_state(root_fd, workspace_id, manifest)
        if requested_digest != current["digest"]:
            raise GatewayError(409, "digest_mismatch", "当前快照 digest 与复核值不一致，请重新 diff")
        entries: dict[str, tuple[int, str]] = current["entries"]
        total_bytes = sum(entry[0] for entry in entries.values())
        session_id = uuid.uuid4().hex
        now = time.monotonic()
        lock, sessions = _session_store(request)
        with lock:
            _prune_sessions_locked(sessions, now)
            own = [
                sid for sid, session in sessions.items()
                if session.get("workspace_id") == workspace_id
                and str(session.get("owner_key_id")) == str(key.id)
            ]
            own.sort(key=lambda sid: sessions[sid].get("last_access", sessions[sid].get("created", 0.0)))
            while len(own) >= MAX_DOWNLOAD_SESSIONS_PER_WORKSPACE:
                sessions.pop(own.pop(0), None)
            while len(sessions) >= MAX_DOWNLOAD_SESSIONS:
                oldest = min(
                    sessions,
                    key=lambda sid: sessions[sid].get("last_access", sessions[sid].get("created", 0.0)),
                )
                sessions.pop(oldest, None)
            sessions[session_id] = {
                "workspace_id": workspace_id,
                "owner_key_id": str(key.id),
                "digest": current["digest"],
                "entries": dict(entries),
                "total_bytes": total_bytes,
                "total_files": len(entries),
                "created": now,
                "last_access": now,
            }
        files, next_page = _manifest_page(entries, 0)
    return {
        "workspace_id": workspace_id,
        "session_id": session_id,
        "digest": current["digest"],
        "total_bytes": total_bytes,
        "total_files": len(entries),
        "page": 0,
        "next_page": next_page,
        "files": files,
    }


@router.post("/{workspace_id}/download/manifest")
def download_manifest(
    workspace_id: str,
    body: _DownloadManifestBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    if not isinstance(body.page, int) or isinstance(body.page, bool) or body.page < 0:
        raise GatewayError(400, "invalid_page", "分页参数无效")
    with _locked_workspace(request, workspace_id, key):
        session = _get_download_session(request, key, workspace_id, body.session_id)
        files, next_page = _manifest_page(session["entries"], body.page)
    return {
        "workspace_id": workspace_id,
        "session_id": body.session_id,
        "digest": session["digest"],
        "page": body.page,
        "next_page": next_page,
        "files": files,
    }


@router.post("/{workspace_id}/download/chunk")
def download_chunk(
    workspace_id: str,
    body: _DownloadChunkBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    path = _validate_rel_path(body.path)
    if not isinstance(body.offset, int) or isinstance(body.offset, bool) or body.offset < 0:
        raise GatewayError(400, "invalid_offset", "分块偏移无效")
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        session = _get_download_session(request, key, workspace_id, body.session_id)
        entry = session["entries"].get(path)
        if entry is None:
            raise GatewayError(404, "file_not_found", f"快照不包含文件: {path}")
        size, sha = entry
        if body.offset > size:
            raise GatewayError(400, "invalid_offset", "分块偏移超出文件大小")
        if body.offset == size:
            data = b""
        else:
            work_fd = _open_workspace_dir(root_fd, workspace_id, "work")
            try:
                fd, st = _open_rel_file(work_fd, path)
                try:
                    if st.st_size != size:
                        raise GatewayError(409, "workspace_changed", f"工作区文件在扫描后发生变化: {path}")
                    want = min(IO_CHUNK_BYTES, size - body.offset)
                    data = os.pread(fd, want, body.offset)
                    if len(data) != want:
                        raise GatewayError(409, "workspace_changed", f"工作区文件在扫描后发生变化: {path}")
                finally:
                    os.close(fd)
            finally:
                os.close(work_fd)
    next_offset = body.offset + len(data)
    return {
        "workspace_id": workspace_id,
        "session_id": body.session_id,
        "path": path,
        "size": size,
        "sha256": sha,
        "offset": body.offset,
        "data": base64.b64encode(data).decode("ascii"),
        "next_offset": next_offset,
        "eof": next_offset == size,
    }


@router.post("/{workspace_id}/download/finish")
def download_finish(
    workspace_id: str,
    body: _DownloadFinishBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    if not _SESSION_ID_RE.match(body.session_id):
        raise GatewayError(404, "download_session_not_found", "下载会话不存在或已过期")
    with _locked_workspace(request, workspace_id, key):
        lock, sessions = _session_store(request)
        removed = False
        with lock:
            session = sessions.get(body.session_id)
            if (
                session is not None
                and session.get("workspace_id") == workspace_id
                and str(session.get("owner_key_id")) == str(key.id)
            ):
                sessions.pop(body.session_id, None)
                removed = True
    return {
        "workspace_id": workspace_id,
        "session_id": body.session_id,
        "removed": removed,
    }


@router.post("/{workspace_id}/cleanup")
def cleanup_workspace(
    workspace_id: str,
    body: _CleanupBody,
    request: Request,
    key: ApiKeyRecord = Depends(require_scope("agy")),
) -> dict[str, Any]:
    if not body.confirm:
        raise GatewayError(409, "confirmation_required", "需要 confirm=true 确认任务已结束")
    with _locked_workspace(request, workspace_id, key) as (_root_path, root_fd):
        manifest = _load_manifest(root_fd, workspace_id)
        current = _current_state(root_fd, workspace_id, manifest)
        if body.digest != current["digest"]:
            raise GatewayError(409, "digest_mismatch", "当前快照 digest 与复核值不一致，请重新 diff")
        _remove_entry_at(root_fd, workspace_id)
        meta_fd = _ensure_meta_dir(root_fd)
        try:
            try:
                staging_fd = _open_staging_dir(meta_fd)
            except GatewayError:
                staging_fd = -1
            if staging_fd >= 0:
                try:
                    _remove_staging_for_wid(staging_fd, workspace_id)
                finally:
                    os.close(staging_fd)
            try:
                os.unlink(_meta_file_name(workspace_id), dir_fd=meta_fd)
            except FileNotFoundError:
                pass
            _unlink_workspace_lock(meta_fd, key, workspace_id)
        finally:
            os.close(meta_fd)
        _purge_workspace_sessions(request, workspace_id)
    return {
        "workspace_id": workspace_id,
        "removed": True,
        "digest": current["digest"],
    }
