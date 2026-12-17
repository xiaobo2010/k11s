from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import stat
from pathlib import Path

from app.errors import GatewayError

KEY_PREFIX_TAG = "gpuk"


def generate_api_key() -> tuple[str, str, str]:
    prefix = secrets.token_hex(4)
    secret = secrets.token_hex(24)
    plaintext = f"{KEY_PREFIX_TAG}_{prefix}_{secret}"
    key_hash = hash_api_key(plaintext)
    return plaintext, prefix, key_hash


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def parse_api_key_token(token: str) -> tuple[str, str] | None:
    stripped = token.strip()
    parts = stripped.split("_", 2)
    if len(parts) != 3:
        return None
    tag, prefix, secret = parts
    if tag != KEY_PREFIX_TAG or not prefix or not secret:
        return None
    return prefix, stripped


def verify_api_key_hash(candidate_plaintext: str, stored_hash: str) -> bool:
    candidate_hash = hash_api_key(candidate_plaintext)
    return hmac.compare_digest(candidate_hash, stored_hash)


def sanitize_filename(name: str, default: str = "file") -> str:
    if not name:
        return default
    if (
        any(ord(ch) < 32 or ord(ch) == 127 for ch in name)
        or "/" in name
        or "\\" in name
    ):
        raise GatewayError(400, "invalid_request", "非法文件名")
    cleaned = Path(name).name.strip()
    if not cleaned or cleaned in (".", ".."):
        raise GatewayError(400, "invalid_request", "非法文件名")
    return cleaned


def safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise GatewayError(400, "invalid_request", "非法文件路径")
    if rel_path.startswith("/"):
        raise GatewayError(400, "invalid_request", "文件路径不允许绝对路径")

    parts = [p for p in rel_path.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        raise GatewayError(400, "invalid_request", "非法文件路径")

    base_resolved = base_dir.resolve()
    current = base_resolved
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise GatewayError(403, "forbidden", "禁止访问符号链接")

    resolved = current.resolve(strict=False)
    if not resolved.is_relative_to(base_resolved) or resolved == base_resolved:
        raise GatewayError(403, "forbidden", "路径越界")
    return resolved


def safe_rmtree_no_follow(target: Path, allowed_parent: Path) -> None:
    parent_resolved = allowed_parent.resolve()
    if target.is_symlink():
        raise GatewayError(403, "forbidden", "拒绝删除符号链接目录")
    target_resolved = target.resolve(strict=False)
    if not target_resolved.is_relative_to(parent_resolved) or target_resolved == parent_resolved:
        raise GatewayError(403, "forbidden", "拒绝删除越界路径")
    if not target.exists():
        return

    for root, dirs, files in os.walk(target_resolved, topdown=False, followlinks=False):
        root_path = Path(root)
        for name in files:
            p = root_path / name
            p.unlink(missing_ok=True)
        for name in dirs:
            p = root_path / name
            if p.is_symlink():
                p.unlink(missing_ok=True)
            else:
                p.rmdir()
    target_resolved.rmdir()


def write_secret_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(
        str(path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        stat.S_IRUSR | stat.S_IWUSR,
    )
    try:
        os.write(fd, content.encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(path, 0o600)
