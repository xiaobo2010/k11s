#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, parse_qs, urlsplit

LOG = logging.getLogger("k11s-drive-gateway")
REMOTE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
DEFAULT_MAX_FILE_BYTES = 256 * 1024 * 1024
DEFAULT_RCLONE_TIMEOUT = 300
MAX_TOKEN_BYTES = 4096
LIST_FIELDS = ("Path", "Name", "Size", "MimeType", "ModTime", "IsDir")


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DriveConfig:
    bind: str = "127.0.0.1"
    port: int = 8788
    rclone_bin: str = "rclone"
    rclone_config: str = "/etc/k11s-drive/rclone.conf"
    remote_root: str = "gdrive:"
    token_file: str = "/etc/k11s-drive/token"
    staging_dir: str = "/var/lib/k11s-drive/staging"
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    rclone_timeout: int = DEFAULT_RCLONE_TIMEOUT

    def __post_init__(self) -> None:
        if not (1 <= self.port <= 65535):
            raise ValueError("K11S_DRIVE_PORT 必须在 1 到 65535 之间")
        if not self.bind.strip():
            raise ValueError("K11S_DRIVE_BIND 不能为空")
        if self.max_file_bytes <= 0:
            raise ValueError("K11S_DRIVE_MAX_FILE_BYTES 必须大于 0")
        if self.rclone_timeout <= 0:
            raise ValueError("K11S_DRIVE_RCLONE_TIMEOUT 必须大于 0")
        remote_name, sep, remote_sub = self.remote_root.partition(":")
        if not sep or not REMOTE_NAME_RE.match(remote_name):
            raise ValueError("K11S_DRIVE_REMOTE_ROOT 必须形如 gdrive: 或 gdrive:k11s-files")
        validate_rel_path(remote_sub, allow_root=True)
        if remote_sub and validate_rel_path(remote_sub, allow_root=True) == "":
            raise ValueError("K11S_DRIVE_REMOTE_ROOT 路径无效")

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "DriveConfig":
        source = os.environ if env is None else env
        try:
            port = int(source.get("K11S_DRIVE_PORT", "8788"))
            max_file_bytes = int(
                source.get("K11S_DRIVE_MAX_FILE_BYTES", str(DEFAULT_MAX_FILE_BYTES))
            )
            timeout = int(
                source.get("K11S_DRIVE_RCLONE_TIMEOUT", str(DEFAULT_RCLONE_TIMEOUT))
            )
        except ValueError as exc:
            raise ValueError("Drive 网关的数字配置无效") from exc
        return cls(
            bind=source.get("K11S_DRIVE_BIND", "127.0.0.1"),
            port=port,
            rclone_bin=source.get("K11S_DRIVE_RCLONE_BIN", "rclone"),
            rclone_config=source.get(
                "K11S_DRIVE_RCLONE_CONFIG", "/etc/k11s-drive/rclone.conf"
            ),
            remote_root=source.get("K11S_DRIVE_REMOTE_ROOT", "gdrive:"),
            token_file=source.get("K11S_DRIVE_TOKEN_FILE", "/etc/k11s-drive/token"),
            staging_dir=source.get(
                "K11S_DRIVE_STAGING_DIR", "/var/lib/k11s-drive/staging"
            ),
            max_file_bytes=max_file_bytes,
            rclone_timeout=timeout,
        )


def validate_rel_path(raw: Any, *, allow_root: bool = False) -> str:
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        raise GatewayError(400, "invalid_path", "path 必须是字符串")
    try:
        encoded = raw.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise GatewayError(400, "invalid_path", "path 不是有效的 UTF-8") from exc
    if len(encoded) > 1024:
        raise GatewayError(400, "invalid_path", "path 过长")
    if "\x00" in raw or "\\" in raw:
        raise GatewayError(400, "invalid_path", "path 包含非法字符")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise GatewayError(400, "invalid_path", "path 包含控制字符")
    if raw == "":
        if allow_root:
            return ""
        raise GatewayError(400, "path_required", "缺少 path 参数")
    if raw.startswith("/") or raw.endswith("/"):
        raise GatewayError(400, "invalid_path", "path 必须是相对路径")
    parts = raw.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise GatewayError(400, "invalid_path", "path 包含非法目录段")
        if len(part.encode("utf-8")) > 255:
            raise GatewayError(400, "invalid_path", "path 目录段过长")
    return "/".join(parts)


def _remote_target(cfg: DriveConfig, rel: str) -> str:
    if not rel:
        return cfg.remote_root
    if cfg.remote_root.endswith(":"):
        return f"{cfg.remote_root}{rel}"
    return f"{cfg.remote_root}/{rel}"


def _rclone_path(cfg: DriveConfig) -> str | None:
    if os.path.isabs(cfg.rclone_bin):
        return (
            cfg.rclone_bin
            if os.path.isfile(cfg.rclone_bin) and os.access(cfg.rclone_bin, os.X_OK)
            else None
        )
    return shutil.which(cfg.rclone_bin)


def _backend_ready(cfg: DriveConfig) -> bool:
    return (
        _rclone_path(cfg) is not None
        and os.path.isfile(cfg.rclone_config)
        and os.access(cfg.rclone_config, os.R_OK)
    )


def _token_ready(cfg: DriveConfig) -> bool:
    try:
        return bool(_load_token(cfg))
    except GatewayError:
        return False


def _is_configured(cfg: DriveConfig) -> bool:
    return _backend_ready(cfg) and _token_ready(cfg)


def _load_token(cfg: DriveConfig) -> str:
    try:
        st = os.stat(cfg.token_file)
        if not os.path.isfile(cfg.token_file):
            raise OSError("not a regular file")
        if st.st_size > MAX_TOKEN_BYTES:
            raise OSError("token file too large")
        token = Path(cfg.token_file).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise GatewayError(503, "drive_auth_not_configured", "Drive 网关未配置访问令牌")
    if not token:
        raise GatewayError(503, "drive_auth_not_configured", "Drive 网关未配置访问令牌")
    return token


def _require_backend(cfg: DriveConfig) -> None:
    if not _backend_ready(cfg):
        raise GatewayError(503, "drive_not_configured", "Drive 网关未配置 rclone")
    if _rclone_path(cfg) is None:
        raise GatewayError(503, "drive_not_configured", "rclone 可执行文件不可用")


def _rclone_env(cfg: DriveConfig) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(Path(cfg.staging_dir).parent),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def _rclone_command(cfg: DriveConfig, *args: str) -> list[str]:
    binary = _rclone_path(cfg)
    if binary is None:
        raise GatewayError(503, "drive_not_configured", "rclone 可执行文件不可用")
    return [binary, *args, "--config", cfg.rclone_config]


def _error_line(stdout: bytes, stderr: bytes) -> str:
    text = (stderr or stdout or b"").decode("utf-8", "replace").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return (lines[-1] if lines else "rclone 执行失败")[:300]


def _is_not_found(rc: int, stdout: bytes, stderr: bytes) -> bool:
    text = (stderr or stdout or b"").decode("utf-8", "replace").lower()
    return "not found" in text or "does not exist" in text or "directory not found" in text


def _run_rclone(cfg: DriveConfig, *args: str, timeout: int | None = None) -> subprocess.CompletedProcess[bytes]:
    _require_backend(cfg)
    try:
        return subprocess.run(
            _rclone_command(cfg, *args),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout or cfg.rclone_timeout,
            env=_rclone_env(cfg),
            check=False,
        )
    except FileNotFoundError as exc:
        raise GatewayError(503, "drive_not_configured", "rclone 可执行文件不可用") from exc
    except subprocess.TimeoutExpired as exc:
        raise GatewayError(504, "drive_timeout", "rclone 执行超时") from exc


def _raise_backend_error(result: subprocess.CompletedProcess[bytes], *, allow_missing: bool = False) -> None:
    if result.returncode == 0:
        return
    if allow_missing and _is_not_found(result.returncode, result.stdout, result.stderr):
        raise GatewayError(404, "drive_path_not_found", "路径不存在")
    LOG.warning("rclone exit=%s error=%s", result.returncode, _error_line(result.stdout, result.stderr))
    raise GatewayError(502, "drive_backend_error", "Google Drive 后端执行失败")


def _json_loads(data: bytes) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise GatewayError(502, "drive_backend_error", "Google Drive 返回了无法解析的数据") from exc


def list_entries(cfg: DriveConfig, rel: str) -> list[dict[str, Any]]:
    target = _remote_target(cfg, rel)
    result = _run_rclone(cfg, "lsjson", target)
    if result.returncode != 0:
        if rel == "" and _is_not_found(result.returncode, result.stdout, result.stderr):
            return []
        _raise_backend_error(result, allow_missing=True)
    data = _json_loads(result.stdout)
    if not isinstance(data, list):
        raise GatewayError(502, "drive_backend_error", "Google Drive 返回的列表格式异常")
    entries: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        entry = {key: item[key] for key in LIST_FIELDS if key in item}
        if "Path" not in entry and "Name" in entry:
            entry["Path"] = entry["Name"]
        entries.append(entry)
    entries.sort(key=lambda entry: (not bool(entry.get("IsDir")), str(entry.get("Path", "")).lower()))
    return entries


def stat_file(cfg: DriveConfig, rel: str) -> dict[str, Any]:
    target = _remote_target(cfg, rel)
    result = _run_rclone(cfg, "lsjson", target, "--stat")
    _raise_backend_error(result, allow_missing=True)
    data = _json_loads(result.stdout)
    if not isinstance(data, dict):
        raise GatewayError(502, "drive_backend_error", "Google Drive 返回的文件信息异常")
    if data.get("IsDir") is True:
        raise GatewayError(400, "path_is_directory", "该路径是目录")
    entry = {key: data[key] for key in LIST_FIELDS if key in data}
    if not isinstance(entry.get("Size"), int) or entry["Size"] < 0:
        entry["Size"] = 0
    return entry


def delete_file(cfg: DriveConfig, rel: str) -> None:
    target = _remote_target(cfg, rel)
    result = _run_rclone(cfg, "deletefile", target, "--drive-use-trash=true")
    _raise_backend_error(result, allow_missing=True)


class DriveServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], cfg: DriveConfig) -> None:
        super().__init__(address, DriveRequestHandler)
        self.cfg = cfg


class DriveRequestHandler(BaseHTTPRequestHandler):
    server_version = "k11s-drive-gateway/1"
    sys_version = ""
    protocol_version = "HTTP/1.0"

    @property
    def cfg(self) -> DriveConfig:
        return self.server.cfg  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, error: GatewayError) -> None:
        self._send_json(error.status, {"ok": False, "error": {"code": error.code, "message": error.message}})

    def _authorize(self) -> None:
        expected = _load_token(self.cfg)
        header = self.headers.get("Authorization", "")
        prefix = "Bearer "
        supplied = header[len(prefix):] if header.startswith(prefix) else ""
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            raise GatewayError(401, "unauthorized", "访问令牌无效")

    def _query(self) -> tuple[str, dict[str, list[str]]]:
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query, keep_blank_values=True)
        return parsed.path, query

    def _path_from_query(self, query: dict[str, list[str]], *, allow_root: bool) -> str:
        raw = query.get("path", [""])[0] if "path" in query else ""
        return validate_rel_path(raw, allow_root=allow_root)

    def _dispatch(self, method: str) -> None:
        try:
            path, query = self._query()
            if path == "/healthz":
                if method != "GET":
                    raise GatewayError(405, "method_not_allowed", "只支持 GET")
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "service": "k11s-drive-gateway",
                        "configured": _is_configured(self.cfg),
                    },
                )
                return
            if path == "/readyz":
                if method != "GET":
                    raise GatewayError(405, "method_not_allowed", "只支持 GET")
                configured = _is_configured(self.cfg)
                self._send_json(
                    200 if configured else 503,
                    {"ok": configured, "configured": configured},
                )
                return
            if path == "/v1/status":
                if method != "GET":
                    raise GatewayError(405, "method_not_allowed", "只支持 GET")
                self._authorize()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "service": "k11s-drive-gateway",
                        "configured": _is_configured(self.cfg),
                        "backend_configured": _backend_ready(self.cfg),
                        "max_file_bytes": self.cfg.max_file_bytes,
                        "rclone_timeout": self.cfg.rclone_timeout,
                    },
                )
                return
            if path == "/v1/list":
                if method != "GET":
                    raise GatewayError(405, "method_not_allowed", "只支持 GET")
                self._authorize()
                rel = self._path_from_query(query, allow_root=True)
                entries = list_entries(self.cfg, rel)
                self._send_json(200, {"ok": True, "path": rel, "entries": entries})
                return
            if path == "/v1/file":
                if method == "GET":
                    self._handle_download(query)
                    return
                if method == "PUT":
                    self._handle_upload(query)
                    return
                if method == "DELETE":
                    self._handle_delete(query)
                    return
                raise GatewayError(405, "method_not_allowed", "只支持 GET、PUT、DELETE")
            raise GatewayError(404, "not_found", "接口不存在")
        except GatewayError as exc:
            self._error(exc)
        except (BrokenPipeError, ConnectionResetError):
            LOG.info("client disconnected method=%s", method)
        except Exception:
            LOG.exception("unexpected gateway error method=%s", method)
            try:
                self._error(GatewayError(500, "internal_error", "内部错误"))
            except OSError:
                pass

    def _handle_download(self, query: dict[str, list[str]]) -> None:
        self._authorize()
        rel = self._path_from_query(query, allow_root=False)
        meta = stat_file(self.cfg, rel)
        size = int(meta.get("Size", 0))
        if size > self.cfg.max_file_bytes:
            raise GatewayError(413, "file_too_large", "文件超过配置的大小上限")
        _require_backend(self.cfg)
        binary = _rclone_path(self.cfg)
        if binary is None:
            raise GatewayError(503, "drive_not_configured", "rclone 可执行文件不可用")
        try:
            proc = subprocess.Popen(
                _rclone_command(self.cfg, "cat", _remote_target(self.cfg, rel)),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_rclone_env(self.cfg),
            )
        except FileNotFoundError as exc:
            raise GatewayError(503, "drive_not_configured", "rclone 可执行文件不可用") from exc
        assert proc.stdout is not None and proc.stderr is not None
        headers_sent = False
        try:
            self.send_response(200)
            self.send_header("Content-Type", str(meta.get("MimeType") or "application/octet-stream"))
            self.send_header("Content-Length", str(size))
            name = rel.rsplit("/", 1)[-1]
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(name))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            headers_sent = True
            sent = 0
            while sent < size:
                chunk = proc.stdout.read(min(65536, size - sent))
                if not chunk:
                    break
                self.wfile.write(chunk)
                sent += len(chunk)
            if sent == size:
                proc.stdout.close()
                try:
                    rc = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=5)
            else:
                LOG.warning("download size mismatch path=%s expected=%s sent=%s", rel, size, sent)
                proc.kill()
                rc = proc.wait(timeout=5)
                self.close_connection = True
            if rc != 0:
                LOG.warning("rclone cat exit=%s path=%s", rc, rel)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    LOG.warning("rclone process did not exit path=%s", rel)
        except Exception:
            self.close_connection = True
            LOG.exception("download failed path=%s headers_sent=%s", rel, headers_sent)
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            for stream in (proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()

    def _handle_upload(self, query: dict[str, list[str]]) -> None:
        self._authorize()
        rel = self._path_from_query(query, allow_root=False)
        _require_backend(self.cfg)
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise GatewayError(411, "length_required", "上传必须提供 Content-Length")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise GatewayError(400, "invalid_content_length", "Content-Length 无效") from exc
        if length < 0:
            raise GatewayError(400, "invalid_content_length", "Content-Length 无效")
        if length > self.cfg.max_file_bytes:
            raise GatewayError(413, "file_too_large", "文件超过配置的大小上限")
        staging = Path(self.cfg.staging_dir)
        try:
            staging.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix="upload-", dir=str(staging))
        except OSError as exc:
            raise GatewayError(503, "staging_unavailable", "上传暂存目录不可用") from exc
        temp_path = Path(temp_name)
        digest = hashlib.sha256()
        try:
            remaining = length
            with os.fdopen(fd, "wb") as handle:
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        raise GatewayError(400, "incomplete_body", "请求体长度不足")
                    handle.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
            result = _run_rclone(self.cfg, "copyto", str(temp_path), _remote_target(self.cfg, rel))
            _raise_backend_error(result)
        finally:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                LOG.warning("failed to remove staging file")
        self._send_json(
            201,
            {"ok": True, "path": rel, "size": length, "sha256": digest.hexdigest()},
        )

    def _handle_delete(self, query: dict[str, list[str]]) -> None:
        self._authorize()
        rel = self._path_from_query(query, allow_root=False)
        confirm = query.get("confirm", [""])[0].lower()
        if confirm not in ("true", "1"):
            raise GatewayError(400, "confirmation_required", "删除需要 confirm=true")
        delete_file(self.cfg, rel)
        self._send_json(200, {"ok": True, "path": rel, "trashed": True})

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")


def create_server(cfg: DriveConfig) -> DriveServer:
    return DriveServer((cfg.bind, cfg.port), cfg)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = DriveConfig.from_env()
    server = create_server(cfg)
    LOG.info("listening on %s:%s configured=%s", cfg.bind, cfg.port, _is_configured(cfg))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
