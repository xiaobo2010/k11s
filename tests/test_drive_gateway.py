from __future__ import annotations

import dataclasses
import hashlib
import http.client
import json
import socket
import threading
import urllib.parse
from pathlib import Path

import pytest

from services.drive_gateway import DriveConfig, _remote_target, create_server

FAKE_RCLONE = r'''#!/usr/bin/env python3
import json
import pathlib
import shutil
import sys

args = sys.argv[1:]
cfg = None
if "--config" in args:
    i = args.index("--config")
    cfg = args[i + 1]
    del args[i:i + 2]
root = None
for line in open(cfg, encoding="utf-8"):
    if line.strip().startswith("root ="):
        root = line.split("=", 1)[1].strip()
if not root:
    print("missing root", file=sys.stderr)
    sys.exit(2)
root = pathlib.Path(root)
prefix = "gdrive:k11s-files"


def target_of(remote):
    if not remote.startswith(prefix):
        print("bad remote", file=sys.stderr)
        sys.exit(2)
    rel = remote[len(prefix):].lstrip("/")
    return root / rel if rel else root


def item(path):
    return {
        "Path": path.name,
        "Name": path.name,
        "Size": path.stat().st_size if path.is_file() else -1,
        "MimeType": "application/octet-stream" if path.is_file() else "inode/directory",
        "ModTime": "2026-01-01T00:00:00Z",
        "IsDir": path.is_dir(),
    }


cmd = args[0]
pos = [a for a in args[1:] if not a.startswith("-")]
try:
    if cmd == "lsjson":
        target = target_of(pos[0])
        if "--stat" in args:
            if not target.is_file():
                print("object not found", file=sys.stderr)
                sys.exit(3)
            print(json.dumps(item(target)))
        else:
            if not target.is_dir():
                print("directory not found", file=sys.stderr)
                sys.exit(3)
            print(json.dumps([item(child) for child in sorted(target.iterdir())]))
    elif cmd == "copyto":
        src = pathlib.Path(pos[0])
        dst = target_of(pos[1])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    elif cmd == "cat":
        target = target_of(pos[0])
        if not target.is_file():
            print("object not found", file=sys.stderr)
            sys.exit(3)
        sys.stdout.buffer.write(target.read_bytes())
    elif cmd == "deletefile":
        target = target_of(pos[0])
        if not target.is_file():
            print("object not found", file=sys.stderr)
            sys.exit(3)
        target.unlink()
    else:
        print("unsupported command", file=sys.stderr)
        sys.exit(2)
except OSError as exc:
    print(str(exc), file=sys.stderr)
    sys.exit(2)
'''


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class RunningGateway:
    def __init__(self, tmp_path: Path, **overrides):
        self.root = tmp_path / "drive"
        self.root.mkdir(exist_ok=True)
        self.conf = tmp_path / "rclone.conf"
        self.conf.write_text(f"[gdrive]\nroot = {self.root}\n", encoding="utf-8")
        self.fake = tmp_path / "rclone"
        self.fake.write_text(FAKE_RCLONE, encoding="utf-8")
        self.fake.chmod(0o755)
        self.token = "test-token"
        self.token_file = tmp_path / "token"
        self.token_file.write_text(self.token + "\n", encoding="utf-8")
        values = {
            "bind": "127.0.0.1",
            "port": _free_port(),
            "rclone_bin": str(self.fake),
            "rclone_config": str(self.conf),
            "remote_root": "gdrive:k11s-files",
            "token_file": str(self.token_file),
            "staging_dir": str(tmp_path / "staging"),
            "max_file_bytes": 128,
            "rclone_timeout": 10,
        }
        values.update(overrides)
        self.cfg = DriveConfig(**values)
        self.server = create_server(self.cfg)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return self.server.server_address[1]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def request(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        result = (resp.status, {k.lower(): v for k, v in resp.getheaders()}, data)
        conn.close()
        return result

    def json(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
        status, response_headers, data = self.request(method, path, body=body, headers=headers)
        return status, response_headers, json.loads(data)


def auth(token: str = "test-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def qs(path: str | None) -> str:
    return urllib.parse.urlencode({"path": path}) if path is not None else ""


@pytest.fixture
def gateway(tmp_path: Path):
    item = RunningGateway(tmp_path)
    try:
        yield item
    finally:
        item.close()


def test_health_auth_and_status(tmp_path: Path):
    gw = RunningGateway(tmp_path)
    try:
        status, _, body = gw.json("GET", "/healthz")
        assert status == 200 and body["configured"] is True
        status, _, body = gw.json("GET", "/v1/status")
        assert status == 401 and body["error"]["code"] == "unauthorized"
        status, _, body = gw.json("GET", "/v1/status", headers=auth("wrong"))
        assert status == 401
        status, _, body = gw.json("GET", "/v1/status", headers=auth())
        assert status == 200 and body["backend_configured"] is True
        assert body["max_file_bytes"] == 128
        status, _, body = gw.json("GET", "/readyz")
        assert status == 200 and body["configured"] is True
    finally:
        gw.close()


def test_upload_list_download_delete(gateway: RunningGateway):
    payload = b"hello drive gateway"
    status, _, body = gateway.json("PUT", "/v1/file?" + qs("docs/readme.txt"), body=payload, headers=auth())
    assert status == 201
    assert body == {"ok": True, "path": "docs/readme.txt", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

    status, _, body = gateway.json("GET", "/v1/list", headers=auth())
    assert status == 200
    assert [entry["Path"] for entry in body["entries"]] == ["docs"]
    assert body["entries"][0]["IsDir"] is True

    status, _, body = gateway.json("GET", "/v1/list?" + qs("docs"), headers=auth())
    assert status == 200
    assert [entry["Name"] for entry in body["entries"]] == ["readme.txt"]

    status, headers, data = gateway.request("GET", "/v1/file?" + qs("docs/readme.txt"), headers=auth())
    assert status == 200
    assert data == payload
    assert headers["content-length"] == str(len(payload))

    status, _, body = gateway.json("DELETE", "/v1/file?" + qs("docs/readme.txt"), headers=auth())
    assert status == 400 and body["error"]["code"] == "confirmation_required"
    status, _, body = gateway.json("DELETE", "/v1/file?" + qs("docs/readme.txt") + "&confirm=true", headers=auth())
    assert status == 200 and body["trashed"] is True
    status, _, body = gateway.json("GET", "/v1/file?" + qs("docs/readme.txt"), headers=auth())
    assert status == 404 and body["error"]["code"] == "drive_path_not_found"
    status, _, body = gateway.json("GET", "/v1/list?" + qs("docs"), headers=auth())
    assert status == 200 and body["entries"] == []


def test_nested_path_and_root_missing(gateway: RunningGateway):
    status, _, body = gateway.json("GET", "/v1/list", headers=auth())
    assert status == 200 and body["entries"] == []
    payload = b"\x00\x01nested"
    status, _, _ = gateway.json("PUT", "/v1/file?" + qs("a/b/c.bin"), body=payload, headers=auth())
    assert status == 201
    status, _, data = gateway.request("GET", "/v1/file?" + qs("a/b/c.bin"), headers=auth())
    assert status == 200 and data == payload


@pytest.mark.parametrize(
    "path",
    ["../secret", "/etc/passwd", "a/../../x", "a//b", "a/./b", "a\\b", "a/\x00b", "x" * 256],
)
def test_rejects_invalid_paths(gateway: RunningGateway, path: str):
    status, _, body = gateway.json("GET", "/v1/file?" + qs(path), headers=auth())
    assert status == 400
    assert body["error"]["code"] == "invalid_path"


def test_missing_path_and_unknown_route(gateway: RunningGateway):
    status, _, body = gateway.json("GET", "/v1/file", headers=auth())
    assert status == 400 and body["error"]["code"] == "path_required"
    status, _, body = gateway.json("GET", "/v1/nope", headers=auth())
    assert status == 404 and body["error"]["code"] == "not_found"
    status, _, body = gateway.json("POST", "/v1/file", headers=auth())
    assert status == 405 and body["error"]["code"] == "method_not_allowed"


def test_oversize_upload_is_rejected_and_cleaned(gateway: RunningGateway):
    payload = b"x" * 129
    status, _, body = gateway.json("PUT", "/v1/file?" + qs("big.bin"), body=payload, headers=auth())
    assert status == 413 and body["error"]["code"] == "file_too_large"
    assert list((Path(gateway.cfg.staging_dir)).glob("*")) == []
    status, _, body = gateway.json("GET", "/v1/list", headers=auth())
    assert status == 200 and body["entries"] == []


def test_missing_auth_or_backend_config(tmp_path: Path):
    gw = RunningGateway(tmp_path, token_file=str(tmp_path / "missing-token"))
    try:
        status, _, body = gw.json("GET", "/healthz")
        assert status == 200 and body["configured"] is False
        status, _, body = gw.json("GET", "/readyz")
        assert status == 503 and body["configured"] is False
        status, _, body = gw.json("GET", "/v1/list", headers=auth())
        assert status == 503 and body["error"]["code"] == "drive_auth_not_configured"
    finally:
        gw.close()

    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    gw = RunningGateway(tmp2, rclone_config=str(tmp_path / "missing-rclone.conf"))
    try:
        status, _, body = gw.json("GET", "/v1/status", headers=auth())
        assert status == 200 and body["configured"] is False and body["backend_configured"] is False
        status, _, body = gw.json("GET", "/v1/list", headers=auth())
        assert status == 503 and body["error"]["code"] == "drive_not_configured"
    finally:
        gw.close()


def test_full_drive_root_target(tmp_path: Path):
    cfg = DriveConfig()
    assert cfg.remote_root == "gdrive:"
    assert _remote_target(cfg, "") == "gdrive:"
    assert _remote_target(cfg, "docs/a.txt") == "gdrive:docs/a.txt"
    sub = dataclasses.replace(cfg, remote_root="gdrive:k11s-files")
    assert _remote_target(sub, "docs/a.txt") == "gdrive:k11s-files/docs/a.txt"
    env_cfg = DriveConfig.from_env({})
    assert env_cfg.remote_root == "gdrive:"


def test_download_too_large_is_rejected(tmp_path: Path):
    gw = RunningGateway(tmp_path)
    try:
        payload = b"x" * 128
        status, _, _ = gw.json("PUT", "/v1/file?" + qs("max.bin"), body=payload, headers=auth())
        assert status == 201
        gw.cfg = dataclasses.replace(gw.cfg, max_file_bytes=10)
        gw.server.cfg = gw.cfg
        status, _, body = gw.json("GET", "/v1/file?" + qs("max.bin"), headers=auth())
        assert status == 413 and body["error"]["code"] == "file_too_large"
    finally:
        gw.close()
