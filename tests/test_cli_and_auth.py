from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from fastapi.testclient import TestClient

from app import cli
from app.config import Settings, load_settings, reset_settings_cache
from app.db import Database
from tests.conftest import make_key


def test_env_file_precedence(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        'GPU_GATEWAY_PORT=9999\nGPU_GATEWAY_BIND="0.0.0.0"\nexport COMFYUI_AUTO_START=false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("GPU_GATEWAY_PORT", "7777")
    monkeypatch.delenv("GPU_GATEWAY_BIND", raising=False)
    monkeypatch.delenv("COMFYUI_AUTO_START", raising=False)
    cfg = load_settings(env_file=env_file)
    assert cfg.port == 7777
    assert cfg.bind_host == "0.0.0.0"
    assert cfg.comfyui_auto_start is False


def test_cli_lifecycle_and_output_file(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "cli-data"
    monkeypatch.setenv("GPU_GATEWAY_DATA_DIR", str(data_dir))
    reset_settings_cache()

    assert cli.main(["init-db"]) == 0
    assert (data_dir / "gateway.db").is_file()

    secret_file = tmp_path / "admin.key"
    from io import StringIO
    import contextlib

    buf = StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(
            [
                "create-key",
                "--name",
                "main-admin",
                "--admin",
                "--output-file",
                str(secret_file),
            ]
        )
    assert rc == 0
    meta = json.loads(buf.getvalue())
    assert "api_key" not in meta
    assert meta["scopes"] == ["admin"]

    plaintext = secret_file.read_text(encoding="utf-8").strip()
    assert plaintext.startswith("gpuk_")
    mode = stat.S_IMODE(os.stat(secret_file).st_mode)
    assert mode == 0o600

    buf2 = StringIO()
    with contextlib.redirect_stdout(buf2):
        assert cli.main(["create-key", "--name", "user-1", "--scopes", "blender,ollama", "--gpu-seconds-limit", "120"]) == 0
    user_payload = json.loads(buf2.getvalue())
    assert user_payload["api_key"].startswith("gpuk_")
    assert user_payload["gpu_seconds_limit"] == 120

    buf3 = StringIO()
    with contextlib.redirect_stdout(buf3):
        assert cli.main(["list-keys"]) == 0
    listed = json.loads(buf3.getvalue())
    assert len(listed) == 2

    assert cli.main(["revoke-key", "--id", user_payload["id"]]) == 0
    db = Database(data_dir / "gateway.db")
    try:
        revoked = db.get_key_by_id(user_payload["id"])
        assert revoked is not None
        assert revoked.is_revoked
    finally:
        db.close()
    reset_settings_cache()


def test_public_endpoints_and_auth_checks(client: TestClient, settings: Settings) -> None:
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"

    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["name"] == "gpu-gateway"

    admin_ui = client.get("/admin")
    assert admin_ui.status_code == 200
    assert "GPU Gateway" in admin_ui.text
    assert "cdn." not in admin_ui.text

    assert client.get("/v1/me").status_code == 401
    assert client.get("/v1/me", headers={"Authorization": "Basic abc"}).status_code == 401
    assert client.get("/v1/me", headers={"Authorization": "Bearer bad_format"}).status_code == 401
    assert client.get("/v1/me", headers={"Authorization": "Bearer gpuk_deadbeef_notfound"}).status_code == 401

    db: Database = client.app.state.db
    rec, token = make_key(db, name="alice", scopes=["blender"], gpu_seconds_limit=500)

    me = client.get("/v1/me", headers={"Authorization": f"  Bearer   {token}  "})
    assert me.status_code == 200
    assert me.json()["id"] == rec.id
    assert me.json()["gpu_seconds_remaining"] == 500

    caps = client.get("/v1/capabilities", headers={"Authorization": f"Bearer {token}"})
    assert caps.status_code == 200
    assert "blender" in caps.json()["backends"]

    assert client.post("/v1/comfyui/jobs", headers={"Authorization": f"Bearer {token}"}).status_code == 403
    assert client.get("/v1/admin/keys", headers={"Authorization": f"Bearer {token}"}).status_code == 403

    db.update_key(rec.id, enabled=False)
    disabled_resp = client.get("/v1/me", headers={"Authorization": f"Bearer {token}"})
    assert disabled_resp.status_code == 403
    assert disabled_resp.json()["error"]["code"] == "key_disabled"

    db.revoke_key(rec.id)
    revoked_resp = client.get("/v1/me", headers={"Authorization": f"Bearer {token}"})
    assert revoked_resp.status_code == 401
    assert revoked_resp.json()["error"]["code"] == "key_revoked"

def test_sanitize_filename_rejects_control_characters() -> None:
    from app.errors import GatewayError
    from app.security import sanitize_filename

    for name in ("bad\nname", "bad\rname", "bad\x1fname", "bad\x7fname"):
        try:
            sanitize_filename(name)
        except GatewayError as exc:
            assert exc.status_code == 400
        else:
            raise AssertionError(f"control character filename accepted: {name!r}")
    assert sanitize_filename("render_0001.png") == "render_0001.png"
