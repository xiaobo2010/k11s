from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from tests.conftest import make_key


def test_job_isolation_artifact_path_traversal_and_retention(client: TestClient, settings: Settings) -> None:
    db: Database = client.app.state.db
    key_a, token_a = make_key(db, name="a", scopes=["blender"])
    key_b, token_b = make_key(db, name="b", scopes=["blender"])
    _, admin_token = make_key(db, name="admin", scopes=["admin"])

    job_dir = settings.jobs_dir / "bl_owner_test"
    work_dir = job_dir / "work"
    output_dir = work_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "frame_0001.png").write_bytes(b"PNGDATA")

    outside_file = settings.data_dir / "secret.txt"
    outside_file.write_text("do-not-leak", encoding="utf-8")
    symlink_path = output_dir / "leak.txt"
    os.symlink(outside_file, symlink_path)

    db.create_job(
        job_id="bl_owner_test",
        key_id=key_a.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(work_dir),
    )
    db.update_job(
        "bl_owner_test",
        status="succeeded",
        finished_at=(datetime.now(timezone.utc) - timedelta(days=10)).isoformat(timespec="seconds"),
        artifacts=[{"name": "frame_0001.png", "size": 7, "content_type": "image/png"}],
    )

    h_a = {"Authorization": f"Bearer {token_a}"}
    h_b = {"Authorization": f"Bearer {token_b}"}
    h_adm = {"Authorization": f"Bearer {admin_token}"}

    assert client.get("/v1/jobs/bl_owner_test", headers=h_b).status_code == 403
    assert client.get("/v1/jobs/bl_owner_test/artifacts", headers=h_b).status_code == 403
    assert client.get("/v1/jobs/bl_owner_test/artifacts/frame_0001.png", headers=h_b).status_code == 403
    assert client.post("/v1/jobs/bl_owner_test/cancel", headers=h_b).status_code == 403

    assert client.get("/v1/jobs/bl_owner_test", headers=h_a).status_code == 200
    assert client.get("/v1/jobs/bl_owner_test", headers=h_adm).status_code == 200
    assert client.get("/v1/jobs/bl_owner_test/artifacts/frame_0001.png", headers=h_a).content == b"PNGDATA"

    assert client.get("/v1/jobs/bl_owner_test/artifacts/../../gateway.db", headers=h_a).status_code in (400, 403, 404)
    assert client.get("/v1/jobs/bl_owner_test/artifacts/%2e%2e%2fsecret.txt", headers=h_a).status_code in (400, 403)
    assert client.get("/v1/jobs/bl_owner_test/artifacts/leak.txt", headers=h_a).status_code == 403

    removed = client.app.state.job_manager.cleanup_expired_jobs()
    assert removed == 1
    assert not job_dir.exists()
    assert outside_file.exists()
    assert db.get_job("bl_owner_test") is None
