from __future__ import annotations

import dataclasses
import os
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from tests.conftest import make_key


def test_artifact_retention_24h_cleanup(client: TestClient, settings: Settings) -> None:
    assert settings.artifact_retention_hours == 24
    assert settings.artifact_cleanup_interval_seconds == 300

    db: Database = client.app.state.db
    key, token = make_key(db, name="artifact-owner", scopes=["blender"])
    headers = {"Authorization": f"Bearer {token}"}
    now = datetime.now(timezone.utc).replace(microsecond=0)

    old_dir = settings.jobs_dir / "bl_old_artifacts"
    old_output = old_dir / "work" / "output"
    old_output.mkdir(parents=True, exist_ok=True)
    (old_output / "frame_0001.png").write_bytes(b"OLD")
    outside = settings.data_dir / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    os.symlink(outside, old_output / "leak.txt")
    old_input = old_dir / "work" / "input"
    old_input.mkdir(parents=True, exist_ok=True)
    (old_input / "scene.blend").write_bytes(b"BLEND")
    db.create_job(
        job_id="bl_old_artifacts",
        key_id=key.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(old_dir / "work"),
    )
    db.update_job(
        "bl_old_artifacts",
        status="succeeded",
        finished_at=(now - timedelta(hours=25)).isoformat(timespec="seconds"),
        artifacts=[{"name": "frame_0001.png", "size": 3, "content_type": "image/png"}],
    )

    recent_dir = settings.jobs_dir / "bl_recent_artifacts"
    recent_output = recent_dir / "work" / "output"
    recent_output.mkdir(parents=True, exist_ok=True)
    (recent_output / "frame_0001.png").write_bytes(b"NEW")
    db.create_job(
        job_id="bl_recent_artifacts",
        key_id=key.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(recent_dir / "work"),
    )
    db.update_job(
        "bl_recent_artifacts",
        status="succeeded",
        finished_at=(now - timedelta(hours=23)).isoformat(timespec="seconds"),
        artifacts=[{"name": "frame_0001.png", "size": 3, "content_type": "image/png"}],
    )

    running_dir = settings.jobs_dir / "bl_running_artifacts"
    running_output = running_dir / "work" / "output"
    running_output.mkdir(parents=True, exist_ok=True)
    (running_output / "partial.png").write_bytes(b"RUN")
    db.create_job(
        job_id="bl_running_artifacts",
        key_id=key.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(running_dir / "work"),
    )
    db.update_job(
        "bl_running_artifacts",
        status="running",
        started_at=(now - timedelta(hours=30)).isoformat(timespec="seconds"),
        artifacts=[{"name": "partial.png", "size": 3, "content_type": "image/png"}],
    )

    manager = client.app.state.job_manager
    assert manager.cleanup_expired_artifacts(now=now) == 1

    assert not old_output.exists()
    assert (old_input / "scene.blend").exists()
    assert outside.exists()
    old_rec = db.get_job("bl_old_artifacts")
    assert old_rec is not None
    assert old_rec.artifacts == []
    assert old_rec.artifacts_cleaned_at == now.isoformat(timespec="seconds")

    old_api = client.get("/v1/jobs/bl_old_artifacts", headers=headers)
    assert old_api.status_code == 200
    assert old_api.json()["artifacts"] == []
    assert old_api.json()["artifacts_cleaned_at"] == now.isoformat(timespec="seconds")
    assert client.get("/v1/jobs/bl_old_artifacts/artifacts/frame_0001.png", headers=headers).status_code == 404
    assert client.get("/v1/jobs/bl_old_artifacts/artifacts.zip", headers=headers).status_code == 404

    assert (recent_output / "frame_0001.png").exists()
    recent_rec = db.get_job("bl_recent_artifacts")
    assert recent_rec is not None
    assert len(recent_rec.artifacts) == 1
    assert recent_rec.artifacts_cleaned_at is None

    assert (running_output / "partial.png").exists()
    running_rec = db.get_job("bl_running_artifacts")
    assert running_rec is not None
    assert len(running_rec.artifacts) == 1

    assert manager.cleanup_expired_artifacts(now=now) == 0

    # 关闭产物自动清理后不再删除
    original_settings = manager.settings
    manager.settings = dataclasses.replace(original_settings, artifact_retention_hours=0)
    try:
        disabled_dir = settings.jobs_dir / "bl_disabled_artifacts"
        disabled_output = disabled_dir / "work" / "output"
        disabled_output.mkdir(parents=True, exist_ok=True)
        disabled_file = disabled_output / "keep.png"
        disabled_file.write_bytes(b"KEEP")
        db.create_job(
            job_id="bl_disabled_artifacts",
            key_id=key.id,
            kind="blender",
            timeout_seconds=60,
            params_summary={},
            work_dir=str(disabled_dir / "work"),
        )
        db.update_job(
            "bl_disabled_artifacts",
            status="succeeded",
            finished_at=(now - timedelta(hours=48)).isoformat(timespec="seconds"),
            artifacts=[{"name": "keep.png", "size": 4, "content_type": "image/png"}],
        )
        assert manager.cleanup_expired_artifacts(now=now) == 0
        assert disabled_file.exists()
    finally:
        manager.settings = original_settings
