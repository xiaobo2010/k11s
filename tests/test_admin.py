from __future__ import annotations

from fastapi.testclient import TestClient

from app.db import Database
from tests.conftest import make_key


def test_admin_key_crud_revoke_and_status(client: TestClient, settings) -> None:
    db: Database = client.app.state.db
    _, admin_token = make_key(db, name="root", scopes=["admin"], gpu_seconds_limit=None)
    headers = {"Authorization": f"Bearer {admin_token}"}

    created = client.post(
        "/v1/admin/keys",
        headers=headers,
        json={
            "name": "worker-key",
            "scopes": ["blender", "ollama"],
            "gpu_seconds_limit": 200,
            "max_call_seconds": 60,
            "max_queue_wait_seconds": 15,
            "max_upload_bytes": 2048,
            "notes": "testing",
        },
    )
    assert created.status_code == 201
    cdata = created.json()
    key_id = cdata["id"]
    user_token = cdata["api_key"]
    assert user_token.startswith("gpuk_")

    listed = client.get("/v1/admin/keys", headers=headers)
    assert listed.status_code == 200
    assert any(k["id"] == key_id and "key_hash" not in k for k in listed.json())

    patched = client.patch(
        f"/v1/admin/keys/{key_id}",
        headers=headers,
        json={"gpu_seconds_limit": 500, "notes": "updated"},
    )
    assert patched.status_code == 200
    assert patched.json()["gpu_seconds_limit"] == 500
    assert patched.json()["notes"] == "updated"

    db.add_key_gpu_usage(key_id, 42)
    fetched = client.get(f"/v1/admin/keys/{key_id}", headers=headers)
    assert fetched.json()["gpu_seconds_used"] == 42
    assert fetched.json()["gpu_seconds_remaining"] == 458

    reset = client.post(f"/v1/admin/keys/{key_id}/reset-usage", headers=headers)
    assert reset.status_code == 200
    assert reset.json()["gpu_seconds_used"] == 0

    queued_job = db.create_job(
        job_id="bl_queued_revoke",
        key_id=key_id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(settings.jobs_dir / "bl_queued_revoke" / "work"),
    )

    revoked = client.post(f"/v1/admin/keys/{key_id}/revoke", headers=headers)
    assert revoked.status_code == 200
    assert revoked.json()["canceled_queued_jobs"] == 1

    job_after = db.get_job(queued_job.id)
    assert job_after is not None
    assert job_after.status == "canceled"
    assert job_after.error_code == "key_revoked"

    assert client.get("/v1/me", headers={"Authorization": f"Bearer {user_token}"}).status_code == 401

    jobs_resp = client.get("/v1/admin/jobs?status=canceled", headers=headers)
    assert jobs_resp.status_code == 200
    assert jobs_resp.json()["total"] == 1

    status_resp = client.get("/v1/admin/status", headers=headers)
    assert status_resp.status_code == 200
    assert "arbiter" in status_resp.json()
    assert "backends" in status_resp.json()
