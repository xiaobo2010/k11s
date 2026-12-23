from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


def test_traffic_counts_ingress_egress_and_enforces_per_key_limit(settings: Settings) -> None:
    clock = [datetime(2026, 12, 15, 8, 0, 0, tzinfo=timezone.utc)]
    app = create_app(settings, now_fn=lambda: clock[0])

    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        admin, admin_token = make_key(db, name="admin", scopes=["admin"], gpu_seconds_limit=None)
        limited, limited_token = make_key(
            db,
            name="limited",
            scopes=["ollama"],
            traffic_bytes_limit=100,
        )
        other, other_token = make_key(
            db,
            name="other",
            scopes=["ollama"],
            traffic_bytes_limit=10_000_000,
        )
        h_admin = {"Authorization": f"Bearer {admin_token}"}
        h_limited = {"Authorization": f"Bearer {limited_token}"}
        h_other = {"Authorization": f"Bearer {other_token}"}

        # Ingress + egress counted for admin key on a JSON POST
        payload = {"name": "made-by-admin", "scopes": ["ollama"], "notes": "x" * 200}
        before_admin = db.get_key_by_id(admin.id)
        assert before_admin is not None
        created = tc.post("/v1/admin/keys", headers=h_admin, json=payload)
        assert created.status_code == 201
        after_admin = db.get_key_by_id(admin.id)
        assert after_admin is not None
        assert after_admin.traffic_ingress_bytes == len(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        )
        assert after_admin.traffic_egress_bytes >= len(created.content)
        assert after_admin.traffic_bytes_used == (
            after_admin.traffic_ingress_bytes + after_admin.traffic_egress_bytes
        )

        # /v1/me is exempt from blocking but still counted; its response exceeds 100 bytes
        me = tc.get("/v1/me", headers=h_limited)
        assert me.status_code == 200
        assert me.json()["traffic_bytes_limit"] == 100
        assert me.json()["traffic_bytes_used"] == 0
        used = db.get_key_by_id(limited.id)
        assert used is not None
        assert used.traffic_egress_bytes == len(me.content)
        assert used.traffic_ingress_bytes == 0
        assert used.traffic_bytes_used == len(me.content)
        assert used.traffic_bytes_used > 100

        blocked = tc.get("/v1/jobs", headers=h_limited)
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "traffic_quota_exceeded"
        assert int(blocked.headers["retry-after"]) > 0
        still_used = db.get_key_by_id(limited.id)
        assert still_used is not None
        assert still_used.traffic_bytes_used == used.traffic_bytes_used

        # Another key is isolated from the exhausted key
        ok_other = tc.get("/v1/jobs", headers=h_other)
        assert ok_other.status_code == 200
        other_after = db.get_key_by_id(other.id)
        assert other_after is not None
        assert other_after.traffic_egress_bytes == len(ok_other.content)


def test_traffic_limit_patch_bonus_reset_and_content_length_guard(settings: Settings) -> None:
    clock = [datetime(2026, 12, 15, 8, 0, 0, tzinfo=timezone.utc)]
    app = create_app(settings, now_fn=lambda: clock[0])

    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, admin_token = make_key(db, name="admin", scopes=["admin"], gpu_seconds_limit=None)
        h_admin = {"Authorization": f"Bearer {admin_token}"}
        rec, token = make_key(
            db,
            name="bonus-key",
            scopes=["ollama"],
            traffic_bytes_limit=100,
            traffic_bytes_bonus=1000,
        )
        h_user = {"Authorization": f"Bearer {token}"}

        me = tc.get("/v1/me", headers=h_user)
        assert me.status_code == 200
        body = me.json()
        assert body["traffic_bytes_limit"] == 100
        assert body["traffic_bytes_bonus"] == 1000
        assert body["traffic_bytes_remaining"] == 1100
        assert body["next_traffic_reset_at"] == "2027-01-01T00:00:00+00:00"

        patched = tc.patch(
            f"/v1/admin/keys/{rec.id}",
            headers=h_admin,
            json={"traffic_bytes_limit": 200, "traffic_bytes_bonus": 0},
        )
        assert patched.status_code == 200
        assert patched.json()["traffic_bytes_limit"] == 200
        assert patched.json()["traffic_bytes_bonus"] == 0

        # Content-Length exceeding remaining quota is rejected before the handler runs
        small_rec, small_token = make_key(
            db,
            name="small",
            scopes=["ollama"],
            traffic_bytes_limit=10,
        )
        big = tc.post(
            "/v1/admin/keys",
            headers={"Authorization": f"Bearer {small_token}"},
            json={"name": "nope", "scopes": ["ollama"], "notes": "z" * 100},
        )
        assert big.status_code == 429
        assert big.json()["error"]["code"] == "traffic_quota_exceeded"

        db.add_key_traffic_usage(rec.id, 30, 40)
        reset = tc.post(f"/v1/admin/keys/{rec.id}/reset-usage", headers=h_admin)
        assert reset.status_code == 200
        assert reset.json()["traffic_bytes_used"] == 0
        assert reset.json()["traffic_ingress_bytes"] == 0
        assert reset.json()["traffic_egress_bytes"] == 0
        assert reset.json()["traffic_bytes_bonus"] == 0
        assert reset.json()["traffic_bytes_limit"] == 200

        cleared = tc.patch(
            f"/v1/admin/keys/{rec.id}",
            headers=h_admin,
            json={"clear_traffic_bytes_limit": True},
        )
        assert cleared.status_code == 200
        assert cleared.json()["traffic_bytes_limit"] is None
        assert cleared.json()["traffic_bytes_remaining"] is None


def test_traffic_monthly_reset_clears_usage_and_bonus(settings: Settings) -> None:
    clock = [datetime(2026, 12, 15, 8, 0, 0, tzinfo=timezone.utc)]
    app = create_app(settings, now_fn=lambda: clock[0])

    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        rec, token = make_key(
            db,
            name="monthly",
            scopes=["ollama"],
            traffic_bytes_limit=50_000,
            traffic_bytes_bonus=1234,
        )
        h_user = {"Authorization": f"Bearer {token}"}

        first = tc.get("/v1/me", headers=h_user)
        assert first.status_code == 200
        assert first.json()["traffic_bytes_bonus"] == 1234
        used_dec = db.get_key_by_id(rec.id)
        assert used_dec is not None
        assert used_dec.traffic_bytes_used > 0

        clock[0] = datetime(2027, 1, 2, 0, 0, 1, tzinfo=timezone.utc)
        second = tc.get("/v1/me", headers=h_user)
        assert second.status_code == 200
        data = second.json()
        assert data["traffic_bytes_used"] == 0
        assert data["traffic_ingress_bytes"] == 0
        assert data["traffic_egress_bytes"] == 0
        assert data["traffic_bytes_bonus"] == 0
        assert data["traffic_bytes_limit"] == 50_000
        assert data["next_traffic_reset_at"] == "2027-02-01T00:00:00+00:00"

        after = db.get_key_by_id(rec.id)
        assert after is not None
        assert after.traffic_bytes_bonus == 0
        assert after.traffic_bytes_used == len(second.content)
