from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings, load_settings, reset_settings_cache
from app.db import Database, utc_now_iso
from app.main import create_app
from tests.conftest import make_key


def test_quota_reset_config_validation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GPU_GATEWAY_DATA_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("QUOTA_RESET_INTERVAL_DAYS", "0")
    monkeypatch.setenv("QUOTA_RESET_CHECK_INTERVAL_SECONDS", "-5")
    reset_settings_cache()
    cfg = load_settings()
    assert cfg.quota_reset_interval_days == 0
    assert cfg.quota_reset_check_interval_seconds == 60.0

    monkeypatch.setenv("QUOTA_RESET_CHECK_INTERVAL_SECONDS", "not-a-number")
    reset_settings_cache()
    cfg2 = load_settings()
    assert cfg2.quota_reset_check_interval_seconds == 60.0
    reset_settings_cache()


def test_quota_reset_due_not_due_and_manual_reset(settings: Settings) -> None:
    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    clock = {"now": t0}

    app = create_app(settings, now_fn=lambda: clock["now"])
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        assert db.get_meta("last_quota_reset_at") == utc_now_iso(t0)

        _, admin_token = make_key(db, name="admin", scopes=["admin"], gpu_seconds_limit=None)
        user_rec, user_token = make_key(db, name="u1", scopes=["ollama"], gpu_seconds_limit=500)
        db.add_key_gpu_usage(user_rec.id, 120)
        db.record_usage_event(
            kind="ollama",
            key_id=user_rec.id,
            job_id=None,
            model="qwen2.5",
            status="succeeded",
            started_at=utc_now_iso(t0),
            ended_at=utc_now_iso(t0),
            gpu_seconds=120,
        )

        h_adm = {"Authorization": f"Bearer {admin_token}"}
        h_usr = {"Authorization": f"Bearer {user_token}"}

        expected_next = utc_now_iso(t0 + timedelta(days=7))
        me = tc.get("/v1/me", headers=h_usr)
        assert me.status_code == 200
        assert me.json()["next_quota_reset_at"] == expected_next
        assert me.json()["gpu_seconds_used"] == 120

        keys_list = tc.get("/v1/admin/keys", headers=h_adm)
        assert keys_list.status_code == 200
        assert all(k["next_quota_reset_at"] == expected_next for k in keys_list.json())

        created = tc.post(
            "/v1/admin/keys",
            headers=h_adm,
            json={"name": "u2", "scopes": ["blender"], "gpu_seconds_limit": 300},
        )
        assert created.status_code == 201
        assert created.json()["next_quota_reset_at"] == expected_next
        u2_id = created.json()["id"]
        db.add_key_gpu_usage(u2_id, 50)

        patched = tc.patch(f"/v1/admin/keys/{u2_id}", headers=h_adm, json={"notes": "n1"})
        assert patched.status_code == 200
        assert patched.json()["next_quota_reset_at"] == expected_next

        status_resp = tc.get("/v1/admin/status", headers=h_adm)
        assert status_resp.status_code == 200
        qr = status_resp.json()["quota_reset"]
        assert qr == {
            "last_quota_reset_at": utc_now_iso(t0),
            "next_quota_reset_at": expected_next,
            "interval_days": 7,
            "pending": False,
        }

        manual = tc.post(f"/v1/admin/keys/{u2_id}/reset-usage", headers=h_adm)
        assert manual.status_code == 200
        assert manual.json()["gpu_seconds_used"] == 0
        assert db.get_meta("last_quota_reset_at") == utc_now_iso(t0)

        clock["now"] = t0 + timedelta(days=6, hours=23)
        res_early = tc.app.state.job_manager.check_quota_reset()
        assert res_early.reset_performed is False
        assert db.get_key_by_id(user_rec.id).gpu_seconds_used == 120

        clock["now"] = t0 + timedelta(days=20)
        res_due = tc.app.state.job_manager.check_quota_reset()
        assert res_due.reset_performed is True
        assert res_due.reset_keys_count == 1

        fresh_u1 = db.get_key_by_id(user_rec.id)
        assert fresh_u1 is not None
        assert fresh_u1.gpu_seconds_used == 0
        assert fresh_u1.gpu_seconds_limit == 500
        assert db.get_meta("last_quota_reset_at") == utc_now_iso(clock["now"])
        assert db.get_usage_summary()["total_usage_events"] == 1

        expected_next_2 = utc_now_iso(clock["now"] + timedelta(days=7))
        assert tc.get("/v1/me", headers=h_usr).json()["next_quota_reset_at"] == expected_next_2


def test_quota_reset_persists_across_restart(settings: Settings) -> None:
    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    clock = {"now": t0}

    app1 = create_app(settings, now_fn=lambda: clock["now"])
    with TestClient(app1) as tc1:
        rec, _ = make_key(tc1.app.state.db, name="u1", gpu_seconds_limit=400)
        tc1.app.state.db.add_key_gpu_usage(rec.id, 99)

    clock["now"] = t0 + timedelta(days=3)
    app2 = create_app(settings, now_fn=lambda: clock["now"])
    with TestClient(app2) as tc2:
        assert tc2.app.state.db.get_key_by_id(rec.id).gpu_seconds_used == 99
        assert tc2.app.state.db.get_meta("last_quota_reset_at") == utc_now_iso(t0)

    clock["now"] = t0 + timedelta(days=8)
    app3 = create_app(settings, now_fn=lambda: clock["now"])
    with TestClient(app3) as tc3:
        assert tc3.app.state.db.get_key_by_id(rec.id).gpu_seconds_used == 0
        assert tc3.app.state.db.get_meta("last_quota_reset_at") == utc_now_iso(clock["now"])


def test_quota_reset_disabled_and_reenabled(settings: Settings) -> None:
    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    clock = {"now": t0}
    disabled_cfg = replace(settings, quota_reset_interval_days=0)

    app1 = create_app(disabled_cfg, now_fn=lambda: clock["now"])
    with TestClient(app1) as tc1:
        db1: Database = tc1.app.state.db
        _, adm_tok = make_key(db1, name="adm", scopes=["admin"], gpu_seconds_limit=None)
        u1, u_tok = make_key(db1, name="u1", scopes=["ollama"], gpu_seconds_limit=300)
        db1.add_key_gpu_usage(u1.id, 75)

        assert db1.get_meta("last_quota_reset_at") is None
        me = tc1.get("/v1/me", headers={"Authorization": f"Bearer {u_tok}"}).json()
        assert me["next_quota_reset_at"] is None
        st = tc1.get("/v1/admin/status", headers={"Authorization": f"Bearer {adm_tok}"}).json()
        assert st["quota_reset"] == {
            "last_quota_reset_at": None,
            "next_quota_reset_at": None,
            "interval_days": 0,
            "pending": False,
        }

        clock["now"] = t0 + timedelta(days=30)
        res = tc1.app.state.job_manager.check_quota_reset()
        assert res.reset_performed is False
        assert db1.get_key_by_id(u1.id).gpu_seconds_used == 75
        assert db1.get_meta("last_quota_reset_at") is None

    enabled_cfg = replace(settings, quota_reset_interval_days=7)
    app2 = create_app(enabled_cfg, now_fn=lambda: clock["now"])
    with TestClient(app2) as tc2:
        db2: Database = tc2.app.state.db
        assert db2.get_key_by_id(u1.id).gpu_seconds_used == 75
        assert db2.get_meta("last_quota_reset_at") == utc_now_iso(clock["now"])


def test_quota_reset_deferred_while_arbiter_busy_then_runs_on_idle(settings: Settings) -> None:
    t0 = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    clock = {"now": t0}
    fast_cfg = replace(settings, quota_reset_check_interval_seconds=0.05)
    app = create_app(fast_cfg, now_fn=lambda: clock["now"])

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            _, adm_tok = make_key(db, name="adm", scopes=["admin"], gpu_seconds_limit=None)
            u1, _ = make_key(db, name="u1", scopes=["ollama"], gpu_seconds_limit=500)
            db.add_key_gpu_usage(u1.id, 88)

            lease = await app.state.arbiter.acquire(kind="ollama", key_id=u1.id)
            clock["now"] = t0 + timedelta(days=8)

            res_busy = app.state.job_manager.check_quota_reset()
            assert res_busy.reset_performed is False
            assert res_busy.pending is True
            assert db.get_key_by_id(u1.id).gpu_seconds_used == 88

            st_resp = await _get_status_asgi(app, adm_tok)
            assert st_resp["quota_reset"]["pending"] is True

            waiter_task = asyncio.create_task(app.state.arbiter.acquire(kind="ollama", key_id=u1.id, wait_timeout=2.0))
            await asyncio.sleep(0)
            lease.release(status="succeeded", bill=False)
            assert app.state.arbiter.is_busy is True
            res_reserved = app.state.job_manager.check_quota_reset()
            assert res_reserved.reset_performed is False
            assert res_reserved.pending is True

            lease2 = await waiter_task
            lease2.release(status="succeeded", bill=False)
            assert app.state.arbiter.is_busy is False

            await asyncio.sleep(0.12)
            assert db.get_key_by_id(u1.id).gpu_seconds_used == 0
            assert db.get_meta("last_quota_reset_at") == utc_now_iso(clock["now"])

            st_after = await _get_status_asgi(app, adm_tok)
            assert st_after["quota_reset"]["pending"] is False

    asyncio.run(_run())


async def _get_status_asgi(app, admin_token: str) -> dict:
    import httpx

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/v1/admin/status", headers={"Authorization": f"Bearer {admin_token}"})
        assert resp.status_code == 200
        return resp.json()
