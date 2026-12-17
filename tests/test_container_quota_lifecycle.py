from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import load_settings, reset_settings_cache
from app.db import Database
from app.main import create_app
from tests.conftest import make_key
from tests.test_containers import FakeContainerRuntime


def _make_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    env: dict[str, str] | None = None,
    now_holder: list[datetime] | None = None,
):
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    reset_settings_cache()
    cfg = load_settings()
    fake = FakeContainerRuntime()
    now_fn = (lambda: now_holder[0]) if now_holder is not None else None
    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 32.0, "memory_mib": 65536},
        now_fn=now_fn,
    )
    return app, fake, cfg


def test_container_quota_defaults_per_key_overrides_and_summary(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _, _ = _make_app(
        monkeypatch,
        env={
            "CONTAINER_DEFAULT_MAX_TOTAL_PER_KEY": "2",
            "CONTAINER_DEFAULT_CPU_CORES_PER_KEY": "4.0",
            "CONTAINER_DEFAULT_MEMORY_MIB_PER_KEY": "2048",
            "CONTAINER_MAX_RUNNING_PER_KEY": "2",
        },
    )
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        _, tok_default = make_key(db, name="default-quota", scopes=["containers"])
        _, adm_tok = make_key(db, name="admin", scopes=["admin"])
        h_default = {"Authorization": f"Bearer {tok_default}"}
        h_admin = {"Authorization": f"Bearer {adm_tok}"}

        c1 = tc.post("/v1/containers", headers=h_default, json={"name": "c1", "image": "alpine:3.20"})
        assert c1.status_code == 201
        assert tc.post("/v1/containers", headers=h_default, json={"name": "c2", "image": "alpine:3.20"}).status_code == 201
        over_total = tc.post("/v1/containers", headers=h_default, json={"name": "c3", "image": "alpine:3.20"})
        assert over_total.status_code == 409
        assert over_total.json()["error"]["code"] == "container_quota_exceeded"

        assert tc.post(f"/v1/containers/{c1.json()['id']}/destroy", headers=h_default).status_code == 200
        assert tc.post("/v1/containers", headers=h_default, json={"name": "c3", "image": "alpine:3.20"}).status_code == 201

        too_big_cpu = tc.post(
            "/v1/containers",
            headers=h_default,
            json={"name": "big-cpu", "image": "alpine:3.20", "cpu_cores": 4.5},
        )
        assert too_big_cpu.status_code == 409
        assert too_big_cpu.json()["error"]["code"] == "container_quota_exceeded"

        # Admin creates a key with explicit per-key container quotas
        created_key = tc.post(
            "/v1/admin/keys",
            headers=h_admin,
            json={
                "name": "quota-key",
                "scopes": ["containers"],
                "container_max_running": 5,
                "container_max_total": 10,
                "container_max_cpu_cores": 1.5,
                "container_max_memory_mib": 1024,
            },
        )
        assert created_key.status_code == 201
        kdata = created_key.json()
        assert kdata["container_max_cpu_cores"] == 1.5
        assert kdata["container_max_memory_mib"] == 1024
        token = kdata["api_key"]
        h = {"Authorization": f"Bearer {token}"}

        q1 = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "q1", "image": "alpine:3.20", "cpu_cores": 1.0, "memory_mib": 512},
        ).json()["id"]
        q2 = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "q2", "image": "alpine:3.20", "cpu_cores": 0.5, "memory_mib": 512},
        ).json()["id"]
        q3 = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "q3", "image": "alpine:3.20", "cpu_cores": 0.5, "memory_mib": 512},
        ).json()["id"]
        q4 = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "q4", "image": "alpine:3.20", "cpu_cores": 0.5, "memory_mib": 600},
        ).json()["id"]

        assert tc.post(f"/v1/containers/{q1}/start", headers=h).status_code == 200
        assert tc.post(f"/v1/containers/{q2}/start", headers=h).status_code == 200
        over_cpu = tc.post(f"/v1/containers/{q3}/start", headers=h)
        assert over_cpu.status_code == 409
        assert over_cpu.json()["error"]["code"] == "container_quota_exceeded"
        assert tc.post(f"/v1/containers/{q1}/stop", headers=h).status_code == 200
        over_mem = tc.post(f"/v1/containers/{q4}/start", headers=h)
        assert over_mem.status_code == 409
        assert over_mem.json()["error"]["code"] == "container_quota_exceeded"

        quota = tc.get("/v1/containers/quota", headers=h)
        assert quota.status_code == 200
        body = quota.json()
        assert body["limits"]["container_max_running"] == 5
        assert body["limits"]["container_max_total"] == 10
        assert body["limits"]["container_max_cpu_cores"] == 1.5
        assert body["limits"]["container_max_memory_mib"] == 1024
        assert body["usage"]["total_containers"] == 4
        assert body["usage"]["running_containers"] == 1
        assert body["usage"]["active_cpu_cores"] == 0.5
        assert body["usage"]["active_memory_mib"] == 512

        # Per-key running quota override
        k_run = tc.post(
            "/v1/admin/keys",
            headers=h_admin,
            json={
                "name": "run-quota",
                "scopes": ["containers"],
                "container_max_running": 1,
                "container_max_cpu_cores": 8.0,
                "container_max_memory_mib": 4096,
            },
        ).json()
        h_run = {"Authorization": f"Bearer {k_run['api_key']}"}
        r1 = tc.post("/v1/containers", headers=h_run, json={"name": "r1", "image": "alpine:3.20"}).json()["id"]
        r2 = tc.post("/v1/containers", headers=h_run, json={"name": "r2", "image": "alpine:3.20"}).json()["id"]
        assert tc.post(f"/v1/containers/{r1}/start", headers=h_run).status_code == 200
        over_run = tc.post(f"/v1/containers/{r2}/start", headers=h_run)
        assert over_run.status_code == 409
        assert over_run.json()["error"]["code"] == "container_limit_exceeded"

        # Admin patch updates & clears overrides
        kdata_id = kdata["id"]
        patched = tc.patch(
            f"/v1/admin/keys/{kdata_id}",
            headers=h_admin,
            json={"container_max_running": 2, "container_max_cpu_cores": 2.0},
        )
        assert patched.status_code == 200
        assert patched.json()["container_max_running"] == 2
        assert patched.json()["container_max_cpu_cores"] == 2.0
        cleared = tc.patch(
            f"/v1/admin/keys/{kdata_id}",
            headers=h_admin,
            json={"clear_container_quota": True},
        )
        assert cleared.status_code == 200
        assert cleared.json()["container_max_running"] is None
        assert cleared.json()["container_max_total"] is None
        assert cleared.json()["container_max_cpu_cores"] is None
        assert cleared.json()["container_max_memory_mib"] is None


def test_container_auto_sleep_destroy_persistent_and_heartbeat(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [datetime(2026, 12, 16, 5, 0, 0, tzinfo=timezone.utc)]
    app, fake, cfg = _make_app(
        monkeypatch,
        env={
            "CONTAINER_TEST_IDLE_SLEEP_SECONDS": "600",
            "CONTAINER_TEST_DESTROY_AFTER_SECONDS": "3600",
            "CONTAINER_PRODUCTION_IDLE_SLEEP_SECONDS": "0",
            "CONTAINER_PRODUCTION_DESTROY_AFTER_SECONDS": "0",
        },
        now_holder=clock,
    )
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        manager = tc.app.state.container_manager
        _, tok = make_key(db, name="lc", scopes=["containers"])
        h = {"Authorization": f"Bearer {tok}"}

        # Default test profile policy: sleep 600s, destroy 3600s after stop
        ct = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "ephemeral",
                "image": "alpine:3.20",
                "volumes": [{"name": "work", "mount_path": "/workspace"}],
                "max_runtime_seconds": 86400,
            },
        )
        assert ct.status_code == 201
        cdata = ct.json()
        cid = cdata["id"]
        assert cdata["profile"] == "test"
        assert cdata["persistent"] is False
        assert cdata["auto_sleep_seconds"] == 600
        assert cdata["destroy_after_seconds"] == 3600
        assert tc.post(f"/v1/containers/{cid}/start", headers=h).status_code == 200

        vol_dir = cfg.container_volumes_dir / cid / "work"
        (vol_dir / "marker.txt").write_text("keep-on-sleep", encoding="utf-8")

        # Heartbeat resets idle timer
        clock[0] = clock[0] + timedelta(seconds=500)
        hb = tc.post(f"/v1/containers/{cid}/heartbeat", headers=h)
        assert hb.status_code == 200
        assert hb.json()["last_active_at"] == clock[0].isoformat(timespec="seconds")
        clock[0] = clock[0] + timedelta(seconds=500)
        asyncio.run(manager.check_expirations())
        still = db.get_container(cid)
        assert still is not None and still.actual_state == "running"

        # 110s more idle -> auto sleep (stop, keep volumes)
        clock[0] = clock[0] + timedelta(seconds=110)
        asyncio.run(manager.check_expirations())
        slept = db.get_container(cid)
        assert slept is not None
        assert slept.actual_state == "stopped"
        assert slept.desired_state == "stopped"
        assert slept.last_stop_reason == "idle_sleep"
        assert slept.last_error_code is None
        assert (vol_dir / "marker.txt").is_file()
        audits, _ = db.list_audit_events(target_id=cid, action="container.auto_sleep")
        assert len(audits) == 1

        # 3600s after stop -> auto destroy + remove volumes
        clock[0] = clock[0] + timedelta(seconds=3600)
        asyncio.run(manager.check_expirations())
        destroyed = db.get_container(cid)
        assert destroyed is not None
        assert destroyed.actual_state == "destroyed"
        assert destroyed.desired_state == "destroyed"
        assert destroyed.last_stop_reason == "auto_destroy"
        assert not vol_dir.exists()
        audits2, _ = db.list_audit_events(target_id=cid, action="container.auto_destroy")
        assert len(audits2) == 1

        # Production profile defaults: persistent + no auto sleep/destroy
        prod = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "prod-service",
                "image": "alpine:3.20",
                "profile": "production",
                "max_runtime_seconds": 86400,
            },
        )
        assert prod.status_code == 201
        pdata = prod.json()
        assert pdata["profile"] == "production"
        assert pdata["persistent"] is True
        assert pdata["auto_sleep_seconds"] == 0
        assert pdata["destroy_after_seconds"] == 0
        pid = pdata["id"]
        assert tc.post(f"/v1/containers/{pid}/start", headers=h).status_code == 200
        clock[0] = clock[0] + timedelta(seconds=36000)
        asyncio.run(manager.check_expirations())
        prod_after = db.get_container(pid)
        assert prod_after is not None and prod_after.actual_state == "running"
        # Manual stop + long wait: persistent never auto-destroyed
        assert tc.post(f"/v1/containers/{pid}/stop", headers=h).status_code == 200
        clock[0] = clock[0] + timedelta(hours=10)
        asyncio.run(manager.check_expirations())
        prod_stopped = db.get_container(pid)
        assert prod_stopped is not None and prod_stopped.actual_state == "stopped"

        # Persistent flag overrides destroy_after_seconds on registration
        persist_test = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "persist-test",
                "image": "alpine:3.20",
                "profile": "test",
                "persistent": True,
                "destroy_after_seconds": 60,
                "auto_sleep_seconds": 0,
                "max_runtime_seconds": 86400,
            },
        ).json()
        assert persist_test["persistent"] is True
        assert persist_test["destroy_after_seconds"] == 0

        # Running container with sleep disabled and destroy_after set -> direct idle destroy
        direct = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "direct-destroy",
                "image": "alpine:3.20",
                "profile": "test",
                "persistent": False,
                "auto_sleep_seconds": 0,
                "destroy_after_seconds": 120,
                "max_runtime_seconds": 86400,
            },
        ).json()
        assert tc.post(f"/v1/containers/{direct['id']}/start", headers=h).status_code == 200
        clock[0] = clock[0] + timedelta(seconds=121)
        asyncio.run(manager.check_expirations())
        direct_after = db.get_container(direct["id"])
        assert direct_after is not None
        assert direct_after.actual_state == "destroyed"
        assert direct_after.last_stop_reason == "auto_destroy"

        # Patch lifecycle fields and clear helper
        other = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "patch-life", "image": "alpine:3.20"},
        ).json()
        other_id = other["id"]
        patched = tc.patch(
            f"/v1/containers/{other_id}",
            headers=h,
            json={
                "profile": "production",
                "persistent": False,
                "auto_sleep_seconds": 123,
                "clear_destroy_after_seconds": True,
            },
        )
        assert patched.status_code == 200
        pj = patched.json()
        assert pj["profile"] == "production"
        assert pj["persistent"] is False
        assert pj["auto_sleep_seconds"] == 123
        assert pj["destroy_after_seconds"] == 0
        cleared = tc.patch(
            f"/v1/containers/{other_id}",
            headers=h,
            json={"clear_auto_sleep_seconds": True},
        ).json()
        assert cleared["auto_sleep_seconds"] == 0

        # Running non-test with explicit sleep policy still auto-sleeps
        explicit = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "prod-sleepy",
                "image": "alpine:3.20",
                "profile": "production",
                "persistent": False,
                "auto_sleep_seconds": 30,
                "destroy_after_seconds": 0,
                "max_runtime_seconds": 86400,
            },
        ).json()
        assert tc.post(f"/v1/containers/{explicit['id']}/start", headers=h).status_code == 200
        clock[0] = clock[0] + timedelta(seconds=31)
        asyncio.run(manager.check_expirations())
        ex_after = db.get_container(explicit["id"])
        assert ex_after is not None
        assert ex_after.actual_state == "stopped"
        assert ex_after.last_stop_reason == "idle_sleep"
