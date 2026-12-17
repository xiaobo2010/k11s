from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import load_settings, reset_settings_cache
from app.containers import ManagedDockerContainer
from app.db import Database
from app.errors import GatewayError
from app.gpu import GpuArbiter
from app.main import create_app
from tests.conftest import make_key
from tests.test_containers import FakeContainerRuntime


def test_startup_reconcile_gpu_exclusive_cpu_takeover_missing_and_orphan(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    reset_settings_cache()
    cfg = load_settings()

    # Pre-seed DB before starting app
    seed_db = Database(cfg.db_path)
    seed_db.init_schema()
    key_rec, _ = make_key(seed_db, name="reconcile-key", scopes=["containers"])

    c_gpu = seed_db.create_container(
        name="gpu-running",
        key_id=key_rec.id,
        owner_id=None,
        image="alpine:3.20",
        command=[],
        args=[],
        working_dir=None,
        env={},
        volumes=[],
        cpu_cores=1.0,
        memory_mib=512,
        gpu_mode="exclusive",
        vram_budget_mib=None,
        pids_limit=128,
        shm_size_mib=64,
        max_runtime_seconds=600,
    )
    seed_db.update_container_state(
        c_gpu.id,
        desired_state="running",
        actual_state="running",
        started_at="2026-12-15T08:00:00+00:00",
    )

    c_cpu_alive = seed_db.create_container(
        name="cpu-alive",
        key_id=key_rec.id,
        owner_id=None,
        image="alpine:3.20",
        command=[],
        args=[],
        working_dir=None,
        env={},
        volumes=[],
        cpu_cores=1.0,
        memory_mib=512,
        gpu_mode="none",
        vram_budget_mib=None,
        pids_limit=128,
        shm_size_mib=64,
        max_runtime_seconds=600,
    )
    seed_db.update_container_state(
        c_cpu_alive.id,
        desired_state="running",
        actual_state="running",
        started_at="2026-12-15T08:05:00+00:00",
    )

    c_cpu_missing = seed_db.create_container(
        name="cpu-missing",
        key_id=key_rec.id,
        owner_id=None,
        image="alpine:3.20",
        command=[],
        args=[],
        working_dir=None,
        env={},
        volumes=[],
        cpu_cores=1.0,
        memory_mib=512,
        gpu_mode="none",
        vram_budget_mib=None,
        pids_limit=128,
        shm_size_mib=64,
        max_runtime_seconds=600,
    )
    seed_db.update_container_state(
        c_cpu_missing.id,
        desired_state="running",
        actual_state="running",
        started_at="2026-12-15T08:06:00+00:00",
    )

    c_starting = seed_db.create_container(
        name="stuck-starting",
        key_id=key_rec.id,
        owner_id=None,
        image="alpine:3.20",
        command=[],
        args=[],
        working_dir=None,
        env={},
        volumes=[],
        cpu_cores=1.0,
        memory_mib=512,
        gpu_mode="none",
        vram_budget_mib=None,
        pids_limit=128,
        shm_size_mib=64,
        max_runtime_seconds=600,
    )
    seed_db.update_container_state(c_starting.id, desired_state="running", actual_state="starting")
    seed_db.close()

    # Pre-seed FakeRuntime with running GPU container, running CPU container, and an orphan
    fake = FakeContainerRuntime()
    fake.managed[c_gpu.container_name] = ManagedDockerContainer(
        id="d_gpu",
        name=c_gpu.container_name,
        state="running",
        labels={"managed_by": "gpu-gateway", "gw_container_id": c_gpu.id},
    )
    fake.managed[c_cpu_alive.container_name] = ManagedDockerContainer(
        id="d_cpu",
        name=c_cpu_alive.container_name,
        state="running",
        labels={"managed_by": "gpu-gateway", "gw_container_id": c_cpu_alive.id},
    )
    fake.managed["gpugw-ct-ct_orphan"] = ManagedDockerContainer(
        id="d_orphan",
        name="gpugw-ct-ct_orphan",
        state="running",
        labels={"managed_by": "gpu-gateway", "gw_container_id": "ct_orphan"},
    )

    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
    )
    with TestClient(app) as tc:
        db: Database = tc.app.state.db

        # Exclusive GPU running container stopped on startup
        r_gpu = db.get_container(c_gpu.id)
        assert r_gpu is not None
        assert r_gpu.actual_state == "stopped"
        assert r_gpu.desired_state == "stopped"
        assert r_gpu.last_error_code == "gateway_restarted"
        assert c_gpu.container_name not in fake.managed

        # Pure CPU running container taken over & started_at preserved
        r_cpu = db.get_container(c_cpu_alive.id)
        assert r_cpu is not None
        assert r_cpu.actual_state == "running"
        assert r_cpu.started_at == "2026-12-15T08:05:00+00:00"
        assert c_cpu_alive.container_name in fake.managed

        # Missing CPU container marked stopped
        r_miss = db.get_container(c_cpu_missing.id)
        assert r_miss is not None
        assert r_miss.actual_state == "stopped"
        assert r_miss.last_error_code == "container_missing"

        # Stuck starting container cleaned up
        r_start = db.get_container(c_starting.id)
        assert r_start is not None
        assert r_start.actual_state == "stopped"
        assert r_start.last_error_code == "gateway_restarted"

        # Orphan removed & audited
        assert "gpugw-ct-ct_orphan" not in fake.managed
        audits, _ = db.list_audit_events(action="container.orphan_removed")
        assert len(audits) == 1
        assert audits[0].target_id == "ct_orphan"


def test_periodic_reconcile_timeout_key_revoked_and_orphan(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    reset_settings_cache()
    cfg = load_settings()

    clock = [datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)]
    fake = FakeContainerRuntime()
    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
        now_fn=lambda: clock[0],
    )

    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        manager = tc.app.state.container_manager

        key_a, tok_a = make_key(db, name="k-a", scopes=["containers"], max_call_seconds=60)
        key_b, tok_b = make_key(db, name="k-b", scopes=["containers"])
        key_c, tok_c = make_key(db, name="k-c", scopes=["containers"])
        h_a = {"Authorization": f"Bearer {tok_a}"}
        h_b = {"Authorization": f"Bearer {tok_b}"}
        h_c = {"Authorization": f"Bearer {tok_c}"}

        # 1. Timeout expiration with GPU exclusive billing
        ct_timeout = tc.post(
            "/v1/containers",
            headers=h_a,
            json={"name": "timeout-gpu", "image": "alpine:3.20", "gpu_mode": "exclusive", "max_runtime_seconds": 300},
        ).json()["id"]
        assert tc.post(f"/v1/containers/{ct_timeout}/start", headers=h_a).status_code == 200
        assert tc.app.state.arbiter.is_busy

        clock[0] = clock[0] + timedelta(seconds=65)
        asyncio.run(manager.reconcile_once())

        rec_to = db.get_container(ct_timeout)
        assert rec_to is not None
        assert rec_to.actual_state == "stopped"
        assert rec_to.last_error_code == "max_runtime_exceeded"
        assert not tc.app.state.arbiter.is_busy
        assert db.get_key_by_id(key_a.id).gpu_seconds_used >= 1

        # 2. Key revoked stops running container
        ct_rev = tc.post("/v1/containers", headers=h_b, json={"name": "rev-cpu", "image": "alpine:3.20"}).json()["id"]
        assert tc.post(f"/v1/containers/{ct_rev}/start", headers=h_b).status_code == 200
        db.revoke_key(key_b.id)
        asyncio.run(manager.check_expirations())
        rec_rev = db.get_container(ct_rev)
        assert rec_rev is not None
        assert rec_rev.actual_state == "stopped"
        assert rec_rev.last_error_code == "key_revoked"

        # 3. Key disabled stops running container
        ct_dis = tc.post("/v1/containers", headers=h_c, json={"name": "dis-cpu", "image": "alpine:3.20"}).json()["id"]
        assert tc.post(f"/v1/containers/{ct_dis}/start", headers=h_c).status_code == 200
        db.update_key(key_c.id, enabled=False)
        asyncio.run(manager.check_expirations())
        rec_dis = db.get_container(ct_dis)
        assert rec_dis is not None
        assert rec_dis.actual_state == "stopped"
        assert rec_dis.last_error_code == "key_disabled"

        # 4. Exited container in runtime + unexpected orphan cleaned up in reconcile_once
        db.update_key(key_c.id, enabled=True)
        ct_crash = tc.post("/v1/containers", headers=h_c, json={"name": "crash-cpu", "image": "alpine:3.20"}).json()["id"]
        started_crash = tc.post(f"/v1/containers/{ct_crash}/start", headers=h_c).json()
        fake.managed[started_crash["container_name"]] = ManagedDockerContainer(
            id="d_crash",
            name=started_crash["container_name"],
            state="exited",
            exit_code=137,
            labels={"managed_by": "gpu-gateway", "gw_container_id": ct_crash},
        )
        fake.managed["gpugw-ct-ct_stray"] = ManagedDockerContainer(
            id="d_stray",
            name="gpugw-ct-ct_stray",
            state="running",
            labels={"managed_by": "gpu-gateway", "gw_container_id": "ct_stray"},
        )

        asyncio.run(manager.reconcile_once())

        rec_crash = db.get_container(ct_crash)
        assert rec_crash is not None
        assert rec_crash.actual_state == "stopped"
        assert rec_crash.last_error_code == "container_exited"
        assert rec_crash.last_exit_code == 137
        assert "gpugw-ct-ct_stray" not in fake.managed


def test_startup_reconcile_tolerates_runtime_unavailable(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    reset_settings_cache()
    cfg = load_settings()

    class UnavailableRuntime(FakeContainerRuntime):
        async def list_managed(self) -> list[ManagedDockerContainer]:
            raise GatewayError(502, "container_runtime_error", "容器运行时不可用")

    fake = UnavailableRuntime()
    fake.fail_next_run = True
    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
    )

    with TestClient(app) as tc:
        hz = tc.get("/healthz")
        assert hz.status_code == 200
        assert hz.json() == {"status": "ok"}

        db: Database = tc.app.state.db
        _, tok = make_key(db, name="k-unavail", scopes=["containers"])
        h = {"Authorization": f"Bearer {tok}"}

        created = tc.post("/v1/containers", headers=h, json={"name": "box", "image": "alpine:3.20"})
        assert created.status_code == 201

        start_resp = tc.post(f"/v1/containers/{created.json()['id']}/start", headers=h)
        assert start_resp.status_code == 502
        assert start_resp.json()["error"]["code"] == "container_runtime_error"


def test_gpu_lease_progress_billing_and_quota_exhaustion_stop(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Direct GpuLease progress billing unit test: sum of partial + release == ceil(total)
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    reset_settings_cache()
    cfg = load_settings()

    unit_db = Database(cfg.db_path)
    unit_db.init_schema()
    u_key, _ = make_key(unit_db, name="unit-lease", scopes=["containers"], gpu_seconds_limit=100)
    arbiter = GpuArbiter(unit_db)
    lease = arbiter.try_acquire(kind="container", key_id=u_key.id)
    assert lease.bill_progress(elapsed_override=2.2) == 3
    assert lease.bill_progress(elapsed_override=2.9) == 0  # already at ceil=3
    assert lease.bill_progress(elapsed_override=4.7) == 2
    assert lease.release(status="stopped", bill=True, elapsed_override=5.1) == 1
    assert lease.billed_seconds == 6
    assert unit_db.get_key_by_id(u_key.id).gpu_seconds_used == 6
    unit_db.close()

    # 2. ContainerManager periodic reconcile progress billing & quota_exceeded auto-stop
    clock = [datetime(2026, 12, 15, 14, 0, 0, tzinfo=timezone.utc)]
    fake = FakeContainerRuntime()
    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
        now_fn=lambda: clock[0],
    )
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        manager = tc.app.state.container_manager
        k_gpu, tok_gpu = make_key(db, name="k-gpu-prog", scopes=["containers"], gpu_seconds_limit=10, max_call_seconds=300)
        k_cpu, tok_cpu = make_key(db, name="k-cpu-free", scopes=["containers"], gpu_seconds_limit=10)
        h_gpu = {"Authorization": f"Bearer {tok_gpu}"}
        h_cpu = {"Authorization": f"Bearer {tok_cpu}"}

        ct_gpu = tc.post(
            "/v1/containers",
            headers=h_gpu,
            json={"name": "gpu-prog", "image": "alpine:3.20", "gpu_mode": "exclusive", "max_runtime_seconds": 300},
        ).json()["id"]
        ct_cpu = tc.post(
            "/v1/containers",
            headers=h_cpu,
            json={"name": "cpu-prog", "image": "alpine:3.20", "gpu_mode": "none"},
        ).json()["id"]

        assert tc.post(f"/v1/containers/{ct_gpu}/start", headers=h_gpu).status_code == 200
        assert tc.post(f"/v1/containers/{ct_cpu}/start", headers=h_cpu).status_code == 200

        # At +4s: progress billed = 4s, container still running, cpu container bills 0
        clock[0] = clock[0] + timedelta(seconds=4)
        asyncio.run(manager.reconcile_once())
        assert db.get_container(ct_gpu).actual_state == "running"
        assert db.get_key_by_id(k_gpu.id).gpu_seconds_used == 4
        assert db.get_key_by_id(k_gpu.id).remaining_gpu_seconds() == 6
        assert db.get_key_by_id(k_cpu.id).gpu_seconds_used == 0

        # At +10s total: remaining hits 0 -> auto-stops with quota_exceeded, no duplicate charge
        clock[0] = clock[0] + timedelta(seconds=6)
        asyncio.run(manager.reconcile_once())
        stopped_rec = db.get_container(ct_gpu)
        assert stopped_rec is not None
        assert stopped_rec.actual_state == "stopped"
        assert stopped_rec.last_error_code == "quota_exceeded"
        assert not tc.app.state.arbiter.is_busy

        fresh_k_gpu = db.get_key_by_id(k_gpu.id)
        assert fresh_k_gpu is not None
        assert fresh_k_gpu.gpu_seconds_used == 10
        assert fresh_k_gpu.remaining_gpu_seconds() == 0

        # Non-GPU container remains running with 0 GPU billed
        assert db.get_container(ct_cpu).actual_state == "running"
        assert db.get_key_by_id(k_cpu.id).gpu_seconds_used == 0

        audits, _ = db.list_audit_events(target_id=ct_gpu, action="container.quota_exceeded_stopped")
        assert len(audits) == 1


def test_volume_quota_runtime_stop_and_retention_cleanup(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTAINER_ENABLED", "true")
    monkeypatch.setenv("CONTAINER_IMAGE_ALLOWLIST", "alpine:3.20")
    monkeypatch.setenv("CONTAINER_VOLUME_QUOTA_MIB", "1")
    monkeypatch.setenv("CONTAINER_VOLUME_RETENTION_DAYS", "7")
    reset_settings_cache()
    cfg = load_settings()

    clock = [datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)]
    fake = FakeContainerRuntime()
    app = create_app(
        cfg,
        container_runtime=fake,
        host_capacity_provider=lambda: {"cpu_cores": 8.0, "memory_mib": 16384},
        now_fn=lambda: clock[0],
    )

    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        manager = tc.app.state.container_manager
        _, tok = make_key(db, name="vol-ret", scopes=["containers"])
        h = {"Authorization": f"Bearer {tok}"}

        ct_a = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "ct-a", "image": "alpine:3.20", "volumes": [{"name": "d", "mount_path": "/data"}]},
        ).json()["id"]
        ct_b = tc.post(
            "/v1/containers",
            headers=h,
            json={"name": "ct-b", "image": "alpine:3.20", "volumes": [{"name": "d", "mount_path": "/data"}]},
        ).json()["id"]
        ct_c = tc.post(
            "/v1/containers",
            headers=h,
            json={
                "name": "ct-c",
                "image": "alpine:3.20",
                "volumes": [{"name": "d", "mount_path": "/data"}],
                "persistent": True,
            },
        ).json()["id"]

        # Start & grow ct_a volume past 1 MiB -> reconcile stops it with volume_quota_exceeded
        assert tc.post(f"/v1/containers/{ct_a}/start", headers=h).status_code == 200
        vol_a = cfg.container_volumes_dir / ct_a / "d"
        (vol_a / "overflow.bin").write_bytes(b"z" * (1024 * 1024 + 512))
        asyncio.run(manager.reconcile_once())

        rec_a = db.get_container(ct_a)
        assert rec_a is not None
        assert rec_a.actual_state == "stopped"
        assert rec_a.last_error_code == "volume_quota_exceeded"
        aud_vq, _ = db.list_audit_events(target_id=ct_a, action="container.volume_quota_exceeded_stopped")
        assert len(aud_vq) == 1

        # Destroy ct_a (keep volume) at day 0; keep ct_c stopped (keep volume) at day 0
        assert tc.post(f"/v1/containers/{ct_a}/destroy", headers=h, json={"remove_volumes": False}).status_code == 200
        assert tc.post(f"/v1/containers/{ct_c}/start", headers=h).status_code == 200
        assert tc.post(f"/v1/containers/{ct_c}/stop", headers=h).status_code == 200

        # Destroy ct_b at day 5
        clock[0] = clock[0] + timedelta(days=5)
        assert tc.post(f"/v1/containers/{ct_b}/start", headers=h).status_code == 200
        assert tc.post(f"/v1/containers/{ct_b}/destroy", headers=h, json={"remove_volumes": False}).status_code == 200

        # Advance to day 8: ct_a destroyed > 7 days ago -> cleaned; ct_b (3 days) and ct_c (stopped) preserved
        clock[0] = clock[0] + timedelta(days=3)
        asyncio.run(manager.reconcile_once())

        assert not (cfg.container_volumes_dir / ct_a).exists()
        assert db.get_container(ct_a) is not None  # DB record preserved
        assert (cfg.container_volumes_dir / ct_b).exists()
        assert (cfg.container_volumes_dir / ct_c).exists()

        aud_ret, _ = db.list_audit_events(target_id=ct_a, action="container.volumes_retention_removed")
        assert len(aud_ret) == 1

        # Second reconcile skips missing ct_a volume dir without duplicate audit
        asyncio.run(manager.reconcile_once())
        aud_ret2, _ = db.list_audit_events(target_id=ct_a, action="container.volumes_retention_removed")
        assert len(aud_ret2) == 1
