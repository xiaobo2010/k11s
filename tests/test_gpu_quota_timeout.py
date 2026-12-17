from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest

from app.backends.blender import BackendResult
from app.config import Settings
from app.db import Database
from app.gpu import GpuArbiter, compute_effective_timeout
from app.main import create_app
from tests.conftest import make_key


def test_compute_effective_timeout_rules() -> None:
    assert compute_effective_timeout(
        requested_timeout=None,
        max_call_seconds=300,
        remaining_gpu_seconds=None,
    ) == 300
    assert compute_effective_timeout(
        requested_timeout=500,
        max_call_seconds=300,
        remaining_gpu_seconds=120,
    ) == 120
    assert compute_effective_timeout(
        requested_timeout=45,
        max_call_seconds=300,
        remaining_gpu_seconds=120,
    ) == 45


def test_fifo_arbiter_queue_and_busy_timeout(db: Database) -> None:
    rec, _ = make_key(db, gpu_seconds_limit=100)
    arbiter = GpuArbiter(db)

    async def _run() -> None:
        order: list[str] = []
        lease1 = await arbiter.acquire(kind="ollama", key_id=rec.id)
        order.append("acquired-1")

        async def _waiter(label: str) -> None:
            l = await arbiter.acquire(kind="ollama", key_id=rec.id, wait_timeout=2.0)
            order.append(f"acquired-{label}")
            l.release(status="succeeded", bill=True)

        t2 = asyncio.create_task(_waiter("2"))
        t3 = asyncio.create_task(_waiter("3"))
        await asyncio.sleep(0.05)

        with pytest.raises(Exception) as exc_info:
            await arbiter.acquire(kind="ollama", key_id=rec.id, wait_timeout=0.05)
        assert exc_info.value.status_code == 503
        assert exc_info.value.code == "gpu_busy"
        assert exc_info.value.headers["Retry-After"] == "5"

        lease1.release(status="succeeded", bill=True)
        await asyncio.gather(t2, t3)
        assert order == ["acquired-1", "acquired-2", "acquired-3"]

    asyncio.run(_run())
    fresh = db.get_key_by_id(rec.id)
    assert fresh is not None
    assert fresh.gpu_seconds_used >= 3


def test_queue_wait_not_billed_and_restart_recovery(settings: Settings) -> None:
    db = Database(settings.db_path)
    db.init_schema()
    rec, token = make_key(db, scopes=["blender", "ollama"], gpu_seconds_limit=100, max_queue_wait_seconds=1)
    db.create_job(
        job_id="bl_running_old",
        key_id=rec.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(settings.jobs_dir / "bl_running_old" / "work"),
    )
    db.update_job("bl_running_old", status="running")

    queued_dir = settings.jobs_dir / "bl_queued_old" / "work"
    (queued_dir / "input").mkdir(parents=True, exist_ok=True)
    (queued_dir / "output").mkdir(parents=True, exist_ok=True)
    db.create_job(
        job_id="bl_queued_old",
        key_id=rec.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={"params": {}},
        work_dir=str(queued_dir),
    )
    db.close()

    async def _run() -> None:
        app = create_app(settings)

        async def _fake_run_job(**kwargs) -> BackendResult:
            return BackendResult(status="succeeded", artifacts=[])

        app.state.blender_backend.run_job = _fake_run_job  # type: ignore[method-assign]
        async with app.router.lifespan_context(app):
            await asyncio.sleep(0.15)
            old_running = app.state.db.get_job("bl_running_old")
            assert old_running is not None
            assert old_running.status == "failed"
            assert old_running.error_code == "gateway_restarted"

            old_queued = app.state.db.get_job("bl_queued_old")
            assert old_queued is not None
            assert old_queued.status == "succeeded"

    asyncio.run(_run())


def test_quota_exhaustion_and_timeout_enforcement(settings: Settings) -> None:
    async def _ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.0"})
        if request.url.path == "/api/generate":
            await asyncio.sleep(0.5)
            return httpx.Response(200, json={"response": "late"})
        return httpx.Response(404)

    app = create_app(settings, ollama_transport=httpx.MockTransport(_ollama_handler))

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            db: Database = app.state.db
            rec, token = make_key(db, scopes=["blender", "ollama"], gpu_seconds_limit=1, max_call_seconds=1)
            zero_rec, zero_token = make_key(db, scopes=["blender", "ollama"], gpu_seconds_limit=0)

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                r0 = await client.post(
                    "/v1/ollama/api/generate",
                    headers={"Authorization": f"Bearer {zero_token}"},
                    json={"model": "qwen2.5", "prompt": "hi", "stream": False},
                )
                assert r0.status_code == 402
                assert r0.json()["error"]["code"] == "quota_exceeded"

                r1 = await client.post(
                    "/v1/ollama/api/generate",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"model": "qwen2.5", "prompt": "hi", "stream": False},
                )
                assert r1.status_code in (200, 504)
                fresh = db.get_key_by_id(rec.id)
                assert fresh is not None
                assert fresh.gpu_seconds_used >= 1

                r2 = await client.post(
                    "/v1/ollama/api/generate",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"model": "qwen2.5", "prompt": "hi", "stream": False},
                )
                assert r2.status_code == 402
                assert r2.json()["error"]["code"] == "quota_exceeded"

    asyncio.run(_run())


def test_arbiter_handoff_reservation_prevents_double_lease(db: Database) -> None:
    rec, _ = make_key(db, gpu_seconds_limit=100)
    arbiter = GpuArbiter(db)

    async def _run() -> None:
        events: list[str] = []
        active_count = 0
        max_active = 0

        lease1 = await arbiter.acquire(kind="ollama", key_id=rec.id, job_id="j1")
        active_count += 1
        max_active = max(max_active, active_count)

        async def _waiter(label: str, hold: float = 0.02) -> None:
            nonlocal active_count, max_active
            lease = await arbiter.acquire(kind="ollama", key_id=rec.id, job_id=label, wait_timeout=2.0)
            events.append(f"got-{label}")
            active_count += 1
            max_active = max(max_active, active_count)
            await asyncio.sleep(hold)
            active_count -= 1
            lease.release(status="succeeded", bill=False)

        t2 = asyncio.create_task(_waiter("j2"))
        await asyncio.sleep(0)

        active_count -= 1
        lease1.release(status="succeeded", bill=False)

        assert arbiter.current_lease is None
        assert arbiter.snapshot_status()["busy"] is True

        t3 = asyncio.create_task(_waiter("j3"))
        await asyncio.sleep(0.1)

        await asyncio.gather(t2, t3)
        assert max_active == 1
        assert events == ["got-j2", "got-j3"]
        assert arbiter.current_lease is None
        assert arbiter.snapshot_status()["busy"] is False

    asyncio.run(_run())


def test_lease_release_usage_failure_frees_arbiter_and_retry_bills_once(
    db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, _ = make_key(db, gpu_seconds_limit=100)
    arbiter = GpuArbiter(db)
    lease = arbiter.try_acquire(kind="ollama", key_id=rec.id, job_id="j1")
    original_add = db.add_key_gpu_usage
    calls = 0

    def flaky_add(key_id: str, gpu_seconds: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("inject add_key_gpu_usage failure")
        original_add(key_id, gpu_seconds)

    monkeypatch.setattr(db, "add_key_gpu_usage", flaky_add)

    with pytest.raises(RuntimeError, match="inject add_key_gpu_usage failure"):
        lease.release(status="succeeded", bill=True, elapsed_override=2.2)

    assert arbiter.current_lease is None
    assert arbiter.snapshot_status()["busy"] is False
    assert lease.billed_seconds == 0
    fresh = db.get_key_by_id(rec.id)
    assert fresh is not None
    assert fresh.gpu_seconds_used == 0
    assert db.get_usage_summary()["total_usage_events"] == 0

    assert lease.release(status="succeeded", bill=True, elapsed_override=99.0) == 3

    fresh = db.get_key_by_id(rec.id)
    assert fresh is not None
    assert fresh.gpu_seconds_used == 3
    summary = db.get_usage_summary()
    assert summary["total_gpu_seconds"] == 3
    assert summary["total_usage_events"] == 1
    assert lease.billed_seconds == 3

    assert lease.release(status="succeeded", bill=True, elapsed_override=99.0) == 0
    fresh = db.get_key_by_id(rec.id)
    assert fresh is not None
    assert fresh.gpu_seconds_used == 3
    assert db.get_usage_summary()["total_usage_events"] == 1

    next_lease = arbiter.try_acquire(kind="ollama", key_id=rec.id, job_id="j2")
    assert arbiter.current_lease is next_lease
    next_lease.release(status="succeeded", bill=False)


def test_lease_release_usage_failure_wakes_next_waiter(
    db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, _ = make_key(db, gpu_seconds_limit=100)
    arbiter = GpuArbiter(db)
    original_add = db.add_key_gpu_usage
    calls = 0

    def flaky_add(key_id: str, gpu_seconds: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("inject add_key_gpu_usage failure")
        original_add(key_id, gpu_seconds)

    monkeypatch.setattr(db, "add_key_gpu_usage", flaky_add)

    async def _run() -> None:
        lease1 = await arbiter.acquire(kind="ollama", key_id=rec.id, job_id="j1")

        async def _acquire() -> str | None:
            lease = await arbiter.acquire(kind="ollama", key_id=rec.id, job_id="j2", wait_timeout=2.0)
            job_id = lease.job_id
            lease.release(status="succeeded", bill=False)
            return job_id

        waiter = asyncio.create_task(_acquire())
        await asyncio.sleep(0)

        with pytest.raises(RuntimeError, match="inject add_key_gpu_usage failure"):
            lease1.release(status="failed", bill=True, elapsed_override=1.0)

        assert await waiter == "j2"
        assert arbiter.current_lease is None
        assert arbiter.snapshot_status()["busy"] is False

    asyncio.run(_run())


def test_lease_release_event_failure_retries_event_without_double_billing(
    db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, _ = make_key(db, gpu_seconds_limit=100)
    arbiter = GpuArbiter(db)
    lease = arbiter.try_acquire(kind="ollama", key_id=rec.id, job_id="j1")
    original_record = db.record_usage_event
    calls = 0

    def flaky_record(**kwargs) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("inject record_usage_event failure")
        original_record(**kwargs)

    monkeypatch.setattr(db, "record_usage_event", flaky_record)

    with pytest.raises(RuntimeError, match="inject record_usage_event failure"):
        lease.release(status="succeeded", bill=True, elapsed_override=2.2)

    assert arbiter.current_lease is None
    assert arbiter.snapshot_status()["busy"] is False
    assert lease.billed_seconds == 3
    fresh = db.get_key_by_id(rec.id)
    assert fresh is not None
    assert fresh.gpu_seconds_used == 3
    assert db.get_usage_summary()["total_usage_events"] == 0

    assert lease.release(status="failed", bill=True, elapsed_override=99.0) == 0

    assert lease.billed_seconds == 3
    fresh = db.get_key_by_id(rec.id)
    assert fresh is not None
    assert fresh.gpu_seconds_used == 3
    summary = db.get_usage_summary()
    assert summary["total_gpu_seconds"] == 3
    assert summary["total_usage_events"] == 1

    assert lease.release(status="succeeded", bill=True, elapsed_override=99.0) == 0
    summary = db.get_usage_summary()
    assert summary["total_gpu_seconds"] == 3
    assert summary["total_usage_events"] == 1


def test_arbiter_handoff_cancel_during_reservation_wakes_next(db: Database) -> None:
    rec, _ = make_key(db, gpu_seconds_limit=100)
    arbiter = GpuArbiter(db)

    async def _run() -> None:
        lease1 = await arbiter.acquire(kind="ollama", key_id=rec.id, job_id="j1")

        async def _acquire(label: str):
            return await arbiter.acquire(kind="ollama", key_id=rec.id, job_id=label, wait_timeout=2.0)

        t2 = asyncio.create_task(_acquire("j2"))
        t3 = asyncio.create_task(_acquire("j3"))
        await asyncio.sleep(0)

        lease1.release(status="succeeded", bill=False)
        t2.cancel()

        with pytest.raises(asyncio.CancelledError):
            await t2

        lease3 = await t3
        assert lease3.job_id == "j3"
        assert arbiter.current_lease is lease3
        lease3.release(status="succeeded", bill=False)
        assert arbiter.current_lease is None
        assert arbiter.snapshot_status()["busy"] is False

    asyncio.run(_run())
