from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

from app.db import ApiKeyRecord, Database, utc_now_iso
from app.errors import GatewayError


def compute_effective_timeout(
    *,
    requested_timeout: int | None,
    max_call_seconds: int,
    remaining_gpu_seconds: int | None,
) -> int:
    if requested_timeout is not None and requested_timeout <= 0:
        raise GatewayError(400, "invalid_timeout", "timeout_seconds 必须大于 0")
    if max_call_seconds <= 0:
        raise GatewayError(400, "invalid_timeout", "Key 的 max_call_seconds 配置无效")
    if remaining_gpu_seconds is not None and remaining_gpu_seconds <= 0:
        raise GatewayError(402, "quota_exceeded", "GPU 配额已耗尽")

    candidates = [max_call_seconds]
    if requested_timeout is not None:
        candidates.append(requested_timeout)
    if remaining_gpu_seconds is not None:
        candidates.append(remaining_gpu_seconds)

    effective = min(candidates)
    if effective <= 0:
        raise GatewayError(402, "quota_exceeded", "剩余 GPU 配额不足")
    return effective


@dataclass
class GpuLease:
    kind: str
    key_id: str
    job_id: str | None
    model: str | None
    acquired_mono: float
    started_at: str
    _arbiter: "GpuArbiter"
    _released: bool = False
    _active_started_mono: float | None = None
    _billed_seconds: int = 0
    _segment_started_at: str = ""
    _is_shared: bool = False
    _vram_budget_mib: int = 0
    _pending_event: dict[str, object] | None = None
    _pending_release: dict[str, object] | None = None

    def mark_execution_started(self) -> None:
        if self._active_started_mono is None:
            self._active_started_mono = time.monotonic()

    @property
    def billed_seconds(self) -> int:
        return self._billed_seconds

    @property
    def elapsed_seconds(self) -> float:
        base = self._active_started_mono if self._active_started_mono is not None else self.acquired_mono
        return max(0.0, time.monotonic() - base)

    def bill_progress(
        self,
        *,
        status: str = "partial",
        now: datetime | None = None,
        elapsed_override: float | None = None,
    ) -> int:
        if self._released:
            return 0
        elapsed = elapsed_override if elapsed_override is not None else max(0.0, time.monotonic() - self.acquired_mono)
        target_total = math.ceil(elapsed) if elapsed > 0 else 0
        delta = target_total - self._billed_seconds
        ended_at = utc_now_iso(now)
        seg_start = self._segment_started_at or self.started_at
        return self._apply_usage_delta(
            delta=delta,
            status=status,
            started_at=seg_start,
            ended_at=ended_at,
        )

    def _flush_pending_event(self) -> None:
        event = self._pending_event
        if event is None:
            return
        self._arbiter.db.record_usage_event(**event)
        self._pending_event = None

    def _apply_usage_delta(
        self,
        *,
        delta: int,
        status: str,
        started_at: str,
        ended_at: str,
    ) -> int:
        self._flush_pending_event()
        if delta <= 0:
            return 0
        self._arbiter.db.add_key_gpu_usage(self.key_id, delta)
        self._billed_seconds += delta
        self._segment_started_at = ended_at
        self._pending_event = {
            "kind": self.kind,
            "key_id": self.key_id,
            "job_id": self.job_id,
            "model": self.model,
            "status": status,
            "started_at": started_at,
            "ended_at": ended_at,
            "gpu_seconds": delta,
        }
        self._flush_pending_event()
        return delta

    def release(
        self,
        *,
        status: str,
        bill: bool = True,
        now: datetime | None = None,
        elapsed_override: float | None = None,
    ) -> int:
        if self._released and self._pending_release is None:
            return 0
        pending = self._pending_release
        if pending is None and bill:
            elapsed = elapsed_override if elapsed_override is not None else max(0.0, time.monotonic() - self.acquired_mono)
            raw_total = max(1, math.ceil(elapsed)) if elapsed > 0 else 1
            target_total = max(self._billed_seconds, raw_total)
            seg_start = self._segment_started_at or self.started_at
            ended_at = utc_now_iso(now)
            pending = {
                "status": status,
                "target_total": target_total,
                "started_at": seg_start,
                "ended_at": ended_at,
            }
            self._pending_release = pending
        gpu_seconds = 0
        try:
            if pending is not None:
                delta = int(pending["target_total"]) - self._billed_seconds
                if delta > 0:
                    gpu_seconds = self._apply_usage_delta(
                        delta=delta,
                        status=str(pending["status"]),
                        started_at=str(pending["started_at"]),
                        ended_at=str(pending["ended_at"]),
                    )
                else:
                    self._flush_pending_event()
                self._pending_release = None
        finally:
            if not self._released:
                self._released = True
                self._arbiter._release_lease(self)
        return gpu_seconds


@dataclass
class _Waiter:
    future: asyncio.Future[None]
    kind: str
    key_id: str
    job_id: str | None


class GpuArbiter:
    def __init__(self, db: Database) -> None:
        self.db = db
        self._holder: GpuLease | None = None
        self._shared_leases: list[GpuLease] = []
        self._reserved_waiter: _Waiter | None = None
        self._waiters: deque[_Waiter] = deque()

    @property
    def current_lease(self) -> GpuLease | None:
        return self._holder

    @property
    def waiting_count(self) -> int:
        return len(self._waiters)

    @property
    def is_busy(self) -> bool:
        return (
            self._holder is not None
            or bool(self._shared_leases)
            or self._reserved_waiter is not None
            or bool(self._waiters)
        )

    def snapshot_status(self) -> dict[str, object]:
        holder = self._holder
        now_mono = time.monotonic()
        shared = [
            {
                "kind": lease.kind,
                "key_id": lease.key_id,
                "job_id": lease.job_id,
                "model": lease.model,
                "vram_budget_mib": lease._vram_budget_mib,
                "started_at": lease.started_at,
                "elapsed_seconds": round(max(0.0, now_mono - lease.acquired_mono), 2),
            }
            for lease in self._shared_leases
        ]
        return {
            "busy": self.is_busy,
            "waiting_count": len(self._waiters),
            "current_lease": (
                {
                    "kind": holder.kind,
                    "key_id": holder.key_id,
                    "job_id": holder.job_id,
                    "model": holder.model,
                    "started_at": holder.started_at,
                    "elapsed_seconds": round(max(0.0, now_mono - holder.acquired_mono), 2),
                }
                if holder is not None
                else None
            ),
            "shared_leases": shared,
            "shared_vram_allocated_mib": sum(lease._vram_budget_mib for lease in self._shared_leases),
        }

    def try_acquire(
        self,
        *,
        kind: str,
        key_id: str,
        job_id: str | None = None,
        model: str | None = None,
    ) -> GpuLease:
        if (
            self._holder is not None
            or bool(self._shared_leases)
            or self._reserved_waiter is not None
            or bool(self._waiters)
        ):
            raise GatewayError(
                503,
                "gpu_busy",
                "GPU 当前被占用或队列繁忙，请稍后重试",
                headers={"Retry-After": "5"},
            )
        lease = GpuLease(
            kind=kind,
            key_id=key_id,
            job_id=job_id,
            model=model,
            acquired_mono=time.monotonic(),
            started_at=utc_now_iso(),
            _arbiter=self,
        )
        self._holder = lease
        return lease

    def try_acquire_shared(
        self,
        *,
        kind: str,
        key_id: str,
        vram_budget_mib: int,
        budget_mib: int,
        job_id: str | None = None,
        model: str | None = None,
    ) -> GpuLease:
        if self._holder is not None or self._reserved_waiter is not None or bool(self._waiters):
            raise GatewayError(
                503,
                "gpu_busy",
                "GPU 当前被独占或队列繁忙，请稍后重试",
                headers={"Retry-After": "5"},
            )
        used = sum(lease._vram_budget_mib for lease in self._shared_leases)
        if used + int(vram_budget_mib) > int(budget_mib):
            raise GatewayError(
                409,
                "shared_vram_budget_exceeded",
                f"共享 GPU 显存预算不足：已分配 {used} MiB + 请求 {vram_budget_mib} MiB > 上限 {budget_mib} MiB",
            )
        lease = GpuLease(
            kind=kind,
            key_id=key_id,
            job_id=job_id,
            model=model,
            acquired_mono=time.monotonic(),
            started_at=utc_now_iso(),
            _arbiter=self,
            _is_shared=True,
            _vram_budget_mib=int(vram_budget_mib),
        )
        self._shared_leases.append(lease)
        return lease

    async def acquire(
        self,
        *,
        kind: str,
        key_id: str,
        job_id: str | None = None,
        model: str | None = None,
        wait_timeout: float | None = None,
    ) -> GpuLease:
        if (
            self._holder is None
            and not self._shared_leases
            and self._reserved_waiter is None
            and not self._waiters
        ):
            lease = GpuLease(
                kind=kind,
                key_id=key_id,
                job_id=job_id,
                model=model,
                acquired_mono=time.monotonic(),
                started_at=utc_now_iso(),
                _arbiter=self,
            )
            self._holder = lease
            return lease

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        waiter = _Waiter(future=fut, kind=kind, key_id=key_id, job_id=job_id)
        self._waiters.append(waiter)

        try:
            if wait_timeout is not None:
                await asyncio.wait_for(asyncio.shield(fut), timeout=wait_timeout)
            else:
                await fut
        except asyncio.TimeoutError:
            self._abort_waiter(waiter)
            raise GatewayError(
                503,
                "gpu_busy",
                "GPU 队列繁忙，等待超时",
                headers={"Retry-After": "5"},
            )
        except asyncio.CancelledError:
            self._abort_waiter(waiter)
            raise

        if self._reserved_waiter is waiter:
            self._reserved_waiter = None

        lease = GpuLease(
            kind=kind,
            key_id=key_id,
            job_id=job_id,
            model=model,
            acquired_mono=time.monotonic(),
            started_at=utc_now_iso(),
            _arbiter=self,
        )
        self._holder = lease
        return lease

    def _abort_waiter(self, waiter: _Waiter) -> None:
        if self._reserved_waiter is waiter:
            self._reserved_waiter = None
            self._wake_next()
            return
        if waiter in self._waiters:
            self._waiters.remove(waiter)

    def _release_lease(self, lease: GpuLease) -> None:
        if lease._is_shared:
            self._shared_leases = [item for item in self._shared_leases if item is not lease]
        elif self._holder is lease:
            self._holder = None
        self._wake_next()

    def _wake_next(self) -> None:
        if self._holder is not None or self._reserved_waiter is not None or bool(self._shared_leases):
            return
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.future.done():
                self._reserved_waiter = waiter
                waiter.future.set_result(None)
                return


def recheck_key_for_execution(
    db: Database,
    key_id: str,
    requested_timeout: int | None,
) -> tuple[ApiKeyRecord, int]:
    fresh = db.get_key_by_id(key_id)
    if fresh is None or fresh.is_revoked:
        raise GatewayError(401, "key_revoked", "API Key 已被吊销")
    if not fresh.enabled:
        raise GatewayError(403, "key_disabled", "API Key 已被禁用")

    remaining = fresh.remaining_gpu_seconds()
    if remaining is not None and remaining < 1:
        raise GatewayError(402, "quota_exceeded", "剩余 GPU 配额不足 1 秒")

    effective = compute_effective_timeout(
        requested_timeout=requested_timeout,
        max_call_seconds=fresh.max_call_seconds,
        remaining_gpu_seconds=remaining,
    )
    return fresh, effective
