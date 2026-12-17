from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any


def parse_proc_stat_cpu(text: str) -> tuple[int, int] | None:
    """Parse aggregate CPU ticks from /proc/stat text, returning (idle_ticks, total_ticks)."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("cpu "):
            continue
        parts = line.split()
        if len(parts) < 5:
            return None
        try:
            values = [int(x) for x in parts[1:]]
        except ValueError:
            return None
        if any(v < 0 for v in values):
            return None
        total_ticks = sum(values)
        idle_ticks = values[3] + (values[4] if len(values) > 4 else 0)
        return idle_ticks, total_ticks
    return None


def parse_proc_meminfo(text: str) -> dict[str, Any] | None:
    """Parse memory metrics (MiB and percentage) from /proc/meminfo text."""
    values_kb: dict[str, int] = {}
    for raw_line in text.splitlines():
        if ":" not in raw_line:
            continue
        key, rest = raw_line.split(":", 1)
        tokens = rest.strip().split()
        if not tokens:
            continue
        try:
            values_kb[key.strip()] = int(tokens[0])
        except ValueError:
            continue

    total_kb = values_kb.get("MemTotal")
    if total_kb is None or total_kb <= 0:
        return None

    avail_kb = values_kb.get("MemAvailable")
    if avail_kb is None:
        free_kb = values_kb.get("MemFree", 0)
        buffers_kb = values_kb.get("Buffers", 0)
        cached_kb = values_kb.get("Cached", 0)
        reclaim_kb = values_kb.get("SReclaimable", 0)
        avail_kb = free_kb + buffers_kb + cached_kb + reclaim_kb

    avail_kb = max(0, min(total_kb, avail_kb))
    used_kb = max(0, total_kb - avail_kb)
    return {
        "total_mib": int(round(total_kb / 1024)),
        "available_mib": int(round(avail_kb / 1024)),
        "used_mib": int(round(used_kb / 1024)),
        "used_percent": round((used_kb / total_kb) * 100.0, 1),
    }


def parse_proc_loadavg(text: str) -> dict[str, float] | None:
    """Parse 1/5/15 minute load averages from /proc/loadavg text."""
    parts = text.strip().split()
    if len(parts) < 3:
        return None
    try:
        load_1 = float(parts[0])
        load_5 = float(parts[1])
        load_15 = float(parts[2])
    except ValueError:
        return None
    if not (math.isfinite(load_1) and math.isfinite(load_5) and math.isfinite(load_15)):
        return None
    if load_1 < 0 or load_5 < 0 or load_15 < 0:
        return None
    return {
        "load_1": round(load_1, 2),
        "load_5": round(load_5, 2),
        "load_15": round(load_15, 2),
    }


def parse_proc_uptime(text: str) -> float | None:
    """Parse system uptime in seconds from /proc/uptime text."""
    parts = text.strip().split()
    if not parts:
        return None
    try:
        uptime = float(parts[0])
    except ValueError:
        return None
    if not math.isfinite(uptime) or uptime < 0:
        return None
    return round(uptime, 1)


class CpuUsageSampler:
    """Thread-safe delta sampler for /proc/stat CPU utilization."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prev: tuple[int, int] | None = None

    def sample(self, proc_stat_text: str | None) -> float | None:
        if proc_stat_text is None:
            return None
        current = parse_proc_stat_cpu(proc_stat_text)
        if current is None:
            return None
        with self._lock:
            prev = self._prev
            self._prev = current
        if prev is None:
            return None
        prev_idle, prev_total = prev
        cur_idle, cur_total = current
        total_delta = cur_total - prev_total
        idle_delta = cur_idle - prev_idle
        if total_delta <= 0:
            return 0.0
        busy_delta = max(0, total_delta - max(0, idle_delta))
        pct = (busy_delta / total_delta) * 100.0
        return round(min(100.0, max(0.0, pct)), 1)


_DEFAULT_CPU_SAMPLER = CpuUsageSampler()


def _read_text_best_effort(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


def get_host_metrics_best_effort(
    *,
    proc_root: Path = Path("/proc"),
    cpu_sampler: CpuUsageSampler | None = None,
    cpu_count_override: int | None = None,
) -> dict[str, Any]:
    """Read CPU, memory, load average, and uptime metrics from procfs without raising."""
    sampler = cpu_sampler or _DEFAULT_CPU_SAMPLER

    stat_text = _read_text_best_effort(proc_root / "stat")
    mem_text = _read_text_best_effort(proc_root / "meminfo")
    load_text = _read_text_best_effort(proc_root / "loadavg")
    uptime_text = _read_text_best_effort(proc_root / "uptime")

    try:
        cpu_usage = sampler.sample(stat_text)
    except Exception:
        cpu_usage = None

    try:
        cores = cpu_count_override if cpu_count_override is not None else os.cpu_count()
    except Exception:
        cores = None

    try:
        memory = parse_proc_meminfo(mem_text) if mem_text is not None else None
    except Exception:
        memory = None

    try:
        load = parse_proc_loadavg(load_text) if load_text is not None else None
    except Exception:
        load = None

    try:
        uptime_seconds = parse_proc_uptime(uptime_text) if uptime_text is not None else None
    except Exception:
        uptime_seconds = None

    return {
        "cpu": {
            "usage_percent": cpu_usage,
            "cores": cores,
        },
        "memory": memory,
        "load": load,
        "uptime_seconds": uptime_seconds,
    }
