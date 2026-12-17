from __future__ import annotations

from pathlib import Path

from app.host import (
    CpuUsageSampler,
    get_host_metrics_best_effort,
    parse_proc_loadavg,
    parse_proc_meminfo,
    parse_proc_stat_cpu,
    parse_proc_uptime,
)


def test_proc_parsers_and_edge_cases() -> None:
    stat_text = "cpu  1000 50 250 8700 0 0 0 0 0 0\ncpu0 500 25 125 4350 0 0 0 0 0 0\n"
    assert parse_proc_stat_cpu(stat_text) == (8700, 10000)
    assert parse_proc_stat_cpu("intr 1 2 3\n") is None
    assert parse_proc_stat_cpu("cpu  10 20 bad 40\n") is None

    mem_text = (
        "MemTotal:       16777216 kB\n"
        "MemFree:         2097152 kB\n"
        "MemAvailable:    8388608 kB\n"
    )
    mem = parse_proc_meminfo(mem_text)
    assert mem == {
        "total_mib": 16384,
        "available_mib": 8192,
        "used_mib": 8192,
        "used_percent": 50.0,
    }

    # Fallback when MemAvailable is absent
    mem_fallback = parse_proc_meminfo(
        "MemTotal: 4194304 kB\nMemFree: 1048576 kB\nBuffers: 524288 kB\nCached: 524288 kB\n"
    )
    assert mem_fallback == {
        "total_mib": 4096,
        "available_mib": 2048,
        "used_mib": 2048,
        "used_percent": 50.0,
    }
    assert parse_proc_meminfo("MemTotal: 0 kB\n") is None

    assert parse_proc_loadavg("1.25 0.90 0.45 2/300 12345\n") == {
        "load_1": 1.25,
        "load_5": 0.9,
        "load_15": 0.45,
    }
    assert parse_proc_loadavg("bad input") is None

    assert parse_proc_uptime("3600.44 14000.11\n") == 3600.4
    assert parse_proc_uptime("nan 0") is None


def test_cpu_sampler_and_best_effort_proc_root(tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    proc_dir.mkdir()
    (proc_dir / "stat").write_text("cpu  1000 0 0 9000 0 0 0 0 0 0\n", encoding="utf-8")
    (proc_dir / "meminfo").write_text("MemTotal: 8388608 kB\nMemAvailable: 6291456 kB\n", encoding="utf-8")
    (proc_dir / "loadavg").write_text("0.50 0.40 0.30 1/100 42\n", encoding="utf-8")
    (proc_dir / "uptime").write_text("7200.5 28000.0\n", encoding="utf-8")

    sampler = CpuUsageSampler()
    # First sample establishes baseline -> usage_percent is None
    m1 = get_host_metrics_best_effort(proc_root=proc_dir, cpu_sampler=sampler, cpu_count_override=8)
    assert m1["cpu"] == {"usage_percent": None, "cores": 8}
    assert m1["memory"] == {
        "total_mib": 8192,
        "available_mib": 6144,
        "used_mib": 2048,
        "used_percent": 25.0,
    }
    assert m1["load"] == {"load_1": 0.5, "load_5": 0.4, "load_15": 0.3}
    assert m1["uptime_seconds"] == 7200.5

    # Second sample: +250 busy ticks, +750 idle ticks = +1000 total -> 25.0%
    (proc_dir / "stat").write_text("cpu  1250 0 0 9750 0 0 0 0 0 0\n", encoding="utf-8")
    m2 = get_host_metrics_best_effort(proc_root=proc_dir, cpu_sampler=sampler, cpu_count_override=8)
    assert m2["cpu"] == {"usage_percent": 25.0, "cores": 8}

    # Identical sample -> 0.0%
    m3 = get_host_metrics_best_effort(proc_root=proc_dir, cpu_sampler=sampler, cpu_count_override=8)
    assert m3["cpu"]["usage_percent"] == 0.0

    # Missing / corrupt proc directory degrades gracefully without raising
    bad_dir = tmp_path / "missing_proc"
    m_missing = get_host_metrics_best_effort(proc_root=bad_dir, cpu_sampler=CpuUsageSampler(), cpu_count_override=4)
    assert m_missing == {
        "cpu": {"usage_percent": None, "cores": 4},
        "memory": None,
        "load": None,
        "uptime_seconds": None,
    }
