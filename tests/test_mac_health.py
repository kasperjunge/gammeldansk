"""Mac health guard: memory pressure warn must last before it stops a run."""

import json

import pytest

from gammeldansk.monitor import mac_health
from gammeldansk.monitor.port import HealthStop

HEALTHY = {"cpu_pct": 1.0, "gpu_pct": 99, "disk_free_gib": 50.0, "swap_used_mib": 0.0,
           "swap_growth_10min_mib": 0.0, "thermal": 0, "rss_mib": 1.0,
           "rss_peak_mib": 1.0}


@pytest.fixture
def guard(tmp_path, monkeypatch):
    clock = {"now": 1000.0, "level": mac_health.NORMAL}
    monkeypatch.setattr(mac_health.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(mac_health, "memory_pressure", lambda: clock["level"])
    monkeypatch.setattr(mac_health.MacHealth, "_sample",
                        lambda self, now: dict(HEALTHY))
    return mac_health.MacHealth(tmp_path / "health.jsonl", tmp_path), clock


def test_short_warn_does_not_stop(guard):
    g, clock = guard
    g.check(force=True)
    clock["level"] = mac_health.WARN
    for _ in range(3):  # 90 s of warn, as after a checkpoint save
        clock["now"] += 30
        g.check()
    clock["level"] = mac_health.NORMAL
    clock["now"] += 30
    g.check()
    clock["level"] = mac_health.WARN  # a new warn starts its own clock
    clock["now"] += 30
    g.check()
    rows = [json.loads(r) for r in g.log.read_text().splitlines()]
    assert [r["pressure"] for r in rows if r["pressure"] != 1] == [2, 2, 2, 2]
    assert not any("stop" in r for r in rows)


def test_sustained_warn_stops(guard):
    g, clock = guard
    clock["level"] = mac_health.WARN
    g.check()
    clock["now"] += 119
    g.check()
    clock["now"] += 1
    with pytest.raises(HealthStop, match="level 2 for 120 s"):
        g.check()
    with pytest.raises(HealthStop):  # stays stopped
        g.check()


def test_critical_stops_at_once(guard):
    g, clock = guard
    clock["level"] = mac_health.CRITICAL
    with pytest.raises(HealthStop, match="Memory pressure level 4"):
        g.check()
    assert json.loads(g.log.read_text().splitlines()[-1])["stop"]
