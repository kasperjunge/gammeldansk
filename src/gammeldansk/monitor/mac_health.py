"""Health guard for training on the Mac mini. Stats go to a JSONL log only.

Checks memory pressure on every call (one sysctl, no process spawn) and
samples swap, thermal state, CPU, GPU and disk every 20 seconds. Stops on:
- memory pressure critical, or warn for two minutes (a checkpoint save
  can raise a short warn, which macOS lowers again within a minute or two);
- less than `min_disk_gib` free;
- thermal state serious or critical, or fair for five minutes;
- swap growing by more than 256 MiB in ten minutes, for 20 seconds.
"""

from __future__ import annotations

import ctypes
import json
import re
import resource
import shutil
import subprocess
import time
from collections import deque
from functools import cache
from pathlib import Path

from .port import HealthStop

# kern.memorystatus_vm_pressure_level
NORMAL, WARN, CRITICAL = 1, 2, 4


@cache
def _sysctl():
    fn = ctypes.CDLL(None, use_errno=True).sysctlbyname
    p = ctypes.c_void_p
    fn.argtypes = [ctypes.c_char_p, p, p, p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    return fn


def memory_pressure() -> int:
    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    if _sysctl()(b"kern.memorystatus_vm_pressure_level", ctypes.byref(level),
                 ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), "Cannot read memory pressure")
    return level.value


def thermal_state() -> int:
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    p = ctypes.c_void_p
    lookup = ctypes.CFUNCTYPE(p, ctypes.c_char_p)
    cls = lookup(("objc_getClass", objc))(b"NSProcessInfo")
    sel = lookup(("sel_registerName", objc))
    send = ctypes.CFUNCTYPE(p, p, p)(("objc_msgSend", objc))
    info = send(cls, sel(b"processInfo"))
    state = ctypes.CFUNCTYPE(ctypes.c_long, p, p)(("objc_msgSend", objc))
    return state(info, sel(b"thermalState"))


def _gpu_pct() -> int | None:
    try:
        out = subprocess.check_output(
            ["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d1", "-l", "-w0"],
            stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(rb'"Device Utilization %"\s*=\s*(\d+)', out)
    return int(m[1]) if m else None


class MacHealth:
    def __init__(self, log: str | Path, disk_root: str | Path, min_disk_gib: float = 10,
                 every: float = 20.0, warn_seconds: float = 120.0):
        self.log, self.disk_root = Path(log), Path(disk_root)
        self.min_disk_gib, self.every = min_disk_gib, every
        self.warn_seconds = warn_seconds
        self.last: float | None = None
        self.failure: str | None = None
        self.since: dict[str, float] = {}
        self.swap: deque[tuple[float, float]] = deque()

    def _sustained(self, key: str, active: bool, now: float, seconds: float) -> bool:
        if not active:
            self.since.pop(key, None)
            return False
        return now - self.since.setdefault(key, now) >= seconds

    def _sample(self, now: float) -> dict:
        import psutil

        swap = psutil.swap_memory().used / 2**20
        self.swap.append((now, swap))
        while self.swap[0][0] < now - 600:
            self.swap.popleft()
        return {
            "cpu_pct": psutil.cpu_percent(interval=None),
            "gpu_pct": _gpu_pct(),
            "disk_free_gib": shutil.disk_usage(self.disk_root).free / 2**30,
            "swap_used_mib": swap,
            "swap_growth_10min_mib": swap - min(v for _, v in self.swap),
            "thermal": thermal_state(),
            "rss_mib": psutil.Process().memory_info().rss / 2**20,
            "rss_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        }

    def _review(self, row: dict, now: float) -> str | None:
        if row["disk_free_gib"] < self.min_disk_gib:
            return f"Less than {self.min_disk_gib} GiB of free disk"
        if row["thermal"] not in (0, 1):
            return f"Unsafe thermal state {row['thermal']}"
        if self._sustained("thermal", row["thermal"] == 1, now, 300):
            return "Elevated thermal state for five minutes"
        if self._sustained("swap", row["swap_growth_10min_mib"] > 256, now, 20):
            return "Swap grew more than 256 MiB in ten minutes"
        return None

    def check(self, force: bool = False) -> None:
        if self.failure:
            raise HealthStop(self.failure)
        now = time.monotonic()
        try:
            pressure = memory_pressure()
            warn = self._sustained("pressure", pressure == WARN, now,
                                   self.warn_seconds)
            due = force or self.last is None or now - self.last >= self.every
            if pressure == NORMAL and not due:
                return
            row: dict = {"time": time.time(), "pressure": pressure}
            if pressure not in (NORMAL, WARN):
                self.failure = f"Memory pressure level {pressure}"
            elif warn:
                self.failure = (f"Memory pressure level {pressure} for "
                                f"{self.warn_seconds:.0f} s")
            else:
                row.update(self._sample(now))
                self.failure = self._review(row, now)
                self.last = now
        except HealthStop:
            raise
        except Exception as exc:  # noqa: BLE001
            self.failure = f"Cannot measure machine health ({type(exc).__name__})"
            row = {"time": time.time()}
        if self.failure:
            row["stop"] = self.failure
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        if self.failure:
            raise HealthStop(self.failure)


PRESSURE = {NORMAL: "normal", WARN: "warn", CRITICAL: "critical"}
THERMAL = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}


def snapshot(disk_root: str | Path) -> dict:
    """The machine now, for the dashboard. Never raises; unknown is None."""
    import psutil

    out: dict = {}
    for key, read in (
            ("disk_free_gib",
             lambda: round(shutil.disk_usage(disk_root).free / 2**30, 1)),
            ("memory_pressure", lambda: PRESSURE.get(memory_pressure(), "unknown")),
            ("thermal", lambda: THERMAL.get(thermal_state(), "unknown")),
            ("swap_used_gib", lambda: round(psutil.swap_memory().used / 2**30, 2)),
            ("memory_used_pct", lambda: psutil.virtual_memory().percent),
            ("gpu_pct", _gpu_pct)):
        try:
            out[key] = read()
        except Exception:  # noqa: BLE001
            out[key] = None
    return out
