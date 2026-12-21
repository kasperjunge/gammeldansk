"""GPU lock: one training process per machine, as a file lock under runs/.

gpu_lock_holder() reads the holder without locking: status and the
orchestrator use it to see that the Mac GPU is busy.
"""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path


class Busy(RuntimeError):
    pass


def gpu_lock_holder(runs_dir: str | Path) -> int | None:
    """PID holding runs/.gpu.lock, if that process is alive. Never locks."""
    path = Path(runs_dir) / ".gpu.lock"
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if not text.startswith("pid "):
        return None
    try:
        pid = int(text.split()[1])
        os.kill(pid, 0)
    except (ValueError, IndexError, ProcessLookupError):
        return None
    except PermissionError:
        pass  # alive, owned by someone else
    return pid


@contextmanager
def gpu_lock(runs_dir: str | Path):
    path = Path(runs_dir) / ".gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            raise Busy(f"GPU lock held: {f.read().strip() or path}") from None
        f.seek(0)
        f.truncate()
        f.write(f"pid {os.getpid()}\n")
        f.flush()
        try:
            yield
        finally:
            f.truncate(0)
            fcntl.flock(f, fcntl.LOCK_UN)
