"""Colab provider: a one-click notebook. Colab has no API to start a session.

- start: publish the code to the run repo (compute.code) and return the
  notebook link. The orchestrator sends it as a notification; Kasper
  opens it, sets RUN, and runs all cells.
- status: from the run's lease. "running" while a colab worker holds it.
- stop: a "stop" handover request on the lease.
- quota: unknown (None). Colab's limits are not published.

The notebook is notebooks/colab_worker.ipynb. It reads HF_TOKEN from
Colab secrets and stops before the session limit with a final
checkpoint and a lease release.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

NOTEBOOK = ("https://colab.research.google.com/github/kasperjunge/gammeldansk/"
            "blob/main/notebooks/colab_worker.ipynb")


class ColabProvider:
    name = "colab"
    manual = True  # starts need a click

    def __init__(self, repo_root: Path, read_lease=None, request_stop=None):
        self.repo_root = Path(repo_root)
        self.read_lease = read_lease  # callable(run) -> Lease | None
        self.request_stop = request_stop

    def start(self, config_path: str) -> dict[str, Any]:
        from ...core.config import load
        from ..code import publish

        c = load(config_path)
        code = publish(self.repo_root, config_path, c.store_repo)
        return {"provider": self.name, "link": NOTEBOOK, "run": c.name,
                "code": code["commit"], "manual": True}

    def status(self, run: str) -> dict[str, Any]:
        lease = self.read_lease(run) if self.read_lease else None
        if lease is not None and lease.holder.split(":")[0] == self.name:
            return {"state": "running", "holder": lease.holder}
        return {"state": "idle"}

    def stop(self, run: str) -> None:
        if self.request_stop is None:
            raise RuntimeError("Colab stop needs the run's lease store")
        self.request_stop(run)

    def quota_seconds(self) -> float | None:
        return None
