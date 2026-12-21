"""Colab provider: a one-click notebook. Colab has no API to start a session.

- start: publish the code to the run repo (compute.code), point
  next.json in the control repo at the run (compute.control), and return
  the notebook link. Whoever opens it (Kasper or a browser agent) sets a
  GPU runtime and clicks Run all; nothing is typed.
- status: "running" while a colab worker holds a live lease.
- stop: a "stop" handover request on the lease.
- quota: unknown (None). Colab's limits are not published.

The notebook is generated (compute.colab.notebook) into
notebooks/colab_worker.ipynb and published as a secret GitHub gist, so
Colab opens it without access to the private repo. `gd colab publish`
updates the gist. The notebook holds no tokens: it reads HF_TOKEN from
Colab secrets.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

GIST_USER = "kasperjunge"
GIST_ID = "90e3180c53e1a1884be7dee373a1dfad"
NOTEBOOK = (f"https://colab.research.google.com/gist/{GIST_USER}/{GIST_ID}/"
            "colab_worker.ipynb")


def publish_notebook(repo_root: Path) -> str:
    """Regenerate the notebook and push it to the gist. Returns the link."""
    from .notebook import write

    path = write(Path(repo_root) / "notebooks" / "colab_worker.ipynb")
    subprocess.run(["gh", "gist", "edit", GIST_ID, "-f", path.name, str(path)],
                   check=True, capture_output=True)
    return NOTEBOOK


class ColabProvider:
    name = "colab"
    manual = True  # starts need a click

    def __init__(self, repo_root: Path, read_lease=None, request_stop=None,
                 write_next=None, clock=None):
        import time

        self.repo_root = Path(repo_root)
        self.read_lease = read_lease  # callable(run) -> Lease | None
        self.request_stop = request_stop
        self.write_next = write_next  # callable(run, run_repo, code) or None
        self.clock = clock or time.time

    def start(self, config_path: str) -> dict[str, Any]:
        from ...core.config import load
        from ..code import publish
        from ..control import write_next

        c = load(config_path)
        code = publish(self.repo_root, config_path, c.store_repo)
        if self.write_next:
            self.write_next(c.name, c.store_repo, code["commit"])
        else:
            write_next(c.name, c.store_repo, self.name, code["commit"])
        return {"provider": self.name, "link": NOTEBOOK, "run": c.name,
                "code": code["commit"], "manual": True}

    def status(self, run: str) -> dict[str, Any]:
        lease = self.read_lease(run) if self.read_lease else None
        if lease is not None and lease.holder.split(":")[0] == self.name:
            if lease.alive(self.clock()):
                return {"state": "running", "holder": lease.holder}
            return {"state": "lost", "holder": lease.holder}
        return {"state": "idle"}

    def stop(self, run: str) -> None:
        if self.request_stop is None:
            raise RuntimeError("Colab stop needs the run's lease store")
        self.request_stop(run)

    def quota_seconds(self) -> float | None:
        return None
