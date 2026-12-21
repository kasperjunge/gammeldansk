"""Colab provider: a one-click notebook. Colab has no API to start a session.

- start: publish the code to the run repo (compute.code), point
  next.json in the control repo at the run (compute.control), make sure
  the gist holds the generated notebook (sync_gist), and return the
  notebook link. Whoever opens it (Kasper or a browser agent) sets a
  GPU runtime and clicks Run all; nothing is typed.
- status: "running" while a colab worker holds a live lease.
- stop: a "stop" handover request on the lease.
- quota: unknown (None). Colab's limits are not published.

The notebook is generated (compute.colab.notebook) into
notebooks/colab_worker.ipynb and published as a secret GitHub gist, so
Colab opens it without access to the private repo. Every start compares
the SHA-256 of the gist's notebook with the generated one and republishes
the gist if they differ. `gd colab publish` does the same by hand. The
notebook holds no tokens: it reads HF_TOKEN from Colab secrets.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Protocol

GIST_USER = "kasperjunge"
GIST_ID = "90e3180c53e1a1884be7dee373a1dfad"
NOTEBOOK = (f"https://colab.research.google.com/gist/{GIST_USER}/{GIST_ID}/"
            "colab_worker.ipynb")


FILE = "colab_worker.ipynb"


class GistClient(Protocol):
    def read(self, gist_id: str, filename: str) -> str | None:
        """The file's content, or None if the gist lacks it."""
        ...

    def write(self, gist_id: str, filename: str, content: str) -> None: ...


class GhGist:
    """GistClient over the `gh` CLI."""

    def read(self, gist_id: str, filename: str) -> str | None:
        out = subprocess.run(["gh", "api", f"gists/{gist_id}"], check=True,
                             capture_output=True, text=True)
        f = json.loads(out.stdout).get("files", {}).get(filename)
        if f is None:
            return None
        if f.get("truncated"):  # over 1 MB: fetch the raw file
            raw = subprocess.run(["gh", "api", f["raw_url"]], check=True,
                                 capture_output=True, text=True)
            return raw.stdout
        return f.get("content")

    def write(self, gist_id: str, filename: str, content: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / filename
            path.write_text(content, encoding="utf-8")
            subprocess.run(["gh", "gist", "edit", gist_id, "-f", filename,
                            str(path)], check=True, capture_output=True)


def _sha(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode()).hexdigest()


def sync_gist(gist: GistClient, content: str | None = None) -> bool:
    """Make the gist hold the generated notebook. True if it was republished."""
    from .notebook import render

    content = render() if content is None else content
    if _sha(gist.read(GIST_ID, FILE)) == _sha(content):
        return False
    gist.write(GIST_ID, FILE, content)
    if _sha(gist.read(GIST_ID, FILE)) != _sha(content):
        raise RuntimeError("The gist still differs from the generated notebook")
    return True


def publish_notebook(repo_root: Path, gist: GistClient | None = None) -> str:
    """Regenerate the notebook file and sync the gist. Returns the link."""
    from .notebook import render, write

    write(Path(repo_root) / "notebooks" / FILE)
    sync_gist(gist or GhGist(), render())
    return NOTEBOOK


class ColabProvider:
    name = "colab"
    manual = True  # starts need a click

    def __init__(self, repo_root: Path, read_lease=None, request_stop=None,
                 write_next=None, clock=None, gist: GistClient | None = None):
        import time

        self.repo_root = Path(repo_root)
        self.read_lease = read_lease  # callable(run) -> Lease | None
        self.request_stop = request_stop
        self.write_next = write_next  # callable(run, run_repo, code) or None
        self.clock = clock or time.time
        self.gist = gist or GhGist()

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
        republished = sync_gist(self.gist)
        return {"provider": self.name, "link": NOTEBOOK, "run": c.name,
                "code": code["commit"], "manual": True,
                "gist": "republished" if republished else "current"}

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
