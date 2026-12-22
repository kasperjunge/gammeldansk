"""Mac provider: run the worker under launchd.

The job restarts only after a crash (nonzero exit). A clean stop,
including a health stop for memory, swap, heat or disk, exits 0, so
launchd never restarts into a resource failure. ThrottleInterval spaces
out restarts after crashes.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from ... import launchd
from ...launchd import find_uv

__all__ = ["LABEL", "MacProvider", "find_uv", "install_orchestrator", "label",
           "plist"]

LABEL = "tech.gammeldansk.worker"


def label(run: str) -> str:
    return f"{LABEL}.{run}"


def plist(run: str, config_path: str, repo: str | Path, runs_dir: str | Path,
          uv: str | None = None, throttle: int = 600) -> dict[str, Any]:
    repo, runs_dir = Path(repo).resolve(), Path(runs_dir).resolve()
    return launchd.job(
        label(run), repo,
        ["worker", "--run", str(Path(config_path).resolve()),
         "--runs-dir", str(runs_dir), "--provider", "mac"],
        runs_dir / run / "logs", "launchd", extras=("mlx", "torch"),
        keep_alive={"SuccessfulExit": False}, throttle=throttle, uv=uv)


class MacProvider:
    name = "mac"

    def __init__(self, repo: str | Path, runs_dir: str | Path,
                 agents_dir: str | Path = launchd.AGENTS):
        self.repo, self.runs_dir = Path(repo), Path(runs_dir)
        self.agents_dir = Path(agents_dir).expanduser()

    def plist_path(self, run: str) -> Path:
        return launchd.plist_path(label(run), self.agents_dir)

    def write_plist(self, run: str, config_path: str) -> Path:
        return launchd.write(plist(run, config_path, self.repo, self.runs_dir),
                             self.agents_dir)

    def start(self, config_path: str) -> dict[str, Any]:
        from ...core.config import load

        run = load(config_path).name
        path = self.write_plist(run, config_path)
        # A worker that exited cleanly stays loaded; reload it to start again.
        if self.status(run).get("state") != "running":
            self.stop(run)
        launchd.bootstrap(path)
        return {"provider": self.name, "label": label(run)}

    def stop(self, run: str) -> None:
        launchd.bootout(label(run))

    def status(self, run: str) -> dict[str, Any]:
        out = subprocess.run(["launchctl", "print", f"{launchd.domain()}/{label(run)}"],
                             capture_output=True, text=True)
        if out.returncode:
            return {"loaded": False, "state": "idle"}
        info: dict[str, Any] = {"loaded": True}
        for line in out.stdout.splitlines():
            line = line.strip()
            for key in ("state", "pid", "last exit code"):
                if line.startswith(key + " ="):
                    info.setdefault(key.replace(" ", "_"),
                                    line.split("=", 1)[1].strip())
        info["state"] = "running" if info.get("state") == "running" else "idle"
        return info

    def quota_seconds(self) -> float | None:
        return None


ORCHESTRATOR = "tech.gammeldansk.orchestrator"


def install_orchestrator(run: str, config_path: str, repo: str | Path,
                         runs_dir: str | Path, interval: float = 120,
                         uv: str | None = None, eval_every: int = 0) -> Path:
    """Run `gd orchestrate` for one run under launchd, always restarted.

    eval_every > 0 also starts `gd eval` on new checkpoints (off by default).
    """
    repo, runs_dir = Path(repo).resolve(), Path(runs_dir).resolve()
    args = ["orchestrate", "--run", str(Path(config_path).resolve()),
            "--runs-dir", str(runs_dir), "--interval", str(int(interval))]
    if eval_every > 0:
        args += ["--eval-every", str(eval_every)]
    return launchd.install(launchd.job(
        f"{ORCHESTRATOR}.{run}", repo, args, runs_dir / "orchestrator", run,
        extras=("kaggle",), throttle=60,
        env={"HF_HUB_DISABLE_PROGRESS_BARS": "1"}, uv=uv))
