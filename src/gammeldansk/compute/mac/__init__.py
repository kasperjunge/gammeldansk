"""Mac provider: run the worker under launchd.

The job restarts only after a crash (nonzero exit). A clean stop,
including a health stop for memory, swap, heat or disk, exits 0, so
launchd never restarts into a resource failure. ThrottleInterval spaces
out restarts after crashes.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

LABEL = "tech.gammeldansk.worker"


def find_uv() -> str:
    """Absolute path to uv. launchd jobs get a minimal PATH without
    ~/.local/bin, so a bare "uv" fails with EX_CONFIG (78)."""
    found = os.environ.get("UV") or shutil.which("uv")
    if found:
        return str(Path(found).resolve())
    for candidate in (Path.home() / ".local/bin/uv", Path("/opt/homebrew/bin/uv"),
                      Path("/usr/local/bin/uv"), Path.home() / ".cargo/bin/uv"):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError("uv not found; set UV to its absolute path")


def label(run: str) -> str:
    return f"{LABEL}.{run}"


def plist(run: str, config_path: str, repo: str | Path, runs_dir: str | Path,
          uv: str | None = None, throttle: int = 600) -> dict[str, Any]:
    repo, runs_dir = Path(repo).resolve(), Path(runs_dir).resolve()
    logs = runs_dir / run / "logs"
    return {
        "Label": label(run),
        "ProgramArguments": [
            uv or find_uv(), "run", "--project", str(repo),
            "--extra", "mlx", "--extra", "torch", "gd", "worker",
            "--run", str(Path(config_path).resolve()),
            "--runs-dir", str(runs_dir), "--provider", "mac",
        ],
        "WorkingDirectory": str(repo),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": throttle,
        "ProcessType": "Background",
        "StandardOutPath": str(logs / "launchd.out.log"),
        "StandardErrorPath": str(logs / "launchd.err.log"),
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1"},
    }


class MacProvider:
    name = "mac"

    def __init__(self, repo: str | Path, runs_dir: str | Path,
                 agents_dir: str | Path = "~/Library/LaunchAgents"):
        self.repo, self.runs_dir = Path(repo), Path(runs_dir)
        self.agents_dir = Path(agents_dir).expanduser()

    def plist_path(self, run: str) -> Path:
        return self.agents_dir / f"{label(run)}.plist"

    def write_plist(self, run: str, config_path: str) -> Path:
        path = self.plist_path(run)
        path.parent.mkdir(parents=True, exist_ok=True)
        (self.runs_dir / run / "logs").mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            plistlib.dump(plist(run, config_path, self.repo, self.runs_dir), f)
        return path

    def _domain(self) -> str:
        return f"gui/{os.getuid()}"

    def start(self, config_path: str) -> dict[str, Any]:
        from ...core.config import load

        run = load(config_path).name
        path = self.write_plist(run, config_path)
        # A worker that exited cleanly stays loaded; reload it to start again.
        if self.status(run).get("state") != "running":
            self.stop(run)
        subprocess.run(["launchctl", "bootstrap", self._domain(), str(path)],
                       check=True)
        return {"provider": self.name, "label": label(run)}

    def stop(self, run: str) -> None:
        subprocess.run(["launchctl", "bootout", f"{self._domain()}/{label(run)}"],
                       capture_output=True, check=False)

    def status(self, run: str) -> dict[str, Any]:
        out = subprocess.run(["launchctl", "print", f"{self._domain()}/{label(run)}"],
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
    logs = runs_dir / "orchestrator"
    logs.mkdir(parents=True, exist_ok=True)
    name = f"{ORCHESTRATOR}.{run}"
    spec = {
        "Label": name,
        "ProgramArguments": [
            uv or find_uv(), "run", "--project", str(repo),
            "--extra", "kaggle", "gd", "orchestrate",
            "--run", str(Path(config_path).resolve()), "--runs-dir", str(runs_dir),
            "--interval", str(int(interval)),
        ] + (["--eval-every", str(eval_every)] if eval_every > 0 else []),
        "WorkingDirectory": str(repo),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 60,
        "ProcessType": "Background",
        "StandardOutPath": str(logs / f"{run}.out.log"),
        "StandardErrorPath": str(logs / f"{run}.err.log"),
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1",
                                 "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
    }
    path = Path("~/Library/LaunchAgents").expanduser() / f"{name}.plist"
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", f"{domain}/{name}"],
                   capture_output=True, check=False)
    with open(path, "wb") as f:
        plistlib.dump(spec, f)
    subprocess.run(["launchctl", "bootstrap", domain, str(path)], check=True)
    return path
