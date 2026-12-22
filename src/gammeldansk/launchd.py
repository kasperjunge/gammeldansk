"""launchd jobs on the Mac: the plist shape, uv's path and (re)install.

Every long-running `gd` process on the Mac (worker, orchestrator, board,
dashboard) runs as a LaunchAgent built here, so they share one uv lookup,
one plist shape and one install step.
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

AGENTS = Path("~/Library/LaunchAgents")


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


def domain() -> str:
    return f"gui/{os.getuid()}"


def plist_path(label: str, agents_dir: str | Path = AGENTS) -> Path:
    return Path(agents_dir).expanduser() / f"{label}.plist"


def job(label: str, repo: str | Path, gd_args: list[str], logs: Path, name: str,
        *, extras: tuple[str, ...] = (), keep_alive: Any = True,
        throttle: int = 30, env: dict[str, str] | None = None,
        uv: str | None = None) -> dict[str, Any]:
    """A plist dict that runs `uv run --project <repo> [--extra X] gd <gd_args>`.

    Logs go to <logs>/<name>.out.log and <logs>/<name>.err.log.
    """
    extra_args = [a for x in extras for a in ("--extra", x)]
    return {
        "Label": label,
        "ProgramArguments": [
            uv or find_uv(), "run", "--project", str(repo), *extra_args, "gd",
            *gd_args,
        ],
        "WorkingDirectory": str(repo),
        "RunAtLoad": True,
        "KeepAlive": keep_alive,
        "ThrottleInterval": throttle,
        "ProcessType": "Background",
        "StandardOutPath": str(logs / f"{name}.out.log"),
        "StandardErrorPath": str(logs / f"{name}.err.log"),
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1", **(env or {})},
    }


def write(spec: dict[str, Any], agents_dir: str | Path = AGENTS) -> Path:
    path = plist_path(spec["Label"], agents_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    Path(spec["StandardOutPath"]).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        plistlib.dump(spec, f)
    return path


def bootstrap(path: Path) -> None:
    subprocess.run(["launchctl", "bootstrap", domain(), str(path)], check=True)


def bootout(label: str) -> None:
    subprocess.run(["launchctl", "bootout", f"{domain()}/{label}"],
                   capture_output=True, check=False)


def install(spec: dict[str, Any], agents_dir: str | Path = AGENTS) -> Path:
    """Replace a running job: bootout, write the plist, bootstrap."""
    bootout(spec["Label"])
    path = write(spec, agents_dir)
    bootstrap(path)
    return path


def list_jobs(prefix: str = "tech.gammeldansk.") -> list[dict]:
    """Loaded jobs whose label starts with prefix: label, pid, last exit."""
    try:
        out = subprocess.run(["launchctl", "list"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    jobs = []
    for line in out.splitlines():
        pid, code, label = (line.split("\t") + ["", "", ""])[:3]
        if label.startswith(prefix):
            exit_code = int(code) if code.lstrip("-").isdigit() else None
            jobs.append({"label": label, "pid": int(pid) if pid.isdigit() else None,
                         "last_exit": exit_code})
    return sorted(jobs, key=lambda j: j["label"])
