"""Board server: TensorBoard on 127.0.0.1, behind Tailscale serve.

Tailscale serve maps https://<mac>.<tailnet>.ts.net:8445 to
127.0.0.1:6006 and adds the Tailscale-User-Login header. The server
answers only requests whose header equals the owner's login (GD_LOGIN),
so other tailnet members get 403. Without a login it refuses to start.

While serving, it syncs every run's records from HF into the logdir.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

LABEL = "tech.gammeldansk.board"
PORT = 6006


def protected(login: str):
    from tensorboard import program

    def server(app, flags):
        def authorized(environ, start_response):
            if environ.get("HTTP_TAILSCALE_USER_LOGIN") != login:
                start_response("403 Forbidden", [("Content-Type", "text/plain")])
                return [b"Access restricted to the training owner."]
            return app(environ, start_response)

        return program.WerkzeugServer(authorized, flags)

    return server


def launch(logdir: Path, login: str, port: int = PORT) -> str:
    from tensorboard import program

    if not login:
        raise ValueError("Missing Tailscale login (GD_LOGIN)")
    board = program.TensorBoard(server_class=protected(login))
    board.configure(argv=[
        "tensorboard", "--logdir", str(logdir), "--host", "127.0.0.1",
        "--port", str(port), "--reload_interval", "15", "--load_fast", "false",
        "--samples_per_plugin", "text=500", "--window_title", "Gammeldansk",
    ])
    return board.launch()


def serve(logdir: Path, login: str, port: int = PORT, sync_every: float = 300,
          log=print) -> None:
    from .board_sync import sync_all

    logdir.mkdir(parents=True, exist_ok=True)
    log(json.dumps({"event": "serve", "url": launch(logdir, login, port)}))
    open_runs: dict = {}
    while True:
        if sync_every > 0:
            out = sync_all(logdir, log=log, open_runs=open_runs)
            if any(out.values()):
                log(json.dumps({"event": "sync", "new_rows": out}))
            time.sleep(sync_every)
        else:
            time.sleep(3600)


def plist(repo: Path, logdir: Path, login: str, port: int = PORT,
          sync_every: float = 300, uv: str | None = None) -> dict[str, Any]:
    logs = logdir / ".logs"
    return {
        "Label": LABEL,
        "ProgramArguments": [
            uv or shutil.which("uv") or "uv", "run", "--project", str(repo), "gd",
            "board", "serve", "--logdir", str(logdir), "--port", str(port),
            "--sync-every", str(int(sync_every)),
        ],
        "WorkingDirectory": str(repo),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "ProcessType": "Background",
        "StandardOutPath": str(logs / "board.out.log"),
        "StandardErrorPath": str(logs / "board.err.log"),
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1", "GD_LOGIN": login,
                                 "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
    }


def plist_path() -> Path:
    return Path("~/Library/LaunchAgents").expanduser() / f"{LABEL}.plist"


def install(repo: Path, logdir: Path, login: str, port: int = PORT,
            sync_every: float = 300) -> Path:
    import plistlib
    import subprocess

    path = plist_path()
    (logdir / ".logs").mkdir(parents=True, exist_ok=True)
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"],
                   capture_output=True, check=False)
    with open(path, "wb") as f:
        plistlib.dump(plist(repo, logdir, login, port, sync_every), f)
    subprocess.run(["launchctl", "bootstrap", domain, str(path)], check=True)
    return path
