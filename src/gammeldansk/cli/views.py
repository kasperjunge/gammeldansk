"""gd board, status and dashboard: read-only views of the runs."""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from pathlib import Path

from .common import REPO, providers, resolve_config


def cmd_board(args) -> int:
    logdir = Path(args.logdir).resolve()
    if args.action == "path":
        print(logdir)
    elif args.action == "sync":
        from ..monitor.board_sync import sync_all

        repos = [args.repo] if args.repo else None
        print(json.dumps(sync_all(logdir, repos)))
    elif args.action == "serve":
        from ..monitor.board_serve import serve

        logging.disable(logging.WARNING)
        serve(logdir, args.login or os.environ.get("GD_LOGIN", ""), args.port,
              args.sync_every)
    else:
        from ..monitor.board_serve import install

        login = args.login or os.environ.get("GD_LOGIN", "")
        if not login:
            raise SystemExit("Set GD_LOGIN or --login to the owner's Tailscale login")
        print(install(REPO, logdir, login, args.port, args.sync_every))
    return 0


def run_report(path: str, runs_dir: str, control: str,
                stall_seconds: float | None = None, history: bool = False) -> dict:
    """`gd status` for one run config: read-only."""
    import tempfile
    from types import SimpleNamespace

    from ..compute import control as ctl
    from ..compute.status import report
    from ..core import config

    c = config.load(path)
    with tempfile.TemporaryDirectory(prefix="gd-status-") as tmp:
        if c.store.kind == "hf":
            from ..runs.hf_hub import HfHubRunStore

            store = HfHubRunStore(c.store_repo, c.name, tmp, provider="status",
                                  create=False)
        else:  # read the files directly; a LocalRunStore would create its folder
            store = SimpleNamespace(root=Path(runs_dir) / c.name)
        all_providers = providers(c, path, runs_dir)
        hub = c.store.kind == "hf"
        return report(
            c, store,
            {n: all_providers[n] for n in c.providers.order if n in all_providers},
            now=time.time(),
            read_next=(lambda: ctl.read_next(repo=control)) if hub else None,
            read_session=((lambda p: ctl.read_session(c.name, p, repo=control))
                          if hub else None),
            orchestrator_state=Path(runs_dir) / "orchestrator" / f"{c.name}.json",
            runs_dir=runs_dir, stall_seconds=stall_seconds, history=history)


def cmd_status(args) -> int:
    from ..compute.status import text

    logging.disable(logging.WARNING)
    r = run_report(resolve_config(args.run), args.runs_dir, args.control,
                    args.stall_seconds)
    print(json.dumps(r, indent=1) if args.json else text(r))
    return 0


def dashboard_collect(runs_dir: str, logdir: Path, control: str) -> dict:
    """Everything the dashboard shows, read once."""
    from .. import launchd
    from ..compute.colab import NOTEBOOK
    from ..monitor.board_sync import PREFIX, list_runs
    from ..monitor.dashboard import tail_notes
    from ..monitor.mac_health import snapshot

    hidden_file = logdir / ".hidden"
    hidden = set(hidden_file.read_text().split()) if hidden_file.exists() else set()
    runs = []
    for repo in list_runs():
        name = repo.split("/", 1)[1][len(PREFIX):]
        if name in hidden:
            continue
        try:
            path = resolve_config(name)
        except SystemExit:
            runs.append({"run": name, "repo": repo, "verdict": "unknown",
                         "reason": "no config in configs/"})
            continue
        try:
            r = run_report(path, runs_dir, control, history=True)
            r["config"] = str(Path(path).resolve().relative_to(REPO))
        except Exception as exc:  # noqa: BLE001 - one bad run must not hide the rest
            r = {"run": name, "repo": repo, "verdict": "unknown",
                 "reason": f"{type(exc).__name__}: {exc}"}
        orch = Path(runs_dir) / "orchestrator" / f"{name}.err.log"
        r["notes"] = tail_notes({
            "orchestrator": orch,
            "worker": Path(runs_dir) / name / "logs" / "launchd.err.log"})
        runs.append(r)
    local = sorted(Path(runs_dir).rglob("*.safetensors"))
    return {
        "host": {"name": socket.gethostname(), **snapshot(REPO)},
        "jobs": launchd.list_jobs(),
        "local_checkpoints": [{"path": str(p.relative_to(runs_dir)),
                               "gib": round(p.stat().st_size / 2**30, 2)}
                              for p in local],
        "colab_notebook": NOTEBOOK,
        "runs": runs,
    }


def cmd_dashboard(args) -> int:
    from ..monitor import dashboard

    logging.disable(logging.WARNING)
    login = args.login or os.environ.get("GD_LOGIN", "")
    if args.action == "once":
        print(json.dumps(dashboard_collect(args.runs_dir, Path(args.logdir),
                                            args.control), indent=1))
    elif args.action == "serve":
        dashboard.serve(lambda: dashboard_collect(args.runs_dir, Path(args.logdir),
                                                   args.control),
                        login, args.port, args.refresh)
    else:
        if not login:
            raise SystemExit("Set GD_LOGIN or --login to the owner's Tailscale login")
        print(dashboard.install(REPO, Path(args.runs_dir) / "dashboard", login,
                                args.port, args.refresh))
    return 0

