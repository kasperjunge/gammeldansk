"""gd mac, kaggle, colab and orchestrate: providers and the orchestrator."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from .common import REPO, open_store, providers, resolve_config


def cmd_mac(args) -> int:
    from ..compute.mac import MacProvider, plist
    from ..core import config

    provider = MacProvider(REPO, args.runs_dir)
    if args.action == "plist":
        import plistlib

        c = config.load(args.run)
        sys.stdout.write(plistlib.dumps(plist(c.name, args.run, REPO,
                                              args.runs_dir)).decode())
    elif args.action == "start":
        provider.start(args.run)
    elif args.action == "stop":
        provider.stop(config.load(args.run).name)
    else:
        print(json.dumps(provider.status(config.load(args.run).name)))
    return 0


def cmd_kaggle(args) -> int:
    from ..core import config

    if args.action == "token":
        from ..compute.kaggle import KaggleProvider

        if not args.token_file:
            raise SystemExit("gd kaggle token needs --token-file")
        k = KaggleProvider(REPO, Path(args.runs_dir))
        print(json.dumps({"dataset": k.upload_token(Path(args.token_file).read_text())}))
        return 0
    if not args.run:
        raise SystemExit(f"gd kaggle {args.action} needs --run")
    c = config.load(args.run)
    k = providers(c, args.run, args.runs_dir)["kaggle"]
    if args.action == "preflight":
        print(json.dumps(k.preflight(c.store_repo)))
    elif args.action == "start":
        print(json.dumps(k.start(args.run)))
    elif args.action == "status":
        print(json.dumps(k.status(c.name)))
    else:
        print(json.dumps({"quota_hours": round(k.quota_seconds() / 3600, 2)}))
    return 0


def cmd_colab(args) -> int:
    from ..compute import colab
    from ..core import config

    if args.action == "notebook":
        from ..compute.colab.notebook import write

        print(write(REPO / "notebooks" / "colab_worker.ipynb"))
        return 0
    if args.action == "publish":
        print(colab.publish_notebook(REPO))
        return 0
    if not args.run:
        raise SystemExit("gd colab start needs --run")
    c = config.load(resolve_config(args.run))
    print(json.dumps(providers(c, args.run, args.runs_dir)["colab"].start(
        resolve_config(args.run))))
    return 0


def cmd_orchestrate(args) -> int:
    from ..compute.orchestrator import Orchestrator
    from ..core import config
    from ..monitor.port import FanOut, LogNotifier

    logging.disable(logging.WARNING)
    c = config.load(args.run)
    if args.install:
        from ..compute.mac import install_orchestrator

        print(install_orchestrator(c.name, args.run, REPO, args.runs_dir,
                                   args.interval, eval_every=args.eval_every))
        return 0
    notifiers = [LogNotifier()]
    if sys.platform == "darwin" and not args.quiet:
        from ..monitor.macos_notify import MacNotifier

        notifiers.append(MacNotifier())
    all_providers = providers(c, args.run, args.runs_dir)
    orch = Orchestrator(
        c, str(Path(args.run).resolve()), open_store(c, args.runs_dir),
        {n: all_providers[n] for n in c.providers.order if n in all_providers},
        FanOut(*notifiers),
        Path(args.runs_dir) / "orchestrator" / f"{c.name}.json",
        dry_run=args.dry_run, lost_cooldown=args.lost_cooldown,
        runs_dir=args.runs_dir)
    if args.eval_every:
        from ..compute.eval_trigger import EvalTrigger

        orch.eval_trigger = EvalTrigger(
            args.eval_every, eval_launcher(str(Path(args.run).resolve()),
                                            args.runs_dir), orch.state)
    if args.reset:
        orch.reset(args.reset)
    orch.loop(args.interval, once=args.once)
    return 0


def eval_launcher(config_path: str, runs_dir: str):
    """Start `gd eval` as a detached low-priority process, logging to runs/."""
    import subprocess

    from ..launchd import find_uv

    logs = Path(runs_dir) / "orchestrator"
    logs.mkdir(parents=True, exist_ok=True)

    def launch():
        with open(logs / "eval.log", "a") as out:
            return subprocess.Popen(
                ["nice", "-n", "10", find_uv(), "run", "--project", str(REPO),
                 "--extra", "torch", "gd", "eval", "--run", config_path,
                 "--runs-dir", str(runs_dir)],
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                cwd=REPO)

    return launch

