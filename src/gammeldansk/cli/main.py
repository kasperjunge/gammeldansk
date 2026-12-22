"""gd: the one command line entry point. Adapters are wired here.

    gd worker --run configs/<x>.toml       train or resume a run
    gd experiment --run configs/<x>.toml   short local run, no checkpoints
    gd board path|sync|serve|install       the TensorBoard, synced from HF
    gd config --run configs/<x>.toml       print the resolved config
    gd mac plist|start|stop|status         run the worker under launchd
    gd kaggle preflight|start|status|quota|token run the worker on Kaggle
    gd colab --run <x>                     publish code, point next.json, print link
    gd colab notebook|publish              regenerate the notebook, update the gist
    gd orchestrate --run <x>               keep the run on the best provider
    gd status --run <x> [--json]           read-only run status for babysitters
    gd dashboard once|serve|install        status page for every run, over Tailscale
    gd export --run <x> --out <dir>        export the best checkpoint to HF
    gd release --run <x> [--push <repo>]   HF model folder with model card
    gd eval --run <x>                      period prompts and val loss on CPU
    gd corpus <step> ...                   the corpus pipeline (gd corpus -h)
"""

from __future__ import annotations

import argparse
import json
import sys

from . import checkpoints, orchestration, training, views
from .common import REPO


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["corpus"]:
        from ..corpus.cli import main as corpus_main

        return corpus_main(argv[1:])
    parser = argparse.ArgumentParser(prog="gd", description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--runs-dir", default=str(REPO / "runs"))
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("worker", "experiment"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True, help="Path to a TOML run config")
        p.add_argument("--runs-dir", default=str(REPO / "runs"))
        p.add_argument("--backend", choices=["mlx", "torch"])
        p.add_argument("--device", help="torch device: cuda, mps or cpu")
        p.add_argument("--precision", choices=["bf16", "fp16", "fp32"])
        p.add_argument("--micro-rows", type=int)
        p.add_argument("--provider", default="mac")
        p.add_argument("--steps", type=int, help="Override budget.steps")
        p.add_argument("--stop-at-step", type=int)
        p.add_argument("--max-seconds", type=float)
        p.add_argument("--deadline", type=float,
                       help="Unix time to stop by (provider session limit)")
        p.add_argument("--wait-lease", type=float, default=0.0,
                       help="If the lease is held, ask for a handover and wait")
        p.add_argument("--lease-seconds", type=float,
                       help="Override [checks] lease_seconds (cloud workers)")
        p.add_argument("--store", choices=["local", "hf"],
                       help="Override the config's store kind")
        p.add_argument("--trace", action="store_true",
                       help="Write per-step batch hash, LR and loss to logs/")
        p.add_argument("--no-health", action="store_true")
        p.add_argument("--save-checkpoints", action="store_true",
                       help="Experiments only: keep checkpoints")

    b = sub.add_parser("board")
    b.add_argument("action", nargs="?", default="path",
                   choices=["path", "sync", "serve", "install"])
    b.add_argument("--logdir", default=str(REPO / "runs" / "board"))
    b.add_argument("--repo", help="sync: one run repo; default is all gd-run-*")
    b.add_argument("--port", type=int, default=6006)
    b.add_argument("--sync-every", type=float, default=300)
    b.add_argument("--login", help="Owner's Tailscale login; default GD_LOGIN")

    show = sub.add_parser("config")
    show.add_argument("--run", required=True)

    m = sub.add_parser("mac")
    m.add_argument("action", choices=["plist", "start", "stop", "status"])
    m.add_argument("--run", required=True)
    m.add_argument("--runs-dir", default=str(REPO / "runs"))

    k = sub.add_parser("kaggle")
    k.add_argument("action", choices=["preflight", "start", "status", "quota", "token"])
    k.add_argument("--run", help="Run config (not needed for token)")
    k.add_argument("--token-file", help="token: file with the HF token to upload")
    k.add_argument("--runs-dir", default=str(REPO / "runs"))

    co = sub.add_parser("colab")
    co.add_argument("action", nargs="?", default="start",
                    choices=["start", "notebook", "publish"])
    co.add_argument("--run")
    co.add_argument("--runs-dir", default=str(REPO / "runs"))

    o = sub.add_parser("orchestrate")
    o.add_argument("--run", required=True)
    o.add_argument("--runs-dir", default=str(REPO / "runs"))
    o.add_argument("--interval", type=float, default=120)
    o.add_argument("--once", action="store_true", help="One poll, then exit")
    o.add_argument("--dry-run", action="store_true", help="Decide, start nothing")
    o.add_argument("--reset", help="Unblock a provider")
    o.add_argument("--quiet", action="store_true", help="No macOS notifications")
    o.add_argument("--install", action="store_true", help="Run it under launchd")
    o.add_argument("--lost-cooldown", type=float, default=3600,
                   help="Block a manual provider this long after its lease is lost")
    o.add_argument("--eval-every", type=int, default=0,
                   help="Run gd eval on the CPU every N checkpoint steps (0: off)")

    st = sub.add_parser("status")
    st.add_argument("--run", required=True, help="Config path or run name")
    st.add_argument("--runs-dir", default=str(REPO / "runs"))
    st.add_argument("--json", action="store_true")
    st.add_argument("--stall-seconds", type=float,
                    help="Heartbeat age that counts as stalled (default 2.5 x beat)")
    st.add_argument("--control", default="Juunge/gd-control",
                    help="Control repo with next.json and session notes")

    d = sub.add_parser("dashboard", help="Status page for every run, behind Tailscale")
    d.add_argument("action", nargs="?", default="once",
                   choices=["once", "serve", "install"])
    d.add_argument("--runs-dir", default=str(REPO / "runs"))
    d.add_argument("--logdir", default=str(REPO / "runs" / "board"),
                   help="Board logdir; runs in its .hidden are left out")
    d.add_argument("--port", type=int, default=6007)
    d.add_argument("--refresh", type=float, default=60,
                   help="Seconds between status reads")
    d.add_argument("--login", help="Owner's Tailscale login; default GD_LOGIN")
    d.add_argument("--control", default="Juunge/gd-control")

    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--slot", choices=["best", "latest"], default="best")
    e.add_argument("--runs-dir", default=str(REPO / "runs"))

    r = sub.add_parser("release", help="HF model folder with a model card")
    r.add_argument("--run", required=True, help="Config path or run name")
    r.add_argument("--checkpoint", choices=["latest", "best"], default="latest")
    r.add_argument("--out", help="Folder to write; default runs/releases/<run>-step-N")
    r.add_argument("--push", metavar="REPO", help="Upload to this HF repo (private)")
    r.add_argument("--public", action="store_true",
                   help="Make the pushed repo public. Kasper's decision only")
    r.add_argument("--runs-dir", default=str(REPO / "runs"))

    ev = sub.add_parser("eval", help="Period prompts and validation loss, on CPU")
    ev.add_argument("--run", required=True, help="Config path or run name")
    ev.add_argument("--checkpoint", choices=["latest", "best"], default="latest")
    ev.add_argument("--windows", type=int, default=512,
                    help="First validation windows of 1,024 tokens (the worker's "
                         "panel is 512)")
    ev.add_argument("--new-tokens", type=int, default=80)
    ev.add_argument("--threads", type=int, default=4, help="CPU threads for torch")
    ev.add_argument("--micro-rows", type=int, default=2)
    ev.add_argument("--ignore-pressure", action="store_true",
                    help="Run even if macOS memory pressure is above normal")
    ev.add_argument("--force", action="store_true", help="Redo an evaluated step")
    ev.add_argument("--out", help="Write the JSON here instead of the run's store")
    ev.add_argument("--runs-dir", default=str(REPO / "runs"))

    args = parser.parse_args(argv)
    if args.command == "config":
        return show_config(args)
    if args.command in ("worker", "experiment"):
        kind = "segment" if args.command == "worker" else "experiment"
        return training.cmd_train(args, kind)
    return COMMANDS[args.command](args)


def show_config(args) -> int:
    from ..core import config

    c = config.load(args.run)
    print(json.dumps({"recipe_hash": c.recipe_hash(),
                      "params": c.model.parameter_count(), **c.to_dict()}, indent=1))
    return 0


COMMANDS = {
    "board": views.cmd_board,
    "status": views.cmd_status,
    "dashboard": views.cmd_dashboard,
    "mac": orchestration.cmd_mac,
    "kaggle": orchestration.cmd_kaggle,
    "colab": orchestration.cmd_colab,
    "orchestrate": orchestration.cmd_orchestrate,
    "export": checkpoints.cmd_export,
    "release": checkpoints.cmd_release,
    "eval": checkpoints.cmd_eval,
}
