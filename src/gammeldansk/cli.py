"""gd: the one command line entry point. Adapters are wired here.

    gd worker --run configs/<x>.toml       train or resume a run
    gd experiment --run configs/<x>.toml   short local run, no checkpoints
    gd board                               print the TensorBoard logdir
    gd config --run configs/<x>.toml       print the resolved config
    gd mac plist|start|stop|status         run the worker under launchd
    gd export --run <x> --out <dir>        export the best checkpoint to HF
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def default_backend() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    return "torch"


def _logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    return log


def _wire(args, c, store, kind: str):
    """Build the worker's dependencies from adapters."""
    from .backends.registry import create
    from .data import panel, tokenizer
    from .data.feed import GenreFeed
    from .data.hf_parquet import HfParquetSource
    from .monitor.port import LogNotifier, NullHealth
    from .monitor.tensorboard import TensorBoard
    from .train.worker import Deps

    d = c.data
    tok = tokenizer.from_hub(d.tokenizer_repo, d.tokenizer_revision, d.tokenizer_sha256)
    if tok.vocab_size != c.model.vocab:
        raise ValueError("Tokenizer and model vocabulary sizes differ")
    source = HfParquetSource(d.repo, d.revision, d.catalog)
    feed = GenreFeed(source, tok, d.genres)
    rows, labels = panel.build(source, tok, d, d.val_windows,
                               cache_dir=Path(args.runs_dir) / "cache")
    val_rows, val_labels = panel.split_context(rows, labels, d.context)
    if args.no_health or sys.platform != "darwin":
        health = NullHealth()
    else:
        from .monitor.mac_health import MacHealth

        health = MacHealth(store.root / "logs" / "health.jsonl", args.runs_dir)
    backend = args.backend or default_backend()

    def make_backend():
        return create(backend, c.model, c.optim, rows=c.budget.rows,
                      context=d.context, device=args.device, precision=args.precision,
                      micro_rows=args.micro_rows)

    return Deps(
        store=store, make_backend=make_backend, feed=feed, val_rows=val_rows,
        val_labels=val_labels, tokenizer=tok, byte_widths=tok.byte_widths(),
        health=health, board=TensorBoard(store.root / "board"),
        notifier=LogNotifier(), provider=args.provider,
        holder=f"{args.provider}:{socket.gethostname()}",
    ), feed


def _train(args, kind: str) -> int:
    from .compute.lock import Busy, gpu_lock
    from .core import config
    from .runs.local import LocalRunStore
    from .train.worker import Options, Worker

    # Hub and transport logs can contain signed URLs.
    logging.disable(logging.WARNING)
    c = config.load(args.run)
    if args.steps:
        c = config.replace(c, **{"budget.steps": args.steps})
    runs = Path(args.runs_dir)
    if kind == "experiment":
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        store = LocalRunStore(runs / "experiments", f"{c.name}-{stamp}")
    else:
        store = LocalRunStore(runs, c.name)
    store.clear_scratch()
    log = _logger(store.root / "logs" / "worker.jsonl")
    try:
        with gpu_lock(runs):
            deps, feed = _wire(args, c, store, kind)
            options = Options(
                kind=kind,
                save_checkpoints=(kind == "segment") or args.save_checkpoints,
                stop_at_step=args.stop_at_step, max_seconds=args.max_seconds,
                stop_file=store.root / "STOP",
                trace=store.root / "logs" / "trace.jsonl" if args.trace else None,
                log=log,
            )
            try:
                result = Worker(c, deps, options).run()
            finally:
                feed.close()
                store.clear_scratch()
    except Busy as exc:
        log(json.dumps({"event": "gpu_busy", "detail": str(exc)}))
        return 0
    if kind == "experiment":
        ledger = store.root / "ledger.jsonl"
        if ledger.exists():
            with open(runs / "ledger.jsonl", "a") as f:
                f.write(ledger.read_text())
    log(json.dumps({"event": "exit", "reason": result.stop_reason,
                    "step": result.end_step}))
    return 0


def _board(args) -> int:
    runs = Path(args.runs_dir).resolve()
    logdir = runs / args.name / "board" if args.name else runs
    print(logdir)
    print(f"uv run tensorboard --logdir {logdir}", file=sys.stderr)
    return 0


def _mac(args) -> int:
    from .compute.mac import MacProvider, plist
    from .core import config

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


def _export(args) -> int:
    from .core import checkpoint as ck
    from .core import config
    from .data import tokenizer
    from .model.hf import export
    from .runs.local import LocalRunStore

    c = config.load(args.run)
    store = LocalRunStore(args.runs_dir, c.name)
    ref = store.best_checkpoint() if args.slot == "best" else store.latest_checkpoint()
    if ref is None:
        raise SystemExit("No checkpoint")
    ckpt = ck.load(store.fetch_checkpoint(ref))
    tok = tokenizer.from_hub(c.data.tokenizer_repo, c.data.tokenizer_revision,
                             c.data.tokenizer_sha256)
    export(c.model, ckpt.weights, args.out, tok.path,
           {k: ckpt.meta[k] for k in ("run", "step", "targets", "val_loss", "code")})
    print(args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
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
        p.add_argument("--trace", action="store_true",
                       help="Write per-step batch hash, LR and loss to logs/")
        p.add_argument("--no-health", action="store_true")
        p.add_argument("--save-checkpoints", action="store_true",
                       help="Experiments only: keep checkpoints")

    b = sub.add_parser("board")
    b.add_argument("--runs-dir", default=str(REPO / "runs"))
    b.add_argument("--name", help="One run; default is all runs")

    show = sub.add_parser("config")
    show.add_argument("--run", required=True)

    m = sub.add_parser("mac")
    m.add_argument("action", choices=["plist", "start", "stop", "status"])
    m.add_argument("--run", required=True)
    m.add_argument("--runs-dir", default=str(REPO / "runs"))

    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--slot", choices=["best", "latest"], default="best")
    e.add_argument("--runs-dir", default=str(REPO / "runs"))

    args = parser.parse_args(argv)
    if args.command in ("worker", "experiment"):
        return _train(args, "segment" if args.command == "worker" else "experiment")
    if args.command == "board":
        return _board(args)
    if args.command == "mac":
        return _mac(args)
    if args.command == "export":
        return _export(args)
    from .core import config

    c = config.load(args.run)
    print(json.dumps({"recipe_hash": c.recipe_hash(),
                      "params": c.model.parameter_count(), **c.to_dict()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
