"""gd worker and gd experiment: wire the adapters and run the training loop."""

from __future__ import annotations

import json
import logging
import platform
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

from .common import open_store


def default_backend() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    return "torch"


def logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    return log


def wire(args, c, store, kind: str):
    """Build the worker's dependencies from adapters."""
    from ..backends.registry import create
    from ..data import panel, tokenizer
    from ..data.feed import GenreFeed
    from ..data.hf_parquet import HfParquetSource
    from ..monitor.port import LogNotifier, NullBoard, NullHealth
    from ..monitor.tensorboard import TensorBoard
    from ..train.worker import Deps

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
        from ..monitor.mac_health import MacHealth

        health = MacHealth(store.root / "logs" / "health.jsonl", args.runs_dir)
    backend = args.backend or default_backend()

    def make_backend():
        return create(backend, c.model, c.optim, rows=c.budget.rows,
                      context=d.context, device=args.device, precision=args.precision,
                      micro_rows=args.micro_rows)

    from ..objectives import build as build_objectives

    return Deps(
        objectives=build_objectives(c.objectives, c.model.vocab, c.seed,
                                    c.budget.steps),
        store=store, make_backend=make_backend, feed=feed, val_rows=val_rows,
        val_labels=val_labels, tokenizer=tok, byte_widths=tok.byte_widths(),
        health=health,
        # Hub runs reach the board through `gd board sync`, from any provider.
        board=(NullBoard() if hasattr(store, "repo")
               else TensorBoard(store.root / "board")),
        notifier=LogNotifier(), provider=args.provider,
        holder=f"{args.provider}:{socket.gethostname()}",
    ), feed


def cmd_train(args, kind: str) -> int:
    from ..compute.lock import Busy, gpu_lock
    from ..core import config
    from ..runs.local import LocalRunStore
    from ..train.worker import Options, Worker

    # Hub and transport logs can contain signed URLs.
    logging.disable(logging.WARNING)
    c = config.load(args.run)
    if args.steps:
        c = config.replace(c, **{"budget.steps": args.steps})
    if args.lease_seconds:  # cloud workers: a short lease frees a dead session fast
        c = config.replace(c, **{"checks.lease_seconds": args.lease_seconds})
    if c.checks.lease_seconds < 3 * c.checks.heartbeat_seconds:
        raise SystemExit("lease_seconds must be at least 3 x heartbeat_seconds")
    runs = Path(args.runs_dir)
    if kind == "experiment":
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        store = LocalRunStore(runs / "experiments", f"{c.name}-{stamp}")
    else:
        store = open_store(c, runs, args.provider, args.store)
        if hasattr(store, "ensure_run"):
            store.ensure_run(c.to_dict(), c.recipe_hash())
    store.clear_scratch()
    log = logger(store.root / "logs" / "worker.jsonl")
    try:
        with gpu_lock(runs):
            deps, feed = wire(args, c, store, kind)
            options = Options(
                kind=kind,
                save_checkpoints=(kind == "segment") or args.save_checkpoints,
                stop_at_step=args.stop_at_step, max_seconds=args.max_seconds,
                deadline=args.deadline, wait_lease=args.wait_lease,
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

