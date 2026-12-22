"""gd export, release and eval: checkpoints out of a run."""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from .common import REPO, open_store, pick, read_store, resolve_config


def cmd_export(args) -> int:
    from ..core import checkpoint as ck
    from ..core import config
    from ..data import tokenizer
    from ..model.hf import export

    c = config.load(args.run)
    store = open_store(c, args.runs_dir)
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


def cmd_release(args) -> int:
    import shutil
    import tempfile

    from ..core import config
    from ..data import tokenizer
    from ..model import release

    logging.disable(logging.WARNING)
    if args.public and not args.push:
        raise SystemExit("--public needs --push <repo>")
    c = config.load(resolve_config(args.run))
    tmp = tempfile.mkdtemp(prefix="gd-release-")
    try:
        store = read_store(c, args.runs_dir, tmp)
        ref = pick(store, args.checkpoint)
        weights, meta = store.fetch_weights(ref)
        evaluation = store.read_eval(ref.step)
        tok = tokenizer.from_hub(c.data.tokenizer_repo, c.data.tokenizer_revision,
                                 c.data.tokenizer_sha256)
        out = Path(args.out or Path(args.runs_dir) / "releases"
                   / f"{c.name}-step-{ref.step:06d}")
        check = release.build(c, weights, meta, out, tok, repo_id=args.push,
                              evaluation=evaluation)
        del weights
        report = {"run": c.name, "step": ref.step, "out": str(out), "check": check}
        if args.push:
            from huggingface_hub import HfApi

            report["url"] = release.push(out, args.push, public=args.public,
                                         api=HfApi(),
                                         message=f"Release {c.name} step {ref.step}")
            report["visibility"] = "public" if args.public else "private"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


def cmd_eval(args) -> int:
    import fcntl
    import resource
    import shutil
    import tempfile

    from ..core import config
    from ..data import panel, tokenizer
    from ..data.hf_parquet import HfParquetSource
    from ..eval import checkpoint as ev
    from ..model.hf import CausalLM

    logging.disable(logging.WARNING)
    t0 = time.monotonic()
    path = resolve_config(args.run)
    c = config.load(path)
    runs = Path(args.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    lock = open(runs / "eval.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"event": "eval_busy"}))
        return 0
    tmp = tempfile.mkdtemp(prefix="gd-eval-")
    try:
        store = read_store(c, runs, tmp)
        ref = pick(store, args.checkpoint)
        if not args.force and not args.out and ref.step in store.eval_steps():
            print(json.dumps({"event": "eval_exists", "step": ref.step}))
            return 0
        if sys.platform == "darwin" and not args.ignore_pressure:
            from ..monitor.mac_health import memory_pressure

            if memory_pressure() != 1:  # stay clear of the worker's guard
                print(json.dumps({"event": "eval_deferred",
                                  "reason": "memory pressure above normal"}))
                return 0
        # One copy of the weights: read straight into the model's parameters.
        lm = CausalLM(c.model, threads=args.threads, micro_rows=args.micro_rows)
        _, meta = store.fetch_weights(ref, into=lm.arrays())
        t_fetch = time.monotonic() - t0
        tok = tokenizer.from_hub(c.data.tokenizer_repo, c.data.tokenizer_revision,
                                 c.data.tokenizer_sha256)
        source = HfParquetSource(c.data.repo, c.data.revision, c.data.catalog)
        t1 = time.monotonic()
        rows, labels = panel.build(source, tok, c.data, args.windows)
        rows, labels = panel.split_context(rows, labels, c.data.context)
        t_panel = time.monotonic() - t1
        result = ev.evaluate(lm, tok, rows=rows, labels=labels,
                             genres=[g.name for g in c.data.genres],
                             byte_widths=tok.byte_widths(),
                             new_tokens=args.new_tokens)
        result["validation"]["windows"] = args.windows
        result["validation"]["panel_sha256"] = panel.digest(rows)
        result["seconds"].update(fetch=round(t_fetch, 1), panel=round(t_panel, 1),
                                 total=round(time.monotonic() - t0, 1))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak /= 2**30 if sys.platform == "darwin" else 2**20  # bytes vs KiB
        from ..core.checkpoint import git_commit

        result = {"run": c.name, "step": ref.step, "checkpoint": {
                      "sha256": ref.sha256, "targets": meta.get("targets"),
                      "val_loss": meta.get("val_loss"), "backend": meta.get("backend")},
                  "time": datetime.now(UTC).isoformat(timespec="seconds"),
                  "code": git_commit(REPO), "device": "cpu",
                  "threads": args.threads, "peak_rss_gib": round(peak, 2), **result}
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
            where = args.out
        else:
            where = store.put_eval(ref.step, result)
            if not hasattr(store, "repo"):  # local runs: board written here
                from ..eval.checkpoint import markdown
                from ..monitor.port import EVAL_BPB, EVAL_LOSS, EVAL_SAMPLES
                from ..monitor.tensorboard import TensorBoard

                board = TensorBoard(store.root / "board")
                v = result["validation"]
                board.scalars(ref.step, {EVAL_LOSS: v["loss"],
                                         EVAL_BPB: v.get("bpb")})
                board.text(ref.step, EVAL_SAMPLES, markdown(result))
                board.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        lock.close()
    v = result["validation"]
    print(json.dumps({"event": "eval_done", "step": ref.step, "where": where,
                      "val_loss": round(v["loss"], 4), "val_bpb": v.get("bpb"),
                      "seconds": result["seconds"],
                      "peak_rss_gib": result["peak_rss_gib"]}))
    return 0

