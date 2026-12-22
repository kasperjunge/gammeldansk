"""gd: the one command line entry point. Adapters are wired here.

    gd worker --run configs/<x>.toml       train or resume a run
    gd experiment --run configs/<x>.toml   short local run, no checkpoints
    gd board path|sync|serve|install       the TensorBoard, synced from HF
    gd config --run configs/<x>.toml       print the resolved config
    gd mac plist|start|stop|status         run the worker under launchd
    gd kaggle preflight|start|status|quota run the worker on Kaggle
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
import logging
import os
import platform
import socket
import sys
import time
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


def open_store(c, runs_dir, provider: str = "mac", kind: str | None = None):
    """The run's RunStore, from the config's [store] section."""
    kind = kind or c.store.kind
    if kind == "hf":
        from .runs.hf_hub import HfHubRunStore

        runs = Path(runs_dir)
        return HfHubRunStore(c.store_repo, c.name, runs, provider=provider,
                             health_log=runs / c.name / "logs" / "health.jsonl")
    from .runs.local import LocalRunStore

    return LocalRunStore(runs_dir, c.name)


def _wire(args, c, store, kind: str):
    """Build the worker's dependencies from adapters."""
    from .backends.registry import create
    from .data import panel, tokenizer
    from .data.feed import GenreFeed
    from .data.hf_parquet import HfParquetSource
    from .monitor.port import LogNotifier, NullBoard, NullHealth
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

    from .objectives import build as build_objectives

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
    log = _logger(store.root / "logs" / "worker.jsonl")
    try:
        with gpu_lock(runs):
            deps, feed = _wire(args, c, store, kind)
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


def _board(args) -> int:
    logdir = Path(args.logdir).resolve()
    if args.action == "path":
        print(logdir)
    elif args.action == "sync":
        from .monitor.board_sync import sync_all

        repos = [args.repo] if args.repo else None
        print(json.dumps(sync_all(logdir, repos)))
    elif args.action == "serve":
        from .monitor.board_serve import serve

        logging.disable(logging.WARNING)
        serve(logdir, args.login or os.environ.get("GD_LOGIN", ""), args.port,
              args.sync_every)
    else:
        from .monitor.board_serve import install

        login = args.login or os.environ.get("GD_LOGIN", "")
        if not login:
            raise SystemExit("Set GD_LOGIN or --login to the owner's Tailscale login")
        print(install(REPO, logdir, login, args.port, args.sync_every))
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


def providers(c, config_path: str, runs_dir) -> dict:
    """Every provider adapter, wired to the run's lease for stop and status."""
    from .compute.colab import ColabProvider
    from .compute.kaggle import KaggleProvider
    from .compute.mac import MacProvider
    from .core import lease as leases

    def request_stop(run: str) -> bool:
        return leases.request_handover(open_store(c, runs_dir), leases.STOP,
                                       time.time())

    def read_lease(run: str):
        return open_store(c, runs_dir).read_lease()[0]

    p = c.providers
    return {
        "mac": MacProvider(REPO, runs_dir),
        "kaggle": KaggleProvider(
            REPO, Path(runs_dir), accelerator=p.kaggle_accelerator,
            token_secret=p.kaggle_token_secret, session_seconds=p.session_seconds,
            margin_seconds=p.margin_seconds, request_stop=request_stop),
        "colab": ColabProvider(REPO, read_lease=read_lease, request_stop=request_stop),
    }


def _kaggle(args) -> int:
    from .core import config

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


def _colab(args) -> int:
    from .compute import colab
    from .core import config

    if args.action == "notebook":
        from .compute.colab.notebook import write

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


def resolve_config(run: str) -> str:
    """A config path from a path or a run name (configs/**/<x>.toml or name = x)."""
    if Path(run).is_file():
        return run
    from .core import config

    candidates = sorted((REPO / "configs").rglob("*.toml"))
    for path in candidates:
        if path.stem == run:
            return str(path)
    for path in candidates:
        try:
            if config.load(path).name == run:
                return str(path)
        except Exception:
            continue
    raise SystemExit(f"No config for run {run!r}")


def _run_report(path: str, runs_dir: str, control: str,
                stall_seconds: float | None = None, history: bool = False) -> dict:
    """`gd status` for one run config: read-only."""
    import tempfile
    from types import SimpleNamespace

    from .compute import control as ctl
    from .compute.status import report
    from .core import config

    c = config.load(path)
    with tempfile.TemporaryDirectory(prefix="gd-status-") as tmp:
        if c.store.kind == "hf":
            from .runs.hf_hub import HfHubRunStore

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


def _status(args) -> int:
    from .compute.status import text

    logging.disable(logging.WARNING)
    r = _run_report(resolve_config(args.run), args.runs_dir, args.control,
                    args.stall_seconds)
    print(json.dumps(r, indent=1) if args.json else text(r))
    return 0


def _tail_notes(paths: dict[str, Path], n: int = 6) -> dict[str, list[dict]]:
    """The last n notifications in each log ({source: path}), newest last."""
    out = {}
    for source, path in paths.items():
        notes = []
        if not path.exists():
            continue
        with open(path, "rb") as f:
            f.seek(max(path.stat().st_size - 65536, 0))
            lines = f.read().decode("utf-8", "replace").splitlines()
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "notify" in row:
                notes.append(row)
        out[source] = notes[-n:]
    return out


def _launchd_jobs() -> list[dict]:
    import subprocess

    try:
        out = subprocess.run(["launchctl", "list"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    jobs = []
    for line in out.splitlines():
        pid, code, label = (line.split("\t") + ["", "", ""])[:3]
        if label.startswith("tech.gammeldansk."):
            exit_code = int(code) if code.lstrip("-").isdigit() else None
            jobs.append({"label": label, "pid": int(pid) if pid.isdigit() else None,
                         "last_exit": exit_code})
    return sorted(jobs, key=lambda j: j["label"])


def _dashboard_collect(runs_dir: str, logdir: Path, control: str) -> dict:
    """Everything the dashboard shows, read once."""
    from .compute.colab import NOTEBOOK
    from .monitor.board_sync import PREFIX, list_runs
    from .monitor.mac_health import snapshot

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
            r = _run_report(path, runs_dir, control, history=True)
            r["config"] = str(Path(path).resolve().relative_to(REPO))
        except Exception as exc:  # noqa: BLE001 - one bad run must not hide the rest
            r = {"run": name, "repo": repo, "verdict": "unknown",
                 "reason": f"{type(exc).__name__}: {exc}"}
        orch = Path(runs_dir) / "orchestrator" / f"{name}.err.log"
        r["notes"] = _tail_notes({
            "orchestrator": orch,
            "worker": Path(runs_dir) / name / "logs" / "launchd.err.log"})
        runs.append(r)
    local = sorted(Path(runs_dir).rglob("*.safetensors"))
    return {
        "host": {"name": socket.gethostname(), **snapshot(REPO)},
        "jobs": _launchd_jobs(),
        "local_checkpoints": [{"path": str(p.relative_to(runs_dir)),
                               "gib": round(p.stat().st_size / 2**30, 2)}
                              for p in local],
        "colab_notebook": NOTEBOOK,
        "runs": runs,
    }


def _dashboard(args) -> int:
    from .monitor import dashboard

    logging.disable(logging.WARNING)
    login = args.login or os.environ.get("GD_LOGIN", "")
    if args.action == "once":
        print(json.dumps(_dashboard_collect(args.runs_dir, Path(args.logdir),
                                            args.control), indent=1))
    elif args.action == "serve":
        dashboard.serve(lambda: _dashboard_collect(args.runs_dir, Path(args.logdir),
                                                   args.control),
                        login, args.port, args.refresh)
    else:
        if not login:
            raise SystemExit("Set GD_LOGIN or --login to the owner's Tailscale login")
        print(dashboard.install(REPO, Path(args.runs_dir) / "dashboard", login,
                                args.port, args.refresh))
    return 0


def _orchestrate(args) -> int:
    from .compute.orchestrator import Orchestrator
    from .core import config
    from .monitor.port import FanOut, LogNotifier

    logging.disable(logging.WARNING)
    c = config.load(args.run)
    if args.install:
        from .compute.mac import install_orchestrator

        print(install_orchestrator(c.name, args.run, REPO, args.runs_dir,
                                   args.interval, eval_every=args.eval_every))
        return 0
    notifiers = [LogNotifier()]
    if sys.platform == "darwin" and not args.quiet:
        from .monitor.macos_notify import MacNotifier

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
        from .compute.eval_trigger import EvalTrigger

        orch.eval_trigger = EvalTrigger(
            args.eval_every, _eval_launcher(str(Path(args.run).resolve()),
                                            args.runs_dir), orch.state)
    if args.reset:
        orch.reset(args.reset)
    orch.loop(args.interval, once=args.once)
    return 0


def _export(args) -> int:
    from .core import checkpoint as ck
    from .core import config
    from .data import tokenizer
    from .model.hf import export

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


def _read_store(c, runs_dir, tmp: str):
    """The run's store for reading checkpoints, without creating anything."""
    if c.store.kind == "hf":
        from .runs.hf_hub import HfHubRunStore

        return HfHubRunStore(c.store_repo, c.name, tmp, provider="eval", create=False)
    from .runs.local import LocalRunStore

    if not (Path(runs_dir) / c.name).is_dir():
        raise SystemExit(f"No local run {c.name} in {runs_dir}")
    return LocalRunStore(runs_dir, c.name)


def _pick(store, which: str):
    ref = store.best_checkpoint() if which == "best" else store.latest_checkpoint()
    if ref is None:
        raise SystemExit("No checkpoint")
    return ref


def _release(args) -> int:
    import shutil
    import tempfile

    from .core import config
    from .data import tokenizer
    from .model import release

    logging.disable(logging.WARNING)
    if args.public and not args.push:
        raise SystemExit("--public needs --push <repo>")
    c = config.load(resolve_config(args.run))
    tmp = tempfile.mkdtemp(prefix="gd-release-")
    try:
        store = _read_store(c, args.runs_dir, tmp)
        ref = _pick(store, args.checkpoint)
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


def _eval(args) -> int:
    import fcntl
    import resource
    import shutil
    import tempfile

    from .core import config
    from .data import panel, tokenizer
    from .data.hf_parquet import HfParquetSource
    from .eval import checkpoint as ev
    from .model.hf import CausalLM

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
        store = _read_store(c, runs, tmp)
        ref = _pick(store, args.checkpoint)
        if not args.force and not args.out and ref.step in store.eval_steps():
            print(json.dumps({"event": "eval_exists", "step": ref.step}))
            return 0
        if sys.platform == "darwin" and not args.ignore_pressure:
            from .monitor.mac_health import memory_pressure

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
        from .core.checkpoint import git_commit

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
                from .eval.checkpoint import markdown
                from .monitor.port import EVAL_BPB, EVAL_LOSS, EVAL_SAMPLES
                from .monitor.tensorboard import TensorBoard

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


def _eval_launcher(config_path: str, runs_dir: str):
    """Start `gd eval` as a detached low-priority process, logging to runs/."""
    import subprocess

    from .compute.mac import find_uv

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


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["corpus"]:
        from .corpus.cli import main as corpus_main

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
    k.add_argument("action", choices=["preflight", "start", "status", "quota"])
    k.add_argument("--run", required=True)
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
    if args.command == "release":
        return _release(args)
    if args.command == "eval":
        return _eval(args)
    if args.command in ("worker", "experiment"):
        return _train(args, "segment" if args.command == "worker" else "experiment")
    if args.command == "board":
        return _board(args)
    if args.command == "mac":
        return _mac(args)
    if args.command == "export":
        return _export(args)
    if args.command == "kaggle":
        return _kaggle(args)
    if args.command == "colab":
        return _colab(args)
    if args.command == "orchestrate":
        return _orchestrate(args)
    if args.command == "status":
        return _status(args)
    if args.command == "dashboard":
        return _dashboard(args)
    from .core import config

    c = config.load(args.run)
    print(json.dumps({"recipe_hash": c.recipe_hash(),
                      "params": c.model.parameter_count(), **c.to_dict()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
