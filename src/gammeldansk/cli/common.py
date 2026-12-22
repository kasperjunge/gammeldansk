"""Shared wiring for the gd commands: repo root, stores, providers, configs."""

from __future__ import annotations

import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def open_store(c, runs_dir, provider: str = "mac", kind: str | None = None):
    """The run's RunStore, from the config's [store] section."""
    kind = kind or c.store.kind
    if kind == "hf":
        from ..runs.hf_hub import HfHubRunStore

        runs = Path(runs_dir)
        return HfHubRunStore(c.store_repo, c.name, runs, provider=provider,
                             health_log=runs / c.name / "logs" / "health.jsonl")
    from ..runs.local import LocalRunStore

    return LocalRunStore(runs_dir, c.name)


def providers(c, config_path: str, runs_dir) -> dict:
    """Every provider adapter, wired to the run's lease for stop and status."""
    from ..compute.colab import ColabProvider
    from ..compute.kaggle import KaggleProvider
    from ..compute.mac import MacProvider
    from ..core import lease as leases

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


def resolve_config(run: str) -> str:
    """A config path from a path or a run name (configs/**/<x>.toml or name = x)."""
    if Path(run).is_file():
        return run
    from ..core import config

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


def read_store(c, runs_dir, tmp: str):
    """The run's store for reading checkpoints, without creating anything."""
    if c.store.kind == "hf":
        from ..runs.hf_hub import HfHubRunStore

        return HfHubRunStore(c.store_repo, c.name, tmp, provider="eval", create=False)
    from ..runs.local import LocalRunStore

    if not (Path(runs_dir) / c.name).is_dir():
        raise SystemExit(f"No local run {c.name} in {runs_dir}")
    return LocalRunStore(runs_dir, c.name)


def pick(store, which: str):
    ref = store.best_checkpoint() if which == "best" else store.latest_checkpoint()
    if ref is None:
        raise SystemExit("No checkpoint")
    return ref

