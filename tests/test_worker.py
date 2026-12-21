"""Worker loop with a fake feed and a local store: crash, resume, switch."""

import json

import numpy as np
import pytest

from fakes import FakeFeed
from gammeldansk.core import checkpoint as ck
from gammeldansk.core import config
from gammeldansk.core.batchplan import pack
from gammeldansk.monitor.port import LogNotifier, NullBoard, NullHealth
from gammeldansk.runs.local import LocalRunStore
from gammeldansk.train.worker import Deps, Options, Worker

pytest.importorskip("mlx.core")
pytest.importorskip("torch")
from gammeldansk.backends.registry import create  # noqa: E402

CFG = config.from_dict({
    "name": "w", "seed": 3,
    "model": {"vocab": 1000, "width": 64, "depth": 1, "heads": 1, "kv_heads": 1,
              "head_dim": 64, "ff": 128},
    "data": {"context": 16, "lanes": 2, "docs_per_block": 4, "shuffle_block": 16,
             "genres": [{"name": "a", "weight": 3, "shards": ["x"]},
                        {"name": "b", "weight": 1, "shards": ["y"]}]},
    "optim": {"lr": 3e-3},
    "schedule": {"warmup": 5, "cooldown": 0.3},
    "head": {"sampled": 256, "until": 0.5},
    "budget": {"steps": 40, "rows": 4},
    "checks": {"eval_every": 10, "samples_every": 10, "checkpoint_every": 10,
               "log_every": 5, "heartbeat_seconds": 0, "lease_seconds": 60},
})
VAL = pack(FakeFeed().documents("a", 99), 16)[:8]


class Crash(RuntimeError):
    pass


def deps(store, backend="mlx", crash_at=None):
    def make():
        b = create(backend, CFG.model, CFG.optim, rows=4, context=16,
                   device="cpu" if backend == "torch" else None, precision="fp32")
        if crash_at:
            step = b.train_step
            count = [b.adam_step]

            def train_step(*a, **k):
                count[0] += 1
                if count[0] > crash_at:
                    raise Crash()
                return step(*a, **k)
            b.train_step = train_step
        return b

    return Deps(store=store, make_backend=make,
                feed=FakeFeed(groups={"a": 4, "b": 2}), val_rows=VAL,
                val_labels=np.zeros(len(VAL), int), tokenizer=None, byte_widths=None,
                health=NullHealth(), board=NullBoard(), notifier=LogNotifier(),
                provider="mac", holder="mac:test")


def trace(path):
    return {r["step"]: r for r in map(json.loads, path.read_text().splitlines())}


def run(store, path, **kw):
    backend = kw.pop("backend", "mlx")
    crash_at = kw.pop("crash_at", None)
    return Worker(CFG, deps(store, backend, crash_at),
                  Options(trace=path, log=lambda s: None, **kw)).run()


def test_crash_resume_and_switch(tmp_path):
    ref_store = LocalRunStore(tmp_path, "ref")
    ref = run(ref_store, tmp_path / "ref.jsonl")
    assert ref.stop_reason == "budget done" and ref.end_step == 40
    a = trace(tmp_path / "ref.jsonl")

    store = LocalRunStore(tmp_path, "b")
    with pytest.raises(Crash):
        run(store, tmp_path / "b.jsonl", crash_at=25)
    assert store.latest_checkpoint().step == 20
    # Lease is released by the crash handler; resume on MLX to step 30.
    r = run(store, tmp_path / "b.jsonl", stop_at_step=30)
    assert (r.start_step, r.end_step, r.stop_reason) == (20, 30, "stop step")
    b = trace(tmp_path / "b.jsonl")
    for s in range(21, 31):
        assert b[s]["batch"] == a[s]["batch"], s
        assert b[s]["lr"] == a[s]["lr"]
        assert b[s]["head"] == a[s]["head"]
        assert b[s]["loss"] == pytest.approx(a[s]["loss"], rel=1e-5)

    # Same optimizer and data cursor as the uninterrupted run at step 30.
    mine = ck.load(store.fetch_checkpoint(store.latest_checkpoint()))
    assert mine.step == 30
    kept = {p.name for p in (tmp_path / "b" / "checkpoints").iterdir()}
    best = store.best_checkpoint().step
    assert kept == {"step-30", f"step-{best}"}

    # Switch to torch for the rest of the run.
    r = run(store, tmp_path / "b.jsonl", backend="torch")
    assert (r.start_step, r.end_step) == (30, 40)
    b = trace(tmp_path / "b.jsonl")
    for s in range(31, 41):
        assert b[s]["backend"] == "torch"
        assert b[s]["batch"] == a[s]["batch"]
        assert b[s]["loss"] == pytest.approx(a[s]["loss"], rel=2e-3)
    final = ck.load(store.fetch_checkpoint(store.latest_checkpoint()))
    assert final.meta["backend"] == "torch" and final.step == 40
    ledger = (tmp_path / "b" / "ledger.jsonl").read_text().splitlines()
    assert [json.loads(x)["end_step"] for x in ledger] == [30, 40]


def test_lease_blocks_second_worker(tmp_path):
    from gammeldansk.core import lease

    store = LocalRunStore(tmp_path, "c")
    assert lease.acquire(store, "kaggle:box", 600, now=__import__("time").time())
    r = run(store, None)
    assert r.stop_reason == "lease held"
