"""Objectives in the backends and the worker: parity, resume, clean eval."""

import json

import numpy as np
import pytest

from fakes import FakeFeed
from gammeldansk.core import checkpoint as ck
from gammeldansk.core import config
from gammeldansk.core.batchplan import pack
from gammeldansk.core.config import ModelSpec, ObjectiveSpec, OptimConfig
from gammeldansk.core.objectives import Batch
from gammeldansk.core.sampled_head import SampledHead
from gammeldansk.monitor.port import LogNotifier, NullBoard, NullHealth
from gammeldansk.objectives import build
from gammeldansk.runs.local import LocalRunStore
from gammeldansk.train.worker import Deps, Options, Worker

pytest.importorskip("mlx.core")
pytest.importorskip("torch")
from gammeldansk.backends.registry import create  # noqa: E402

SPEC = ModelSpec(vocab=512, width=128, depth=2, heads=2, kv_heads=1, head_dim=64,
                 ff=256)
OPT = OptimConfig(lr=1e-3)
NOISE = (ObjectiveSpec("input_noise", rate=0.1),
         ObjectiveSpec("span_corruption", rate=0.15, mode="unigram"))


def make(name, micro_rows=None):
    return create(name, SPEC, OPT, rows=4, context=32,
                  device="cpu" if name == "torch" else None, precision="fp32",
                  micro_rows=micro_rows)


def batch(seed=0):
    return np.random.default_rng(seed).integers(1, SPEC.vocab, size=(4, 33)).astype(
        np.int32)


def states_equal(a, b):
    for k in a.weights:
        assert np.array_equal(a.weights[k], b.weights[k]), k


def test_next_token_batch_is_bit_identical_to_rows():
    rows = batch()
    nt = build((ObjectiveSpec("next_token"),), SPEC.vocab, 1, 10).apply(
        rows, np.ones(4, int), 0)
    head = SampledHead(SPEC.vocab, 256, seed=1)
    for name in ("mlx", "torch"):
        a, b = make(name), make(name)
        a.init(3)
        b.init(3)
        for h in (None, head.draw(rows)):
            assert a.train_step(rows, 1e-3, h).loss == b.train_step(nt, 1e-3, h).loss
        states_equal(a.get_state(), b.get_state())


def noisy(rows):
    return build(NOISE, SPEC.vocab, 4, 10).apply(rows, np.ones(len(rows), int), 0)


@pytest.mark.parametrize("masked", [False, True])
def test_mlx_torch_parity_with_objective(masked):
    from test_backends import close_updates

    rows = batch(1)
    b = noisy(rows)
    assert isinstance(b, Batch) and (b.inputs != rows[:, :-1]).any()
    if masked:
        b.mask = (np.random.default_rng(0).random(b.targets.shape) < 0.7).astype(
            np.float32)
    m, t = make("mlx"), make("torch")
    m.init(7)
    t.init(7)
    head = SampledHead(SPEC.vocab, 256, seed=1).draw(b)
    for h in (None, head):
        rm, rt = m.train_step(b, 1e-3, h), t.train_step(b, 1e-3, h)
        assert rm.loss == pytest.approx(rt.loss, rel=1e-4)
        assert rm.grad_norm == pytest.approx(rt.grad_norm, rel=1e-3)
    sm, st = m.get_state(), t.get_state()
    for k in sm.weights:
        close_updates(sm.weights[k], st.weights[k], 1e-3)


def test_mask_normalises_over_the_global_batch():
    rows = batch(2)
    b = Batch.from_rows(rows)
    for name in ("mlx", "torch"):
        plain, ones, micro = make(name), make(name), make(name, micro_rows=1)
        for x in (plain, ones, micro):
            x.init(5)
        b1 = Batch(b.inputs, b.targets, np.ones(b.targets.shape, np.float32))
        lp = plain.train_step(rows, 1e-3).loss
        assert ones.train_step(b1, 1e-3).loss == pytest.approx(lp, rel=1e-5)
        # Uneven masks per micro-batch still weight every target equally.
        b2 = Batch(b.inputs, b.targets, np.ones(b.targets.shape, np.float32))
        b2.mask[0, :20] = 0
        mf, mm = make(name), make(name, micro_rows=1)
        mf.init(5)
        mm.init(5)
        assert mf.train_step(b2, 1e-3).loss == pytest.approx(
            mm.train_step(b2, 1e-3).loss, rel=1e-5)


# Worker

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
    "objectives": [{"kind": "input_noise", "rate": 0.1, "rows": 0.5},
                   {"kind": "span_corruption", "rate": 0.15, "from_step": 15}],
})
VAL = pack(FakeFeed().documents("a", 99), 16)[:8]


class Crash(RuntimeError):
    pass


class Spy:
    """Wraps a backend and records what eval and train calls receive."""

    def __init__(self, inner, crash_at=None):
        self.inner, self.crash_at = inner, crash_at
        self.evals, self.train_inputs = [], []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def token_losses(self, rows):
        self.evals.append(rows.copy())
        return self.inner.token_losses(rows)

    def row_losses(self, rows):
        self.evals.append(rows.copy())
        return self.inner.row_losses(rows)

    def train_step(self, rows, lr, head=None):
        if self.crash_at and self.inner.adam_step + 1 > self.crash_at:
            raise Crash()
        self.train_inputs.append(rows)
        return self.inner.train_step(rows, lr, head)


def run(store, path, backend="mlx", crash_at=None, spies=None, **kw):
    def make_backend():
        b = create(backend, CFG.model, CFG.optim, rows=4, context=16,
                   device="cpu" if backend == "torch" else None, precision="fp32")
        spy = Spy(b, crash_at)
        if spies is not None:
            spies.append(spy)
        return spy

    deps = Deps(store=store, make_backend=make_backend,
                feed=FakeFeed(groups={"a": 4, "b": 2}), val_rows=VAL,
                val_labels=np.zeros(len(VAL), int), tokenizer=None,
                byte_widths=None, health=NullHealth(), board=NullBoard(),
                notifier=LogNotifier(), provider="mac", holder="mac:test",
                objectives=build(CFG.objectives, CFG.model.vocab, CFG.seed,
                                 CFG.budget.steps))
    return Worker(CFG, deps, Options(trace=path, log=lambda s: None, **kw)).run()


def trace(path):
    return {r["step"]: r for r in map(json.loads, path.read_text().splitlines())}


def test_worker_resume_replays_objectives_and_eval_stays_clean(tmp_path):
    spies = []
    ref = run(LocalRunStore(tmp_path, "ref"), tmp_path / "ref.jsonl", spies=spies)
    assert ref.end_step == 40
    a = trace(tmp_path / "ref.jsonl")
    # Validation and the recovery check only ever see the clean panel.
    assert spies[0].evals and all(
        np.array_equal(e, VAL) or np.array_equal(e, VAL[: len(e)])
        for e in spies[0].evals)
    noisy_steps = [s for s, r in a.items() if r["inputs"]]
    assert len(noisy_steps) > 20

    store = LocalRunStore(tmp_path, "b")
    with pytest.raises(Crash):
        run(store, tmp_path / "b.jsonl", crash_at=25)
    meta = ck.load(store.fetch_checkpoint(store.latest_checkpoint())).meta
    assert meta["step"] == 20 and "objectives" in meta["rng"]
    run(store, tmp_path / "b.jsonl", stop_at_step=30)
    run(store, tmp_path / "b.jsonl", backend="torch")
    b = trace(tmp_path / "b.jsonl")
    for s in range(21, 41):
        assert b[s]["batch"] == a[s]["batch"], s
        assert b[s]["inputs"] == a[s]["inputs"], s
        tol = 1e-5 if s <= 30 else 2e-3
        assert b[s]["loss"] == pytest.approx(a[s]["loss"], rel=tol), s
