"""A checkpoint upload that outlives the lease (torch on CPU)."""

import threading
import time

import numpy as np
import pytest

from fakes import FakeFeed
from gammeldansk.core import config
from gammeldansk.core import lease as L
from gammeldansk.core.batchplan import pack
from gammeldansk.monitor.port import LogNotifier, NullBoard, NullHealth
from gammeldansk.runs.local import LocalRunStore
from gammeldansk.train.worker import Deps, Options, Worker

pytest.importorskip("torch")
from gammeldansk.backends.registry import create  # noqa: E402

TTL = 60.0


def cfg(heartbeat, ttl):
    return config.from_dict({
        "name": "l", "seed": 3,
        "model": {"vocab": 1000, "width": 32, "depth": 1, "heads": 1,
                  "kv_heads": 1, "head_dim": 32, "ff": 64},
        "data": {"context": 16, "lanes": 2, "docs_per_block": 4,
                 "shuffle_block": 16,
                 "genres": [{"name": "a", "weight": 1, "shards": ["x"]}]},
        "optim": {"lr": 3e-3},
        "head": {"sampled": 256, "until": 0.5},
        "budget": {"steps": 20, "rows": 4},
        "checks": {"eval_every": 10, "samples_every": 1000, "checkpoint_every": 10,
                   "log_every": 5, "heartbeat_seconds": heartbeat,
                   "lease_seconds": ttl},
    })


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class SlowUploadStore(LocalRunStore):
    """A fenced store whose checkpoint upload takes `upload` seconds.

    `during(store)` runs mid-upload, for example another worker taking an
    expired lease. The commit is fenced like the hub store: it refuses
    (LeaseLost) if the lease token changed since the upload started.
    """

    def __init__(self, root, name, clock, upload, during=None, real=False):
        super().__init__(root, name)
        self.clock, self.upload, self.during, self.real = clock, upload, during, real
        self.puts: list[int] = []

    def put_checkpoint(self, local, step, score):
        before, _ = self.read_lease()
        if self.real:
            time.sleep(self.upload)
        else:
            self.clock.now += self.upload
        if self.during:
            self.during(self)
        now, _ = self.read_lease()
        if now is None or now.token != before.token:
            raise L.LeaseLost("The lease moved to another holder")
        self.puts.append(step)
        return super().put_checkpoint(local, step, score)


def deps(store, c, clock):
    val = pack(FakeFeed().documents("a", 99), 16)[:8]

    def make():
        return create("torch", c.model, c.optim, rows=4, context=16, device="cpu",
                      precision="fp32")

    return Deps(store=store, make_backend=make, feed=FakeFeed(groups={"a": 4}),
                val_rows=val, val_labels=np.zeros(len(val), int), tokenizer=None,
                byte_widths=None, health=NullHealth(), board=NullBoard(),
                notifier=LogNotifier(), provider="mac", holder="mac:test",
                clock=clock)


def run(store, c, clock):
    return Worker(c, deps(store, c, clock), Options(log=lambda s: None)).run()


def test_upload_longer_than_lease_commits_and_keeps_lease(tmp_path):
    """No keepalive beat fires (fake clock); the expired lease is renewed."""
    clock = Clock()
    c = cfg(heartbeat=TTL / 4, ttl=TTL)
    store = SlowUploadStore(tmp_path, "r", clock, upload=5 * TTL)
    tokens = []

    def during(s):
        lease, _ = s.read_lease()
        tokens.append(lease.token)
        assert not lease.alive(clock.now)  # expired, nobody took it

    store.during = during
    r = run(store, c, clock)
    assert r.stop_reason == "budget done" and store.puts == [10, 20]
    assert len(set(tokens)) == 1  # the same lease, renewed, not re-acquired
    assert store.latest_checkpoint().step == 20
    assert store.read_lease()[0] is None  # released cleanly at the end


def test_taker_during_upload_wins_and_old_worker_stops(tmp_path):
    clock = Clock()
    c = cfg(heartbeat=3600, ttl=TTL)
    taken = []

    def during(s):
        if not taken:
            taken.append(L.acquire(s, "colab:x", TTL, clock.now))

    store = SlowUploadStore(tmp_path, "r", clock, upload=5 * TTL, during=during)
    r = run(store, c, clock)
    assert taken[0] is not None
    assert r.stop_reason == "lost lease" and r.end_step == 10
    assert store.puts == [] and store.latest_checkpoint() is None
    lease, _ = store.read_lease()
    assert lease.token == taken[0].token  # not released or overwritten
    assert not (tmp_path / "r" / "ledger.jsonl").exists() or "lost lease" in (
        tmp_path / "r" / "ledger.jsonl").read_text()


def test_keepalive_thread_heartbeats_during_upload(tmp_path):
    """Real time: the upload outlasts the TTL; a challenger finds it alive."""
    c = cfg(heartbeat=0.05, ttl=0.5)
    blocked = []

    def during(s):
        blocked.append(L.acquire(s, "colab:x", 0.5, time.time()))

    store = SlowUploadStore(tmp_path, "r", None, upload=1.5, during=during,
                            real=True)
    r = run(store, c, time.time)
    assert blocked and all(b is None for b in blocked)
    assert r.stop_reason == "budget done" and store.puts == [10, 20]


def test_keepalive_stops_when_another_takes_the_lease(tmp_path):
    """A lost lease seen by the thread stops the worker; no further writes."""
    c = cfg(heartbeat=0.05, ttl=0.5)
    store = SlowUploadStore(tmp_path, "r", None, upload=0.0, real=True)
    orig = store.read_lease
    stolen = threading.Event()

    def steal(s):  # take the lease by force (a misbehaving peer) mid-upload
        lease, version = orig()
        thief = L.Lease("colab:x", "thief", 0, 0, time.time() + 60)
        assert s.write_lease(thief, version)
        stolen.set()

    store.during = steal
    r = run(store, c, time.time)
    assert stolen.is_set()
    assert r.stop_reason == "lost lease" and store.puts == []
    assert store.read_lease()[0].token == "thief"
