"""HF Hub RunStore against a real throwaway private repo, deleted afterwards.

Run with: uv run pytest -m hub -s tests/test_hf_hub.py
Needs an HF token with write access to Juunge.
"""

import os
import threading
import time

import numpy as np
import pytest

from gammeldansk.core import checkpoint as ck
from gammeldansk.core import lease as L
from gammeldansk.runs.hf_hub import HfHubRunStore, LeaseLost

pytestmark = pytest.mark.hub


@pytest.fixture(scope="module")
def repo():
    from huggingface_hub import HfApi

    name = f"Juunge/gd-scratch-test-{os.urandom(3).hex()}"
    HfApi().create_repo(name, private=True)
    yield name
    HfApi().delete_repo(name)


def store(repo, tmp_path, who):
    return HfHubRunStore(repo, "t", tmp_path / who, provider=who, create=False)


def test_lease_race_two_concurrent_acquirers(repo, tmp_path):
    """Both read the same head, then write at once. Exactly one may win."""
    results = []
    for round_ in range(4):
        a, b = store(repo, tmp_path, "a"), store(repo, tmp_path, "b")
        if round_:  # free the lease from the last round
            cur, version = a.read_lease()
            assert a.write_lease(None, version) is not None
        barrier = threading.Barrier(2)
        won = {}

        def race(s, who, barrier=barrier, won=won):
            _, version = s.read_lease()  # both see the same free lease
            barrier.wait()
            lease = L.Lease(who, os.urandom(8).hex(), time.time(), time.time(),
                            time.time() + 60)
            won[who] = s.write_lease(lease, version) is not None

        threads = [threading.Thread(target=race, args=(s, w))
                   for s, w in ((a, "a"), (b, "b"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        holder = a.read_lease()[0].holder
        results.append((won, holder))
        print(f"RACE round {round_}: {won}, holder {holder}")
        assert sum(won.values()) == 1
        assert won[holder]

    # The same with the core acquire(): one wins, the other sees it held.
    a, b = store(repo, tmp_path, "a"), store(repo, tmp_path, "b")
    _, version = a.read_lease()
    a.write_lease(None, version)
    barrier = threading.Barrier(2)
    got = {}

    def take(s, who):
        barrier.wait()
        got[who] = L.acquire(s, who, 60, time.time())

    threads = [threading.Thread(target=take, args=(s, w)) for s, w in
               ((a, "a"), (b, "b"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"RACE acquire(): {[w for w, x in got.items() if x]} won")
    assert sum(x is not None for x in got.values()) == 1
    winner = next(w for w, x in got.items() if x)
    assert L.release({"a": a, "b": b}[winner], got[winner])


def tiny_checkpoint(step, seed):
    rng = np.random.default_rng(seed)
    w = {"model.embed_tokens.weight": rng.standard_normal((64, 256), np.float32)}
    zeros = {k: np.zeros_like(x) for k, x in w.items()}
    return ck.Checkpoint(w, zeros, zeros, {"step": step, "run": "t"})


def test_checkpoints_fencing_records_and_retention(repo, tmp_path):
    a = store(repo, tmp_path, "a")
    _, version = a.read_lease()
    a.write_lease(None, version)
    lease = L.acquire(a, "a", 60, time.time())
    assert lease is not None

    scores = {100: 5.0, 200: 4.0, 300: 4.5}
    for step, score in scores.items():
        staged = ck.save(tiny_checkpoint(step, step), a.scratch_dir() / f"step-{step}")
        a.append_metrics([{"step": step, "loss": score}])
        ref = a.put_checkpoint(staged, step, score)
        assert not staged.exists()  # deleted after the verified upload
        assert ref.step == step
    assert a.latest_checkpoint().step == 300
    assert a.best_checkpoint().step == 200
    info = a.storage()
    print(f"STORAGE after 3 checkpoints: {info['lfs_files']} LFS files, "
          f"{info['lfs_bytes']} bytes, {len(info['unreferenced'])} unreferenced")
    assert info["lfs_files"] == 2 and not info["unreferenced"]

    path = a.fetch_checkpoint(a.latest_checkpoint())
    back = ck.load(path)
    ck.verify_equal(back, ck.load(path))
    assert back.meta["step"] == 300
    a.evict_cache()
    assert not (a.root / "cache-ckpt").exists()

    # A challenger asks for a handover; the holder sees it and keeps the lease.
    b = store(repo, tmp_path, "b")
    assert L.request_handover(b, "b", time.time())
    assert b._token is None  # the request did not make b a holder
    renewed = L.heartbeat(a, lease, 60, time.time())
    assert renewed is not None and renewed.yield_to == "b"

    # Fencing: once the lease has moved, a's writes are refused.
    cur, version = b.read_lease()
    taken = L.Lease("b", "tok-b", time.time(), time.time(), time.time() + 60)
    assert b.write_lease(taken, version) is not None
    staged = ck.save(tiny_checkpoint(400, 4), a.scratch_dir() / "step-400")
    with pytest.raises(LeaseLost):
        a.put_checkpoint(staged, 400, 1.0)
    assert a.latest_checkpoint().step == 300

    # Records reached the hub with the checkpoint commits.
    files = [f.rfilename for f in a.api.model_info(repo).siblings]
    metrics = [f for f in files if f.startswith(f"records/{a.session}/metrics")]
    assert metrics
    text = a.read_text(metrics[0])
    assert [int(x.split('"step": ')[1].split(",")[0]) for x in
            text.splitlines()] == [100, 200, 300]


def test_eval_results_and_weights_without_the_lease(repo, tmp_path):
    a = store(repo, tmp_path, "w")
    _, version = a.read_lease()
    a.write_lease(None, version)
    lease = L.acquire(a, "w", 60, time.time())
    assert lease is not None
    c = tiny_checkpoint(7, 3)
    path = a.scratch_dir() / "step-7"
    ck.save(c, path)
    a.put_checkpoint(path, 7, 1.0)
    e = store(repo, tmp_path, "eval")  # holds no lease
    weights, meta = e.fetch_weights(e.latest_checkpoint())
    assert meta["step"] == 7
    np.testing.assert_array_equal(weights["model.embed_tokens.weight"],
                                  c.weights["model.embed_tokens.weight"])
    assert e.eval_steps() == []
    e.put_eval(7, {"step": 7, "validation": {"loss": 1.5}, "text": "Kjøbenhavn"})
    assert e.eval_steps() == [7] and e.read_eval(7)["text"] == "Kjøbenhavn"
    # The worker keeps its lease across the eval commit.
    assert L.heartbeat(a, lease, 60, time.time()) is not None
