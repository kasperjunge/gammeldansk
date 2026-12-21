import numpy as np
import pytest

from gammeldansk.core import checkpoint as ck


def make(step=3):
    rng = np.random.default_rng(0)
    w = {"model.embed_tokens.weight": rng.normal(size=(10, 4)).astype(np.float32),
         "model.norm.weight": np.ones(4, np.float32)}
    m = {k: rng.normal(size=x.shape).astype(np.float32) for k, x in w.items()}
    v = {k: rng.random(size=x.shape).astype(np.float32) for k, x in w.items()}
    meta = {"step": step, "data_cursor": {"index": 4, "rng": {"s": 2**100}},
            "config_hash": "abc"}
    return ck.Checkpoint(w, m, v, meta)


def test_round_trip(tmp_path):
    a = make()
    ck.save(a, tmp_path / "c")
    b = ck.load(tmp_path / "c")
    ck.verify_equal(a, b)
    assert b.step == 3
    assert not (tmp_path / "c.partial").exists()


def test_detects_damage(tmp_path):
    ck.save(make(), tmp_path / "c")
    p = tmp_path / "c" / ck.WEIGHTS
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="Damaged"):
        ck.load(tmp_path / "c")


def test_refuses_nonfinite_and_mismatch(tmp_path):
    a = make()
    a.weights["model.norm.weight"][0] = np.nan
    with pytest.raises(ValueError):
        ck.save(a, tmp_path / "c")
    b = make()
    del b.m["model.norm.weight"]
    with pytest.raises(ValueError):
        ck.save(b, tmp_path / "d")
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()
