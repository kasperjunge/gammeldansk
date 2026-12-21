import math

import numpy as np

from gammeldansk.core.sampled_head import SampledHead


def test_targets_map_back_and_bias():
    rows = np.random.default_rng(0).integers(0, 1000, size=(4, 33)).astype(np.int32)
    head = SampledHead(vocab=1000, width=256, seed=1)
    s = head.draw(rows)
    assert len(s.ids) == 256 and len(np.unique(s.ids)) == 256
    assert np.array_equal(s.ids[s.targets], rows[:, 1:])
    p = len(np.unique(rows[:, 1:]))
    assert s.bias[:p].max() == 0
    assert np.allclose(s.bias[p:], math.log((1000 - p) / (256 - p)))


def test_state_round_trip():
    rows = np.ones((2, 9), np.int32)
    a = SampledHead(100, 20, seed=3)
    a.draw(rows)
    state = a.state_dict()
    x = a.draw(rows).ids
    b = SampledHead(100, 20, seed=99)
    b.load_state_dict(state)
    assert np.array_equal(b.draw(rows).ids, x)


def test_full_head_when_targets_fill_width():
    rows = np.arange(40, dtype=np.int32).reshape(2, 20)
    assert SampledHead(100, 10, seed=0).draw(rows) is None
