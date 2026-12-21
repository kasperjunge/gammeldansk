"""Objective port and adapters: identity, noise, spans, schedule, resume."""

import json

import numpy as np
import pytest

from fakes import FakeFeed
from gammeldansk.core import config
from gammeldansk.core.batchplan import EOS, BatchPlan, PlanSpec
from gammeldansk.core.config import ObjectiveSpec
from gammeldansk.core.objectives import Batch
from gammeldansk.objectives import build

VOCAB = 1000


def rows(n=8, t=64, seed=0):
    r = np.random.default_rng(seed).integers(1, VOCAB, size=(n, t + 1)).astype(np.int32)
    r[:, ::17] = EOS
    return r


def stack(*specs, seed=1, total=100):
    return build(tuple(ObjectiveSpec(**s) for s in specs), VOCAB, seed, total)


def ones(n=8):
    return np.ones(n, np.int64)


def test_no_objectives_means_no_stack():
    assert build((), VOCAB, 1, 10) is None


def test_next_token_is_identity():
    r = rows()
    out = stack({"kind": "next_token"}).apply(r, ones(), 0)
    assert np.array_equal(out.inputs, r[:, :-1])
    assert np.array_equal(out.targets, r[:, 1:]) and out.mask is None


def test_inactive_objective_returns_rows_untouched():
    r = rows()
    s = stack({"kind": "input_noise", "rate": 0.5, "from_step": 10})
    assert s.apply(r, ones(), 9) is r
    s = stack({"kind": "input_noise", "rate": 0.5, "from_pass": 2})
    assert s.apply(r, ones(), 0) is r


@pytest.mark.parametrize("mode", ["uniform", "unigram"])
def test_input_noise_rate_and_clean_targets(mode):
    r = rows(64, 512)
    out = stack({"kind": "input_noise", "rate": 0.05, "mode": mode}).apply(
        r, ones(64), 0)
    x = r[:, :-1]
    changed = out.inputs != x
    assert np.array_equal(out.targets, r[:, 1:])
    assert not changed[x == EOS].any() and not (out.inputs[changed] == EOS).any()
    rate = changed[x != EOS].mean()
    if mode == "uniform":
        assert 0.045 < rate < 0.055  # always a different ID
    else:
        assert 0.04 < rate < 0.055  # a drawn token can equal the original
        assert np.isin(out.inputs[changed], x[x != EOS]).all()
    assert r is not out.inputs and np.array_equal(r[:, :-1], x)  # rows not mutated


def test_span_corruption_makes_contiguous_spans():
    r = rows(256, 512)
    r[:, :] = np.maximum(r, 1)  # no EOS, so every span shows in full
    obj = {"kind": "span_corruption", "rate": 0.15, "span": 3.0}
    out = stack(obj).apply(r, ones(256), 0)
    changed = out.inputs != r[:, :-1]
    assert np.array_equal(out.targets, r[:, 1:])
    assert 0.11 < changed.mean() < 0.16  # overlaps merge some spans
    edges = np.diff(np.pad(changed.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    runs = (edges == 1).sum()
    assert 3.0 < changed.sum() / runs < 4.5  # mean run length near the span


def test_rows_fraction_and_pass_gate():
    r = rows(400, 64)
    passes = np.where(np.arange(400) < 200, 1, 2)
    out = stack({"kind": "input_noise", "rate": 0.3, "from_pass": 2,
                 "rows": 0.5}).apply(r, passes, 0)
    touched = (out.inputs != r[:, :-1]).any(axis=1)
    assert not touched[:200].any()
    assert 70 < touched[200:].sum() < 130


def test_objectives_compose_in_order():
    r = rows(16, 128)
    a = stack({"kind": "input_noise", "rate": 0.1},
              {"kind": "span_corruption", "rate": 0.1, "until_step": 5})
    out = a.apply(r, ones(16), 0)
    assert (out.inputs != r[:, :-1]).mean() > 0.12
    later = a.apply(r, ones(16), 5)  # spans off, noise on
    assert 0.05 < (later.inputs != r[:, :-1]).mean() < 0.15


def test_deterministic_and_state_round_trip():
    spec = ({"kind": "input_noise", "rate": 0.1}, {"kind": "span_corruption",
                                                   "rate": 0.1, "rows": 0.5})
    a, b = stack(*spec), stack(*spec)
    r = rows()
    assert np.array_equal(a.apply(r, ones(), 0).inputs, b.apply(r, ones(), 0).inputs)
    state = json.loads(json.dumps(a.state_dict()))  # goes through meta.json
    first = a.apply(r, ones(), 1).inputs
    c = stack(*spec, seed=99)
    c.load_state_dict(state)
    assert np.array_equal(c.apply(r, ones(), 1).inputs, first)
    assert not np.array_equal(stack(*spec, seed=2).apply(r, ones(), 0).inputs,
                              b.apply(r, ones(), 0).inputs)


def test_unknown_kind_and_bad_options_rejected():
    with pytest.raises(ValueError, match="Unknown objectives"):
        stack({"kind": "fim"})
    with pytest.raises(ValueError, match="rate > 0"):
        stack({"kind": "input_noise"})
    with pytest.raises(ValueError, match="mode"):
        stack({"kind": "input_noise", "rate": 0.1, "mode": "zipf"})


def test_config_parses_objectives_and_keeps_old_hash():
    base = {"name": "x"}
    plain = config.from_dict(base)
    with_obj = config.from_dict({**base, "objectives": [
        {"kind": "input_noise", "rate": 0.03, "from_pass": 2}]})
    assert with_obj.objectives == (ObjectiveSpec("input_noise", rate=0.03,
                                                 from_pass=2),)
    assert plain.recipe_hash() != with_obj.recipe_hash()
    # An empty list hashes like a config from before objectives existed.
    import hashlib
    d = plain.to_dict()
    for key in ("hypothesis", "checks", "store", "providers", "objectives"):
        d.pop(key)
    d["data"].pop("tokenizer_repo")
    d["data"].pop("tokenizer_revision")
    d["budget"].pop("session_seconds")
    old = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    assert plain.recipe_hash() == old
    with pytest.raises(ValueError, match="rat"):
        config.from_dict({**base, "objectives": [{"kind": "input_noise", "rat": 1}]})


def test_batch_plan_reports_pass_per_row_and_resumes_it():
    spec = PlanSpec((("a", 2), ("b", 1)), 16, 2, 4, 32, 3, 7)
    feed = FakeFeed(groups={"a": 2, "b": 1}, docs=6)
    plan = BatchPlan(spec, feed)
    seen = {}
    for _ in range(60):
        _, genres = plan.next_batch(4)
        for g, p in zip(genres, plan.last_passes, strict=True):
            seen.setdefault(int(g), set()).add(int(p))
    assert seen[0] >= {1, 2} and seen[1] >= {1, 2}
    ref = BatchPlan(spec, feed)
    ref.next_batch(37)
    state = json.loads(json.dumps(ref.state_dict()))
    ref.next_batch(20)
    again = BatchPlan(spec, feed, state=state)
    again.next_batch(20)
    assert np.array_equal(ref.last_passes, again.last_passes)


def test_batch_from_rows_copies():
    r = rows()
    b = Batch.from_rows(r)
    b.inputs[:] = 5
    b.targets[:] = 5
    assert np.array_equal(r, rows())


def test_train_subset_picks_groups_and_keeps_old_hash():
    from gammeldansk.data.feed import groups

    class Source:
        def group_count(self, shard):
            return {"x": 3, "y": 2}[shard]

    assert groups(Source(), ("x", "y#1")) == [("x", 0), ("x", 1), ("x", 2), ("y", 1)]
    with pytest.raises(ValueError):
        groups(Source(), ("y#2",))
    genre = {"name": "a", "weight": 1, "shards": ["x"]}
    plain = config.from_dict({"name": "x", "data": {"genres": [genre]}})
    sub = config.from_dict({"name": "x", "data": {"genres": [{**genre,
                                                              "train": ["x#0"]}]}})
    assert sub.data.genres[0].train == ("x#0",)
    assert plain.recipe_hash() != sub.recipe_hash()


def test_repeat_noise_switch_from_the_findings_doc(tmp_path):
    """The documented switch: 3% input noise on repeated passes only."""
    p = tmp_path / "run.toml"
    p.write_text('name = "x"\n\n[[objectives]]\nkind = "input_noise"\n'
                 'rate = 0.03\nfrom_pass = 2\n')
    c = config.load(p)
    s = build(c.objectives, VOCAB, c.seed, 100)
    r = rows(400, 512)
    passes = np.where(np.arange(400) % 2 == 0, 1, 2)
    out = s.apply(r, passes, 0)
    changed = out.inputs != r[:, :-1]
    assert not changed[passes == 1].any()
    assert 0.025 < changed[passes == 2][r[passes == 2, :-1] != EOS].mean() < 0.035
    assert np.array_equal(out.targets, r[:, 1:])
    assert config.from_dict({"name": "x"}).objectives == ()  # off by default
