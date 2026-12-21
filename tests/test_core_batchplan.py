import numpy as np

from fakes import FakeFeed
from gammeldansk.core.batchplan import EOS, BatchPlan, PlanSpec, pack


def spec(**kw):
    base = dict(genres=(("a", 3), ("b", 2), ("c", 1)), context=16, lanes=2,
                docs_per_block=4, shuffle_block=32, passes=2, seed=7)
    base.update(kw)
    return PlanSpec(**base)


def test_pack_joins_with_eos_and_shares_boundary_token():
    docs = [np.arange(1, 8), np.arange(10, 15)]
    w = pack(docs, 4)
    flat = np.concatenate([np.arange(1, 8), [EOS], np.arange(10, 15), [EOS]])
    assert w.shape == (3, 5)
    assert (w[0] == flat[0:5]).all() and (w[1] == flat[4:9]).all()


def test_genre_schedule_follows_weights():
    plan = BatchPlan(spec(), FakeFeed())
    _, genres = plan.next_batch(600)
    counts = np.bincount(genres, minlength=3)
    assert counts.tolist() == [300, 200, 100]


def test_same_seed_same_order_and_seed_changes_it():
    a = BatchPlan(spec(), FakeFeed()).next_batch(100)[0]
    b = BatchPlan(spec(), FakeFeed()).next_batch(100)[0]
    c = BatchPlan(spec(seed=8), FakeFeed()).next_batch(100)[0]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_resume_from_any_cursor_reproduces_stream():
    ref = BatchPlan(spec(), FakeFeed())
    full = ref.next_batch(200)[0]
    for cut in (0, 1, 31, 32, 33, 77, 150):
        plan = BatchPlan(spec(), FakeFeed())
        plan.next_batch(cut) if cut else None
        state = plan.state_dict()
        import json
        state = json.loads(json.dumps(state))  # must survive JSON
        resumed = BatchPlan(spec(), FakeFeed(), state=state)
        rest = resumed.next_batch(200 - cut)[0]
        assert np.array_equal(rest, full[cut:]), cut


def test_cursor_rejects_other_recipe():
    plan = BatchPlan(spec(), FakeFeed())
    plan.next_batch(5)
    import pytest
    with pytest.raises(ValueError):
        BatchPlan(spec(seed=1), FakeFeed(), state=plan.state_dict())


def test_lanes_interleave_groups():
    feed = FakeFeed(groups={"a": 6}, docs=40)
    plan = BatchPlan(spec(genres=(("a", 1),), lanes=3, shuffle_block=8), feed)
    plan.next_batch(8)
    # Three lanes means three different groups were opened for one genre.
    assert feed.reads == 3


def test_runs_out_cleanly():
    import pytest
    feed = FakeFeed(groups={"a": 1}, docs=3)
    plan = BatchPlan(spec(genres=(("a", 1),), lanes=1, passes=1), feed)
    with pytest.raises(StopIteration):
        plan.next_batch(10_000)


def test_coverage_counts_rows():
    plan = BatchPlan(spec(), FakeFeed())
    plan.next_batch(60)
    cov = plan.coverage()
    assert sum(v["rows"] for v in cov.values()) == 60
    assert cov["a"]["rows"] == 30
