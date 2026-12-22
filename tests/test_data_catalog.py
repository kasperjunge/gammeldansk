"""The v0.15 catalog: shards and the dropped row gate."""

from gammeldansk.data import catalog


def test_v015_replaces_early_and_older_only():
    v14, v15 = catalog.CATALOGS["v014"], catalog.CATALOGS["v015"]
    assert set(v15) == set(v14) - {"6/early", "9/older"} | {"15/early", "15/older"}
    assert all(v15[k] == v14[k] for k in v14 if k in v15)
    assert catalog.shard_path("15/early") == "releases/v0.15/early.parquet"


def test_v015_has_no_row_gate_but_keeps_the_split():
    work = next(f"early:x {i}" for i in range(10000)
                if catalog.split_of(f"early:x {i}") == "train")
    row = {"work_id": work, "year": 1850, "edition_year": 1850, "text": "kort"}
    assert not catalog.keep(row, "train")
    assert catalog.keep(row, "train", gate=False)
    assert not catalog.keep(row, "test", gate=False)
