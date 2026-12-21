"""Stage, dedup and release folder on small fixtures, with both engines."""

import random
import shutil
from collections import Counter

import pyarrow.parquet as pq
import pytest

from gammeldansk.corpus import manifest, release
from gammeldansk.corpus.filters import stage

WORDS = ("hus skib mand kone barn by land konge kirke præst bonde gaard mark skov "
         "vand havn sø æble øl år kro vej bro dør port tag").split()


def text(seed, n=60):
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) + str(rng.randrange(50)) for _ in range(n))


def row(source, i, body):
    r = {"id": f"{source}:1850:{i}:1", "work_id": f"{source}:w{i}", "title": "t",
         "year": 1850, "text": body, "locator": "here"}
    return stage.enrich(r, source, "newspaper", "r", "m", "u", "s")


@pytest.fixture
def setup(tmp_path):
    ref = tmp_path / "ref.parquet"
    stage.write([row("eno", 0, text(0))], ref)
    copy = text(0).split()
    copy[10] = "anden"
    rows = [row("early", 1, text(1)),
            row("early", 2, " ".join(copy)),            # near copy of the reference
            row("early", 3, text(1)),                   # exact copy of row 1
            row("early", 4, text(4) + " the cat and the dog with my hat"),
            row("early", 5, text(5))]
    st = tmp_path / "stage"
    release._write_stage(iter(rows), st, "test", {}, {}, Counter())
    return ref, st, tmp_path


@pytest.mark.parametrize("engine", ["python", "native"])
def test_release_folder(setup, engine):
    if engine == "native" and shutil.which("c++") is None:
        pytest.skip("needs a C++17 compiler")
    ref, st, tmp = setup
    out = tmp / f"out-{engine}"
    m = release.build([ref], [st], out, engine=engine, work=tmp / "work")
    kept = pq.read_table(out / "early.parquet")["id"].to_pylist()
    assert kept == ["early:1850:1:1", "early:1850:5:1"]
    removed = {r["id"]: (r["reason"], r["matched_id"])
               for r in pq.read_table(out / "removed.parquet").to_pylist()}
    assert removed == {"early:1850:2:1": ("near", "eno:1850:0:1"),
                       "early:1850:3:1": ("exact", "early:1850:1:1"),
                       "early:1850:4:1": ("mixed_en", "")}
    assert m["stats"]["kept"] == 2
    assert manifest.verify(out) == 2
