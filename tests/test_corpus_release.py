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


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++17 compiler")
def test_stages_in_chunks_match_one_python_pass(tmp_path):
    ref = tmp_path / "ref.parquet"
    stage.write([row("eno", i, text(i)) for i in range(5)], ref)
    stages = []
    for k in range(3):
        rows = [row("kbl", 100 * k + j, text(10000 + 1000 * k + j)) for j in range(6)]
        rows.append(row("kbl", 100 * k + 50, text(k)))          # copy of a reference
        if k:
            rows.append(row("kbl", 100 * k + 60, text(10000 + 1000 * (k - 1) + 2)))
            rows.append(row("kbl", 100 * k + 61, text(10000 + 1000 * k + 3)))
        d = tmp_path / f"s{k}"
        release._write_stage(iter(rows), d, "test", {}, {}, Counter())
        stages.append(d)
    py = release.decide([ref], stages, engine="python")
    nat = release.decide([ref], stages, engine="native", work=tmp_path / "w")
    assert [d.previous for d in nat] == [d.previous for d in py]
    assert sum(1 for d in py if d.previous) == 7
    m = release.build([ref], stages, tmp_path / "out", engine="native",
                      work=tmp_path / "w2")
    assert m["outputs"]["kbl.parquet"]["rows"] == 18 and m["stats"]["exact"] == 7
    copies = []
    for d in stages:
        c = tmp_path / f"copy-{d.name}"
        shutil.copytree(d, c)
        copies.append(c)
    m2 = release.build([ref], copies, tmp_path / "out2", engine="native",
                       work=tmp_path / "w3", delete_stages=True)
    assert not any((c / "rows.parquet").exists() for c in copies)
    for name in ("kbl.parquet", "removed.parquet"):
        assert (pq.read_table(tmp_path / "out" / name)
                == pq.read_table(tmp_path / "out2" / name))
    assert m2["stats"] == m["stats"]


def test_store_months_fetches_one_year_at_a_time(tmp_path):
    from contextlib import contextmanager

    log = []

    class Store:
        def list(self, prefixes):
            names = ["p/1849/1849-01.jsonl.zst", "p/1849/1849-01.jsonl.zst.json",
                     "p/1850/1850-02.jsonl.zst", "p/1851/1851-01.jsonl.zst"]
            return {n: {} for n in names}

        @contextmanager
        def materialized(self, names, root):
            log.append(("fetch", tuple(names)))
            yield root
            log.append(("delete", tuple(names)))

    got = []
    for path in release.store_months(Store(), "p", [1849, 1850, 1852], tmp_path):
        got.append(path.name)
        log.append(("read", path.name))
    assert got == ["1849-01.jsonl.zst", "1850-02.jsonl.zst"]
    assert log == [("fetch", ("p/1849/1849-01.jsonl.zst",)),
                   ("read", "1849-01.jsonl.zst"),
                   ("delete", ("p/1849/1849-01.jsonl.zst",)),
                   ("fetch", ("p/1850/1850-02.jsonl.zst",)),
                   ("read", "1850-02.jsonl.zst"),
                   ("delete", ("p/1850/1850-02.jsonl.zst",))]
