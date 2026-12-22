"""NB catalog records, the Danish rule and NCC book passages."""

import json
import random

import pyarrow as pa
import pyarrow.parquet as pq

from gammeldansk.corpus import release
from gammeldansk.corpus.sources import nbcatalog


def answer(city, langs, title="Bog", creators=("Holberg, Ludvig",)):
    return {"_embedded": {"items": [{"metadata": {
        "title": title, "creators": list(creators), "geographic": {"city": city},
        "originInfo": {"publisher": "Gyldendal", "issued": "1890"},
        "languages": [{"code": c} for c in langs]}}]}}


def test_place():
    assert nbcatalog.place("Kjøbenhavn") == "dk"
    assert nbcatalog.place("Kiøbenhavn") == "dk"
    assert nbcatalog.place("Danmark - København") == "dk"
    assert nbcatalog.place("Kristiania") == "no"
    assert nbcatalog.place("Norge - Oslo") == "no"
    assert nbcatalog.place("Kristiania og Kjøbenhavn") == "joint"
    assert nbcatalog.place("Minneapolis, Minn") == "other"
    assert nbcatalog.place(None) == "other"


def test_danish_needs_place_and_language():
    def rec(city, langs):
        return nbcatalog.parse("x", answer(city, langs))

    assert nbcatalog.danish(rec("Kjøbenhavn", ["dan"]))
    assert not nbcatalog.danish(rec("Kjøbenhavn", ["nob"]))      # Ibsen at Gyldendal
    assert not nbcatalog.danish(rec("Christiania", ["dan"]))     # Norwegian law book
    assert not nbcatalog.danish(nbcatalog.parse("x", {}))
    assert not nbcatalog.danish(None)


def test_lookup_resumes_and_merges_parts(tmp_path):
    asked = []

    def get(url):
        asked.append(url)
        return answer("København", ["dan"])

    out = tmp_path / "meta.jsonl"
    ids = ["digibok_1", "digibok_2_part1", "digibok_2_part2"]
    assert nbcatalog.lookup(ids, out, get=get, workers=1) == 2
    assert nbcatalog.lookup(ids + ["digibok_3"], out, get=get, workers=1) == 1
    assert len(asked) == 3 and "no-nb_digibok_2%22" in asked[1]
    assert sorted(nbcatalog.load(out)) == ["digibok_1", "digibok_2", "digibok_3"]


def test_stage_ncc(tmp_path):
    rng = random.Random(0)
    words = "hus skib mand kone barn by land konge kirke præst bonde gaard".split()

    def body(n):
        return "  ".join(rng.choice(words) + str(rng.randrange(99)) for _ in range(n))

    books = tmp_path / "ncc_books.parquet"
    pq.write_table(pa.table({
        "id": ["digibok_1_part1", "digibok_1_part2", "digibok_2", "digibok_3",
               "digibok_4"],
        "text": [body(400), body(100), body(300), body(300), body(10)],
        "created": ["1890-01-01, 1890-12-31", "1890-01-01, 1890-12-31",
                    "1890-01-01, 1890-12-31", "1650-01-01, 1650-12-31",
                    "1890-01-01, 1890-12-31"]}), books)
    meta = tmp_path / "nbcatalog.jsonl"
    meta.write_text("\n".join(json.dumps(r) for r in [
        nbcatalog.parse("digibok_1", answer("Kjøbenhavn", ["dan"])),
        nbcatalog.parse("digibok_2", answer("Kristiania", ["nob"])),
        nbcatalog.parse("digibok_3", answer("Kjøbenhavn", ["dan"])),
        nbcatalog.parse("digibok_4", answer("Kjøbenhavn", ["dan"]))]))
    m = release.stage_ncc(books, meta, tmp_path / "stage")
    got = pq.read_table(tmp_path / "stage" / "rows.parquet").to_pylist()
    assert {r["work_id"] for r in got} == {"ncc:digibok_1"}
    assert got[0]["id"] == "ncc:digibok_1_part1:1"
    assert got[0]["genre"] == "books" and got[0]["author"] == "Holberg, Ludvig"
    assert "nb.no/items/URN:NBN:no-nb_digibok_1" in got[0]["locator"]
    assert sum(r["words"] for r in got) == 500
    c = m["stats"]["counts"]
    assert c["books"] == 3 and c["not_danish_words"] == 300
    assert c["out_of_years_words"] == 300 and c["short_words"] == 10
