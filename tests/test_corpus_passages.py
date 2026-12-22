"""Passages, release rows and the ENO overlap on small fixtures."""

import io
from collections import Counter

import pyarrow.parquet as pq
import pytest

zstandard = pytest.importorskip("zstandard")

from gammeldansk.corpus import passages, rows  # noqa: E402
from gammeldansk.corpus.build import kbrebuild  # noqa: E402

DANISH = (
    "Det var en kold morgen da skibet kom ind i havnen og alle folk stod paa broen "
    "for at se hvem der var med. Kaptainen havde ikke sovet i tre dage men han "
    "smilede dog naar han saa sin hustru og sine smaa børn vente ved muren. Om "
    "aftenen samledes venner og naboer i det lille hus hvor der blev fortalt om "
    "storme fremmede byer og meget andet.")
RECORD = "doms_newspaperCollection:uuid:0123abcd-0000-1111-2222-333344445555-segment_7"


def test_passages_prefer_sentence_ends_and_keep_a_long_tail():
    words = [f"w{i}" for i in range(400)]
    words[129] += "."
    cuts = list(passages.passages(words))
    assert cuts[0][0] == 0 and len(cuts[0][1]) == 130
    assert all(len(s) >= 50 for _, s in cuts)
    assert sum(len(s) for _, s in cuts) == 400
    assert [s for _, s in passages.passages(words[:200])] == [words[:200]]


def test_reserved_and_dates_are_deterministic():
    issues = [f"paper 1850-01-{d:02} 001" for d in range(1, 29)]
    held = [i for i in issues if passages.reserved(i)]
    assert held == [i for i in issues if passages.reserved(i)]
    assert passages.valid_date(1850, "1850-01-02T00:00:00Z", "paper 1850-01-02 001")
    assert not passages.valid_date(1850, "1851-01-02T00:00:00Z", "paper 1851-01-02 001")
    assert not passages.valid_date(1850, "1850-01-02", "paper 1850-01-03 001")


def kb_csv(lines: list[str]) -> bytes:
    head = "recordID,sort_year_asc,editionId,newspaper_page,fulltext_org\n"
    return zstandard.compress((head + "".join(lines)).encode())


def issue_not_reserved() -> str:
    for d in range(1, 29):
        issue = f"avis 1850-01-{d:02} 001"
        if not passages.reserved(issue):
            return issue
    raise AssertionError


def test_kb_csv_lines_and_escaped_quotes(tmp_path):
    issue = issue_not_reserved()
    day = issue.split()[1]
    lines = [
        f'"{RECORD}","{day}T00:00:00Z","{issue}","3","{DANISH}"\n',
        "not,a,record,line,here\n",
        f'"{RECORD}","{day}T00:00:00Z","{issue}","3","{DANISH} sagde \\"ja\\""\n',
    ]
    path = tmp_path / "n.csv.zst"
    path.write_bytes(kb_csv(lines))
    stats = Counter()
    parsed = {n: kbrebuild.parse_line(line, stats)
              for n, line in kbrebuild.kb_csv_lines(path)}
    assert sorted(parsed) == [2, 3, 4]
    assert parsed[2][0] == RECORD and parsed[3] is None
    assert parsed[4][4].endswith('sagde "ja"')
    assert stats["unreadable_lines"] == 1 and stats["escaped_rows"] == 1


def test_select_kblabs_ids_and_locators():
    issue = issue_not_reserved()
    doc = {"recordID": RECORD, "timestamp": f"{issue.split()[1]}T00:00:00Z",
           "editionId": issue, "newspaper_page": 3,
           "fulltext_org": DANISH.replace(" Om ", "\nOm ")}
    stats = Counter()
    got = list(passages.select_kblabs([(5, doc)], 1850, stats, "kblabs"))
    assert got[0]["id"] == "kblabs:1850:5:1"
    assert got[0]["locator"].startswith("1850 record 5, ")


def test_rows_enrich_and_write(tmp_path):
    row = {"id": "early:1850:2:1", "work_id": "early:x", "title": "x", "year": 1850,
           "text": " ".join(DANISH.split()), "locator": "here"}
    out = rows.enrich(row, "early", "newspaper", "rights", "v0.6/early", "url", "sha")
    assert out["words"] == len(DANISH.split()) and out["edition_year"] == 1850
    counts = rows.write([out], tmp_path / "s.parquet")
    assert counts["rows"] == 1
    assert pq.read_schema(tmp_path / "s.parquet").equals(rows.SCHEMA)
    with pytest.raises(ValueError):
        rows.enrich(dict(row, text="kort tekst"), "early", "n", "r", "m", "u", "s")
    with pytest.raises(ValueError):
        rows.enrich(dict(row, id="press:1"), "early", "n", "r", "m", "u", "s")


def test_select_kblabs_skip_counts_words_and_keeps_numbers():
    issue = issue_not_reserved()
    doc = {"recordID": RECORD, "timestamp": f"{issue.split()[1]}T00:00:00Z",
           "editionId": issue, "newspaper_page": 3, "fulltext_org": DANISH}
    stats = Counter()
    skip = lambda d: "eno" if d is first else None  # noqa: E731
    first = dict(doc)
    got = list(passages.select_kblabs([(1, first), (2, doc)], 1850, stats,
                                      "older", skip))
    assert {r["id"].split(":")[2] for r in got} == {"2"}
    assert stats["eno_words"] == len(DANISH.split())
    assert stats["raw_rows"] == 2


def test_overlap_eno_issues_and_older_skip(tmp_path):
    from gammeldansk.corpus.dedup import overlap

    table = [["text", "date", "id", "pwa", "newspaper"],
            ["x", "1800-01-02", "berlingske_1800-01-02_p1_s1", "0.9", "B"],
            ["x", "1680-03-01", "danske_mercurius_1680-03-01_p1", "0.9", "M"],
            ["x", "", "corsaren_p1", "0.9", "C"],
            ["x", "1844-02", "jp1838_1844-02_p1", "0.9", "J"],
            ["x", "1810-05", "viborg_1810-05_p1", "0.9", "V"],
            ["x", "1810-07-01", "viborg_1810-07-01_p1", "0.9", "V"]]
    buf = io.StringIO()
    import csv

    csv.writer(buf).writerows(table)
    path = tmp_path / "eno.csv.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(buf.getvalue().encode()))
    issues = overlap.eno_issues(path)
    assert issues["berlingske"]["dates"] == ["1800-01-02"]
    assert issues["corsaren"]["dates"] == [] and issues["corsaren"]["undated"] == 1
    overlap.save(issues, tmp_path / "eno.json")
    skip = overlap.older_skip(overlap.load(tmp_path / "eno.json"))

    def doc(edition):
        return {"editionId": edition}

    assert skip(doc("berlingsketidende 1800-01-02 001")) == "eno"
    assert skip(doc("berlingsketidende 1800-01-03 001")) is None
    assert skip(doc("dendanskemercurius1666 1680-03-15 001")) == "eno"
    assert skip(doc("corsaren1840 1841-01-01 001")) == "eno"
    assert skip(doc("jyllandsposten1838 1844-02-03 001")) == "eno"
    assert skip(doc("jyllandsposten1838 1844-03-03 001")) is None
    assert skip(doc("viborgstiftstidende 1810-05-07 001")) == "eno"
    assert skip(doc("viborgstiftstidende 1810-06-07 001")) is None
    assert skip(doc("dagen1803 1837-07-13 001")) == "sampled"
    assert skip(doc("forposten1827 1830-01-01 001")) == "supplement"
    assert skip(doc("stcroixavisdvi 1830-01-01 001")) is None
    assert skip(doc("dagen1803 1830-01-01 001")) is None


def test_select_kblabs_keeps_noisy_text():
    issue = issue_not_reserved()
    noisy = " ".join(f"x{i}Q" for i in range(30))
    doc = {"recordID": "doms_newspaperCollection:uuid:x-_nogroup_",
           "timestamp": f"{issue.split()[1]}T00:00:00Z", "editionId": issue,
           "newspaper_page": "", "fulltext_org": noisy}
    stats = Counter()
    got = list(passages.select_kblabs([(1, doc), (2, dict(doc, fulltext_org="a b"))],
                                      1850, stats, "early"))
    assert [r["text"] for r in got] == [noisy]
    assert stats["short_words"] == 2
