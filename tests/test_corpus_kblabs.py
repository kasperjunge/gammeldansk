"""The KB Labs fetcher against a fake API: plan, resumable fetch, verify."""

import json
from urllib.parse import parse_qs, urlparse

import pytest

pytest.importorskip("zstandard")

from gammeldansk.corpus.sources import kblabs  # noqa: E402


def month_of(q: str) -> tuple[int, int | None]:
    year = int(q.split("py:")[1][:4])
    if "timestamp:[" in q and " AND " in q and not q.startswith("timestamp"):
        if "-py:" in q or q.count("-") and q.split(" AND ")[1].startswith("-"):
            return year, -1
        return year, int(q.split("timestamp:[")[1][5:7])
    if q.startswith("timestamp"):
        return year, -1
    return year, None


class FakeKB:
    """Two records in March 1850, one in July. No other year has hits."""

    def __init__(self):
        self.docs = {3: [self.doc(1, 3), self.doc(2, 3)], 7: [self.doc(3, 7)]}
        self.calls = []

    @staticmethod
    def doc(i, m):
        return {"recordID": f"r{i}", "timestamp": f"1850-{m:02}-02T00:00:00Z",
                "fulltext_org": "en to tre"}

    def __call__(self, url, timeout):
        self.calls.append(url)
        q = parse_qs(urlparse(url).query)["query"][0]
        if "/hits?" in url:
            year, month = month_of(q)
            if year != 1850 or month == -1:
                n = 0
            elif month is None:
                n = 3
            else:
                n = len(self.docs.get(month, []))
            return Response(json.dumps({"public": n}).encode())
        year, month = month_of(q)
        body = "\n".join(json.dumps(d) for d in self.docs.get(month, []))
        return Response(body.encode())


class Response:
    status = 200

    def __init__(self, body):
        self.body, self.pos = body, 0
        self.headers = {"Content-Length": str(len(body))}

    def read(self, n=-1):
        n = len(self.body) - self.pos if n < 0 else n
        out = self.body[self.pos:self.pos + n]
        self.pos += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_plan_fetch_resume_verify(tmp_path):
    kb = FakeKB()
    client = kblabs.Client(kb, sleep=lambda s: None)
    rows = kblabs.plan(client, [1849, 1850], tmp_path)
    assert {r["year"] for r in rows} == {1850} and sum(r["hits"] for r in rows) == 3
    assert kblabs.fetch(client, tmp_path) == 2
    assert kblabs.fetch(client, tmp_path) == 0  # valid receipts: nothing again
    (summary,) = kblabs.verify(tmp_path)
    assert summary["records"] == 3 and summary["months"] == 2
    assert summary["fields"] == 9 and summary["outside"] == 0
    docs = list(kblabs.read_month(kblabs.target(tmp_path, 1850, 3)))
    assert [n for n, _ in docs] == [1, 2] and docs[1][1]["recordID"] == "r2"
    path = kblabs.target(tmp_path, 1850, 7)
    path.write_bytes(path.read_bytes()[:-1] + b"\0")
    assert not kblabs.valid(path, kblabs.export_url(kblabs.query(1850, 7)))
    with pytest.raises(ValueError):
        kblabs.verify(tmp_path)
    assert kblabs.fetch(client, tmp_path) == 1  # the damaged month comes again


def test_a_short_month_is_refused(tmp_path):
    kb = FakeKB()
    client = kblabs.Client(kb, sleep=lambda s: None)
    kblabs.plan(client, [1850], tmp_path)
    kb.docs[3] = kb.docs[3][:1]
    hits = kb.__call__

    def lying(url, timeout):
        q = parse_qs(urlparse(url).query)["query"][0]
        if "/hits?" in url and q == kblabs.query(1850, 3):
            return Response(b'{"public": 2}')
        return hits(url, timeout)

    client.opener = lying
    with pytest.raises(ValueError, match="1850-03"):
        kblabs.fetch(client, tmp_path, [(1850, 3)])
    assert not kblabs.target(tmp_path, 1850, 3).exists()


def test_queries_cover_the_year_in_utc():
    assert kblabs.span(1850, 12) == (
        "timestamp:[1850-12-01T00:00:00Z TO 1851-01-01T00:00:00Z}")
    assert kblabs.query(1850, 2).startswith("py:1850 AND timestamp:[1850-02-01")


def test_registry_covers_every_raw_original_and_direct_fetch_checks_sha(tmp_path):
    import hashlib
    import io

    from gammeldansk.corpus.sources import registry

    reg = registry.load()
    assert len(reg) == 91 and reg["raw/kb-v1/adl.zip"]["kind"] == "direct"
    assert reg["raw/kb-v1/eno.csv.zst"]["kind"] == "recompressed"
    with pytest.raises(ValueError, match="assembled"):
        registry.fetch("raw/debates07/19051F-joined.zip.zst", tmp_path / "x")

    class Body(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    with pytest.raises(ValueError, match="changed"):
        registry.fetch("raw/books/pelle-1.txt", tmp_path / "p.txt",
                       opener=lambda url: Body(b"not the book"))
    assert not (tmp_path / "p.txt").exists()
    out = registry.fetch("raw/kb-v1/eno.csv.zst", tmp_path / "e.zst",
                         opener=lambda url: Body(b"text,date\n"))
    body = (tmp_path / "e.zst").read_bytes()
    assert out["sha256"] == hashlib.sha256(body).hexdigest()
