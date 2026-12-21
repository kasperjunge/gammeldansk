"""The KB Labs newspaper export, one month per request, with receipts.

Ported from homerepo quality/raw_press_kbfetch.py (1850-1877) and the
`full-*` commands of raw_press_kb77.py (1666-1849). Both runs are in the
bucket under `sources/kblabs-press-<first>-<last>/`.

- plan: hits per year and month; the months must add up to the year and
  no record may fall outside its year (by `py` and by `timestamp`).
- fetch: stream each month into `<year>/<year>-<mm>.jsonl.zst` with a
  `.json` receipt (URL, hits, records, sizes, SHA-256 of both streams).
  A month with a valid receipt is skipped, so a fetch can be resumed.
- verify: re-read every file, check its receipt and that recordIDs are
  unique per year. Returns one summary row per year.

`export/fields` with `max=-1` and the month query
`py:YEAR AND timestamp:[...}` matched its hit count in every month so far.
Some KB "restricted" articles are missing from the public export.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://labs.statsbiblioteket.dk/labsapi/api/aviser/"
MONTHS = range(1, 13)
# All fields export/fields offers. KB leaves a field out when it is empty.
FIELDS = (
    "link", "recordID", "timestamp", "pwa", "cer", "fulltext_org", "pageUUID",
    "editionUUID", "titleUUID", "editionId", "familyId", "newspaper_page",
    "newspaper_edition", "lplace", "location_name", "location_coordinates",
)
LEVEL = 10
CHUNK = 1 << 20
PAUSE = 2.0
BACKOFF = (30, 120, 300)
AGENT = {"User-Agent": "gammeldansk-research-fetch/1.0"}

Opener = Callable[[str, float], object]


def default_open(url: str, timeout: float):
    return urlopen(Request(url, headers=AGENT), timeout=timeout)


def span(year: int, month: int | None = None) -> str:
    # timestamp is UTC, as in the export. iso_date puts some records from
    # 1 January on 31 December the year before, and its wildcard misses them.
    start = f"{year}-{month or 1:02}-01T00:00:00Z"
    if month in (None, 12):
        end = f"{year + 1}-01-01T00:00:00Z"
    else:
        end = f"{year}-{month + 1:02}-01T00:00:00Z"
    return f"timestamp:[{start} TO {end}}}"


def query(year: int, month: int | None = None) -> str:
    if month is None:
        return f"py:{year}"
    return f"py:{year} AND {span(year, month)}"


def export_url(q: str) -> str:
    params = [("query", q)] + [("fields", f) for f in FIELDS]
    return API + "export/fields?" + urlencode(
        params + [("format", "JSONL"), ("max", "-1")])


def target(root: Path, year: int, month: int) -> Path:
    return Path(root) / f"{year}" / f"{year}-{month:02}.jsonl.zst"


def receipt_of(path: Path) -> Path:
    return path.with_name(path.name + ".json")


class Client:
    """Polite HTTP: a pause before each call, retries on 429, 5xx and
    network errors, and a hard stop on 401 or 403."""

    def __init__(self, opener: Opener = default_open, pause: float = PAUSE,
                 backoff=BACKOFF, sleep=time.sleep):
        self.opener, self.pause = opener, pause
        self.backoff, self.sleep = backoff, sleep

    def call(self, fn, pause: float | None = None):
        for attempt in range(len(self.backoff) + 1):
            self.sleep(self.pause if pause is None else pause)
            try:
                return fn()
            except HTTPError as exc:
                if exc.code in (401, 403) or not (exc.code == 429 or exc.code >= 500):
                    raise
                err = exc
            except (URLError, TimeoutError, IncompleteRead, ConnectionError) as exc:
                err = exc
            if attempt == len(self.backoff):
                raise RuntimeError(f"Stopping after {attempt + 1} attempts: {err}")
            print(f"retry in {self.backoff[attempt]} s: {err}", flush=True)
            self.sleep(self.backoff[attempt])

    def hits(self, q: str) -> int:
        def go():
            url = API + "hits?" + urlencode({"query": q})
            with self.opener(url, 120) as r:
                return json.loads(r.read())["public"]

        return self.call(go, pause=min(self.pause, 1.0))


def plan(client: Client, years: list[int], root: Path) -> list[dict]:
    """Hits per month. Years without hits are skipped after one request."""
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    rows = []
    for year in years:
        total = client.hits(query(year))
        if not total:
            continue
        months = [client.hits(query(year, m)) for m in MONTHS]
        rest = client.hits(f"py:{year} AND -{span(year)}")
        outside = client.hits(f"{span(year)} AND -py:{year}")
        if sum(months) != total or rest or outside:
            raise ValueError(f"Months do not cover {year}")
        rows += [{"year": year, "month": m, "year_hits": total,
                  "query": query(year, m), "hits": n}
                 for m, n in zip(MONTHS, months, strict=True)]
        print(year, total, flush=True)
    stamp = {"fetched_utc": datetime.now(UTC).isoformat(), "rows": rows}
    (root / "plan.json").write_text(json.dumps(stamp, indent=1) + "\n")
    return rows


def planned(root: Path) -> dict[tuple[int, int], dict]:
    rows = json.loads((Path(root) / "plan.json").read_bytes())["rows"]
    return {(r["year"], r["month"]): r for r in rows}


def valid(path: Path, url: str) -> bool:
    from ..manifest import sha256_file

    r = receipt_of(path)
    if not (r.exists() and path.exists()):
        return False
    meta = json.loads(r.read_bytes())
    return (meta["url"] == url and meta["status"] == 200
            and meta["records"] == meta["hits"]
            and meta["compressed_bytes"] == path.stat().st_size
            and meta["compressed_sha256"] == sha256_file(path))


class _Hashing:
    """Write-through wrapper that hashes and counts compressed bytes."""

    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, b):
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)


def stream(client: Client, url: str, path: Path) -> tuple[Path, dict]:
    import zstandard

    tmp = path.with_name(path.name + ".part")
    meta: dict = {}

    def go():
        size = lines = 0
        last = b"\n"
        started = time.monotonic()
        with client.opener(url, 600) as r, tmp.open("wb") as f:
            meta["status"] = r.status
            meta["content_length"] = r.headers.get("Content-Length")
            raw = hashlib.sha256()
            out = _Hashing(f)
            with zstandard.ZstdCompressor(level=LEVEL).stream_writer(
                    out, closefd=False) as z:
                while chunk := r.read(CHUNK):
                    raw.update(chunk)
                    z.write(chunk)
                    size += len(chunk)
                    lines += chunk.count(b"\n")
                    last = chunk[-1:]
            f.flush()
            os.fsync(f.fileno())
        if meta["content_length"] is not None and int(meta["content_length"]) != size:
            raise ValueError("Content-Length")
        # KB ends the stream without a final newline.
        meta.update(records=lines + (last != b"\n"), uncompressed_bytes=size,
                    uncompressed_sha256=raw.hexdigest(), compressed_bytes=out.n,
                    compressed_sha256=out.h.hexdigest(),
                    seconds=round(time.monotonic() - started, 3))

    try:
        client.call(go)
    finally:
        if not meta.get("compressed_sha256"):
            tmp.unlink(missing_ok=True)
    return tmp, meta


def fetch(client: Client, root: Path, months: list[tuple[int, int]] | None = None,
          ) -> int:
    """Fetch planned months with hits (or the given ones). Returns the
    number fetched now."""
    plan_rows = planned(root)
    wanted = months or [k for k, r in sorted(plan_rows.items()) if r["hits"]]
    done = 0
    for year, month in wanted:
        path = target(root, year, month)
        url = export_url(query(year, month))
        if valid(path, url):
            continue
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        now = client.hits(query(year, month))
        tmp, meta = stream(client, url, path)
        meta.update(url=url, query=query(year, month),
                    fetched_utc=datetime.now(UTC).isoformat(), hits=now,
                    planned_hits=plan_rows[year, month]["hits"], zstd_level=LEVEL)
        if meta["records"] != now:
            tmp.unlink()
            receipt_of(path).with_suffix(".failed.json").write_text(
                json.dumps(meta, sort_keys=True, indent=1) + "\n")
            got = meta["records"]
            raise ValueError(f"{year}-{month:02}: {got} records, {now} hits")
        os.replace(tmp, path)
        receipt_of(path).write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")
        done += 1
        print(f"{year}-{month:02} {meta['records']} records {meta['seconds']} s",
              flush=True)
    return done


def read_month(path: Path):
    """(number, record) pairs of one month file, numbered from 1."""
    import zstandard

    with path.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as z:
        rest, number = b"", 0
        while chunk := z.read(CHUNK):
            *lines, rest = (rest + chunk).split(b"\n")
            for line in lines:
                if line.strip():
                    number += 1
                    yield number, json.loads(line)
        if rest.strip():
            yield number + 1, json.loads(rest)


def verify(root: Path) -> list[dict]:
    """Re-read every month with a receipt. One summary row per year."""
    import zstandard

    plan_rows = planned(root)
    rows = []
    for year in sorted({y for y, _ in plan_rows}):
        ids, c = set(), Counter()
        for month in MONTHS:
            path = target(root, year, month)
            if not receipt_of(path).exists():
                continue
            meta = json.loads(receipt_of(path).read_bytes())
            if meta["url"] != export_url(query(year, month)):
                raise ValueError(f"{path.name}: URL")
            comp, raw = hashlib.sha256(), hashlib.sha256()
            size, records, rest = 0, 0, b""
            comp.update(path.read_bytes())
            dctx = zstandard.ZstdDecompressor()
            with path.open("rb") as f, dctx.stream_reader(f) as z:
                while chunk := z.read(CHUNK):
                    raw.update(chunk)
                    size += len(chunk)
                    *lines, rest = (rest + chunk).split(b"\n")
                    for line in lines:
                        records += _count(line, year, month, ids, c)
            if rest:
                records += _count(rest, year, month, ids, c)
            if (comp.hexdigest() != meta["compressed_sha256"]
                    or raw.hexdigest() != meta["uncompressed_sha256"]
                    or size != meta["uncompressed_bytes"]
                    or not records == meta["records"] == meta["hits"]):
                raise ValueError(f"{path.name}: does not match its receipt")
            c["months"] += 1
            c["records"] += records
            c["compressed_bytes"] += meta["compressed_bytes"]
            c["uncompressed_bytes"] += size
        if not c["months"]:
            continue
        if len(ids) != c["records"]:
            raise ValueError(f"{year}: recordIDs are not unique")
        rows.append({"year": year, **{k: c[k] for k in (
            "months", "records", "fields", "outside", "compressed_bytes",
            "uncompressed_bytes")}})
    if not rows:
        raise ValueError("No fetched months")
    return rows


def _count(line: bytes, year: int, month: int, ids: set, c: Counter) -> int:
    if not line.strip():
        return 0
    doc = json.loads(line)
    ids.add(doc["recordID"])
    c["fields"] += len((doc.get("fulltext_org") or "").split())
    c["outside"] += not doc["timestamp"].startswith(f"{year}-{month:02}")
    return 1
