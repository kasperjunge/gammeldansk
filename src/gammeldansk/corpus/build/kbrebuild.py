"""The rebuilt newspaper layer: one Parquet row per KB Labs record.

Ported from homerepo quality/raw_press_rebuild.py. The kb-v1 newspaper
files (1850-1877) and the pre-1850 archive keep only the first text block
of many segments. The KB Labs export has the full `fulltext_org`. This
step writes each month of the export as `<year>/<year>-<mm>.parquet`.

- `text` is `fulltext_org` in the raw corpus convention: a backslash
  becomes two and a line break the two characters \\n. So `sha256`
  compares directly with kb-v1 rows. `kb_sha256` hashes the text exactly
  as KB gives it, and `kb_text()` undoes the convention.
- `kbv1_relation` says how the record relates to the kb-v1 row with the
  same recordID: `identical`, `first_block` (kb-v1 has only the first
  block), `other`, or `no_kbv1`. `kbv1_row` is that row's CSV line.

Left out from the homerepo version: the links to the long layers (files
77, 80, 81) and the per-year study tables, which needed the study-only
binary register.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..sources import kblabs
from .tabular import newspaper_field

RECORD = re.compile(
    r"doms_newspaperCollection:uuid:([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
    r"-(?:segment_([0-9]+)|_nogroup_)")
STRINGS = [f for f in kblabs.FIELDS if f not in ("pwa", "cer", "fulltext_org")]
SCHEMA = pa.schema([
    ("recordID", pa.string()),
    ("page_uuid", pa.string()),
    ("segment", pa.int64()),
    ("date", pa.string()),
    *((f, pa.string()) for f in STRINGS if f != "recordID"),
    ("pwa", pa.float64()),
    ("cer", pa.float64()),
    ("text", pa.string()),
    ("sha256", pa.binary(32)),
    ("kb_sha256", pa.binary(32)),
    ("fields", pa.int64()),
    ("kb_fields", pa.int64()),
    ("blocks", pa.int64()),
    ("kbv1_relation", pa.string()),
    ("kbv1_row", pa.uint32()),
])
ORDER = ("identical", "first_block", "other")
KB_CSV_HEADER = ["recordID", "sort_year_asc", "editionId", "newspaper_page",
                 "fulltext_org"]
LEVEL = 9
GROUP = 50_000
SEP = r"\n"
# Matches the published layer's columns up to `blocks`.
SHARED = [f.name for f in SCHEMA][:SCHEMA.get_field_index("blocks") + 1]


def convention(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\n", SEP)


def kb_text(text: str) -> str:
    """Undo the raw corpus convention: \\\\ is a backslash, \\n a line break."""
    return re.sub(r"\\(.)", lambda m: "\n" if m[1] == "n" else m[1], text, flags=re.S)


def digest(s: str) -> bytes:
    return sha256(s.encode()).digest()


def variants(s: str) -> dict[bytes, str]:
    """SHA-256 of the full text and of its first block, escaped or not."""
    first = s.partition("\n")[0]
    found: dict[bytes, str] = {}
    for label, part in (("identical", s), ("first_block", first)):
        for esc in (True, False):
            text = part.replace("\\", "\\\\") if esc else part
            found.setdefault(digest(text.replace("\n", SEP)), label)
    return found


def parse_line(line: str, stats: Counter) -> tuple[str, ...] | None:
    """One kb-v1 CSV line; retry once with \\" read as an escaped quote."""
    for attempt in range(2):
        try:
            fields = next(csv.reader([line], strict=True))
            record, day, issue, page, text = fields
            if not record.startswith("doms_newspaperCollection:uuid:"):
                break
            if attempt:
                stats["escaped_rows"] += 1
            return record, day, issue, page, text
        except (csv.Error, ValueError, StopIteration):
            if attempt or r'\"' not in line:
                break
            line = line.replace(r'\"', '""')
    stats["unreadable_lines"] += 1
    return None


def kb_csv_lines(path: Path) -> Iterator[tuple[int, str]]:
    """Numbered lines of a kb-v1 newspaper CSV, read as v0.6 read them.

    Text mode with newline="" splits on \\r too, and numbering starts at 2
    (the header is line 1). Both matter for reproducing IDs.
    """
    import zstandard

    with zstandard.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        if next(csv.reader([next(stream)])) != KB_CSV_HEADER:
            raise ValueError(f"Unexpected header in {Path(path).name}")
        yield from enumerate(stream, 2)


def kbv1_links(path: Path) -> dict[str, list[tuple[int, bytes]]]:
    """recordID to (CSV line, SHA-256 of the stored text) for a kb-v1 year file."""
    out: dict[str, list[tuple[int, bytes]]] = defaultdict(list)
    stats: Counter = Counter()
    limit = csv.field_size_limit(50_000_000)
    try:
        for number, line in kb_csv_lines(path):
            parsed = parse_line(line, stats)
            if parsed:
                out[parsed[0]].append((number, digest(parsed[4])))
            elif line.startswith('"doms_newspaperCollection:uuid:'):
                # Malformed quoting: frame the text field as the raw corpus does.
                record = line[1:].split('"', 1)[0]
                _, text = newspaper_field(line.rstrip("\r\n"))
                out[record].append((number, digest(text)))
    finally:
        csv.field_size_limit(limit)
    return out


def month_table(docs: Iterable[tuple[int, dict]], year: int, month: int,
                links: dict | None, stats: Counter) -> pa.Table:
    out: dict[str, list] = defaultdict(list)
    seen = set()
    for _, doc in docs:
        if not set(doc) <= set(kblabs.FIELDS):
            raise ValueError("Unknown field in KB Labs record")
        hit = RECORD.fullmatch(doc["recordID"])
        if hit is None or doc["pageUUID"] != "doms_aviser_page:uuid:" + hit[1]:
            raise ValueError("Unexpected recordID or pageUUID")
        if not doc["timestamp"].startswith(f"{year}-{month:02}-"):
            raise ValueError("Record outside its month")
        if doc["recordID"] in seen:
            raise ValueError("Repeated recordID")
        seen.add(doc["recordID"])
        raw = doc.get("fulltext_org")
        s = raw or ""
        text = convention(s)
        out["recordID"].append(doc["recordID"])
        out["page_uuid"].append(hit[1])
        out["segment"].append(int(hit[2]) if hit[2] is not None else None)
        out["date"].append(doc["timestamp"][:10])
        for f in STRINGS:
            if f == "recordID":
                continue
            out[f].append(doc.get(f))
        out["pwa"].append(doc.get("pwa"))
        out["cer"].append(doc.get("cer"))
        out["text"].append(None if raw is None else text)
        out["sha256"].append(digest(text))
        out["kb_sha256"].append(digest(s))
        out["fields"].append(len(text.split()))
        out["kb_fields"].append(len(s.split()))
        out["blocks"].append(s.count("\n") + 1 if s else 0)
        relation, row = "no_kbv1", None
        if links is not None:
            found = variants(s)
            linked = links.get(doc["recordID"], ())
            if linked:
                labels = [(ORDER.index(found.get(h, "other")), n) for n, h in linked]
                best, row = min(labels)
                relation = ORDER[best]
        out["kbv1_relation"].append(relation)
        out["kbv1_row"].append(row)
        stats["records"] += 1
        stats[f"kbv1_{relation}"] += 1
        stats["records_without_text"] += raw is None
    return pa.table(dict(out), schema=SCHEMA)


def build_month(src: Path, year: int, month: int, out: Path,
                links: dict | None, stats: Counter) -> Path:
    path = kblabs.target(src, year, month)
    if not kblabs.valid(path, kblabs.export_url(kblabs.query(year, month))):
        raise ValueError(f"{path.name}: no valid receipt")
    table = month_table(kblabs.read_month(path), year, month, links, stats)
    receipt = kblabs.receipt_of(path)
    if len(table) != json.loads(receipt.read_bytes())["records"]:
        raise ValueError(f"{path.name}: record count differs from the receipt")
    dest = Path(out) / f"{year}" / f"{year}-{month:02}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dest, compression="zstd", compression_level=LEVEL,
                   row_group_size=GROUP, write_statistics=False)
    return dest


def check(path: Path) -> int:
    """Deep check of one month file: text, sha256 and kb_sha256 agree."""
    t = pq.read_table(path, columns=["text", "sha256", "kb_sha256"])
    for text, s, k in zip(*(t[n].to_pylist() for n in t.column_names), strict=True):
        body = text or ""
        if digest(body) != s or digest(kb_text(body)) != k:
            raise ValueError(f"{Path(path).name}: convention broken")
    return len(t)
