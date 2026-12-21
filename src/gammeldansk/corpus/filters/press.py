"""The press criteria: newspaper OCR rows to passages, or a reason to reject.

Ported from homerepo releases/v0.6/code/v06_press.py and v06_early.py.
These rules built the newspaper shards in the published dataset
(`6/press`, `6/early`, `8/press`, `9/older`). Behaviour is unchanged, so
the same input gives the same passages, IDs and text.

Per row (one KB segment):
- the date must parse, fall in the file's year and match the issue name;
- issues whose hash falls in the reserved slice are left out;
- the record must be a page segment with a numeric page;
- at least 50 words.

Each row is cut into passages of 90 to 150 words, preferring sentence
ends, with a tail of at least 50. A passage is rejected for the first
failing check in `reject`: lexicon coverage overall and per 25 words,
Danish function words, symbols, mixed case, repetition and modern
markers (URLs, odd glyphs, years after 1946).

The lexicon is the word forms of 19 Archive for Danish Literature (ADL)
volumes, chosen for v0.4. It never learns from OCR.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

TEI = "{http://www.tei-c.org/ns/1.0}"
ADL_SHA256 = "9b3f56fc661047d6eca5b9ae592dc5228bace3d5fb78c85d690e2974a1fa4b8a"
# The 19 ADL development volumes listed in v0.4 (all printed by 1939).
LEXICON_VOLUMES = (
    "hjort_13", "gjellerup03", "gjellerup01", "jacobjf_01", "michs_09", "hjort_03",
    "skjold_04", "gjellerup02", "michs_08", "hjort_06", "hjort_12", "hjort_07",
    "brandesed_05", "rode_05", "brandesed_06", "larsenk_03", "rode_09",
    "larsenk_04", "rode_12",
)
SEGMENT = re.compile(r"doms_newspaperCollection:uuid:([0-9a-f-]{36})-segment_\d+")
PAGE = "https://www2.statsbiblioteket.dk/mediestream/avis/record/doms_aviser_page:uuid:"
MARKER = re.compile(
    r"https?://|www\.|[<>@{}\ufffd]|\b(?:194[7-9]|19[5-9][0-9]|20[0-9]{2})\b", re.I)
FUNCTION = set("""
og at af paa er den som det der til med for var jeg han en de fra ikke har blev saa vil
sig men eller have efter skal havde ere da nu vi ham hende os du dog hvis hun disse
maa kun mere over deres denne dem samme naar sin hans hvad kan være et
""".split())
PUNCT = """.,!?;:«»„“”’-()[]*"'"""
# The shortest release row (`stage.enrich`), used when the criteria are off.
MIN_WORDS = 20
KB_CSV_HEADER = ["recordID", "sort_year_asc", "editionId", "newspaper_page",
                 "fulltext_org"]


def lexicon(adl_zip: Path, check: bool = True) -> frozenset[str]:
    """Word forms of the 19 ADL volumes, lower case and capitalised."""
    if check:
        from ..manifest import sha256_file

        if sha256_file(adl_zip) != ADL_SHA256:
            raise ValueError("Unexpected adl.zip")
    forms = FUNCTION | {"i"}
    with ZipFile(adl_zip) as adl:
        for key in LEXICON_VOLUMES:
            root = ET.fromstring(adl.read(f"mekuni_adl_dataset/{key}.xml"))
            (body,) = root.iter(TEI + "body")
            for p in body.iter(TEI + "p"):
                for line in p.iter(TEI + "lb"):
                    line.text = " "
                forms.update(re.findall("[a-zæøå]{2,}", "".join(p.itertext()).lower()))
    return frozenset(forms | {s.capitalize() for s in forms})


def reserved(issue: str, salt: str = "v0.6:press") -> bool:
    """About 5 % of issues (first hash byte below 13) are held back."""
    return sha256(f"{salt}:{issue}".encode()).digest()[0] < 13


def valid_date(year: int, timestamp: str, issue: str) -> bool:
    try:
        date = datetime.fromisoformat(timestamp).date()
    except ValueError:
        return False
    return (date.year == year and date.isoformat() == timestamp[:10]
            and issue.split()[1:2] == [timestamp[:10]])


def passages(words: list[str]) -> Iterator[tuple[int, list[str]]]:
    """Zero-based slices. Prefer punctuation, leaving at least 50 words in the tail."""
    start = 0
    while len(words) - start > 200:
        end = next((pos for pos in range(start + 150, start + 89, -1)
                    if words[pos - 1].endswith((".", "!", "?"))), start + 150)
        yield start, words[start:end]
        start = end
    yield start, words[start:]


def reject(words: list[str], known) -> str | None:
    """The first failing check for a passage, or None to keep it."""
    n = len(words)
    tokens = [w.strip(PUNCT) for w in words]
    hits = [t in known for t in tokens]
    if hits.count(True) * 100 < n * 76:
        return "coverage"
    # Check local damage even within otherwise well-recognised blocks.
    for i in range(0, n, 25):
        start = min(i, n - 25)
        part = hits[start:start + 25]
        if part.count(True) < 13:
            return "local_coverage"
    markers = [t.lower() for t in tokens if len(t) <= 5 and t.lower() in FUNCTION]
    if 100 * len(markers) < n * 15 or len(set(markers)) < 6:
        return "language"
    if 100 * sum(not t.isalpha() for t in tokens) > n * 8:
        return "symbols"
    # Mixed case inside words is a common OCR artefact in these scans.
    if 100 * sum(not t[1:].islower() for t in tokens
                 if len(t) > 1 and t.isalpha()) > n * 2:
        return "case"
    if len(set(tokens)) * 100 < n * 45:
        return "repetition"
    if MARKER.search(" ".join(words)):
        return "marker"
    return None


def select_row(source: str, year: int, number: int, record: str, day: str,
               issue: str, page: str, text: str, known, stats: Counter,
               line_label: str = "CSV line") -> Iterator[dict]:
    """Passages from one KB segment. `text` uses \\n for line breaks.

    With `known=None` the press criteria are off (the v0.15 rule): every
    dated, unreserved segment of at least `MIN_WORDS` words is cut into
    passages and kept, grouped or not.
    """
    words = text.replace(r"\n", " ").split()
    size = len(words)
    stats["raw_words"] += size
    stats["raw_rows"] += 1
    match = SEGMENT.fullmatch(record)
    if not valid_date(year, day, issue):
        stats["bad_date_words"] += size
    elif reserved(issue):
        stats["reserved_words"] += size
    elif known is not None and (not match or not page.isdecimal()):
        stats["ungrouped_words"] += size
    elif size < (50 if known is not None else MIN_WORDS):
        stats["short_words"] += size
    else:
        for start, section in passages(words):
            reason = reject(section, known) if known is not None else None
            stats[(reason or "candidate") + "_words"] += len(section)
            if reason:
                continue
            stats["candidate_passages"] += 1
            yield {
                "id": f"{source}:{year}:{number}:{start + 1}",
                "work_id": f"{source}:{issue}", "title": issue, "year": year,
                "text": " ".join(section),
                "locator": (f"{year} {line_label} {number}, {record}, page {page}, "
                            f"fulltext_org words {start + 1}-{start + len(section)}, "
                            f"{PAGE}{match[1] if match else ''}"),
            }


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


def select_kb_csv(path: Path, year: int, known, stats: Counter,
                  source: str = "early") -> Iterator[dict]:
    """The v0.6 `early` selection for one kb-v1 newspaper year file."""
    limit = csv.field_size_limit(50_000_000)
    try:
        for number, line in kb_csv_lines(path):
            parsed = parse_line(line, stats)
            if parsed:
                yield from select_row(source, year, number, *parsed, known, stats)
    finally:
        csv.field_size_limit(limit)


def kblabs_text(fulltext: str | None) -> str:
    """KB Labs fulltext_org in the kb-v1 convention: \\ doubled, newline as \\n."""
    return (fulltext or "").replace("\\", "\\\\").replace("\n", r"\n")


def select_kblabs(docs: Iterable[dict], year: int, known, stats: Counter,
                  source: str, skip=None) -> Iterator[dict]:
    """The same criteria over KB Labs export records (one JSON object each).

    IDs use the record's position in its month file, so they are stable
    for a pinned export. `docs` yields (number, doc) pairs. `skip(doc)`
    may return a reason to leave a whole record out (see `overlap`); its
    words count as `<reason>_words`.
    """
    for number, doc in docs:
        reason = skip(doc) if skip else None
        if reason:
            size = len(kblabs_text(doc.get("fulltext_org")).replace(r"\n", " ").split())
            stats["raw_words"] += size
            stats["raw_rows"] += 1
            stats[reason + "_words"] += size
            continue
        yield from select_row(
            source, year, number, doc["recordID"], doc.get("timestamp", ""),
            doc.get("editionId", ""), str(doc.get("newspaper_page", "")),
            kblabs_text(doc.get("fulltext_org")), known, stats,
            line_label="record")

