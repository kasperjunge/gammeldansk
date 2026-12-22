"""KB newspaper segments to release passages. No quality filtering.

Ported from homerepo releases/v0.6/code/v06_press.py, with the press
criteria removed (docs/corpus/minimal-filtering.md). This is the v0.15
rule. Per KB segment:

- the date must parse, fall in the year and match the issue name, since
  IDs and work IDs use it;
- issues whose hash falls in the reserved slice are left out;
- at least `MIN_WORDS` words, the shortest release row (`rows.enrich`).

Each segment is cut into passages of 90 to 150 words, preferring
sentence ends, with a tail of at least 50.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime
from hashlib import sha256

SEGMENT = re.compile(r"doms_newspaperCollection:uuid:([0-9a-f-]{36})-segment_\d+")
PAGE = "https://www2.statsbiblioteket.dk/mediestream/avis/record/doms_aviser_page:uuid:"
MIN_WORDS = 20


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


def select_row(source: str, year: int, number: int, record: str, day: str,
               issue: str, page: str, text: str, stats: Counter,
               line_label: str = "record") -> Iterator[dict]:
    """Passages from one KB segment. `text` uses \\n for line breaks."""
    words = text.replace(r"\n", " ").split()
    size = len(words)
    stats["raw_words"] += size
    stats["raw_rows"] += 1
    match = SEGMENT.fullmatch(record)
    if not valid_date(year, day, issue):
        stats["bad_date_words"] += size
    elif reserved(issue):
        stats["reserved_words"] += size
    elif size < MIN_WORDS:
        stats["short_words"] += size
    else:
        for start, section in passages(words):
            stats["candidate_words"] += len(section)
            stats["candidate_passages"] += 1
            yield {
                "id": f"{source}:{year}:{number}:{start + 1}",
                "work_id": f"{source}:{issue}", "title": issue, "year": year,
                "text": " ".join(section),
                "locator": (f"{year} {line_label} {number}, {record}, page {page}, "
                            f"fulltext_org words {start + 1}-{start + len(section)}, "
                            f"{PAGE}{match[1] if match else ''}"),
            }


def kblabs_text(fulltext: str | None) -> str:
    """KB Labs fulltext_org in the kb-v1 convention: \\ doubled, newline as \\n."""
    return (fulltext or "").replace("\\", "\\\\").replace("\n", r"\n")


def select_kblabs(docs: Iterable[dict], year: int, stats: Counter, source: str,
                  skip=None) -> Iterator[dict]:
    """Passages from KB Labs export records (one JSON object each).

    IDs use the record's position in its month file, so they are stable
    for a pinned export. `docs` yields (number, doc) pairs. `skip(doc)`
    may return a reason to leave a whole record out (see `dedup.overlap`);
    its words count as `<reason>_words`.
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
            kblabs_text(doc.get("fulltext_org")), stats)
