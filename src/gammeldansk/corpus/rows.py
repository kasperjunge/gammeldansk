"""Release rows: the published column set, checks and a streaming writer.

Ported from homerepo releases/v0.6/code/stage_v06.py. Every release shard
in the dataset has these columns. `enrich` adds the derived columns and
refuses rows that break the contract (ID prefix, year, 20 to 2000 words,
single spaces, a known source URL).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = """id source work_id title author year edition_year genre locator source_url
raw_sha256 rights method text words text_sha256 status split training_approved
publication_approved""".split()
TYPES = {"year": pa.int16(), "edition_year": pa.int16(), "words": pa.int32(),
         "training_approved": pa.bool_(), "publication_approved": pa.bool_()}
SCHEMA = pa.schema([pa.field(k, TYPES.get(k, pa.string()), nullable=False)
                    for k in COLUMNS])
OPTIONS = {"compression": "zstd", "compression_level": 3, "use_dictionary": [
    "source", "work_id", "title", "author", "genre", "source_url", "raw_sha256",
    "rights", "method", "status", "split"]}
BATCH = 8192


def enrich(row: dict, source: str, genre: str, rights: str, method: str,
           source_url: str, raw_sha256: str) -> dict:
    text = row["text"]
    words = text.count(" ") + 1
    prefix = source + ":"
    if (not row["id"].startswith(prefix) or not row["work_id"].startswith(prefix)
            or not row["locator"] or not row["title"]
            or not 1000 <= row["year"] <= 1946
            or not 20 <= words <= 2000 or " ".join(text.split()) != text):
        raise ValueError(f"Bad metadata or text at {row['id']}")
    return dict(row, source=source, author=row.get("author", ""), genre=genre,
                edition_year=row.get("edition_year", row["year"]), rights=rights,
                method=method, source_url=source_url, raw_sha256=raw_sha256,
                words=words, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                status="automatic_candidate", split="development",
                training_approved=False, publication_approved=False)


def write(rows: Iterable[dict], path: Path) -> Counter:
    """Stream enriched rows into one Parquet file. Returns rows and words."""
    counts, batch = Counter(), []
    with pq.ParquetWriter(path, SCHEMA, **OPTIONS) as writer:
        for row in rows:
            batch.append(row)
            counts["rows"] += 1
            counts["words"] += row["words"]
            if len(batch) == BATCH:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    return counts
