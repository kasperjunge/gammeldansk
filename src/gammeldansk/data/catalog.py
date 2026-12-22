"""Dataset definition for a pinned revision: shards, splits and the row gate.

Ported from the homerepo gd350 stream. The split is by work, never by
row, page or file. The test split is sealed: nothing here reads it unless
asked for "test" explicitly, and the training code never does.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache

# Physical Parquet row groups per shard at the v0.14 revision. No listing.
V015_EARLY, V015_OLDER = 2443, 474  # row groups of releases/v0.15
V014_GROUPS = {
    "6/eno": 283, "8/press": 152, "6/press": 127, "6/early": 101, "9/older": 6,
    "10/briefs": 17, "10/sections": 3, "6/memo": 34, "6/dod": 37, "9/books": 17,
    "7/adl": 2, "7/gutenberg": 1, "12/books": 1, "14/prose": 1, "7/jensen": 1,
    "13/encyclopedia": 14, "8/journals": 12, "8/debates": 5, "11/parliament": 5,
    "12/parliament": 5, "14/chamber": 3, "7/debates": 2, "14/biography": 2,
    "13/technical": 1, "13/statistics": 1, "7/statistics": 1, "13/journals": 1,
    "7/letters": 1, "6/baseline": 19, "7/journals": 4, "11/science": 3,
}
# v0.15 (no filters, docs/corpus/minimal-filtering.md): 15/early and
# 15/older replace 6/early and 9/older; every other shard is as in v0.14.
V015_GROUPS = {**{k: v for k, v in V014_GROUPS.items()
                  if k not in ("6/early", "9/older")},
               "15/early": V015_EARLY, "15/older": V015_OLDER}
# v0.16: v0.15 plus the Danish NCC books (docs/corpus/v016.md).
V016_GROUPS = {**V015_GROUPS, "16/ncc": 45}
CATALOGS = {"v014": V014_GROUPS, "v015": V015_GROUPS, "v016": V016_GROUPS}
# Whether `keep` applies the row gate. v0.15 drops it; v0.14 keeps it so
# earlier runs reproduce.
GATED = {"v014": True, "v015": False, "v016": False}
COLUMNS = ["work_id", "year", "edition_year", "text"]
SPLITS = ("train", "val", "test")


def shard_path(shard: str) -> str:
    return f"releases/v0.{shard}.parquet"


@lru_cache(maxsize=65536)
def split_of(work: str) -> str:
    """Train, val or test for a work ID. Same rule as the gd350 stream."""
    if work == "debates:19051F":
        return "val"
    if work == "debates:19251F":
        return "test"
    source = work.partition(":")[0]
    if source in ("debates", "parliament", "chamber", "encyclopedia", "biography",
                  "letters", "prose", "jensen"):
        return "train"
    cutoff = 500
    if source in ("dod", "memo"):
        cutoff = 150
    elif source in ("eno", "press", "early", "older", "briefs", "sections"):
        cutoff = 200
    digest = hashlib.sha256(("gd350-21:" + work).encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10000
    return "val" if bucket < cutoff else "test" if bucket >= 10000 - cutoff else "train"


_JUNK = re.compile(r"[\ufffd\x00]|\S{100}|(\S)\1{9}|(?:\b[^\W\d_]\s+){7}")


def keep(row: dict, split: str, gate: bool = True) -> bool:
    """The split, then the row gate shared by tokenizer and model training.
    With `gate=False` (catalog v015) only the split decides."""
    work = row["work_id"]
    if not work or split_of(work) != split:
        return False
    if not gate:
        return True
    if not all(1500 <= (row[k] or 0) <= 1946 for k in ("year", "edition_year")):
        return False
    text = row["text"]
    if not text or _JUNK.search(text):
        return False
    words = text.split()
    return len(words) >= 12 and len(set(words)) >= len(words) * 0.2
