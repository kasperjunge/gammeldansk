"""Validation panel: the first windows of the gd350 validation stream.

This reproduces the homerepo gd350 stream for the val split exactly, so
the panel matches its receipts: the first 64 windows of 1,024 targets
hash to the recorded prefix SHA-256. The in-loop check uses the first
`val_windows` windows. The test split is sealed and refused here.
"""

from __future__ import annotations

import hashlib
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..core.config import DataConfig
from .port import Tokenizer

LENGTH = 1024
PREFIX = 64
# (revision, tokenizer file SHA-256) -> SHA-256 of the first 64 val windows.
RECEIPTS = {
    ("879989feed47a83b63a0f05f6df15707b6d4e58d",
     "1906dfb13eb18d7b65a2a9c9fc1391ebaf2b6e4f7a1a2c91c9eb6be329017573"):
        "fd98e62f82224c6b12d7e653dcab9a9f5034bb036d4437f61d625341f8b53133",
}
# Populated row groups first, for a quick and mixed panel.
_FIRST = {"books": ("6/memo", 7), "nonfiction": ("8/journals", 3),
          "debates": ("7/debates", 0), "misc": ("11/science", 0)}
# Files without held-out works. Skipped, cursor positions unchanged.
_NO_HELDOUT = {"8/debates", "11/parliament", "12/parliament", "14/chamber",
               "13/encyclopedia", "14/biography", "7/letters", "7/jensen", "14/prose"}


class _ValStream:
    def __init__(self, source, tokenizer: Tokenizer, data: DataConfig):
        self.source, self.tok = source, tokenizer
        self.genres = {g.name: g.shards for g in data.genres}
        self.weights = [(g.name, g.weight) for g in data.genres]
        self.streams = {g: self._blocks(g) for g in self.genres}
        self.data: dict[str, tuple[np.ndarray, int]] = {}
        self.turn = 0

    def _plan(self, genre):
        groups = [(s, i) for s in self.genres[genre]
                  for i in range(self.source.group_count(s))]
        random.Random(f"gd350:val:{genre}:0").shuffle(groups)
        first = _FIRST.get(genre)
        if first:
            groups.remove(first)
            groups.insert(0, first)
        return groups

    def _tables(self, plan):
        yield 0, self.source.read(*plan[0], "val")
        later = [i for i in range(1, len(plan)) if plan[i][0] not in _NO_HELDOUT]
        for j in range(0, len(later), 4):
            idx = later[j : j + 4]
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(lambda i: self.source.read(*plan[i], "val"), idx))
            yield from zip(idx, rows, strict=True)

    def _windows(self, rows, seed):
        from .feed import works

        texts = works(rows)
        if not texts:
            return None
        ids = []
        for doc in self.tok.encode_batch(texts):
            ids.extend(doc)
            ids.append(0)
        n = (len(ids) - 1) // LENGTH
        if not n:
            return None
        order = list(range(n))
        random.Random(seed).shuffle(order)
        a = np.asarray(ids, np.int32)
        return np.lib.stride_tricks.sliding_window_view(a, LENGTH + 1)[::LENGTH][order]

    def _blocks(self, genre):
        for position, rows in self._tables(self._plan(genre)):
            for index in range(0, len(rows), 512):
                w = self._windows(rows[index : index + 512],
                                  f"val:{genre}:{position}:{index}")
                if w is not None:
                    yield w

    def _order(self, cycle):
        order = [g for g, w in self.weights for _ in range(w)]
        random.Random(f"gd350:mix:{cycle}").shuffle(order)
        return order

    def _refill(self, genres):
        with ThreadPoolExecutor(max_workers=len(genres)) as pool:
            got = list(pool.map(lambda g: next(self.streams[g], None), genres))
        for g, w in zip(genres, got, strict=True):
            if w is None:
                del self.streams[g]
            else:
                self.data[g] = (w, 0)

    def take(self, n):
        self._refill([g for g in self.streams if g not in self.data])
        rows, labels = [], []
        names = [g for g, _ in self.weights]
        cycle = sum(w for _, w in self.weights)
        while len(rows) < n:
            if not self.streams:
                raise StopIteration("Validation stream ran out")
            order = self._order(self.turn // cycle)
            genre = order[self.turn % cycle]
            self.turn += 1
            if genre not in self.streams:
                continue
            if genre not in self.data:
                self._refill([genre])
                if genre not in self.streams:
                    continue
            w, offset = self.data[genre]
            rows.append(w[offset])
            labels.append(names.index(genre))
            if offset + 1 == len(w):
                del self.data[genre]
            else:
                self.data[genre] = (w, offset + 1)
        return np.stack(rows), np.asarray(labels, np.uint8)


def build(source, tokenizer: Tokenizer, data: DataConfig, windows: int,
          cache_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """First `windows` val windows of 1,025 tokens, and their genre indexes."""
    count = max(windows, PREFIX)
    key = hashlib.sha256(repr((data.revision, tokenizer.sha256,
                               [(g.name, g.weight, g.shards) for g in data.genres],
                               count)).encode()).hexdigest()[:16]
    path = cache_dir / f"val-panel-{key}.npz" if cache_dir else None
    if path and path.exists():
        z = np.load(path)
        rows, labels = z["rows"], z["labels"]
    else:
        rows, labels = _ValStream(source, tokenizer, data).take(count)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, rows=rows, labels=labels)
    receipt = RECEIPTS.get((data.revision, tokenizer.sha256))
    if receipt and hashlib.sha256(rows[:PREFIX]).hexdigest() != receipt:
        raise ValueError("Validation panel prefix differs from its receipt")
    return rows[:windows], labels[:windows]


def split_context(rows: np.ndarray, labels: np.ndarray, context: int):
    """Cut 1,025-token windows into rows of context + 1, keeping every target."""
    if LENGTH % context:
        raise ValueError("Context must divide 1024")
    k = LENGTH // context
    out = np.stack([rows[:, i * context : i * context + context + 1] for i in range(k)],
                   axis=1).reshape(-1, context + 1)
    return out, np.repeat(labels, k)


def digest(rows: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rows)).hexdigest()
