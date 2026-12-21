"""DocFeed for the batch plan: genre groups from a TextSource, tokenized.

A genre's group index runs over its shards' row groups in config order.
Each work becomes one document: its passages joined by blank lines.
Reads run ahead in a small thread pool when the plan hints at them.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from ..core.config import GenreSpec
from .port import TextSource, Tokenizer


def works(rows: list[tuple[str, str]]) -> list[str]:
    docs: list[list[str]] = []
    previous = None
    for work, text in rows:
        if work != previous:
            docs.append([])
            previous = work
        docs[-1].append(text)
    return ["\n\n".join(d) for d in docs]


def groups(source: TextSource, entries: tuple[str, ...]) -> list[tuple[str, int]]:
    """(shard, group) pairs for "shard" (every group) or "shard#group" entries."""
    out = []
    for entry in entries:
        shard, _, group = entry.partition("#")
        count = source.group_count(shard)
        if not group:
            out.extend((shard, i) for i in range(count))
        elif 0 <= int(group) < count:
            out.append((shard, int(group)))
        else:
            raise ValueError(f"No group {group} in {shard}")
    return out


class GenreFeed:
    def __init__(self, source: TextSource, tokenizer: Tokenizer,
                 genres: tuple[GenreSpec, ...], split: str = "train",
                 workers: int = 4):
        if split == "test":
            raise ValueError("The test split is sealed")
        self.source, self.tokenizer, self.split = source, tokenizer, split
        self.index: dict[str, list[tuple[str, int]]] = {
            g.name: groups(source, g.train or g.shards) for g in genres
        }
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="feed")
        self.pending: dict[tuple[str, int], Future] = {}
        self.lock = threading.Lock()
        self.reads = 0

    def group_count(self, genre: str) -> int:
        return len(self.index[genre])

    def _load(self, genre: str, group: int) -> list[np.ndarray]:
        shard, g = self.index[genre][group]
        texts = works(self.source.read(shard, g, self.split))
        self.reads += 1
        if not texts:
            return []
        return [np.asarray(ids, np.int32) for ids in self.tokenizer.encode_batch(texts)]

    def prefetch(self, genre: str, group: int) -> None:
        with self.lock:
            key = (genre, group)
            if key not in self.pending:
                self.pending[key] = self.pool.submit(self._load, genre, group)

    def documents(self, genre: str, group: int) -> list[np.ndarray]:
        with self.lock:
            future = self.pending.pop((genre, group), None)
        if future is None:
            return self._load(genre, group)
        return future.result()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
