"""Batch plan: genre lanes, window packing and shuffling.

Everything is driven by NumPy PCG64 streams, so the data order depends
only on the config and the cursor, never on the backend or hardware.

- Genres follow a fixed cycle of slots (for example 9/5/3/2/1 out of 20),
  shuffled per cycle.
- Each genre reads from several lanes at once. Lane k visits positions
  k, k + lanes, ... of the genre's group order, so a long work or one
  shard cannot dominate a stretch of training.
- A group's documents are packed in blocks: documents joined with EOS,
  cut into windows of context + 1 tokens, then shuffled within the block.
- Rows are emitted in buffers. Inside a buffer, rows of the same genre
  swap places (the genre schedule stays). This RNG is stateful and its
  state goes in the checkpoint with the cursor.

The plan never reads data itself. It asks a DocFeed for a group's
tokenized documents.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

EOS = 0
_CYCLE, _GROUPS, _WINDOWS, _BUFFER = 1, 2, 3, 4


class DocFeed(Protocol):
    """Tokenized documents of one genre, addressed by group index."""

    def group_count(self, genre: str) -> int: ...

    def documents(self, genre: str, group: int) -> list[np.ndarray]: ...

    def prefetch(self, genre: str, group: int) -> None: ...


def keyed_rng(seed: int, *key: int) -> np.random.Generator:
    """A PCG64 stream derived from the run seed and a structural key."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, *key])))


def pack(docs: list[np.ndarray], length: int) -> np.ndarray:
    """Join documents with EOS and cut windows of length + 1 tokens.

    Consecutive windows share one token: the last target of a window is the
    first input of the next. The trailing partial window is dropped.
    """
    if not docs:
        return np.empty((0, length + 1), np.int32)
    parts = []
    for d in docs:
        parts.append(np.asarray(d, np.int32))
        parts.append(np.array([EOS], np.int32))
    ids = np.concatenate(parts)
    n = (len(ids) - 1) // length
    if n <= 0:
        return np.empty((0, length + 1), np.int32)
    view = np.lib.stride_tricks.sliding_window_view(ids, length + 1)[::length][:n]
    return np.ascontiguousarray(view)


@dataclass(frozen=True)
class PlanSpec:
    genres: tuple[tuple[str, int], ...]
    context: int
    lanes: int
    docs_per_block: int
    shuffle_block: int
    passes: int
    seed: int

    @property
    def signature(self) -> list[Any]:
        return [list(map(list, self.genres)), self.context, self.lanes,
                self.docs_per_block, self.shuffle_block, self.passes, self.seed]


class _Lane:
    """One reader inside a genre. Holds at most one group's documents."""

    def __init__(self, cursor: list[int]):
        self.pos, self.block, self.offset = cursor
        self.docs: list[np.ndarray] | None = None
        self.windows: np.ndarray | None = None
        self.done = False

    def cursor(self) -> list[int]:
        return [self.pos, self.block, self.offset]


class BatchPlan:
    def __init__(self, spec: PlanSpec, feed: DocFeed, state: dict | None = None):
        if spec.shuffle_block < 1 or spec.context < 1 or spec.lanes < 1:
            raise ValueError("Expected positive context, lanes and shuffle block")
        self.spec = spec
        self.feed = feed
        self.names = [g for g, _ in spec.genres]
        self.slots = np.array(
            [i for i, (_, w) in enumerate(spec.genres) for _ in range(w)], np.int64
        )
        self.groups = {g: feed.group_count(g) for g in self.names}
        self.lane_count = {g: min(spec.lanes, n) for g, n in self.groups.items()}
        self._orders: dict[tuple[str, int], np.ndarray] = {}
        self._cycles: dict[int, np.ndarray] = {}
        if state is None:
            snapshot = {
                "turn": 0,
                "picks": dict.fromkeys(self.names, 0),
                "lanes": {g: [[k, 0, 0] for k in range(n)]
                          for g, n in self.lane_count.items()},
                "rng": np.random.PCG64(
                    np.random.SeedSequence([spec.seed, _BUFFER])
                ).state,
                "seen": dict.fromkeys(self.names, 0),
            }
            index = 0
        else:
            if state["signature"] != spec.signature:
                raise ValueError("Batch plan cursor belongs to a different recipe")
            snapshot, index = copy.deepcopy(state["snapshot"]), state["index"]
        self._restore(snapshot)
        self.buffer: np.ndarray | None = None
        self.labels: np.ndarray | None = None
        self.row_passes: np.ndarray | None = None
        self.last_passes = np.empty(0, np.int64)
        self.index = index
        if index:
            self._fill()

    # Structural orders, derived from the seed. No state needed.

    def _group_order(self, genre: str, p: int) -> np.ndarray:
        key = (genre, p)
        if key not in self._orders:
            gi = self.names.index(genre)
            self._orders[key] = keyed_rng(self.spec.seed, _GROUPS, gi, p).permutation(
                self.groups[genre]
            )
        return self._orders[key]

    def _cycle(self, n: int) -> np.ndarray:
        if n not in self._cycles:
            self._cycles = {n: keyed_rng(self.spec.seed, _CYCLE, n).permutation(
                self.slots)}
        return self._cycles[n]

    def group_at(self, genre: str, pos: int) -> int:
        n = self.groups[genre]
        return int(self._group_order(genre, pos // n)[pos % n])

    # State

    def _restore(self, s: dict) -> None:
        self.turn = s["turn"]
        self.picks = dict(s["picks"])
        self.lanes = {g: [_Lane(list(c)) for c in v] for g, v in s["lanes"].items()}
        self.rng = np.random.Generator(np.random.PCG64())
        self.rng.bit_generator.state = copy.deepcopy(s["rng"])
        self.seen = dict(s["seen"])

    def _snapshot(self) -> dict:
        return {
            "turn": self.turn,
            "picks": dict(self.picks),
            "lanes": {g: [lane.cursor() for lane in v] for g, v in self.lanes.items()},
            "rng": copy.deepcopy(self.rng.bit_generator.state),
            "seen": dict(self.seen),
        }

    def state_dict(self) -> dict:
        """The cursor: the snapshot that rebuilds the current buffer, and the
        index of the next unconsumed row in it."""
        if self.buffer is None:
            return {"signature": self.spec.signature, "snapshot": self._snapshot(),
                    "index": 0}
        return {"signature": self.spec.signature,
                "snapshot": copy.deepcopy(self._start), "index": self.index}

    def coverage(self) -> dict[str, dict[str, int]]:
        """Rows consumed and the current pass, per genre."""
        seen = dict(self._start["seen"]) if self.buffer is not None else dict(self.seen)
        if self.buffer is not None:
            for i in self.labels[: self.index]:
                seen[self.names[i]] += 1
        out = {}
        for g in self.names:
            lanes = self.lanes[g]
            far = max(lane.pos for lane in lanes)
            out[g] = {"rows": seen[g], "pass": far // self.groups[g] + 1}
        return out

    # Reading

    def _load_windows(self, genre: str, lane: _Lane) -> bool:
        """Point the lane at a nonempty block at or after its cursor."""
        n = self.groups[genre]
        total = n * self.spec.passes
        step = self.lane_count[genre]
        while lane.pos < total:
            if lane.docs is None:
                lane.docs = self.feed.documents(genre, self.group_at(genre, lane.pos))
                if lane.pos + step < total:
                    self.feed.prefetch(genre, self.group_at(genre, lane.pos + step))
            dpb = self.spec.docs_per_block
            while lane.block * dpb < len(lane.docs):
                docs = lane.docs[lane.block * dpb : (lane.block + 1) * dpb]
                windows = pack(docs, self.spec.context)
                if lane.offset < len(windows):
                    gi = self.names.index(genre)
                    order = keyed_rng(
                        self.spec.seed, _WINDOWS, gi, lane.pos, lane.block
                    ).permutation(len(windows))
                    lane.windows = windows[order]
                    return True
                lane.block += 1
                lane.offset = 0
            lane.pos += step
            lane.block = lane.offset = 0
            lane.docs = None
        lane.done = True
        return False

    def _next_row(self) -> tuple[np.ndarray, int, int]:
        while True:
            if all(lane.done for v in self.lanes.values() for lane in v):
                raise StopIteration("Every genre ran out of data")
            cycle = len(self.slots)
            gi = int(self._cycle(self.turn // cycle)[self.turn % cycle])
            self.turn += 1
            genre = self.names[gi]
            lanes = self.lanes[genre]
            for _ in range(len(lanes)):
                lane = lanes[self.picks[genre] % len(lanes)]
                self.picks[genre] += 1
                if lane.done:
                    continue
                if lane.windows is None and not self._load_windows(genre, lane):
                    continue
                row = lane.windows[lane.offset]
                pass_ = lane.pos // self.groups[genre] + 1
                lane.offset += 1
                if lane.offset >= len(lane.windows):
                    lane.windows = None
                    lane.block += 1
                    lane.offset = 0
                return row, gi, pass_

    def _start_prefetch(self) -> None:
        for g, lanes in self.lanes.items():
            for lane in lanes:
                if lane.docs is None and lane.pos < self.groups[g] * self.spec.passes:
                    self.feed.prefetch(g, self.group_at(g, lane.pos))

    def _fill(self) -> None:
        """Build the buffer from the restored snapshot, then skip to index."""
        self._start = self._snapshot()
        self._start_prefetch()
        size = self.spec.shuffle_block
        rows = np.empty((size, self.spec.context + 1), np.int32)
        labels = np.empty(size, np.int64)
        passes = np.empty(size, np.int64)
        count = 0
        try:
            for count in range(size):
                rows[count], labels[count], passes[count] = self._next_row()
            count = size
        except StopIteration:
            if count == 0:
                raise
        rows, labels, passes = rows[:count], labels[:count], passes[:count]
        index = np.arange(count)
        for gi in np.unique(labels):
            slots = np.flatnonzero(labels == gi)
            index[slots] = self.rng.permutation(slots)
        for gi in labels:
            self.seen[self.names[gi]] += 1
        self.buffer, self.labels, self.row_passes = rows[index], labels, passes[index]
        # Rows keep their genre slot, so labels are unchanged by the shuffle.

    def next_batch(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """n rows of context + 1 tokens, and the genre index of each row.

        last_passes then holds each row's pass over its genre, from 1.
        """
        rows, genres, passes = [], [], []
        for _ in range(n):
            if self.buffer is None or self.index >= len(self.buffer):
                self.buffer = None
                self.index = 0
                self._fill()
            rows.append(self.buffer[self.index])
            genres.append(self.labels[self.index])
            passes.append(self.row_passes[self.index])
            self.index += 1
        self.last_passes = np.asarray(passes, np.int64)
        return np.stack(rows), np.asarray(genres, np.int64)
