"""TextSource port: documents from a pinned dataset revision.

Adapters: data.hf_parquet. A source addresses data as (shard, row group)
and returns the rows of one split that pass the row gate, as
(work_id, text) pairs in file order. It never returns another split.
"""

from __future__ import annotations

from typing import Protocol


class TextSource(Protocol):
    revision: str

    def group_count(self, shard: str) -> int: ...

    def read(self, shard: str, group: int, split: str) -> list[tuple[str, str]]: ...


class Tokenizer(Protocol):
    sha256: str
    eos_id: int

    def encode_batch(self, texts: list[str]) -> list[list[int]]: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...
