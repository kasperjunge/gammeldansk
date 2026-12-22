"""TextSource adapter: private HF dataset Parquet files, by range reads.

Reads one row group at a time through HfFileSystem, so nothing large
lands on disk. Errors are re-raised without their message, because hub
and transport errors can contain signed URLs.
"""

from __future__ import annotations

import time
from functools import cached_property

import pyarrow.parquet as pq

from .catalog import CATALOGS, COLUMNS, GATED, SPLITS, keep, shard_path


class HfParquetSource:
    def __init__(self, repo: str, revision: str, catalog: str = "v014",
                 attempts: int = 5):
        self.repo, self.revision, self.attempts = repo, revision, attempts
        self.groups = CATALOGS[catalog]
        self.gate = GATED[catalog]

    @cached_property
    def _fs(self):
        from huggingface_hub import HfFileSystem

        return HfFileSystem()

    def group_count(self, shard: str) -> int:
        if shard not in self.groups:
            raise ValueError(f"Unknown shard {shard}")
        return self.groups[shard]

    def read_table(self, shard: str, group: int):
        url = f"datasets/{self.repo}@{self.revision}/{shard_path(shard)}"
        for attempt in range(self.attempts):
            try:
                with self._fs.open(url, "rb", block_size=4 << 20,
                                   cache_type="readahead") as handle:
                    f = pq.ParquetFile(handle, pre_buffer=False)
                    if f.num_row_groups != self.group_count(shard):
                        raise ValueError(f"Unexpected Parquet layout in {shard}")
                    return f.read_row_group(group, columns=COLUMNS, use_threads=False)
            except Exception as exc:  # noqa: BLE001
                if attempt == self.attempts - 1:
                    raise RuntimeError(
                        f"Cannot read {shard} group {group}: {type(exc).__name__}"
                    ) from None
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def read(self, shard: str, group: int, split: str) -> list[tuple[str, str]]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split}")
        table = self.read_table(shard, group)
        rows = [(r["work_id"], r["text"]) for r in table.to_pylist()
                if keep(r, split, self.gate)]
        del table
        return rows
