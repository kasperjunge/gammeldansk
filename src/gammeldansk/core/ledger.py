"""Ledger: one record per experiment or run segment."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LedgerRecord:
    kind: str  # "experiment" or "segment"
    run: str
    hypothesis: str
    config_hash: str
    config: dict[str, Any]
    provider: str
    backend: str
    start_step: int
    end_step: int
    started_at: str
    finished_at: str
    stop_reason: str
    result: dict[str, Any] = field(default_factory=dict)
    code: str = "unknown"

    def __post_init__(self) -> None:
        if self.kind not in ("experiment", "segment"):
            raise ValueError(f"Unknown ledger kind {self.kind}")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, line: str) -> LedgerRecord:
        return cls(**json.loads(line))
