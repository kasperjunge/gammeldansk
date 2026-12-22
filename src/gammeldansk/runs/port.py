"""RunStore port: where a run's state lives.

Adapters: runs.local (a directory under runs/, for tests, experiments and
Mac-only runs) and runs.hf_hub (a private HF repo, the source of truth for
long runs).

A store keeps two checkpoint slots, latest and best. It is also the lease
store, so it implements core.lease.LeaseStore.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..core.lease import Lease
from ..core.ledger import LedgerRecord


@dataclass(frozen=True)
class CheckpointRef:
    step: int
    score: float
    sha256: str
    location: str


class RunStore(Protocol):
    name: str

    # Lease (compare-and-swap)
    def read_lease(self) -> tuple[Lease | None, str | None]: ...

    def write_lease(self, lease: Lease | None, expected: str | None) -> str | None: ...

    # Checkpoints
    def latest_checkpoint(self) -> CheckpointRef | None: ...

    def best_checkpoint(self) -> CheckpointRef | None: ...

    def fetch_checkpoint(self, ref: CheckpointRef) -> Path:
        """A local directory holding the checkpoint. May be a cache copy."""
        ...

    def fetch_weights(self, ref: CheckpointRef,
                      into: dict | None = None) -> tuple[dict, dict[str, Any]]:
        """Weights only (no AdamW moments) and meta.json, for eval and release.

        With `into` (name -> writable FP32 array, such as a model's
        parameters), the weights are read straight into those arrays.
        Leaves no local copy behind.
        """
        ...

    def put_checkpoint(self, local: Path, step: int, score: float) -> CheckpointRef:
        """Store a verified local checkpoint as latest (and best if better).

        Takes ownership of `local`: afterwards it may be moved or deleted.
        Returns only after the stored copy is verified.
        """
        ...

    # Records
    def append_metrics(self, rows: list[dict[str, Any]]) -> None: ...

    def append_samples(self, step: int, samples: list[dict[str, Any]]) -> None: ...

    def append_ledger(self, record: LedgerRecord) -> None: ...

    # Checkpoint evaluations (gd eval). Written without the lease: an eval
    # is not training, and it may run while a worker holds the run.
    def put_eval(self, step: int, result: dict[str, Any]) -> str:
        """Store eval/step-NNNNNN.json and return where it went."""
        ...

    def read_eval(self, step: int) -> dict[str, Any] | None: ...

    def eval_steps(self) -> list[int]:
        """Steps that have a stored evaluation, ascending."""
        ...

    def scratch_dir(self) -> Path:
        """Local working space for staging checkpoints. Cleared on start."""
        ...
