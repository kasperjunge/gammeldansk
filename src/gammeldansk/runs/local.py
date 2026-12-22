"""Local RunStore: a directory under runs/, gitignored.

Layout of runs/<name>/:
- lease.json: the lease with a version counter, written under a file lock.
- checkpoints/step-<n>/: at most two, the latest and the best.
- slots.json: which checkpoints are latest and best, with their SHA-256.
- metrics.jsonl, samples.jsonl, ledger.jsonl.
- eval/step-NNNNNN.json: checkpoint evaluations (gd eval).
- scratch/: staging for checkpoint writes, cleared on start.
- board/ and logs/ are written by the monitor, not by the store.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..core import checkpoint as ck
from ..core.lease import Lease
from ..core.ledger import LedgerRecord
from .port import CheckpointRef


class LocalRunStore:
    def __init__(self, root: str | Path, name: str):
        self.name = name
        self.root = Path(root) / name
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "checkpoints").mkdir(exist_ok=True)

    @contextmanager
    def _locked(self):
        with open(self.root / ".store.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _write_json(self, path: Path, value: Any) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(value, indent=1, allow_nan=False))
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        tmp.replace(path)

    # Lease

    def _lease_file(self) -> tuple[Lease | None, str]:
        path = self.root / "lease.json"
        if not path.exists():
            return None, "0"
        d = json.loads(path.read_text())
        lease = Lease.from_dict(d["lease"]) if d["lease"] else None
        return lease, str(d["version"])

    def read_lease(self) -> tuple[Lease | None, str | None]:
        with self._locked():
            return self._lease_file()

    def write_lease(self, lease: Lease | None, expected: str | None) -> str | None:
        with self._locked():
            _, version = self._lease_file()
            if expected != version:
                return None
            new = str(int(version) + 1)
            self._write_json(self.root / "lease.json", {
                "version": int(new), "lease": lease.to_dict() if lease else None})
            return new

    # Checkpoints

    def _slots(self) -> dict[str, dict]:
        path = self.root / "slots.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _ref(self, entry: dict | None) -> CheckpointRef | None:
        if not entry:
            return None
        return CheckpointRef(entry["step"], entry["score"], entry["sha256"],
                             str(self.root / "checkpoints" / f"step-{entry['step']}"))

    def latest_checkpoint(self) -> CheckpointRef | None:
        return self._ref(self._slots().get("latest"))

    def best_checkpoint(self) -> CheckpointRef | None:
        return self._ref(self._slots().get("best"))

    def fetch_checkpoint(self, ref: CheckpointRef) -> Path:
        path = Path(ref.location)
        if ck.read_meta(path)["weights_sha256"] != ref.sha256:
            raise ValueError("Checkpoint differs from its slot entry")
        return path

    def fetch_weights(self, ref: CheckpointRef,
                      into: dict | None = None) -> tuple[dict, dict[str, Any]]:
        path = self.fetch_checkpoint(ref)
        with open(path / ck.WEIGHTS, "rb") as f:
            return ck.read_weights(f, into), ck.read_meta(path)

    def put_checkpoint(self, local: Path, step: int, score: float) -> CheckpointRef:
        dest = self.root / "checkpoints" / f"step-{step}"
        meta = ck.read_meta(local)
        if meta["step"] != step:
            raise ValueError("Checkpoint step differs from its metadata")
        if ck.file_sha256(local / ck.WEIGHTS) != meta["weights_sha256"]:
            raise ValueError("Staged checkpoint is damaged")
        with self._locked():
            slots = self._slots()
            if slots.get("latest") and slots["latest"]["step"] >= step:
                raise ValueError("Checkpoint is not newer than the latest")
            if dest.exists():
                shutil.rmtree(dest)
            Path(local).rename(dest)
            if ck.file_sha256(dest / ck.WEIGHTS) != meta["weights_sha256"]:
                raise ValueError("Stored checkpoint failed verification")
            entry = {"step": step, "score": score, "sha256": meta["weights_sha256"]}
            best = slots.get("best")
            if best is None or score < best["score"]:
                best = entry
            self._write_json(self.root / "slots.json", {"latest": entry, "best": best})
            keep = {f"step-{entry['step']}", f"step-{best['step']}"}
            for old in (self.root / "checkpoints").iterdir():
                if old.name not in keep:
                    shutil.rmtree(old, ignore_errors=True)
        return self._ref(entry)

    # Records

    def _append(self, name: str, lines: list[str]) -> None:
        with open(self.root / name, "a", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")

    def append_metrics(self, rows: list[dict[str, Any]]) -> None:
        self._append("metrics.jsonl", [json.dumps(r, allow_nan=False) for r in rows])

    def append_samples(self, step: int, samples: list[dict[str, Any]]) -> None:
        row = {"step": step, "samples": samples}
        self._append("samples.jsonl", [json.dumps(row, ensure_ascii=False)])

    def append_ledger(self, record: LedgerRecord) -> None:
        self._append("ledger.jsonl", [record.to_json()])

    def put_eval(self, step: int, result: dict[str, Any]) -> str:
        path = self.root / "eval" / f"step-{step:06d}.json"
        path.parent.mkdir(exist_ok=True)
        self._write_json(path, result)
        return str(path)

    def read_eval(self, step: int) -> dict[str, Any] | None:
        path = self.root / "eval" / f"step-{step:06d}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def eval_steps(self) -> list[int]:
        return sorted(int(p.stem.removeprefix("step-"))
                      for p in (self.root / "eval").glob("step-*.json"))

    def scratch_dir(self) -> Path:
        path = self.root / "scratch"
        path.mkdir(exist_ok=True)
        return path

    def clear_scratch(self) -> None:
        shutil.rmtree(self.root / "scratch", ignore_errors=True)
