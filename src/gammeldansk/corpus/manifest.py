"""Manifests: what a step read, what it wrote, and with which code.

Every corpus step writes `manifest.json` next to its outputs. A manifest
names its step, parameters, inputs and outputs. Inputs and outputs are
recorded by size and SHA-256, so a later step (or a later reader) can
check that nothing changed. Parquet outputs also record their row count.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

SCHEMA = "gammeldansk-corpus-manifest-v1"
CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def describe(path: Path) -> dict:
    """Size and SHA-256 of a file, plus rows for Parquet."""
    path = Path(path)
    out = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        out["rows"] = pq.ParquetFile(path).metadata.num_rows
    return out


def code_version() -> str:
    try:
        return metadata.version("gammeldansk")
    except metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


def dumps(data) -> str:
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def make(step: str, params: dict, inputs: dict, root: Path, outputs: list[str],
         stats: dict | None = None) -> dict:
    """Describe `outputs` (paths relative to `root`) and return the manifest."""
    root = Path(root)
    return {
        "schema": SCHEMA,
        "step": step,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code_version(),
        "params": params,
        "inputs": inputs,
        "outputs": {name: describe(root / name) for name in sorted(outputs)},
        "stats": stats or {},
    }


def write(root: Path, manifest: dict) -> Path:
    path = Path(root) / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dumps(manifest), encoding="utf-8")
    tmp.replace(path)
    return path


def read(root: Path) -> dict:
    data = json.loads((Path(root) / "manifest.json").read_bytes())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Not a corpus manifest: {root}")
    return data


def verify(root: Path, manifest: dict | None = None, exhaustive: bool = True) -> int:
    """Check every output against the manifest. Returns the number checked.

    With `exhaustive`, a Parquet file under `root` that the manifest does
    not list is an error too.
    """
    root = Path(root)
    manifest = manifest or read(root)
    for name, want in manifest["outputs"].items():
        got = describe(root / name)
        if got != want:
            raise ValueError(f"Output changed: {name}")
    if exhaustive:
        listed = {root / n for n in manifest["outputs"]}
        extra = [p for p in root.rglob("*.parquet") if p not in listed]
        if extra:
            raise ValueError(f"Unlisted Parquet files: {extra[:3]}")
    return len(manifest["outputs"])
