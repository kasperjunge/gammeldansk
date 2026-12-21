"""The raw corpus: every original's text layer, without selection or cleanup.

Ported from homerepo sources/build_raw.py. One Parquet file per original,
`text/<original>.parquet`, with columns `text` and `locator`, plus a
`manifest.json` (schema `gammeldansk-raw-v1`, as published in the dataset
under `raw-corpus/`). No filtering, cleaning or dedup happens here.

`build_from_store` fetches one original at a time from the bucket, writes
its part and deletes the original, so local disk holds at most one
original plus the parts.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import tempfile
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from .members import member
from .tabular import csv_text, has_text_column, newspaper_text, tabular

SCHEMA = pa.schema([pa.field("text", pa.large_string(), nullable=False),
                    pa.field("locator", pa.string(), nullable=False)])
MANIFEST_SCHEMA = "gammeldansk-raw-v1"
TOTALS = ("rows", "characters", "empty", "raw_rows", "recovered_fields")


def sha256_stream(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def signature(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": sha256_stream(stream)}


def wrapped_rows(source, book, prefix, unrendered):
    import zstandard

    for item in book.infolist():
        if item.is_dir():
            continue
        name = item.filename
        location = f"{prefix}{name}"
        lower = name.lower()
        if lower.endswith(".zip"):
            # Spill to disk for large nested originals.
            with tempfile.TemporaryFile() as child, book.open(item) as packed:
                for chunk in iter(lambda: packed.read(1 << 20), b""):
                    child.write(chunk)
                with ZipFile(child, metadata_encoding="cp850") as archive:
                    yield from wrapped_rows(source, archive, location + "!", unrendered)
            continue
        if lower.endswith(".csv.zst"):
            with book.open(item) as packed, zstandard.open(packed, "rb") as stream:
                for locator, text in newspaper_text(io.BufferedReader(stream), name):
                    yield f"{location}#{locator}", text
            continue
        if lower.endswith(".csv"):
            with book.open(item) as stream:
                has_text = has_text_column(stream)
            if has_text:
                with book.open(item) as stream:
                    for locator, text in csv_text(stream, name):
                        yield f"{location}#{locator}", text
                continue
        rows = member(None, source, name, lambda item=item: book.read(item))
        if rows is None:
            unrendered[location] += 1
        else:
            for locator, text in rows:
                yield f"{location}#{locator}", text


def source_rows(path: Path, source: str, unrendered: Counter):
    import zstandard

    rows = tabular(None, path)
    if rows is not None:
        yield from rows
    elif path.name.endswith(".zip.zst"):
        with path.open("rb") as stream, tempfile.TemporaryFile() as temporary:
            zstandard.ZstdDecompressor().copy_stream(stream, temporary)
            with ZipFile(temporary, metadata_encoding="cp850") as book:
                yield from wrapped_rows(source, book, "", unrendered)
    elif path.suffix == ".zip":
        with ZipFile(path, metadata_encoding="cp850") as book:
            yield from wrapped_rows(source, book, "", unrendered)
    else:
        rows = member(None, source, path.name, path.read_bytes)
        if rows is None:
            unrendered[path.name] += 1
        else:
            yield from rows


def write_source(raw: Path, output: Path, source: Path) -> tuple[str, dict]:
    """Write `text/<source>.parquet` for one original under `raw`."""
    path = raw / source
    relative = Path("text") / source.parent / (source.name + ".parquet")
    output_file = output / relative
    output_file.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    metadata = signature(path)
    counts, unrendered = Counter(), Counter()
    try:
        with tempfile.TemporaryDirectory(dir=output_file.parent) as temp:
            temporary = Path(temp) / "rows.parquet"
            with pq.ParquetWriter(temporary, SCHEMA, compression="zstd",
                                  use_dictionary=False) as writer:
                texts, locators, size = [], [], 0
                for locator, text in source_rows(path, source.as_posix(), unrendered):
                    if not text:
                        counts["empty"] += 1
                    if locator.endswith(":raw-row"):
                        counts["raw_rows"] += 1
                    if locator.endswith((":recovered-field", ":verbatim-field")):
                        counts["recovered_fields"] += 1
                    counts["rows"] += 1
                    counts["characters"] += len(text)
                    texts.append(text)
                    locators.append(locator)
                    size += len(text)
                    if len(texts) >= 4096 or size >= 4 * 1024 * 1024:
                        writer.write_table(
                            pa.Table.from_arrays([texts, locators], schema=SCHEMA))
                        texts, locators, size = [], [], 0
                if texts:
                    writer.write_table(
                        pa.Table.from_arrays([texts, locators], schema=SCHEMA))
            if counts["rows"]:
                part = signature(temporary)
                temporary.replace(output_file)
            else:
                part = None
    except Exception as error:
        raise RuntimeError(f"Unable to extract {source}") from error
    metadata.update(rows=counts["rows"], characters=counts["characters"],
                    empty=counts["empty"], raw_rows=counts["raw_rows"],
                    recovered_fields=counts["recovered_fields"],
                    part=str(relative) if part else None, part_signature=part,
                    data_without_text=sorted(unrendered.elements()))
    return source.as_posix(), metadata


def write_manifest(output: Path, entries: dict) -> dict:
    totals = {f: sum(row[f] for row in entries.values()) for f in TOTALS}
    totals["source_files"] = len(entries)
    totals["text_files"] = sum(row["part"] is not None for row in entries.values())
    manifest = {"schema": MANIFEST_SCHEMA, "training_approved": False,
                "totals": totals, "sources": dict(sorted(entries.items()))}
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build(raw: Path, sources: Iterable[Path], output: Path, workers: int = 2) -> dict:
    """Build parts for originals already on disk under `raw`, in parallel."""
    sources = sorted(Path(s) for s in sources)
    output.mkdir(parents=True, exist_ok=True)
    entries, failures = {}, []
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = sorted(sources, key=lambda s: (-(raw / s).stat().st_size, s))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(write_source, raw, output, s) for s in queue]
            for future in as_completed(futures):
                try:
                    name, data = future.result()
                except Exception as error:
                    print(str(error), flush=True)
                    failures.append(error)
                    continue
                entries[name] = data
        (output / ".lock").unlink()
    if failures:
        n = len(failures)
        raise RuntimeError(f"{n} originals failed to decode") from failures[0]
    return write_manifest(output, entries)


def build_from_store(store, names: list[str], output: Path, work: Path) -> dict:
    """Fetch, extract and delete one original at a time. `names` start raw/."""
    output.mkdir(parents=True, exist_ok=True)
    old = output / "manifest.json"
    entries = json.loads(old.read_bytes())["sources"] if old.exists() else {}
    for name in names:
        source = Path(name).relative_to("raw")
        if source.as_posix() in entries:
            continue
        with store.materialized([name], work):
            _, data = write_source(work / "raw", output, source)
        entries[source.as_posix()] = data
        write_manifest(output, entries)
        print(f"{name}: {data['rows']} rows", flush=True)
    return write_manifest(output, entries)


def verify(output: Path, raw: Path | None = None) -> int:
    """Check parts against the manifest, and originals too if `raw` is given."""
    manifest = json.loads((output / "manifest.json").read_bytes())
    if manifest["schema"] != MANIFEST_SCHEMA:
        raise ValueError("Not a raw corpus manifest")
    parts = set()
    for name, info in manifest["sources"].items():
        if raw is not None and signature(raw / name) != {
                k: info[k] for k in ("bytes", "sha256")}:
            raise ValueError(f"Original changed: {name}")
        if info["part"]:
            path = output / info["part"]
            parts.add(path)
            if signature(path) != info["part_signature"]:
                raise ValueError(f"Output changed: {info['part']}")
            with pq.ParquetFile(path) as file:
                if (file.metadata.num_rows != info["rows"]
                        or not file.schema_arrow.equals(SCHEMA)):
                    raise ValueError(f"Unexpected metadata: {info['part']}")
    if parts != set(output.rglob("*.parquet")):
        raise ValueError("Unregistered Parquet files in raw corpus")
    return len(parts)


def content_digest(source) -> tuple[int, int, str]:
    """Rows, characters and a SHA-256 over every (text, locator) in order.

    Independent of Parquet encoding, so a part built with another pyarrow
    version compares equal when its content is equal.
    """
    digest, rows, chars = hashlib.sha256(), 0, 0
    with pq.ParquetFile(source) as f:
        for batch in f.iter_batches(batch_size=4096, columns=["text", "locator"]):
            for text, loc in zip(batch.column(0).to_pylist(),
                                 batch.column(1).to_pylist(), strict=True):
                t, lo = text.encode(), loc.encode()
                digest.update(len(t).to_bytes(8, "big") + t)
                digest.update(len(lo).to_bytes(8, "big") + lo)
                rows += 1
                chars += len(text)
    return rows, chars, digest.hexdigest()
