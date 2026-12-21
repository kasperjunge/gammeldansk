"""Filter and dedup steps that turn sources into a release folder.

1. `stage_*`: apply the press criteria to one source and write
   `<stage>/rows.parquet` (release columns) and `<stage>/screen.parquet`
   (id and reason for passages the language screen flags), plus a
   manifest with the filter counts.
2. `build`: run the near-copy rule over the reference shards (already
   published, in order) and then the stages (in order). Survivors that
   the screen did not flag go to `<out>/<source>.parquet`; everything
   else goes to `<out>/removed.parquet` with its first reason, as in
   every release since v0.6: `exact` or `near` (with the matched ID)
   before the screen's reason.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import manifest as mf
from .dedup.grams import Decision, Deduper
from .filters import language, press, stage

KB_RIGHTS = ("Det Kgl. Bibliotek | Public Domain Mark 1.0 | "
             "https://loar.kb.dk/handle/1902/157")
REMOVED = pa.schema([
    ("id", pa.string()), ("source", pa.string()), ("text_sha256", pa.string()),
    ("reason", pa.string()), ("matched_id", pa.string()), ("year", pa.int32()),
    ("words", pa.int32()), ("shared", pa.int32()), ("union", pa.int32()),
])
SCREEN = pa.schema([("id", pa.string()), ("reason", pa.string())])
BATCH = 8192


def _write_stage(rows: Iterator[dict], out: Path, step: str, params: dict,
                 inputs: dict, stats: Counter) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    flags = []

    def screened():
        for row in rows:
            reason = language.reason(row["text"])
            if reason:
                flags.append({"id": row["id"], "reason": reason})
                stats["screen_" + reason] += 1
            yield row

    counts = stage.write(screened(), out / "rows.parquet")
    pq.write_table(pa.Table.from_pylist(flags, schema=SCREEN), out / "screen.parquet")
    m = mf.make(step, params, inputs, out, ["rows.parquet", "screen.parquet"],
                {"selected": dict(counts), "filters": dict(stats)})
    mf.write(out, m)
    return m


def stage_kb_csv(csv_path: Path, adl_zip: Path, year: int, out: Path,
                 source: str = "early", url: str = "", raw_sha256: str = "") -> dict:
    """The v0.6 `early` selection of one kb-v1 newspaper year file."""
    known = press.lexicon(adl_zip)
    stats: Counter = Counter()
    rows = (stage.enrich(r, source, "newspaper", KB_RIGHTS, f"v0.6/{source}", url,
                         raw_sha256)
            for r in press.select_kb_csv(csv_path, year, known, stats, source))
    inputs = {csv_path.name: mf.describe(csv_path), adl_zip.name: mf.describe(adl_zip)}
    return _write_stage(rows, out, "stage-kb-csv",
                        {"year": year, "source": source}, inputs, stats)


def stage_kblabs(months: list[Path], adl_zip: Path, out: Path, source: str,
                 url: str = "https://labs.statsbiblioteket.dk/labsapi/") -> dict:
    """The same criteria over KB Labs month files (`<year>-<mm>.jsonl.zst`).

    IDs are `<source>:<year>:<mm><record number, 6 digits>:<word>`, stable
    for a pinned export.
    """
    from .sources import kblabs

    known = press.lexicon(adl_zip)
    stats: Counter = Counter()

    def rows():
        for path in months:
            year, month = int(path.name[:4]), int(path.name[5:7])
            sha = mf.sha256_file(path)
            numbered = ((month * 1_000_000 + n, d) for n, d in kblabs.read_month(path))
            for r in press.select_kblabs(numbered, year, known, stats, source):
                yield stage.enrich(r, source, "newspaper", KB_RIGHTS,
                                   f"kblabs/{source}", url, sha)

    inputs = {p.name: mf.describe(p) for p in months}
    inputs[adl_zip.name] = mf.describe(adl_zip)
    return _write_stage(rows(), out, "stage-kblabs", {"source": source}, inputs, stats)


def _texts(path) -> Iterator[tuple[str, str, int, int]]:
    """(id, text, year, words) of a release shard, in order."""
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(BATCH, columns=["id", "text", "year", "words"]):
        yield from zip(*(c.to_pylist() for c in batch.columns), strict=True)


def decide(references: list, stages: list[Path], rule: str = "v011",
           engine: str = "python", work: Path | None = None) -> list[Decision]:
    """Decisions for every stage row, in order. Row numbers count the
    reference rows first, then the stage rows, from 1."""
    if engine == "python":
        d = Deduper(rule)
        for ref in references:
            for _, text, _, _ in _texts(ref):
                d.add(text, "A")
        return [d.add(text) for s in stages for _, text, _, _ in _texts(
            s / "rows.parquet")]
    if rule != "v011":
        raise ValueError("The native tools implement the v0.11 rule only")
    from .dedup import native

    tools = native.compile_tools(work)
    indexes = []
    for i, ref in enumerate(references):
        index = Path(work) / f"ref-{i}.bin"
        native.build_index(tools, (t for _, t, _, _ in _texts(ref)), index)
        indexes.append(index)
    rows = ((t, False) for s in stages for _, t, _, _ in _texts(s / "rows.parquet"))
    return native.query(tools, indexes, rows, Path(work) / "decisions.bin")


def _ids(sources: list, wanted: set[int]) -> dict[int, tuple[str, str]]:
    """Resolve row numbers to (ID, text SHA-256) with one pass."""
    found, n = {}, 0
    for path in sources:
        f = pq.ParquetFile(path)
        for batch in f.iter_batches(BATCH, columns=["id", "text_sha256"]):
            for key, sha in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                n += 1
                if n in wanted:
                    found[n] = (key, sha)
    return found


def build(references: list, stages: list[Path], out: Path, rule: str = "v011",
          engine: str = "python", work: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    decisions = decide(references, stages, rule, engine, work)
    sources = [*references, *(s / "rows.parquet" for s in stages)]
    matched = _ids(sources, {d.previous for d in decisions if d.previous})
    removed, totals, outputs, i = [], Counter(), [], 0
    for s in stages:
        meta = mf.read(s)
        flags = {r["id"]: r["reason"] for r in pq.read_table(
            s / "screen.parquet").to_pylist()}
        source = None
        f = pq.ParquetFile(s / "rows.parquet")
        writer = None
        for batch in f.iter_batches(BATCH):
            keep = []
            cols = {n: batch.column(n).to_pylist() for n in
                    ("id", "source", "text_sha256", "year", "words")}
            for j in range(batch.num_rows):
                d = decisions[i]
                i += 1
                key = cols["id"][j]
                source = cols["source"][j]
                reason, other = flags.get(key), ""
                if d.previous:
                    other, sha = matched[d.previous]
                    same = sha == cols["text_sha256"][j]
                    reason = "exact" if same else "near"
                keep.append(reason is None)
                totals[reason or "kept"] += 1
                if reason:
                    removed.append({"id": key, "source": source,
                                    "text_sha256": cols["text_sha256"][j],
                                    "reason": reason, "matched_id": other,
                                    "year": cols["year"][j], "words": cols["words"][j],
                                    "shared": d.shared, "union": d.total})
            if writer is None:
                name = f"{source}.parquet"
                writer = pq.ParquetWriter(out / name, stage.SCHEMA, **stage.OPTIONS)
                outputs.append(name)
            writer.write_table(pa.Table.from_batches([batch]).filter(pa.array(keep)))
        if writer is not None:
            writer.close()
        totals[f"stage:{meta['step']}"] += 1
    if i != len(decisions):
        raise ValueError("Decision stream and stages differ in length")
    pq.write_table(pa.Table.from_pylist(removed, schema=REMOVED),
                   out / "removed.parquet")
    outputs.append("removed.parquet")
    inputs = {str(s): mf.read(s)["outputs"] for s in stages}
    inputs["references"] = [str(r) for r in references]
    m = mf.make("release", {"rule": rule, "engine": engine}, inputs, out, outputs,
                dict(totals))
    mf.write(out, m)
    return m

