"""Stage and dedup steps that turn sources into a release folder.

1. `stage_kblabs`: cut one source into passages and write
   `<stage>/rows.parquet` (release columns), plus a manifest with the
   counts. No quality filtering (docs/corpus/minimal-filtering.md).
2. `build`: run the near-copy rule over the reference shards (already
   published, in order) and then the stages (in order). Survivors go to
   `<out>/<source>.parquet`; the rest go to `<out>/removed.parquet` with
   the reason `exact` or `near` and the matched ID.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import manifest as mf
from . import passages, rows
from .dedup.grams import Decision, Deduper, has_grams

KB_RIGHTS = ("Det Kgl. Bibliotek | Public Domain Mark 1.0 | "
             "https://loar.kb.dk/handle/1902/157")
REMOVED = pa.schema([
    ("id", pa.string()), ("source", pa.string()), ("text_sha256", pa.string()),
    ("reason", pa.string()), ("matched_id", pa.string()), ("year", pa.int32()),
    ("words", pa.int32()), ("shared", pa.int32()), ("union", pa.int32()),
])
BATCH = 8192


def _write_stage(stage_rows: Iterator[dict], out: Path, step: str, params: dict,
                 inputs: dict, stats: Counter) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    counts = rows.write(stage_rows, out / "rows.parquet")
    m = mf.make(step, params, inputs, out, ["rows.parquet"],
                {"selected": dict(counts), "counts": dict(stats)})
    mf.write(out, m)
    return m


def stage_kblabs(months, out: Path, source: str,
                 url: str = "https://labs.statsbiblioteket.dk/labsapi/",
                 skip=None, params: dict | None = None) -> dict:
    """Passages from KB Labs month files (`<year>-<mm>.jsonl.zst`).

    `months` may be a lazy iterable, so a caller can fetch and delete one
    year at a time. IDs are `<source>:<year>:<mm><record number, 6
    digits>:<word>`, stable for a pinned export. `skip` is passed to
    `passages.select_kblabs`.
    """
    from .sources import kblabs

    stats: Counter = Counter()
    inputs: dict = {}

    def selected():
        for path in months:
            year, month = int(path.name[:4]), int(path.name[5:7])
            inputs[path.name] = mf.describe(path)
            sha = inputs[path.name]["sha256"]
            numbered = ((month * 1_000_000 + n, d) for n, d in kblabs.read_month(path))
            for r in passages.select_kblabs(numbered, year, stats, source, skip):
                # A passage without a 5-gram cannot be checked by the
                # near-copy rule, so it stays out.
                if not has_grams(r["text"]):
                    stats["no_grams_passages"] += 1
                    stats["no_grams_words"] += r["text"].count(" ") + 1
                    continue
                yield rows.enrich(r, source, "newspaper", KB_RIGHTS,
                                  f"kblabs/{source}", url, sha)

    params = {"source": source, **(params or {})}
    return _write_stage(selected(), out, "stage-kblabs", params, inputs, stats)


NCC_RIGHTS = ("Nasjonalbiblioteket, via NCC and Danish Dynaword | CC0 1.0 | "
              "https://huggingface.co/datasets/NbAiLab/NCC")
NCC_URL = ("https://huggingface.co/datasets/danish-foundation-models/danish-dynaword/"
           "resolve/cf88e1afe7a886bae6e1c8caeb1549091227373b/data/ncc_books/data.parquet")


def stage_ncc(books: Path, catalog: Path, out: Path, source: str = "ncc",
              years: tuple[int, int] = (1700, 1920)) -> dict:
    """Passages from the Danish NCC books (`nbcatalog.danish`) in `years`.

    A book is cut into passages of 90 to 150 words like a KB segment.
    IDs are `<source>:<Dynaword ID>:<first word>`; the work is the NB
    item, so the parts of a long book share one work and one split.
    """
    from .sources import nbcatalog

    meta = nbcatalog.load(catalog)
    stats: Counter = Counter()
    inputs = {books.name: mf.describe(books), catalog.name: mf.describe(catalog)}
    sha = inputs[books.name]["sha256"]

    def selected():
        f = pq.ParquetFile(books)
        for batch in f.iter_batches(64, columns=["id", "text", "created"]):
            for doc_id, text, created in zip(*(c.to_pylist() for c in batch.columns),
                                             strict=True):
                words = text.split()
                stats["raw_books"] += 1
                stats["raw_words"] += len(words)
                year = int(created[:4])
                record = meta.get(nbcatalog.book(doc_id))
                if not years[0] <= year <= years[1]:
                    stats["out_of_years_words"] += len(words)
                    continue
                if not nbcatalog.danish(record):
                    stats["not_danish_words"] += len(words)
                    continue
                stats["books"] += 1
                work = nbcatalog.book(doc_id)
                for start, section in passages.passages(words):
                    if len(section) < passages.MIN_WORDS:
                        stats["short_words"] += len(section)
                        continue
                    body = " ".join(section)
                    if not has_grams(body):
                        stats["no_grams_words"] += len(section)
                        continue
                    stats["candidate_words"] += len(section)
                    r = {"id": f"{source}:{doc_id}:{start + 1}",
                         "work_id": f"{source}:{work}",
                         "title": record["title"] or work,
                         "author": "; ".join(record["creators"]),
                         "year": year, "text": body,
                         "locator": (f"{doc_id} words {start + 1}-"
                                     f"{start + len(section)}, "
                                     f"{nbcatalog.item_url(doc_id)}")}
                    yield rows.enrich(r, source, "books", NCC_RIGHTS,
                                      f"ncc/{source}", NCC_URL, sha)

    params = {"source": source, "years": list(years), "rule": "nbcatalog.danish"}
    return _write_stage(selected(), out, "stage-ncc", params, inputs, stats)


def store_months(store, prefix: str, years: list[int], work: Path):
    """Month files under `prefix` for `years`, fetched one year at a time
    into `work` and deleted after use."""
    names = sorted(n for n in store.list([prefix]) if n.endswith(".jsonl.zst"))
    for year in years:
        batch = [n for n in names if n.split("/")[-2] == str(year)]
        if not batch:
            continue
        with store.materialized(batch, work):
            for name in batch:
                yield Path(work) / name


def _texts(path) -> Iterator[tuple[str, str, int, int]]:
    """(id, text, year, words) of a release shard, in order."""
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(BATCH, columns=["id", "text", "year", "words"]):
        yield from zip(*(c.to_pylist() for c in batch.columns), strict=True)


def _stage_decisions(references: list, stages: list[Path], rule: str = "v011",
                     engine: str = "python", work: Path | None = None):
    """Yield (stage, decisions) one stage at a time. `previous` is a global
    row number: the reference rows first, then the stage rows, from 1.

    A stage's rows are read before its decisions are yielded, so the
    caller may delete them afterwards.
    """
    if engine == "python":
        d = Deduper(rule)
        for ref in references:
            for _, text, _, _ in _texts(ref):
                d.add(text, "A")
        for s in stages:
            yield s, [d.add(text) for _, text, _, _ in _texts(s / "rows.parquet")]
        return
    if rule != "v011":
        raise ValueError("The native tools implement the v0.11 rule only")
    from .dedup import native

    # One query per stage keeps memory bounded. After each stage its
    # survivors are indexed as a reference for the next, which gives the
    # same decisions as one pass. `numbers` maps index rows to global rows.
    work = Path(work)
    tools = native.compile_tools(work)
    indexes, numbers, total = [], [], 0
    for i, ref in enumerate(references):
        index = work / f"ref-{i}.bin"
        n = native.build_index(tools, (t for _, t, _, _ in _texts(ref)), index)
        indexes.append(index)
        numbers.extend(range(total + 1, total + n + 1))
        total += n
    for k, s in enumerate(stages):
        texts = [t for _, t, _, _ in _texts(s / "rows.parquet")]
        got = native.query(tools, indexes, ((t, False) for t in texts),
                           work / f"decisions-{k}.bin")
        (work / f"decisions-{k}.bin").unlink()
        out = []
        for d in got:
            prev = d.previous
            if prev:
                prev = numbers[prev - 1] if prev <= len(numbers) else (
                    total + prev - len(numbers))
            out.append(Decision(prev, d.shared, d.total, d.letters))
        # The last stage's survivors are never queried, so not indexed.
        keep = [j for j, d in enumerate(got) if not d.previous]
        index = work / f"stage-{k}.bin"
        if keep and k < len(stages) - 1:
            native.build_index(tools, (texts[j] for j in keep), index)
            indexes.append(index)
            numbers.extend(total + j + 1 for j in keep)
        del texts, got
        total += len(out)
        yield s, out


def decide(references: list, stages: list[Path], rule: str = "v011",
           engine: str = "python", work: Path | None = None) -> list[Decision]:
    """Decisions for every stage row, in order (see `_stage_decisions`)."""
    return [d for _, ds in _stage_decisions(references, stages, rule, engine, work)
            for d in ds]


def _ids(spans: list[tuple[int, Path]], wanted: set[int]) -> dict[int, tuple[str, str]]:
    """Resolve global row numbers to (ID, text SHA-256). `spans` lists
    (first row number, file with id and text_sha256 columns); only files
    holding a wanted number are read."""
    found = {}
    for i, (first, path) in enumerate(spans):
        last = spans[i + 1][0] - 1 if i + 1 < len(spans) else None
        if not any(first <= w and (last is None or w <= last) for w in wanted):
            continue
        n = first - 1
        f = pq.ParquetFile(path)
        for batch in f.iter_batches(BATCH, columns=["id", "text_sha256"]):
            for key, sha in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                n += 1
                if n in wanted:
                    found[n] = (key, sha)
    return found


def build(references: list, stages: list[Path], out: Path, rule: str = "v011",
          engine: str = "python", work: Path | None = None,
          delete_stages: bool = False) -> dict:
    """Write the release folder, one stage at a time.

    With `delete_stages`, each stage's Parquet files are deleted once its
    rows are written; a small ID table in `work` keeps `matched_id`
    resolvable for later stages.
    """
    import tempfile

    out.mkdir(parents=True, exist_ok=True)
    totals, outputs, writers = Counter(), [], {}
    inputs = {str(s): mf.read(s)["outputs"] for s in stages}
    inputs["references"] = [str(r) for r in references]
    spans, n = [], 0
    for ref in references:
        spans.append((n + 1, Path(ref)))
        n += pq.ParquetFile(ref).metadata.num_rows
    removed = pq.ParquetWriter(out / "removed.parquet", REMOVED)
    if work is not None:
        Path(work).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp)
        for k, (s, decisions) in enumerate(
                _stage_decisions(references, stages, rule, engine, tmp)):
            rows_path = s / "rows.parquet"
            meta = mf.read(s)
            spans.append((n + 1, rows_path))
            matched = _ids(spans, {d.previous for d in decisions if d.previous})
            i, gone = 0, []
            f = pq.ParquetFile(rows_path)
            for batch in f.iter_batches(BATCH):
                keep = []
                cols = {c: batch.column(c).to_pylist() for c in
                        ("id", "source", "text_sha256", "year", "words")}
                for j in range(batch.num_rows):
                    d = decisions[i]
                    i += 1
                    key = cols["id"][j]
                    reason, other = None, ""
                    if d.previous:
                        other, sha = matched[d.previous]
                        reason = "exact" if sha == cols["text_sha256"][j] else "near"
                    keep.append(reason is None)
                    totals[reason or "kept"] += 1
                    if reason:
                        gone.append({"id": key, "source": cols["source"][j],
                                     "text_sha256": cols["text_sha256"][j],
                                     "reason": reason, "matched_id": other,
                                     "year": cols["year"][j],
                                     "words": cols["words"][j],
                                     "shared": d.shared, "union": d.total})
                source = cols["source"][-1] if batch.num_rows else None
                if source is None:
                    continue
                if source not in writers:
                    name = f"{source}.parquet"
                    writers[source] = pq.ParquetWriter(out / name, rows.SCHEMA,
                                                       **rows.OPTIONS)
                    outputs.append(name)
                writers[source].write_table(
                    pa.Table.from_batches([batch]).filter(pa.array(keep)))
                if len(gone) >= BATCH:
                    removed.write_table(pa.Table.from_pylist(gone, schema=REMOVED))
                    gone.clear()
            if gone:
                removed.write_table(pa.Table.from_pylist(gone, schema=REMOVED))
            if i != len(decisions):
                raise ValueError("Decision stream and stage differ in length")
            totals[f"stage:{meta['step']}"] += 1
            if delete_stages:
                ids = tmp / f"ids-{k}.parquet"
                pq.write_table(pq.read_table(rows_path,
                                             columns=["id", "text_sha256"]), ids)
                spans[-1] = (n + 1, ids)
                rows_path.unlink()
            n += len(decisions)
            print(f"{s.name} {dict(totals)}", flush=True)
    for w in writers.values():
        w.close()
    removed.close()
    outputs.append("removed.parquet")
    m = mf.make("release", {"rule": rule, "engine": engine}, inputs, out, outputs,
                dict(totals))
    mf.write(out, m)
    return m
