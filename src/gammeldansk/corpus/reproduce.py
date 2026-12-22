"""Check the port against the published dataset on a small sample.

Runs in a few minutes with about 250 MB of scratch, deleted afterwards.
Compares counts and hashes only; no text is printed.

1. raw: rebuild four raw corpus parts (CSV, ZIP of TEI XML, text, PDF)
   and compare rows, characters and a content hash with the published
   parts and manifest.
2. v015-1850-01: stage one KB Labs month (January 1850) as v0.15 did.
   Every staged row must be either a published `15/early` row with the
   same text hash, work ID and locator, or a dedup entry in
   `v0.15/removed.parquet`, and nothing else. Dedup itself is checked
   by step 4.
3. kbrebuild-1850-01: rebuild one month of the KB Labs layer and compare
   every record column and kb-v1 relation with the published file.
4. dedup-v014: the published v0.14 shards (biography, prose, chamber),
   run in order through the C++ tools with the v0.11 rule, must not
   suppress one another, since they are the survivors of that rule.
"""

from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

RAW_SAMPLE = ("raw/kb-v1/newspapers-1850.csv.zst", "raw/kb-v1/letters.zip",
              "raw/books/pelle-1.txt", "raw/books/automobiles-review.pdf")
KB_CSV = "raw/kb-v1/newspapers-1850.csv.zst"
KBL = "sources/kblabs-press-1850-1877"
KBR = "reconstruction/raatal/aviser/kbrebuild"


def check_raw(store, work: Path) -> dict:
    import json

    from .build import raw

    out = work / "raw-corpus"
    raw.build_from_store(store, list(RAW_SAMPLE), out, work / "fetch")
    published = work / "published"
    store.fetch(["raw-corpus/manifest.json"], published)
    pub = json.loads((published / "raw-corpus/manifest.json").read_bytes())["sources"]
    mine = json.loads((out / "manifest.json").read_bytes())["sources"]
    result = {}
    for name, info in mine.items():
        part = f"raw-corpus/{info['part']}"
        with store.materialized([part], published):
            theirs = raw.content_digest(published / part)
        ours = raw.content_digest(out / info["part"])
        same_meta = all(info[k] == pub[name][k] for k in (
            "sha256", "rows", "characters", "empty", "data_without_text"))
        result[name] = {"rows": ours[0], "characters": ours[1],
                        "content_equal": ours == theirs, "manifest_equal": same_meta}
    return result


def _month_one(key: str) -> bool:
    _, year, number, _ = key.split(":")
    return year == "1850" and int(number) // 1_000_000 == 1


def check_v015(store, work: Path) -> dict:
    from huggingface_hub import HfFileSystem

    from . import release

    root = work / "v015"
    month = f"{KBL}/1850/1850-01.jsonl.zst"
    store.fetch([month], root)
    stage_dir = root / "stage"
    release.stage_kblabs([root / month], stage_dir, "early")
    cols = ["id", "text_sha256", "work_id", "locator"]
    staged = pq.read_table(stage_dir / "rows.parquet", columns=cols).to_pylist()
    ours = {r["id"]: (r["text_sha256"], r["work_id"], r["locator"]) for r in staged}
    fs = HfFileSystem()
    base = f"datasets/{store.pins['dataset']}@{store.pins['revision']}/releases/v0.15/"
    pub = {}
    with fs.open(base + "early.parquet", "rb") as fh:
        # Rows are in stage order: 1850 first, then month by month.
        f = pq.ParquetFile(fh)
        for g in range(f.metadata.num_row_groups):
            t = f.read_row_group(g, columns=cols).to_pylist()
            pub.update({r["id"]: (r["text_sha256"], r["work_id"], r["locator"])
                        for r in t if _month_one(r["id"])})
            if not _month_one(t[-1]["id"]):
                break
    with fs.open(base + "removed.parquet", "rb") as fh:
        rem = {r["id"]: r["reason"] for r in pq.read_table(
            fh, columns=["id", "reason"]).to_pylist()
            if r["id"].startswith("early:1850:") and _month_one(r["id"])}
    return {"staged_rows": len(ours), "published_rows": len(pub),
            "removed": dict(Counter(rem.values())),
            "kept_equal": all(ours.get(k) == v for k, v in pub.items()),
            "partition_equal": (set(pub) | set(rem)) == set(ours)
            and not set(pub) & set(rem)}


def check_kbrebuild(store, work: Path) -> dict:
    from .build import kbrebuild as kr

    root = work / "kbr"
    month = "1850/1850-01"
    store.fetch([f"{KBL}/{month}.jsonl.zst", f"{KBL}/{month}.jsonl.zst.json",
                 f"{KBL}/plan.json", f"{KBR}/{month}.parquet", KB_CSV], root)
    links = kr.kbv1_links(root / KB_CSV)
    dest = kr.build_month(root / KBL, 1850, 1, root / "out", links, Counter())
    ours, theirs = pq.read_table(dest), pq.read_table(root / f"{KBR}/{month}.parquet")
    differing = [c for c in kr.SHARED if not ours[c].equals(theirs[c])]
    rel = ours["kbv1_relation"].to_pylist() == theirs["kbv1_relation"].to_pylist()
    return {"records": len(ours), "columns_compared": len(kr.SHARED),
            "columns_differing": differing, "relations_equal": rel,
            "relations": dict(Counter(ours["kbv1_relation"].to_pylist()))}


def check_dedup(store, work: Path) -> dict:
    from . import release

    root = work / "v014"
    names = ("biography", "prose", "chamber")
    store.fetch([f"releases/v0.14/{n}.parquet" for n in names], root)
    stages = []
    for n in names:
        d = root / n
        d.mkdir()
        os.link(root / f"releases/v0.14/{n}.parquet", d / "rows.parquet")
        stages.append(d)
    decisions = release.decide([], stages, "v011", "native", root / "tools")
    return {"rows": len(decisions),
            "suppressed": sum(1 for d in decisions if d.previous)}


def run(store, work: Path) -> dict:
    checks = {"raw": check_raw, "v015-1850-01": check_v015,
              "kbrebuild-1850-01": check_kbrebuild, "dedup-v014": check_dedup}
    report = {}
    for name, fn in checks.items():
        folder = work / name
        folder.mkdir(parents=True)
        try:
            report[name] = fn(store, folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        print(name, report[name], flush=True)
    return report


def passed(report: dict) -> bool:
    return (all(v["content_equal"] and v["manifest_equal"]
                for v in report["raw"].values())
            and report["v015-1850-01"]["kept_equal"]
            and report["v015-1850-01"]["partition_equal"]
            and not report["kbrebuild-1850-01"]["columns_differing"]
            and report["kbrebuild-1850-01"]["relations_equal"]
            and report["dedup-v014"]["suppressed"] == 0)
