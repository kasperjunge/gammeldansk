"""gd corpus: one entry per pipeline step. Adapters are wired here.

    gd corpus store list|fetch|verify PREFIX ...    the pinned bucket catalog
    gd corpus store add DIR PREFIX GROUP            upload and chain a catalog
    gd corpus fetch list|get PATH ...               originals from their publishers
    gd corpus kblabs plan|fetch|verify --dir D      the KB Labs newspaper export
    gd corpus raw build|verify                      the raw corpus (no filtering)
    gd corpus rebuild --dir D --years A-B --out O   KB Labs months to Parquet
    gd corpus stage --source S --out O ...          KB Labs months to passages
    gd corpus eno --out F                           ENO issue dates, for --older
    gd corpus ncc meta|stage ...                    Danish NCC books
    gd corpus dedup --stage DIR ... --out DIR       near-copy rule, release folder
    gd corpus publish DIR --path-in-repo P          a new dataset revision
    gd corpus reproduce                             check the port on a sample

Scratch goes to --work (default: a temporary folder) and is deleted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _years(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def _store():
    from .store_hf import open_store

    return open_store()


def _cmd_store(args) -> int:
    store = _store()
    if args.action == "list":
        for name, item in store.list(args.paths).items():
            print(item["size"], name)
    elif args.action == "fetch":
        created = store.fetch(args.paths, Path(args.root))
        print(f"Fetched {len(created)} files into {args.root}")
    elif args.action == "verify":
        print(f"Verified {store.verify(args.paths)} entries")
    elif args.action == "add":
        local, prefix, group = args.paths
        count = (args.count[0], int(args.count[1])) if args.count else None
        print(store.add(Path(local), prefix, group, count))
    return 0


def _work(args):
    import tempfile

    if args.work:
        Path(args.work).mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=args.work, prefix="gd-corpus-")
    return tempfile.TemporaryDirectory(prefix="gd-corpus-")


def _cmd_raw(args) -> int:
    from .build import raw

    out = Path(args.out)
    if args.action == "verify":
        print(f"Verified {raw.verify(out)} parts")
        return 0
    store = _store()
    names = sorted(store.list(args.sources or ["raw"]))
    with _work(args) as work:
        m = raw.build_from_store(store, names, out, Path(work))
    print(json.dumps(m["totals"]))
    return 0


def _cmd_fetch(args) -> int:
    from .sources import registry

    if args.action == "list":
        for name, e in sorted(registry.load().items()):
            print(e["kind"], e["size"], name)
        return 0
    for name in args.paths:
        info = registry.fetch(name, Path(args.root) / name)
        print(info["kind"], info["bytes"], info["sha256"], name)
    return 0


def _cmd_kblabs(args) -> int:
    from .sources import kblabs

    root, client = Path(args.dir), kblabs.Client()
    if args.action == "plan":
        rows = kblabs.plan(client, _years(args.years), root)
        print(f"{sum(r['hits'] for r in rows)} records in "
              f"{sum(1 for r in rows if r['hits'])} months")
    elif args.action == "fetch":
        months = [(int(m[:4]), int(m[5:7])) for m in args.months] or None
        print(f"Fetched {kblabs.fetch(client, root, months)} months")
    else:
        rows = kblabs.verify(root)
        print(json.dumps({"years": len(rows),
                          "records": sum(r["records"] for r in rows)}))
    return 0


def _cmd_rebuild(args) -> int:
    from collections import Counter

    from .build import kbrebuild as kr
    from .manifest import make, write

    src, out = Path(args.dir), Path(args.out)
    stats: Counter = Counter()
    store = _store() if args.kbv1 else None
    written = []
    for year in _years(args.years):
        with _work(args) as work:
            links = None
            if store is not None:
                name = f"raw/kb-v1/newspapers-{year}.csv.zst"
                with store.materialized([name], Path(work)):
                    links = kr.kbv1_links(Path(work) / name)
            for month in range(1, 13):
                if kr.kblabs.target(src, year, month).exists():
                    dest = kr.build_month(src, year, month, out, links, stats)
                    written.append(dest.relative_to(out).as_posix())
                    print(dest.name, flush=True)
    write(out, make("kbrebuild", {"years": args.years, "kbv1": args.kbv1},
                    {}, out, written, dict(stats)))
    print(json.dumps(dict(stats)))
    return 0


def _cmd_stage(args) -> int:
    from . import manifest as mf
    from . import release

    skip, params = None, {}
    if args.older:
        from .dedup import overlap

        skip = overlap.older_skip(overlap.load(args.older))
        params = {"older": mf.describe(Path(args.older))}
    with _work(args) as work:
        if args.from_store:
            params["prefix"] = args.from_store
            months = release.store_months(_store(), args.from_store,
                                          _years(args.years), Path(work) / "months")
        else:
            months = sorted(Path(args.dir).glob("*/*.jsonl.zst"))
        m = release.stage_kblabs(months, Path(args.out), args.source, skip=skip,
                                 params=params)
    print(json.dumps(m["stats"]["selected"]))
    return 0


def _cmd_ncc(args) -> int:
    from . import release
    from .sources import nbcatalog

    if args.action == "meta":
        import pyarrow.parquet as pq

        ids = pq.read_table(args.books, columns=["id"]).column("id").to_pylist()
        print(f"Fetched {nbcatalog.lookup(ids, Path(args.out))} records")
        return 0
    books = f"{args.prefix}/ncc_books.parquet"
    catalog = f"{args.prefix}/nbcatalog.jsonl"
    years = _years(args.years)
    with _work(args) as work:
        with _store().materialized([books, catalog], Path(work)):
            m = release.stage_ncc(Path(work) / books, Path(work) / catalog,
                                  Path(args.out), args.source,
                                  (years[0], years[-1]))
    stats = m["stats"]
    print(json.dumps({**stats["selected"], "books": stats["counts"]["books"]}))
    return 0


def _cmd_eno(args) -> int:
    from .dedup import overlap

    name = "raw/kb-v1/eno.csv.zst"
    with _work(args) as work:
        with _store().materialized([name], Path(work)):
            issues = overlap.eno_issues(Path(work) / name)
    overlap.save(issues, Path(args.out))
    print(json.dumps({"codes": len(issues),
                      "rows": sum(v["rows"] for v in issues.values()),
                      "undated": sum(v["undated"] for v in issues.values())}))
    return 0


def _cmd_dedup(args) -> int:
    from . import release

    with _work(args) as work:
        m = release.build([Path(r) for r in args.reference],
                          [Path(s) for s in args.stage], Path(args.out),
                          args.rule, args.engine, Path(work),
                          delete_stages=args.delete_stages)
    print(json.dumps(m["stats"]))
    return 0


def _cmd_publish(args) -> int:
    from huggingface_hub import HfApi

    from . import publish
    from .store import load_pins

    pins = load_pins()
    rev = publish.publish(HfApi(), pins["dataset"], Path(args.folder),
                          args.path_in_repo, args.message,
                          args.parent or pins["revision"])
    print(rev)
    return 0


def _cmd_reproduce(args) -> int:
    from . import reproduce

    with _work(args) as work:
        report = reproduce.run(_store(), Path(work))
    ok = reproduce.passed(report)
    print(json.dumps({"passed": ok, **report}, indent=1))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gd corpus", description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)

    s = sub.add_parser("store", help="the pinned bucket catalog")
    s.add_argument("action", choices=["list", "fetch", "verify", "add"])
    s.add_argument("paths", nargs="+")
    s.add_argument("--root", default="data", help="fetch: where to put files")
    s.add_argument("--count", nargs=2, metavar=("SUFFIX", "N"))

    r = sub.add_parser("raw", help="the raw corpus, one original at a time")
    r.add_argument("action", choices=["build", "verify"])
    r.add_argument("sources", nargs="*", help="catalog paths under raw/ (default all)")
    r.add_argument("--out", required=True)
    r.add_argument("--work", help="scratch folder (default: system temp)")

    f = sub.add_parser("fetch", help="originals from their publishers (fallback)")
    f.add_argument("action", choices=["list", "get"])
    f.add_argument("paths", nargs="*")
    f.add_argument("--root", default="data")

    k = sub.add_parser("kblabs", help="the KB Labs newspaper export")
    k.add_argument("action", choices=["plan", "fetch", "verify"])
    k.add_argument("--dir", required=True, help="e.g. data/sources/kblabs-press-X-Y")
    k.add_argument("--years", help="plan: first-last")
    k.add_argument("months", nargs="*", help="fetch: YYYY-MM (default all planned)")

    rb = sub.add_parser("rebuild", help="KB Labs months to the Parquet layer")
    rb.add_argument("--dir", required=True, help="fetched KB Labs months")
    rb.add_argument("--years", required=True)
    rb.add_argument("--out", required=True)
    rb.add_argument("--kbv1", action="store_true", help="link to kb-v1 rows")
    rb.add_argument("--work")

    st = sub.add_parser("stage", help="KB Labs months to passages (no filtering)")
    st.add_argument("--dir", help="fetched months")
    st.add_argument("--from-store", help="catalog prefix of the months, fetched "
                    "one year at a time, e.g. sources/kblabs-press-1850-1877")
    st.add_argument("--years", help="--from-store: first-last")
    st.add_argument("--older", help="ENO issues JSON (gd corpus eno); "
                    "leaves out issues ENO has and the v0.9 guards")
    st.add_argument("--source", required=True, help="ID prefix, e.g. early")
    st.add_argument("--out", required=True)
    st.add_argument("--work")

    nc = sub.add_parser("ncc", help="Danish NCC books: catalog records, passages")
    nc.add_argument("action", choices=["meta", "stage"])
    nc.add_argument("--books", help="meta: the Dynaword ncc_books Parquet")
    nc.add_argument("--prefix", default="raw/ncc16", help="stage: catalog prefix")
    nc.add_argument("--years", default="1700-1920", help="stage: first-last")
    nc.add_argument("--source", default="ncc", help="stage: ID prefix")
    nc.add_argument("--out", required=True)
    nc.add_argument("--work")

    en = sub.add_parser("eno", help="ENO issue dates (metadata only) as JSON")
    en.add_argument("--out", required=True)
    en.add_argument("--work")

    dd = sub.add_parser("dedup", help="near-copy rule; writes a release folder")
    dd.add_argument("--reference", nargs="*", default=[],
                    help="published shards, in release order")
    dd.add_argument("--stage", nargs="+", required=True)
    dd.add_argument("--out", required=True)
    dd.add_argument("--rule", choices=["v011", "v06"], default="v011")
    dd.add_argument("--engine", choices=["native", "python"], default="native")
    dd.add_argument("--delete-stages", action="store_true",
                    help="delete each stage's Parquet files once written")
    dd.add_argument("--work")

    pb = sub.add_parser("publish", help="commit a release folder to the dataset")
    pb.add_argument("folder")
    pb.add_argument("--path-in-repo", required=True, help="e.g. releases/v0.15")
    pb.add_argument("--message", required=True)
    pb.add_argument("--parent", help="default: the pinned revision")

    rp = sub.add_parser("reproduce", help="check the port on a sample")
    rp.add_argument("--work")

    args = parser.parse_args(argv)
    handler = {"store": _cmd_store, "raw": _cmd_raw, "fetch": _cmd_fetch,
               "kblabs": _cmd_kblabs, "rebuild": _cmd_rebuild,
               "stage": _cmd_stage, "ncc": _cmd_ncc, "eno": _cmd_eno,
               "dedup": _cmd_dedup,
               "publish": _cmd_publish, "reproduce": _cmd_reproduce}[args.step]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
