"""gd corpus: one entry per pipeline step. Adapters are wired here.

    gd corpus store list|fetch|verify PREFIX ...    the pinned bucket catalog
    gd corpus store add DIR PREFIX GROUP            upload and chain a catalog
    gd corpus fetch list|get PATH ...               originals from their publishers
    gd corpus kblabs plan|fetch|verify --years A-B  the KB Labs newspaper export
    gd corpus raw build|verify                      the raw corpus (no filtering)
    gd corpus rebuild --years A-B                   KB Labs months to Parquet
    gd corpus filter press ...                      the v0.6 press criteria
    gd corpus dedup ...                             the 5-gram near-copy rule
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

    args = parser.parse_args(argv)
    handler = {"store": _cmd_store, "raw": _cmd_raw}[args.step]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
