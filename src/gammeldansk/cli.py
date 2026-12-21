"""gd: the one command line entry point. Adapters are wired here."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gd", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("config", help="Print a resolved run config")
    show.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    if args.command == "config":
        import json

        from .core import config

        c = config.load(args.run)
        print(json.dumps({"recipe_hash": c.recipe_hash(),
                          "params": c.model.parameter_count(), **c.to_dict()},
                         indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
