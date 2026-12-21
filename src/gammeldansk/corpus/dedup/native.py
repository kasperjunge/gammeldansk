"""The C++ near-copy tools, for whole releases.

- `posting_index` reads reference rows (`A` + text) and writes immutable
  posting blocks: built once per retained shard, reusable.
- `query_index` reads candidate (`N`) and held (`X`) rows, merges them
  against the given posting files in order and then against each other,
  and writes one 16-byte decision per candidate.

Same rule as `grams.Deduper` with rule "v011"; tests check they agree.
The tools are compiled on first use into a cache folder (needs C++17).
"""

from __future__ import annotations

import hashlib
import struct
import subprocess
from collections.abc import Iterable
from pathlib import Path

from .grams import Decision

HERE = Path(__file__).with_name("native")
SOURCES = ("grams.hpp", "posting_index.cpp", "query_index.cpp")
COMMAND = ("c++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-pedantic")
DECISION = struct.Struct("=IIII")


def _digest() -> str:
    h = hashlib.sha256()
    for name in SOURCES:
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:16]


def compile_tools(cache: Path) -> dict[str, Path]:
    folder = Path(cache) / f"dedup-{_digest()}"
    folder.mkdir(parents=True, exist_ok=True)
    tools = {}
    for name in ("posting_index", "query_index"):
        exe = folder / name
        if not exe.exists():
            tmp = folder / (name + ".tmp")
            subprocess.run([*COMMAND, str(HERE / f"{name}.cpp"), "-o", str(tmp)],
                           check=True)
            tmp.replace(exe)
        tools[name] = exe
    return tools


def _line(mode: str, text: str) -> bytes:
    if "\n" in text or "\r" in text:
        raise ValueError("Row text must be one line")
    return (mode + text.casefold() + "\n").encode()


def _pipe(exe: Path, args: list[str], lines: Iterable[bytes], out) -> int:
    n = 0
    with subprocess.Popen([str(exe), *args], stdin=subprocess.PIPE, stdout=out) as p:
        for line in lines:
            p.stdin.write(line)
            n += 1
        p.stdin.close()
        if p.wait():
            raise RuntimeError(f"{exe.name} failed")
    return n


def build_index(tools: dict, texts: Iterable[str], out: Path) -> int:
    """Posting blocks for reference texts, in order. Returns the row count."""
    with Path(out).open("xb") as f:
        return _pipe(tools["posting_index"], [], (_line("A", t) for t in texts), f)


def query(tools: dict, indexes: list[Path], rows: Iterable[tuple[str, bool]],
          out: Path) -> list[Decision]:
    """Decisions for (text, held) candidates against `indexes`, in order."""
    with Path(out).open("xb") as f:
        n = _pipe(tools["query_index"], [str(p) for p in indexes],
                  (_line("X" if held else "N", t) for t, held in rows), f)
    # The stream starts with one record per reference row, then candidates.
    data = Path(out).read_bytes()
    if len(data) % DECISION.size or len(data) < DECISION.size * n:
        raise RuntimeError("Incomplete decision stream")
    tail = data[len(data) - DECISION.size * n:]
    return [Decision(*d) for d in DECISION.iter_unpack(tail)]
