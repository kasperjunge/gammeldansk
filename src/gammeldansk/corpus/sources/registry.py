"""Where each original came from, and a fallback fetcher for direct ones.

The bucket copy is authoritative: `gd corpus store fetch` is the normal
way to get an original. Use this only to re-derive an original from its
publisher, for example to check that a publisher still serves it.
See registry.json for the three kinds (direct, recompressed, assembled).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from ..manifest import sha256_file

REGISTRY = Path(__file__).with_name("registry.json")
AGENT = {"User-Agent": "gammeldansk-research-fetch/1.0"}


def load() -> dict:
    return json.loads(REGISTRY.read_bytes())["sources"]


def fetch(name: str, dest: Path, opener=None) -> dict:
    """Download one original. Direct ones must match the catalogued SHA-256.

    A recompressed one is written zstd-compressed with a new digest, which
    is returned; add it with `gd corpus store add` if it should be kept.
    """
    entry = load()[name]
    if entry["kind"] == "assembled":
        raise ValueError(f"{name} was assembled by a one-off script; use the bucket")
    opener = opener or (lambda url: urlopen(Request(url, headers=AGENT), timeout=600))
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with opener(entry["url"]) as r, tmp.open("wb") as f:
            if entry["kind"] == "direct":
                shutil.copyfileobj(r, f, length=1 << 20)
            else:
                import zstandard

                with zstandard.ZstdCompressor(level=10).stream_writer(
                        f, closefd=False) as z:
                    shutil.copyfileobj(r, z, length=1 << 20)
        digest = sha256_file(tmp)
        if entry["kind"] == "direct" and digest != entry["sha256"]:
            raise ValueError(f"{name}: the publisher's file has changed")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return {"name": name, "kind": entry["kind"], "sha256": digest,
            "bytes": dest.stat().st_size, "url": entry["url"]}
