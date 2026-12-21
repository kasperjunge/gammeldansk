"""The corpus store: private bucket objects located through a pinned catalog.

Replaces homerepo's `cloud_data.py` and `bucket_add.py`.

- The bucket holds originals and derived layers, keyed
  `raw/<group>/<sha256>/<name>`. An object's key carries its SHA-256.
- A catalog (`catalog/<sha256>/catalog.json` in the bucket) maps paths
  such as `raw/kb-v1/adl.zip` to `size`, `sha256` and either a bucket
  `key` (optionally a ZIP `member` inside that object) or nothing, in
  which case the file lives in the dataset repo at the pinned revision.
- `pins.json` pins the catalog and the dataset revision. Adding files
  chains a new catalog and rewrites the pin. Old catalogs and objects are
  never deleted.

The HF calls sit behind the small `Remote` port so the logic is tested
without a network. `store_hf.HfRemote` is the adapter.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from .manifest import sha256_file

PINS = Path(__file__).with_name("pins.json")


class Remote(Protocol):
    def private(self) -> bool: ...
    def get_object(self, key: str, dest: Path) -> None: ...
    def get_dataset_file(self, name: str, revision: str, dest: Path) -> None: ...
    def object_sizes(self, keys: list[str]) -> dict[str, int]: ...
    def put_objects(self, items: list[tuple[Path, str]]) -> None: ...


def load_pins(path: Path = PINS) -> dict:
    return json.loads(Path(path).read_bytes())


def save_pins(pins: dict, path: Path = PINS) -> None:
    Path(path).write_text(json.dumps(pins, indent=2) + "\n")


def check(path: Path, item: dict) -> None:
    path = Path(path)
    if path.is_symlink() or path.stat().st_size != item["size"] or (
            sha256_file(path) != item["sha256"]):
        raise ValueError(f"Unexpected file contents: {path.name}")


def select(catalog: dict, prefixes: list[str]) -> dict:
    chosen = {}
    for arg in prefixes:
        prefix = arg.strip("/")
        subset = {k: v for k, v in catalog.items()
                  if k == prefix or k.startswith(prefix + "/")}
        if not subset:
            raise ValueError(f"Unknown path: {arg}")
        chosen.update(subset)
    return chosen


class Store:
    def __init__(self, remote: Remote, pins: dict | None = None,
                 pins_path: Path = PINS):
        self.remote = remote
        self.pins_path = Path(pins_path)
        self.pins = pins or load_pins(self.pins_path)
        self._catalog: dict | None = None

    # Reading

    def catalog(self) -> dict:
        if self._catalog is None:
            if not self.remote.private():
                raise ValueError("Bucket and dataset must be private")
            self._catalog = self._load_catalog(self.pins["catalog"])
        return self._catalog

    def _load_catalog(self, digest: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            self.remote.get_object(f"catalog/{digest}/catalog.json", path)
            if sha256_file(path) != digest:
                raise ValueError("Catalog checksum mismatch")
            return json.loads(path.read_bytes())

    def list(self, prefixes: list[str]) -> dict:
        return select(self.catalog(), prefixes)

    def fetch(self, prefixes: list[str], root: Path) -> list[Path]:
        """Place verified copies under `root` (paths as in the catalog).

        Files already present are checked, not fetched again. Returns the
        files this call created.
        """
        root = Path(root)
        created: list[Path] = []
        groups: dict[str | None, list[tuple[str, dict]]] = defaultdict(list)
        for name, item in self.list(prefixes).items():
            path = root / name
            if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
                raise ValueError(f"Unsafe destination: {name}")
            if path.exists():
                check(path, item)
            else:
                groups[item.get("key")].append((name, item))
        root.mkdir(parents=True, exist_ok=True)
        for key, items in groups.items():
            with tempfile.TemporaryDirectory(dir=root, prefix=".fetch-") as tmp:
                tmp = Path(tmp)
                blob = tmp / "object"
                if key:
                    self.remote.get_object(key, blob)
                    if sha256_file(blob) != key.split("/")[-2]:
                        raise ValueError(f"Bucket checksum mismatch: {key}")
                for name, item in items:
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    source = tmp / "file"
                    if not key:
                        self.remote.get_dataset_file(
                            name, self.pins["revision"], source)
                    elif "member" in item:
                        with zipfile.ZipFile(blob) as z, z.open(item["member"]) as f, \
                                source.open("wb") as out:
                            shutil.copyfileobj(f, out)
                    else:
                        os.link(blob, source)
                    check(source, item)
                    os.replace(source, path)
                    created.append(path)
        return created

    @contextmanager
    def materialized(self, prefixes: list[str], root: Path) -> Iterator[Path]:
        """Fetch for the duration of a block, then delete the unchanged copies."""
        root = Path(root)
        catalog = self.list(prefixes)
        created = self.fetch(prefixes, root)
        try:
            yield root
        finally:
            for path in reversed(created):
                name = path.relative_to(root).as_posix()
                if not path.exists():
                    continue
                try:
                    check(path, catalog[name])
                except ValueError:
                    print(f"Keeping changed file: {name}", flush=True)
                else:
                    path.unlink()
            for folder in sorted({p.parent for p in created},
                                 key=lambda p: len(p.parts), reverse=True):
                while folder != root and folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
                    folder = folder.parent

    def verify(self, prefixes: list[str]) -> int:
        """Every bucket-backed entry exists with the catalogued size."""
        entries = self.list(prefixes)
        keys = sorted({v["key"] for v in entries.values() if v.get("key")})
        sizes = {}
        for i in range(0, len(keys), 500):
            sizes.update(self.remote.object_sizes(keys[i:i + 500]))
        missing = [k for k in keys if k not in sizes]
        if missing:
            raise ValueError(f"{len(missing)} objects missing, e.g. {missing[0]}")
        for name, v in entries.items():
            if v.get("key") and "member" not in v and sizes[v["key"]] != v["size"]:
                raise ValueError(f"Size differs: {name}")
        return len(entries)

    # Writing

    def add(self, local: Path, prefix: str, group: str,
            count: tuple[str, int] | None = None, batch: int = 40) -> str:
        """Upload `local` as catalog paths under `prefix` and chain a catalog.

        A file with a sibling `NAME.json` receipt must have its SHA-256 in
        that receipt. Returns the new catalog digest and updates the pin.
        """
        prefix = prefix.strip("/")
        catalog = dict(self.catalog())
        if any(n == prefix or n.startswith(prefix + "/") for n in catalog):
            raise ValueError(f"Catalog already has {prefix}")
        files = sorted(p for p in Path(local).rglob("*")
                       if p.is_file() and not p.name.endswith(".part"))
        if not files:
            raise ValueError(f"No files in {local}")
        if count:
            suffix, n = count
            found = sum(p.name.endswith(suffix) for p in files)
            if found != n:
                raise ValueError(f"Expected {n} files ending {suffix}, found {found}")
        entries, paths = {}, {}
        for path in files:
            digest = sha256_file(path)
            receipt = path.with_name(path.name + ".json")
            if receipt.is_file() and digest not in receipt.read_text():
                raise ValueError(f"Receipt mismatch: {path.name}")
            name = f"{prefix}/{path.relative_to(local).as_posix()}"
            entries[name] = {"key": f"raw/{group}/{digest}/{path.name}",
                             "sha256": digest, "size": path.stat().st_size}
            paths[name] = path
        keys = [v["key"] for v in entries.values()]
        present = self.remote.object_sizes(keys)
        todo = [(paths[n], v["key"]) for n, v in entries.items()
                if present.get(v["key"]) != v["size"]]
        for i in range(0, len(todo), batch):
            self.remote.put_objects(todo[i:i + batch])
            print(f"uploaded {min(i + batch, len(todo))} of {len(todo)}", flush=True)
        present = self.remote.object_sizes(keys)
        missing = [v["key"] for v in entries.values()
                   if present.get(v["key"]) != v["size"]]
        if missing:
            raise ValueError(f"{len(missing)} objects missing after upload")
        # Spot check: the smallest and the largest object come back intact.
        ranked = sorted((v["size"], n) for n, v in entries.items())
        with tempfile.TemporaryDirectory() as tmp:
            for _, name in {ranked[0], ranked[-1]}:
                target = Path(tmp) / "check"
                self.remote.get_object(entries[name]["key"], target)
                if sha256_file(target) != entries[name]["sha256"]:
                    raise ValueError(f"Download mismatch: {name}")
                target.unlink()
            catalog.update(entries)
            new = Path(tmp) / "catalog.json"
            new.write_text(json.dumps(catalog, indent=2, sort_keys=True))
            digest = sha256_file(new)
            self.remote.put_objects([(new, f"catalog/{digest}/catalog.json")])
        if self._load_catalog(digest) != catalog:
            raise ValueError("New catalog did not round-trip")
        old = self.pins["catalog"]
        self.pins = {**self.pins, "catalog": digest}
        self._catalog = catalog
        save_pins(self.pins, self.pins_path)
        print(f"catalog {old} -> {digest}, {len(catalog)} entries", flush=True)
        return digest
