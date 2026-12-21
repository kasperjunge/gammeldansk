"""Corpus store and manifests against an in-memory remote."""

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gammeldansk.corpus import manifest
from gammeldansk.corpus.store import Store


class FakeRemote:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.dataset: dict[str, bytes] = {}
        self.is_private = True

    def private(self):
        return self.is_private

    def get_object(self, key, dest):
        if key not in self.objects:
            raise FileNotFoundError(key)
        Path(dest).write_bytes(self.objects[key])

    def get_dataset_file(self, name, revision, dest):
        assert revision == "rev"
        Path(dest).write_bytes(self.dataset[name])

    def object_sizes(self, keys):
        return {k: len(self.objects[k]) for k in keys if k in self.objects}

    def put_objects(self, items):
        for path, key in items:
            self.objects[key] = Path(path).read_bytes()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def put_catalog(remote, catalog) -> str:
    body = json.dumps(catalog, indent=2, sort_keys=True).encode()
    remote.objects[f"catalog/{sha(body)}/catalog.json"] = body
    return sha(body)


@pytest.fixture
def world(tmp_path):
    remote = FakeRemote()
    plain = b"plain original"
    remote.objects[f"raw/kb/{sha(plain)}/a.txt"] = plain
    member = b"member text"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("inner/b.txt", member)
    archive = buf.getvalue()
    remote.objects[f"raw/kb/{sha(archive)}/pack.zip"] = archive
    remote.dataset["releases/v0.1/x.parquet"] = b"dataset file"
    catalog = {
        "raw/kb/a.txt": {"key": f"raw/kb/{sha(plain)}/a.txt", "sha256": sha(plain),
                         "size": len(plain)},
        "raw/kb/b.txt": {"key": f"raw/kb/{sha(archive)}/pack.zip",
                         "member": "inner/b.txt", "sha256": sha(member),
                         "size": len(member)},
        "releases/v0.1/x.parquet": {"sha256": sha(b"dataset file"), "size": 12},
    }
    pins = {"bucket": "b", "dataset": "d", "revision": "rev",
            "catalog": put_catalog(remote, catalog)}
    pins_path = tmp_path / "pins.json"
    pins_path.write_text(json.dumps(pins))
    return Store(remote, pins, pins_path), remote, tmp_path


def test_fetch_verifies_and_materialized_cleans_up(world):
    store, _, tmp = world
    root = tmp / "data"
    with store.materialized(["raw", "releases"], root) as r:
        assert (r / "raw/kb/a.txt").read_bytes() == b"plain original"
        assert (r / "raw/kb/b.txt").read_bytes() == b"member text"
        assert (r / "releases/v0.1/x.parquet").read_bytes() == b"dataset file"
    assert not (root / "raw").exists() and not (root / "releases").exists()


def test_materialized_keeps_changed_files(world):
    store, _, tmp = world
    root = tmp / "data"
    with store.materialized(["raw/kb/a.txt"], root) as r:
        (r / "raw/kb/a.txt").write_bytes(b"edited")
    assert (root / "raw/kb/a.txt").read_bytes() == b"edited"


def test_tampered_object_is_refused(world):
    store, remote, tmp = world
    key = store.list(["raw/kb/a.txt"])["raw/kb/a.txt"]["key"]
    remote.objects[key] = b"tampered!!!!!!"
    with pytest.raises(ValueError, match="checksum"):
        store.fetch(["raw/kb/a.txt"], tmp / "data")


def test_unknown_prefix_and_public_store_are_refused(world):
    store, remote, _ = world
    with pytest.raises(ValueError, match="Unknown"):
        store.list(["raw/nope"])
    store._catalog = None
    remote.is_private = False
    with pytest.raises(ValueError, match="private"):
        store.list(["raw"])


def test_add_chains_a_catalog_and_rewrites_the_pin(world):
    store, remote, tmp = world
    old = store.pins["catalog"]
    src = tmp / "new"
    (src / "1850").mkdir(parents=True)
    body = b"month data"
    (src / "1850/1850-01.jsonl.zst").write_bytes(body)
    (src / "1850/1850-01.jsonl.zst.json").write_text(json.dumps({"sha": sha(body)}))
    digest = store.add(src, "sources/test", "test", count=(".jsonl.zst", 1))
    assert digest != old and f"catalog/{old}/catalog.json" in remote.objects
    assert json.loads(store.pins_path.read_text())["catalog"] == digest
    fresh = Store(remote, json.loads(store.pins_path.read_text()), store.pins_path)
    assert "sources/test/1850/1850-01.jsonl.zst" in fresh.list(["sources/test"])
    assert fresh.verify(["sources/test"]) == 2
    with pytest.raises(ValueError, match="already has"):
        fresh.add(src, "sources/test", "test")


def test_add_refuses_a_receipt_mismatch(world):
    store, _, tmp = world
    src = tmp / "bad"
    src.mkdir()
    (src / "f.zst").write_bytes(b"x")
    (src / "f.zst.json").write_text("{}")
    with pytest.raises(ValueError, match="Receipt"):
        store.add(src, "sources/bad", "bad")


def test_manifest_round_trip_and_tamper(tmp_path):
    pq.write_table(pa.table({"text": ["a", "b"]}), tmp_path / "part.parquet")
    m = manifest.make("demo", {"k": 1}, {"in": {"sha256": "0"}}, tmp_path,
                      ["part.parquet"])
    assert m["outputs"]["part.parquet"]["rows"] == 2
    manifest.write(tmp_path, m)
    assert manifest.verify(tmp_path) == 1
    shutil.copy(tmp_path / "part.parquet", tmp_path / "extra.parquet")
    with pytest.raises(ValueError, match="Unlisted"):
        manifest.verify(tmp_path)
    (tmp_path / "extra.parquet").unlink()
    pq.write_table(pa.table({"text": ["a"]}), tmp_path / "part.parquet")
    with pytest.raises(ValueError, match="changed"):
        manifest.verify(tmp_path)
