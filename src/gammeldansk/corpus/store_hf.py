"""Hugging Face adapter for the corpus store: the bucket and the dataset repo."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path


class HfRemote:
    def __init__(self, bucket: str, dataset: str, api=None):
        from huggingface_hub import HfApi

        self.bucket, self.dataset = bucket, dataset
        self.api = api or HfApi()

    def private(self) -> bool:
        return bool(self.api.dataset_info(self.dataset).private
                    and self.api.bucket_info(self.bucket).private)

    def get_object(self, key: str, dest: Path) -> None:
        self.api.download_bucket_files(self.bucket, [(key, Path(dest))],
                                       raise_on_missing_files=True)

    def get_dataset_file(self, name: str, revision: str, dest: Path) -> None:
        dest = Path(dest)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            got = self.api.hf_hub_download(self.dataset, name, repo_type="dataset",
                                           revision=revision, local_dir=tmp)
            shutil.move(got, dest)

    def object_sizes(self, keys: list[str]) -> dict[str, int]:
        infos = self.api.get_bucket_paths_info(self.bucket, keys)
        return {f.path: f.size for f in infos}

    def put_objects(self, items: list[tuple[Path, str]]) -> None:
        self.api.batch_bucket_files(self.bucket, add=[(str(p), k) for p, k in items])


def open_store():
    from .store import Store, load_pins

    pins = load_pins()
    return Store(HfRemote(pins["bucket"], pins["dataset"]), pins)
