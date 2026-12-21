"""Publishing a release folder, against a fake HF API."""

from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gammeldansk.corpus import manifest, publish


class FakeApi:
    def __init__(self, existing=()):
        self.existing = set(existing)
        self.commits = []
        self.private = True
        self.corrupt = None

    def dataset_info(self, repo):
        return SimpleNamespace(private=self.private)

    def list_repo_files(self, repo, repo_type, revision):
        assert revision == "parent"
        return sorted(self.existing)

    def create_commit(self, repo, ops, commit_message, repo_type, parent_commit):
        self.commits.append({o.path_in_repo: o.path_or_fileobj for o in ops})
        return SimpleNamespace(oid="newrev")

    def get_paths_info(self, repo, paths, repo_type, revision):
        assert revision == "newrev"
        out = []
        for p, src in self.commits[-1].items():
            d = manifest.describe(src)
            sha = "0" * 64 if p == self.corrupt else d["sha256"]
            out.append(SimpleNamespace(path=p, size=d["bytes"],
                                       lfs=SimpleNamespace(sha256=sha)))
        return out


@pytest.fixture
def folder(tmp_path):
    pq.write_table(pa.table({"text": ["a"]}), tmp_path / "early.parquet")
    manifest.write(tmp_path, manifest.make("release", {}, {}, tmp_path,
                                           ["early.parquet"]))
    return tmp_path


def test_publish_adds_files_and_checks_them(folder):
    api = FakeApi(existing={"releases/v0.14/prose.parquet"})
    rev = publish.publish(api, "r", folder, "releases/v0.15", "msg", "parent")
    assert rev == "newrev"
    assert set(api.commits[0]) == {"releases/v0.15/early.parquet",
                                   "releases/v0.15/manifest.json"}


def test_publish_refuses_overwrites_public_repos_and_bad_uploads(folder):
    with pytest.raises(ValueError, match="Already"):
        publish.publish(FakeApi(existing={"releases/v0.15/early.parquet"}), "r",
                        folder, "releases/v0.15", "m", "parent")
    api = FakeApi()
    api.private = False
    with pytest.raises(ValueError, match="private"):
        publish.publish(api, "r", folder, "releases/v0.15", "m", "parent")
    api = FakeApi()
    api.corrupt = "releases/v0.15/early.parquet"
    with pytest.raises(ValueError, match="Checksum"):
        publish.publish(api, "r", folder, "releases/v0.15", "m", "parent")
