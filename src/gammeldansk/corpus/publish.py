"""Publish a release folder as a new revision of the private dataset repo.

The folder holds the release shards (`<source>.parquet`), `removed.parquet`
and `manifest.json`. One commit adds it under `releases/v0.<N>/`. Nothing
already in the repo is changed or deleted, so every earlier revision,
including the one training is pinned to, stays as it was.

After the commit, the size and LFS SHA-256 of every uploaded file are
read back at the new revision and compared with the manifest. The new
revision is printed; training picks it up only when a run config pins it.
"""

from __future__ import annotations

from pathlib import Path

from . import manifest as mf


def plan(folder: Path, path_in_repo: str) -> dict[str, dict]:
    folder = Path(folder)
    m = mf.read(folder)
    mf.verify(folder, m)
    files = {f"{path_in_repo}/{name}": m["outputs"][name] for name in m["outputs"]}
    files[f"{path_in_repo}/manifest.json"] = mf.describe(folder / "manifest.json")
    return files


def publish(api, repo: str, folder: Path, path_in_repo: str, message: str,
            parent: str) -> str:
    """Commit `folder` on top of `parent` and return the new revision."""
    from huggingface_hub import CommitOperationAdd

    path_in_repo = path_in_repo.strip("/")
    if not api.dataset_info(repo).private:
        raise ValueError("The dataset must be private")
    files = plan(folder, path_in_repo)
    existing = set(api.list_repo_files(repo, repo_type="dataset", revision=parent))
    clash = [p for p in files if p in existing]
    if clash:
        raise ValueError(f"Already in the dataset: {clash[:3]}")
    ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(
        Path(folder) / p[len(path_in_repo) + 1:])) for p in sorted(files)]
    info = api.create_commit(repo, ops, commit_message=message, repo_type="dataset",
                             parent_commit=parent)
    revision = info.oid
    check(api, repo, revision, files)
    return revision


def check(api, repo: str, revision: str, files: dict[str, dict]) -> None:
    infos = api.get_paths_info(repo, sorted(files), repo_type="dataset",
                               revision=revision)
    got = {i.path: i for i in infos}
    for path, want in files.items():
        info = got.get(path)
        if info is None or info.size != want["bytes"]:
            raise ValueError(f"Missing or wrong size after upload: {path}")
        lfs = getattr(info, "lfs", None)
        if lfs is not None and lfs.sha256 != want["sha256"]:
            raise ValueError(f"Checksum differs after upload: {path}")
