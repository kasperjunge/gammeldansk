"""HF Hub RunStore: one private HF model repo per run, Juunge/gd-run-<name>.

Why one repo per run: the lease's compare-and-swap uses the commit
`parent_commit` check, which is repo wide. In a shared repo, every commit
from one run would fail the lease writes of all the others. Retention
(history squash, LFS deletion) and clean-up are also per repo.

Repo layout:
- run.json: the run config and recipe hash, written once.
- lease.json: the lease. Its version is the repo head commit.
- slots.json: step, score and SHA-256 of the latest and best checkpoints.
- checkpoints/latest/, checkpoints/best/: portable checkpoints
  (model.safetensors, meta.json).
- records/<session>/metrics-NNNN.jsonl, samples-NNNN.jsonl,
  ledger-NNNN.jsonl: one session per worker start. A part is closed at
  about 1 MB and the next one starts.
- records/<session>/health.jsonl: the last lines of the health log.
- code/: the wheel and config that cloud workers install (see
  compute.code).
- eval/step-NNNNNN.json: checkpoint evaluations from `gd eval`. Written
  without the lease, in one plain commit: a worker's lease write that
  races it gets 412 and retries (heartbeats retry three times, fenced
  commits five), so an eval never costs a worker its lease.

Writes:
- Lease writes are compare-and-swap: create_commit(parent_commit=<the
  head that was read>). The hub refuses a stale parent with HTTP 412.
- Every other write by a worker is fenced: it reads the lease at head,
  checks that it still holds it, and commits with that head as parent.
- Records are buffered in memory and go out with the next lease write
  (each heartbeat) or checkpoint commit. No extra commits.
- The weights are uploaded before the fenced commit, outside the store
  lock, so heartbeats (from a worker thread) keep the lease alive during
  a long upload. The commit itself only references the uploaded object.

Verification and retention (checkpoints):
- The staged checkpoint is hashed locally, committed, then checked on the
  hub: LFS SHA-256 and size of model.safetensors, and the bytes of
  meta.json and slots.json. Only then is the local copy deleted.
- Then the history is squashed and every LFS object that head no longer
  references (older checkpoints, kept by history) is permanently deleted.
  The hub keeps exactly latest and best, plus small text files.

Local cache, under runs/<name>/: scratch/ (staging, one checkpoint) and
cache/ (one fetched checkpoint, evicted after loading). Never both at
once in a worker: the fetched copy is evicted before training starts.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..core import checkpoint as ck
from ..core.lease import Lease, LeaseLost
from ..core.ledger import LedgerRecord
from .port import CheckpointRef

PART_BYTES = 1_000_000
HEALTH_LINES = 200
CK_FILES = (ck.WEIGHTS, ck.META)


__all__ = ["HfHubRunStore", "LeaseLost"]


def _quiet() -> None:
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except ImportError:
        pass


def _status(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None)


class HfHubRunStore:
    def __init__(self, repo: str, name: str, root: str | Path, *,
                 provider: str = "unknown", health_log: Path | None = None,
                 api: Any = None, create: bool = True):
        from huggingface_hub import HfApi

        _quiet()
        self.repo, self.name = repo, name
        self.root = Path(root) / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.api = api or HfApi()
        self.health_log = health_log
        self.session = (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                        + f"-{provider}-{os.urandom(2).hex()}")
        self._token: str | None = None  # the lease this store holds
        self._seen: str | None = None  # token of the lease last read
        self._parts: dict[str, list] = {}  # kind -> [index, lines, dirty]
        self._pending_closed: list[tuple[str, int, list[str]]] = []
        self._health_sent: tuple | None = None
        self._health_mark: tuple | None = None
        # Serialises lease writes, fenced commits and record buffers: a worker
        # heartbeats from a thread while the main thread saves or evaluates.
        self._lock = threading.RLock()
        if create:
            self.api.create_repo(repo, private=True, exist_ok=True)

    # Hub helpers

    def head(self) -> str:
        return self.api.repo_info(self.repo).sha

    def read_text(self, path: str, revision: str | None = None) -> str | None:
        from huggingface_hub.errors import EntryNotFoundError

        tmp = Path(tempfile.mkdtemp(prefix="gd-hf-", dir=self._tmp_root()))
        try:
            local = self.api.hf_hub_download(self.repo, path, revision=revision,
                                             local_dir=tmp)
            return Path(local).read_text(encoding="utf-8")
        except EntryNotFoundError:
            return None
        except Exception as exc:  # older hubs raise a plain 404
            if _status(exc) == 404:
                return None
            raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _tmp_root(self) -> Path:
        path = self.root / "tmp"
        path.mkdir(exist_ok=True)
        return path

    def _commit(self, ops: list, message: str, parent: str | None) -> str | None:
        """Commit; None if the parent is stale (someone else wrote first)."""
        from huggingface_hub.errors import HfHubHTTPError

        try:
            info = self.api.create_commit(self.repo, ops, commit_message=message,
                                          parent_commit=parent)
        except HfHubHTTPError as exc:
            if _status(exc) in (409, 412):
                return None
            raise
        return info.oid

    def _fenced(self, ops_fn, message: str, tries: int = 5) -> str:
        """Commit only while holding the lease. ops_fn(head) builds the ops."""
        with self._lock:
            return self._fenced_locked(ops_fn, message, tries)

    def _fenced_locked(self, ops_fn, message: str, tries: int) -> str:
        if self._token is None:
            raise LeaseLost("This store holds no lease")
        for _ in range(tries):
            head = self.head()
            lease = self._lease_at(head)
            if lease is None or lease.token != self._token:
                self._token = None
                raise LeaseLost("The lease moved to another holder")
            oid = self._commit(ops_fn(head) + self._record_ops(), message, head)
            if oid is not None:
                self._records_sent()
                return oid
        raise RuntimeError("Could not commit after several retries")

    # Run metadata

    def ensure_run(self, config: dict, recipe_hash: str) -> None:
        from huggingface_hub import CommitOperationAdd

        if self.read_text("run.json") is not None:
            return
        body = json.dumps({"name": self.name, "recipe_hash": recipe_hash,
                           "config": config}, indent=1).encode()
        self._commit([CommitOperationAdd("run.json", body)], "Create run", None)

    # Lease

    def _lease_at(self, revision: str) -> Lease | None:
        text = self.read_text("lease.json", revision)
        if not text:
            return None
        d = json.loads(text).get("lease")
        return Lease.from_dict(d) if d else None

    def read_lease(self) -> tuple[Lease | None, str | None]:
        with self._lock:
            head = self.head()
            lease = self._lease_at(head)
            self._seen = lease.token if lease else None
            return lease, head

    def write_lease(self, lease: Lease | None, expected: str | None) -> str | None:
        with self._lock:
            return self._write_lease(lease, expected)

    def _write_lease(self, lease: Lease | None, expected: str | None) -> str | None:
        from huggingface_hub import CommitOperationAdd

        body = json.dumps({"lease": lease.to_dict() if lease else None}).encode()
        ops = [CommitOperationAdd("lease.json", body)]
        mine = self._token is not None and (lease is None or lease.token == self._token)
        if mine:
            ops += self._record_ops()
        what = "Release" if lease is None else f"Lease {lease.holder}"
        oid = self._commit(ops, what, expected)
        if oid is None:
            return None
        if mine:
            self._records_sent()
        if lease is None:
            self._token = None
        elif mine or lease.token != self._seen:
            self._token = lease.token  # a renewal, or a fresh acquire
        # else: a handover request on someone else's lease; not ours
        return oid

    # Checkpoints

    def _slots(self, revision: str | None = None) -> dict:
        text = self.read_text("slots.json", revision)
        return json.loads(text) if text else {}

    def _ref(self, entry: dict | None, slot: str,
             revision: str) -> CheckpointRef | None:
        if not entry:
            return None
        return CheckpointRef(entry["step"], entry["score"], entry["sha256"],
                             f"{revision}:checkpoints/{slot}")

    def latest_checkpoint(self) -> CheckpointRef | None:
        head = self.head()
        return self._ref(self._slots(head).get("latest"), "latest", head)

    def best_checkpoint(self) -> CheckpointRef | None:
        head = self.head()
        return self._ref(self._slots(head).get("best"), "best", head)

    def evict_cache(self) -> None:
        shutil.rmtree(self.root / "cache-ckpt", ignore_errors=True)
        shutil.rmtree(self.root / "tmp", ignore_errors=True)

    def fetch_checkpoint(self, ref: CheckpointRef) -> Path:
        revision, folder = ref.location.split(":", 1)
        self.evict_cache()
        dest = self.root / "cache-ckpt" / f"step-{ref.step}"
        dl = self.root / "cache-ckpt" / "download"
        for name in CK_FILES:
            self.api.hf_hub_download(self.repo, f"{folder}/{name}", revision=revision,
                                     local_dir=dl)
        (dl / folder).rename(dest)
        shutil.rmtree(dl, ignore_errors=True)
        if ck.file_sha256(dest / ck.WEIGHTS) != ref.sha256:
            raise ValueError("Downloaded checkpoint differs from its slot entry")
        return dest

    def fetch_weights(self, ref: CheckpointRef,
                      into: dict | None = None) -> tuple[dict, dict[str, Any]]:
        """Weights by ranged reads of the stored model.safetensors.

        Reads the header and the weight bytes only, a third of the file, and
        writes nothing to disk. The file's SHA-256 can't be checked without
        the moments; meta.json must name the slot's SHA-256, and the hub
        serves LFS objects by content hash.
        """
        revision, folder = ref.location.split(":", 1)
        text = self.read_text(f"{folder}/{ck.META}", revision)
        if text is None:
            raise ValueError("Checkpoint meta.json is missing")
        meta = json.loads(text)
        if meta.get("weights_sha256") != ref.sha256:
            raise ValueError("Checkpoint meta.json differs from its slot entry")
        with self._open_remote(f"{self.repo}@{revision}/{folder}/{ck.WEIGHTS}") as f:
            return ck.read_weights(f, into), meta

    def _open_remote(self, path: str):
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem(token=getattr(self.api, "token", None))
        return fs.open(path, "rb", block_size=16 << 20, cache_type="none")

    def put_checkpoint(self, local: Path, step: int, score: float) -> CheckpointRef:
        from huggingface_hub import CommitOperationAdd

        local = Path(local)
        meta = ck.read_meta(local)
        sha = meta["weights_sha256"]
        if meta["step"] != step or ck.file_sha256(local / ck.WEIGHTS) != sha:
            raise ValueError("Staged checkpoint is damaged")
        size = (local / ck.WEIGHTS).stat().st_size
        entry = {"step": step, "score": score, "sha256": sha}
        state: dict = {}

        def ops(head):
            slots = self._slots(head)
            if slots.get("latest") and slots["latest"]["step"] >= step:
                raise ValueError("Checkpoint is not newer than the latest")
            best = slots.get("best")
            new_best = best is None or score < best["score"]
            state["slots"] = {"latest": entry, "best": entry if new_best else best}
            slots_body = json.dumps(state["slots"], indent=1).encode()
            state["slots_body"] = slots_body
            out = [CommitOperationAdd("slots.json", slots_body)]
            for slot in ("latest", "best") if new_best else ("latest",):
                for name in CK_FILES:
                    out.append(CommitOperationAdd(f"checkpoints/{slot}/{name}",
                                                  str(local / name)))
            return out

        self._preupload(local / ck.WEIGHTS)
        oid = self._fenced(ops, f"Checkpoint step {step}")
        self._verify(oid, sha, size, (local / ck.META).read_bytes(),
                     state["slots_body"], state["slots"])
        shutil.rmtree(local)
        self.prune()
        return CheckpointRef(step, score, sha, f"{oid}:checkpoints/latest")

    def _preupload(self, weights: Path) -> None:
        """Upload the weights now, unlocked. The commit then finds them stored."""
        from huggingface_hub import CommitOperationAdd

        if self._token is None:
            raise LeaseLost("This store holds no lease")
        preupload = getattr(self.api, "preupload_lfs_files", None)
        if preupload is not None:
            preupload(self.repo, [CommitOperationAdd(
                f"checkpoints/latest/{ck.WEIGHTS}", str(weights))])

    def _verify(self, oid, sha, size, meta_bytes, slots_body, slots) -> None:
        slots_now = self.read_text("slots.json", oid)
        if slots_now is None or slots_now.encode() != slots_body:
            raise ValueError("slots.json on the hub differs from what was sent")
        for slot in ("latest", "best"):
            entry = slots[slot]
            if entry["sha256"] != sha:
                continue
            path = f"checkpoints/{slot}/{ck.WEIGHTS}"
            info = self.api.get_paths_info(self.repo, [path], expand=True,
                                           revision=oid)
            if not info or not info[0].lfs:
                raise ValueError(f"{path} is missing on the hub")
            if info[0].lfs.sha256 != sha or info[0].size != size:
                raise ValueError(f"{path} on the hub failed verification")
            meta_now = self.read_text(f"checkpoints/{slot}/{ck.META}", oid)
            if meta_now is None or meta_now.encode() != meta_bytes:
                raise ValueError(f"{slot} meta.json on the hub differs")

    def storage(self) -> dict:
        """Real LFS storage, history included, and what head references."""
        files = list(self.api.list_lfs_files(self.repo))
        keep = self._referenced_lfs()
        return {"lfs_files": len(files), "lfs_bytes": sum(f.size for f in files),
                "unreferenced": [f.file_oid for f in files if f.file_oid not in keep]}

    def _referenced_lfs(self) -> set[str]:
        paths = [f"checkpoints/{s}/{ck.WEIGHTS}" for s in ("latest", "best")]
        files = [f.rfilename for f in self.api.model_info(self.repo).siblings or []]
        paths += [f for f in files if f.startswith("code/")]
        info = self.api.get_paths_info(self.repo, paths, expand=True)
        return {f.lfs.sha256 for f in info if getattr(f, "lfs", None)}

    def prune(self) -> dict:
        """Retention: squash history, then delete LFS objects head doesn't use.

        Runs after a verified checkpoint commit. The lease may move during the
        squash only through a CAS commit, which the squash keeps (it keeps
        head's tree), so no state is lost.
        """
        files = list(self.api.list_lfs_files(self.repo))
        keep = self._referenced_lfs()
        old = [f for f in files if f.file_oid not in keep]
        if old:
            self.api.super_squash_history(self.repo, commit_message="Squash history")
            self.api.permanently_delete_lfs_files(self.repo, old)
        return {"deleted": len(old), "deleted_bytes": sum(f.size for f in old),
                "kept_bytes": sum(f.size for f in files if f.file_oid in keep)}

    # Records

    def _append(self, kind: str, lines: list[str]) -> None:
        with self._lock:
            self._append_locked(kind, lines)

    def _append_locked(self, kind: str, lines: list[str]) -> None:
        part = self._parts.setdefault(kind, [0, [], False])
        if part[1] and sum(len(x) + 1 for x in part[1]) > PART_BYTES:
            self._pending_closed.append((kind, part[0], list(part[1])))
            part[0], part[1] = part[0] + 1, []
        part[1].extend(lines)
        part[2] = True

    def _record_ops(self) -> list:
        from huggingface_hub import CommitOperationAdd

        ops = []
        base = f"records/{self.session}"
        for kind, index, lines in self._pending_closed:
            body = ("\n".join(lines) + "\n").encode()
            ops.append(CommitOperationAdd(f"{base}/{kind}-{index:04d}.jsonl", body))
        for kind, (index, lines, dirty) in self._parts.items():
            if dirty and lines:
                body = ("\n".join(lines) + "\n").encode()
                ops.append(CommitOperationAdd(f"{base}/{kind}-{index:04d}.jsonl", body))
        if self.health_log and self.health_log.exists():
            stat = self.health_log.stat()
            mark = (stat.st_size, stat.st_mtime)
            if mark != self._health_sent:
                tail = self.health_log.read_text().splitlines()[-HEALTH_LINES:]
                ops.append(CommitOperationAdd(f"{base}/health.jsonl",
                                              ("\n".join(tail) + "\n").encode()))
                self._health_mark = mark
        return ops

    def _records_sent(self) -> None:
        self._pending_closed = []
        for part in self._parts.values():
            part[2] = False
        if self._health_mark:
            self._health_sent = self._health_mark

    def append_metrics(self, rows: list[dict[str, Any]]) -> None:
        self._append("metrics", [json.dumps(r, allow_nan=False) for r in rows])

    def append_samples(self, step: int, samples: list[dict[str, Any]]) -> None:
        self._append("samples", [json.dumps({"step": step, "samples": samples},
                                            ensure_ascii=False)])

    def append_ledger(self, record: LedgerRecord) -> None:
        self._append("ledger", [record.to_json()])

    def put_eval(self, step: int, result: dict[str, Any], tries: int = 5) -> str:
        """One unfenced commit of eval/step-NNNNNN.json. Needs no lease."""
        from huggingface_hub import CommitOperationAdd

        path = f"eval/step-{step:06d}.json"
        body = json.dumps(result, indent=1, ensure_ascii=False,
                          allow_nan=False).encode()
        for attempt in range(tries):
            if self._commit([CommitOperationAdd(path, body)], f"Eval step {step}",
                            None) is not None:
                return f"{self.repo}/{path}"
            time.sleep(2 ** attempt)
        raise RuntimeError("Could not commit the evaluation")

    def read_eval(self, step: int) -> dict[str, Any] | None:
        text = self.read_text(f"eval/step-{step:06d}.json")
        return json.loads(text) if text else None

    def eval_steps(self) -> list[int]:
        from huggingface_hub.errors import EntryNotFoundError

        try:
            tree = self.api.list_repo_tree(self.repo, path_in_repo="eval")
            names = [e.path.rsplit("/", 1)[-1] for e in tree]
        except EntryNotFoundError:
            return []
        except Exception as exc:  # older hubs raise a plain 404
            if _status(exc) == 404:
                return []
            raise
        return sorted(int(n[5:-5]) for n in names
                      if n.startswith("step-") and n.endswith(".json"))

    def flush(self) -> None:
        """Push buffered records now (fenced). No-op if nothing is pending."""
        with self._lock:
            if self._token is not None and self._record_ops():
                self._fenced(lambda head: [], "Records")

    # Local space

    def scratch_dir(self) -> Path:
        path = self.root / "scratch"
        path.mkdir(exist_ok=True)
        return path

    def clear_scratch(self) -> None:
        shutil.rmtree(self.root / "scratch", ignore_errors=True)
        self.evict_cache()

    def delete_local(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
