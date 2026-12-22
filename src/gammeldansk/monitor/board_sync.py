"""Board sync: pull every run's records from HF into one local TensorBoard.

Workers on any provider push records/<session>/*.jsonl to the run's repo
(runs.hf_hub). This pulls them into <logdir>/<run>/, one TensorBoard run
per training run, so the lines continue across providers. Only new lines
are written. A session that starts at or before the last written step
(a resume after a crash) first marks a restart, so TensorBoard drops the
orphaned points.

State per run: <logdir>/.sync/<run>.json, with lines written per file.
Checkpoint evaluations (eval/step-NNNNNN.json from `gd eval`) become two
scalars and one text entry at their step. They are written in step order;
a file seen before is not written again.

Runs named in <logdir>/.hidden (one per line) are skipped.
Delete a run's folder and its state file to rebuild it from scratch.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path

from ..eval import checkpoint as checkpoint_eval
from ..eval.samples import markdown
from .port import (
    EVAL_BPB,
    EVAL_LOSS,
    EVAL_SAMPLES,
    PERCENT,
    PROVIDER,
    PROVIDER_CODES,
    SAMPLES,
    SPEED,
    TRAIN_LOSS,
    TRAIN_LR,
    VALIDATION,
)

PREFIX = "gd-run-"
FILE = re.compile(r"records/([^/]+)/(metrics|samples)-(\d+)\.jsonl$")
EVAL_FILE = re.compile(r"eval/step-(\d+)\.json$")


def _wall(row: dict) -> float | None:
    try:
        return datetime.fromisoformat(row["time"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return None


def list_runs(owner: str = "Juunge", api=None) -> list[str]:
    from huggingface_hub import HfApi

    api = api or HfApi()
    return sorted(m.id for m in api.list_models(author=owner, search=PREFIX)
                  if m.id.split("/", 1)[1].startswith(PREFIX))


class RunSync:
    def __init__(self, repo: str, logdir: Path, api):
        self.repo, self.api = repo, api
        self.run = repo.split("/", 1)[1][len(PREFIX):]
        self.dir = Path(logdir) / self.run
        self.state_path = Path(logdir) / ".sync" / f"{self.run}.json"
        self.state = (json.loads(self.state_path.read_text())
                      if self.state_path.exists() else
                      {"files": {}, "last_step": 0, "provider": None, "layout": False})
        self.board = None

    def _tb(self):
        if self.board is None:
            from .tensorboard import TensorBoard

            self.board = TensorBoard(self.dir)
        return self.board

    def _files(self) -> list[tuple[str, str, str, int, str]]:
        """(session, kind, part, path, blob id) for each record file, in order."""
        from huggingface_hub.errors import EntryNotFoundError

        try:
            tree = self.api.list_repo_tree(self.repo, path_in_repo="records",
                                           recursive=True)
            entries = [(e.path, e.blob_id) for e in tree if hasattr(e, "blob_id")]
        except EntryNotFoundError:
            return []
        out = []
        for path, blob in entries:
            m = FILE.match(path)
            if m:
                out.append((m.group(1), m.group(2), int(m.group(3)), path, blob))
        # Sessions start with a UTC stamp; metrics before samples in a session.
        return sorted(out, key=lambda x: (x[0], x[1], x[2]))

    def _read(self, path: str) -> list[str]:
        import shutil
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="gd-sync-"))
        try:
            local = self.api.hf_hub_download(self.repo, path, local_dir=tmp)
            return Path(local).read_text(encoding="utf-8").splitlines()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def sync(self) -> int:
        """Write new points. Returns the number of new rows."""
        files = self._files()
        seen = self.state["files"]
        new_rows = 0
        for session, kind, _part, path, blob in files:
            entry = seen.get(path, {"blob": None, "lines": 0})
            if entry["blob"] == blob:
                continue
            lines = self._read(path)
            for line in lines[entry["lines"]:]:
                if line.strip():
                    self._write(session, kind, json.loads(line))
                    new_rows += 1
            seen[path] = {"blob": blob, "lines": len(lines)}
            self._save()
        return new_rows + self._sync_evals()

    def _sync_evals(self) -> int:
        from huggingface_hub.errors import EntryNotFoundError

        try:
            tree = self.api.list_repo_tree(self.repo, path_in_repo="eval")
            entries = [(e.path, e.blob_id) for e in tree if hasattr(e, "blob_id")]
        except EntryNotFoundError:
            return 0
        seen = self.state.setdefault("evals", {})
        found = sorted((int(m.group(1)), path) for path, blob in entries
                       if (m := EVAL_FILE.match(path)) and seen.get(path) != blob)
        blobs = dict(entries)
        for step, path in found:
            result = json.loads("\n".join(self._read(path)))
            tb, v = self._tb(), result["validation"]
            tb.wall = _wall(result)
            tb.scalars(step, {EVAL_LOSS: v["loss"], EVAL_BPB: v.get("bpb")})
            tb.text(step, EVAL_SAMPLES, checkpoint_eval.markdown(result))
            seen[path] = blobs[path]
            self._save()
        return len(found)

    def _save(self) -> None:
        if self.board is not None:
            self.board.writer.flush()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.state_path)

    def _write(self, session: str, kind: str, row: dict) -> None:
        tb, st = self._tb(), self.state
        step = int(row.get("step", 0))
        tb.wall = _wall(row)
        if not st["layout"]:
            tb.layout(max(step, 1))
            st["layout"] = True
        if kind == "samples":
            tb.text(step, SAMPLES, markdown(row["samples"]))
            return
        if st.get("session") != session:
            if step <= st["last_step"]:
                tb.restart(step)  # resumed from an earlier checkpoint
            st["session"] = session
        if "loss" in row:
            provider = row.get("provider", "unknown")
            values = {TRAIN_LOSS: row["loss"], TRAIN_LR: row["lr"],
                      PERCENT: 100 * row.get("progress", 0.0),
                      SPEED: row.get("tokens_per_s", 0.0),
                      PROVIDER: PROVIDER_CODES.get(provider, 0)}
            tb.scalars(step, values)
            if provider != st["provider"]:
                tb.text(step, "provider", f"{provider} ({row.get('backend', '?')})")
                st["provider"] = provider
        elif "val_loss" in row:
            values = {VALIDATION + "overall": row["val_loss"]}
            values.update({VALIDATION + g: v
                           for g, v in row.get("val_genres", {}).items()})
            tb.scalars(step, values)
        else:
            return  # coverage rows stay in the records
        st["last_step"] = max(st["last_step"], step)

    def close(self) -> None:
        if self.board is not None:
            self.board.close()
            self.board = None


def sync_all(logdir: str | Path, repos: list[str] | None = None, api=None,
             log=print, open_runs: dict | None = None) -> dict[str, int]:
    """Sync every run. Pass the same `open_runs` dict to keep writers open
    between calls (one event file per run instead of one per sync)."""
    from huggingface_hub import HfApi

    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    api = api or HfApi()
    keep = open_runs is not None
    open_runs = open_runs if keep else {}
    out = {}
    hidden_file = Path(logdir) / ".hidden"
    hidden = (set(hidden_file.read_text().split()) if hidden_file.exists() else set())
    for repo in repos or list_runs(api=api):
        if repo.split("/", 1)[-1].removeprefix(PREFIX) in hidden:
            continue
        try:
            if repo not in open_runs:
                open_runs[repo] = RunSync(repo, Path(logdir), api)
            out[repo] = open_runs[repo].sync()
        except Exception as exc:  # one broken run must not stop the others
            log(json.dumps({"event": "sync_error", "repo": repo,
                            "error": type(exc).__name__}))
            bad = open_runs.pop(repo, None)
            if bad:
                bad.close()
    if not keep:
        for run in open_runs.values():
            run.close()
    return out
