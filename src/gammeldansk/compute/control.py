"""The control repo: a small private HF repo that tells cloud sessions what to do.

`Juunge/gd-control` holds:
- next.json: the run the next cloud session should train,
  {run, run_repo, provider, requested_at, code}. `gd colab` and the
  orchestrator write it when they start Colab. The notebook reads it when
  RUN is empty, so whoever opens the notebook types nothing.
- sessions/<run>/<provider>.json: what a cloud session last said about
  itself, {run, provider, host, state, at, deadline, rc}. The bootstrap
  writes it when it starts and when the worker exits. `gd status` reads it
  for the deadline and to see a session that is still installing.

No secrets go here. One commit per write, never on a hot path.
"""

from __future__ import annotations

import json
import time
from typing import Any

CONTROL_REPO = "Juunge/gd-control"
NEXT = "next.json"


def session_path(run: str, provider: str) -> str:
    return f"sessions/{run}/{provider}.json"


def _read(api, repo: str, path: str, revision: str | None = None) -> dict | None:
    import tempfile

    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    with tempfile.TemporaryDirectory(prefix="gd-control-") as tmp:
        try:
            local = api.hf_hub_download(repo, path, revision=revision, local_dir=tmp)
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) == 404:
                return None
            raise
        with open(local, encoding="utf-8") as f:
            return json.load(f)


def write_next(run: str, run_repo: str, provider: str, code: str = "", *,
               repo: str = CONTROL_REPO, api=None, now: float | None = None) -> dict:
    """Point the next cloud session at a run."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = api or HfApi()
    note = {"run": run, "run_repo": run_repo, "provider": provider,
            "requested_at": time.time() if now is None else now, "code": code}
    api.create_repo(repo, private=True, exist_ok=True)
    api.create_commit(repo, [CommitOperationAdd(NEXT, json.dumps(note).encode())],
                      commit_message=f"Next: {run} on {provider}")
    return note


def read_next(*, repo: str = CONTROL_REPO, api=None) -> dict | None:
    from huggingface_hub import HfApi

    return _read(api or HfApi(), repo, NEXT)


def read_session(run: str, provider: str, *, repo: str = CONTROL_REPO,
                 api=None) -> dict[str, Any] | None:
    from huggingface_hub import HfApi

    return _read(api or HfApi(), repo, session_path(run, provider))
