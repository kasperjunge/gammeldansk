"""Kaggle provider: run the worker in a private Kaggle notebook (kernel).

- start: publish the code to the run repo (compute.code), then push a new
  version of the private kernel <user>/gammeldansk-worker with a GPU and a
  session timeout. The kernel reads the HF token from the private dataset
  <user>/gd-worker-config (`gd kaggle token`), attached as a dataset source,
  installs the wheel and runs `gd worker` with a deadline before the
  session limit. Kaggle secrets work in the editor but not in versions
  pushed through the API (400 from the secrets service, 2026-12-22), so
  the secret (HF_WRITE_TOKEN) is only a fallback.
- status: the latest kernel version's state.
- stop: Kaggle's API can't cancel a running session, so stop goes through
  the lease: a "stop" handover request, which the worker honours at its
  next heartbeat with a final checkpoint. The session timeout is the
  backstop.
- quota: Kaggle's quota API (30 h a week). If it fails, an estimate from
  our own start log (runs/providers/kaggle-usage.jsonl). Zero until
  `gd kaggle preflight` has passed (GPU, internet, secret, HF access), so
  the orchestrator never starts a kernel that can't train.

One GPU: CUDA_VISIBLE_DEVICES=0, also on T4 x2. Prefer T4 over P100:
recent PyTorch wheels dropped P100 (sm_60) kernels.

No retries here. The orchestrator decides what to start, and it blocks a
provider after an error until Kasper resets it.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .code import BOOTSTRAP, CLOUD_LEASE_SECONDS

SLUG = "gammeldansk-worker"
MARK = "# gammeldansk managed worker: "
WEEK = 7 * 24 * 3600
FREE_WEEKLY = 30 * 3600
MAX_SESSION = 12 * 3600
TOKEN_DATASET = "gd-worker-config"
TOKEN_FILE = "config"


def token_code(secret: str) -> str:
    """Kernel code that defines gd_token() -> (token or None, source or error).
    The dataset file first, then the Kaggle secret."""
    return f"""import glob
def gd_token():
    for path in glob.glob("/kaggle/input/**/{TOKEN_FILE}", recursive=True):
        token = open(path).read().strip()
        if token:
            return token, "dataset"
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret({secret!r}), "secret"
    except Exception as exc:
        cause = exc.__cause__
        return None, f"no dataset file; secret: {{type(cause or exc).__name__}} {{getattr(cause, 'code', '')}}"
"""


def kernel_code(run_repo: str, session_seconds: float, margin_seconds: float,
                wait_lease: float, token_secret: str) -> str:
    return f"""{MARK}{run_repo}
import os, shutil, time
T0 = time.time()
{token_code(token_secret)}
token, source = gd_token()
if not token:
    raise SystemExit("No HF token: " + source)
os.environ["HF_TOKEN"] = token
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
if not torch.cuda.is_available():  # e.g. an account without GPU access
    raise SystemExit("No CUDA GPU in this Kaggle session")
{BOOTSTRAP}
rc = gd_worker({run_repo!r}, "kaggle", T0 + {session_seconds - margin_seconds:.0f},
               {wait_lease:.0f}, "/tmp/gd", lease_seconds={CLOUD_LEASE_SECONDS})
shutil.rmtree("/tmp/gd", ignore_errors=True)
if rc:
    raise SystemExit(rc)
"""


def preflight_code(secret: str, repo: str) -> str:
    return f"""{MARK}preflight
import os, socket
try:
    socket.gethostbyname("huggingface.co")
    print("GD_NET ok", flush=True)
except Exception as exc:
    print("GD_NET", type(exc).__name__, flush=True)
import torch
print("GD_GPU", "ok" if torch.cuda.is_available() else "none", flush=True)
{token_code(secret)}
token, source = gd_token()
print("GD_DETAIL token_source", source, flush=True)
print("GD_SECRET", "present" if token else "missing", flush=True)
if token:
    from huggingface_hub import HfApi
    try:
        HfApi(token=token).model_info({repo!r})
        print("GD_HF", "ok", flush=True)
    except Exception as exc:
        print("GD_HF", type(exc).__name__, flush=True)
"""


class KaggleProvider:
    name = "kaggle"

    def __init__(self, repo_root: Path, runs_dir: Path, *,
                 accelerator: str = "NvidiaTeslaT4",
                 token_secret: str = "HF_WRITE_TOKEN",
                 session_seconds: float = 11 * 3600, margin_seconds: float = 900,
                 wait_lease: float = 1800, request_stop=None):
        self.repo_root, self.runs_dir = Path(repo_root), Path(runs_dir)
        self.accelerator, self.token_secret = accelerator, token_secret
        self.session_seconds = min(session_seconds, MAX_SESSION)
        self.margin_seconds, self.wait_lease = margin_seconds, wait_lease
        self.request_stop = request_stop  # callable(run) -> bool, from cli
        self.usage_log = self.runs_dir / "providers" / "kaggle-usage.jsonl"
        self._api_obj = None

    # Kaggle API

    def _api(self):
        if self._api_obj is None:
            from kaggle import api

            api.authenticate()
            self._api_obj = api
        return self._api_obj

    def ref(self) -> str:
        user = self._api().get_config_value("username")
        if not user or not re.fullmatch(r"[A-Za-z0-9_-]+", user):
            raise RuntimeError("No Kaggle username in the Kaggle config")
        return f"{user}/{SLUG}"

    def token_dataset(self) -> str:
        return self.ref().split("/")[0] + "/" + TOKEN_DATASET

    def upload_token(self, token: str) -> str:
        """Create or update the private dataset that holds the HF token, with
        old versions deleted. The local copy lives in a 0700 temp folder and is
        deleted at once."""
        if not re.fullmatch(r"hf_[A-Za-z0-9]{20,}", token.strip()):
            raise ValueError("That doesn't look like an HF token")
        ref = self.token_dataset()
        folder = Path(tempfile.mkdtemp(prefix="gd-token-"))
        try:
            (folder / TOKEN_FILE).write_text(token.strip())
            (folder / TOKEN_FILE).chmod(0o600)
            (folder / "dataset-metadata.json").write_text(json.dumps({
                "id": ref, "title": "gd worker config", "licenses": [{"name": "other"}]}))
            api = self._api()
            try:
                api.dataset_status(ref)
                exists = True
            except Exception:
                exists = False
            if exists:
                result = api.dataset_create_version(
                    str(folder), "update", quiet=True, delete_old_versions=True)
            else:
                result = api.dataset_create_new(str(folder), public=False, quiet=True)
            if getattr(result, "error", None):
                raise RuntimeError(f"Kaggle dataset upload failed: {result.error[:200]}")
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return ref

    def _push(self, code: str, timeout: int, gpu: bool) -> int:
        kernelspec = {"name": "python3", "display_name": "Python 3",
                      "language": "python"}
        notebook = {"nbformat": 4, "nbformat_minor": 4, "metadata": {
            "kernelspec": kernelspec, "language_info": {"name": "python"}}, "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {},
             "outputs": [], "source": code}]}
        meta = {"id": self.ref(), "title": "Gammeldansk worker",
                "code_file": "worker.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu,
                "enable_internet": True, "enable_tpu": False,
                "dataset_sources": [self.token_dataset()]}
        folder = Path(tempfile.mkdtemp(prefix="gd-kaggle-"))
        try:
            (folder / "kernel-metadata.json").write_text(json.dumps(meta))
            (folder / "worker.ipynb").write_text(json.dumps(notebook))
            result = self._api().kernels_push(
                str(folder), timeout=str(timeout),
                acc=self.accelerator if gpu else None)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        if not result or result.error or not result.version_number:
            error = (result.error if result else "") or "no version"
            raise RuntimeError(f"Kaggle push failed: {error[:200]}")
        return int(result.version_number)

    def _state(self) -> dict:
        path = self.runs_dir / "providers" / "kaggle.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _save_state(self, state: dict) -> None:
        path = self.runs_dir / "providers" / "kaggle.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state))

    # Provider port

    def start(self, config_path: str) -> dict[str, Any]:
        from ..core.config import load
        from .code import publish

        c = load(config_path)
        code = publish(self.repo_root, config_path, c.store_repo)
        timeout = int(self.session_seconds)
        version = self._push(kernel_code(c.store_repo, timeout, self.margin_seconds,
                                         self.wait_lease, self.token_secret),
                             timeout, True)
        started = time.time()
        self._save_state({"run": c.name, "version": version, "started": started,
                          "timeout": timeout, "code": code["commit"]})
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.usage_log, "a") as f:
            f.write(json.dumps({"run": c.name, "started": started,
                                "timeout": timeout}) + "\n")
        return {"provider": self.name, "version": version, "code": code["commit"]}

    def status(self, run: str) -> dict[str, Any]:
        state = self._state()
        if state.get("run") != run:
            return {"state": "idle"}
        result = self._api().kernels_status(f"{self.ref()}/{state['version']}")
        name = result.status.name if result.status is not None else "UNKNOWN"
        message = result.failure_message or ""
        if name in ("QUEUED", "RUNNING", "CANCEL_REQUESTED", "NEW"):
            s = "running"
        elif name == "COMPLETE":
            s = "done"
        elif re.search(r"quota", message, re.IGNORECASE):
            s = "quota"
        elif name in ("ERROR", "CANCEL_ACKNOWLEDGED"):
            s = "error"
        else:
            s = name.lower()
        return {"state": s, "kaggle": name, "version": state["version"],
                "started": state["started"]}

    def stop(self, run: str) -> None:
        if self.request_stop is None:
            raise RuntimeError("Kaggle stop needs the run's lease store")
        self.request_stop(run)

    def ready(self) -> bool:
        path = self.runs_dir / "providers" / "kaggle-preflight.json"
        if not path.exists():
            return False
        r = json.loads(path.read_text())
        return (r.get("gpu"), r.get("net"), r.get("secret"), r.get("hf")) == (
            "ok", "ok", "present", "ok")

    def quota_seconds(self) -> float | None:
        if not self.ready():
            return 0.0
        try:
            q = self._api().quota_view().gpu_quota
            left = q.total_time_allowed - q.time_used - q.time_reserved
            return max(0.0, left.total_seconds())
        except Exception:
            return self._estimated_left()

    def _estimated_left(self) -> float:
        if not self.usage_log.exists():
            return float(FREE_WEEKLY)
        now, used = time.time(), 0.0
        for line in self.usage_log.read_text().splitlines():
            r = json.loads(line)
            if r["started"] > now - WEEK:
                used += min(r["timeout"], now - r["started"])
        return max(0.0, FREE_WEEKLY - used)

    def logs(self, version: int | None = None) -> str:
        """The kernel log. Lines are JSON records with a `data` field."""
        v = version or self._state().get("version")
        return self._api().kernels_logs(f"{self.ref()}/{v}" if v else self.ref())

    def preflight(self, run_repo: str, wait: float = 3600) -> dict[str, str]:
        """Check GPU, internet, the secret and HF access. Uses about a minute
        of GPU quota. All four must be "ok"/"present" before a real start."""
        code = preflight_code(self.token_secret, run_repo)
        version = self._push(code, 300, True)
        give_up = time.time() + wait
        state = "running"
        while time.time() < give_up:
            r = self._api().kernels_status(f"{self.ref()}/{version}")
            state = r.status.name
            if state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
                break
            time.sleep(15)
        out = {"kaggle": state}
        for line in self.logs(version).splitlines():
            m = re.search(r"GD_(SECRET|HF|NET|GPU) (\w+)", line)
            if m:
                out[m.group(1).lower()] = m.group(2)
            d = re.search(r'GD_DETAIL (\w+) (.*?)(?:\\n|"|$)', line)
            if d:
                out[d.group(1)] = d.group(2)
        path = self.runs_dir / "providers" / "kaggle-preflight.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**out, "checked": time.time()}))
        return out
