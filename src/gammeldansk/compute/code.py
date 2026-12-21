"""Ship the code to cloud workers through the run's HF repo.

The GitHub repo is private, so Kaggle and Colab can't pip install it
directly. Before a cloud start, the Mac builds a wheel and uploads it
with the run config to code/ in the run repo. A cloud worker needs only
the HF token: it downloads code/, installs the wheel and runs
`gd worker`. The same bootstrap serves every cloud provider.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def publish(repo_root: Path, config_path: str | Path, run_repo: str,
            api=None) -> dict:
    """Build the wheel, upload it and the config to <run_repo>/code/."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    from ..core.checkpoint import git_commit

    api = api or HfApi()
    out = Path(tempfile.mkdtemp(prefix="gd-wheel-"))
    try:
        subprocess.run(["uv", "build", "--wheel", "-o", str(out), "-q"],
                       cwd=repo_root, check=True, capture_output=True)
        wheel = next(out.glob("*.whl"))
        commit = git_commit(repo_root)
        version = {"wheel": wheel.name, "commit": commit}
        api.create_repo(run_repo, private=True, exist_ok=True)
        old = [f.rfilename for f in api.model_info(run_repo).siblings or []
               if f.rfilename.startswith("code/")]
        ops = [CommitOperationDelete(f) for f in old
               if f not in (f"code/{wheel.name}", "code/config.toml",
                            "code/version.json")]
        ops += [
            CommitOperationAdd(f"code/{wheel.name}", str(wheel)),
            CommitOperationAdd("code/config.toml", Path(config_path).read_bytes()),
            CommitOperationAdd("code/version.json", json.dumps(version).encode()),
        ]
        api.create_commit(run_repo, ops, commit_message=f"Code {commit[:12]}")
        return version
    finally:
        shutil.rmtree(out, ignore_errors=True)


# Seconds a cloud worker's lease lives without a heartbeat. Heartbeats come
# every [checks] heartbeat_seconds (60 s or more on hub runs: each one is a
# commit), so 300 s survives a few missed beats and a slow checkpoint upload,
# yet a dead session frees the run within five minutes.
CLOUD_LEASE_SECONDS = 300

# Runs inside the cloud session, with HF_TOKEN set. Plain Python, no package.
# The Colab notebook embeds it verbatim (compute.colab.notebook) and the
# Kaggle kernel does too (compute.kaggle.kernel_code).
BOOTSTRAP = r"""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

CONTROL_REPO = "Juunge/gd-control"

def gd_next(control_repo=CONTROL_REPO, work="/tmp/gd"):
    # The run that `gd colab` or the orchestrator handed to the next session.
    path = hf_hub_download(control_repo, "next.json", local_dir=Path(work) / "control")
    note = json.loads(Path(path).read_text())
    hours = (time.time() - note["requested_at"]) / 3600
    print(f"next.json: run {note['run']} ({note['run_repo']}) for "
          f"{note['provider']}, requested {hours:.1f} h ago", flush=True)
    return note

def gd_session_note(control_repo, run, provider, state, deadline=None, rc=None):
    # Tell `gd status` what this session is doing. Never fatal.
    note = {"run": run, "provider": provider, "host": socket.gethostname(),
            "state": state, "at": time.time(), "deadline": deadline, "rc": rc}
    try:
        HfApi().upload_file(path_or_fileobj=json.dumps(note).encode(),
                            path_in_repo=f"sessions/{run}/{provider}.json",
                            repo_id=control_repo,
                            commit_message=f"Session {run} {provider} {state}")
    except Exception as exc:
        print("session note not written:", type(exc).__name__, flush=True)

def gd_worker(run_repo, provider, deadline, wait_lease, work, extra_args=(),
              lease_seconds=300, run=None, control_repo=CONTROL_REPO):
    # Install the run's code from HF and run the worker until the deadline.
    run = run or run_repo.split("/")[-1].removeprefix("gd-run-")
    gd_session_note(control_repo, run, provider, "starting", deadline)
    code = Path(work) / "code"
    get = lambda name: hf_hub_download(run_repo, f"code/{name}", local_dir=code)
    version = json.loads(Path(get("version.json")).read_text())
    wheel = get(version["wheel"])
    config = get("config.toml")
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run(pip + [wheel + "[torch]"], check=True)  # deps, if missing
    # Same version number on every build: force the wheel itself in.
    subprocess.run(pip + ["--force-reinstall", "--no-deps", wheel], check=True)
    env = dict(os.environ, GD_CODE_VERSION=version["commit"], PYTHONUNBUFFERED="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1")
    cmd = [sys.executable, "-m", "gammeldansk.cli", "worker", "--run", config,
           "--runs-dir", str(Path(work) / "runs"), "--provider", provider,
           "--store", "hf", "--deadline", str(deadline),
           "--wait-lease", str(wait_lease), "--lease-seconds", str(lease_seconds),
           *extra_args]
    print("gd worker:", version["commit"][:12], provider, flush=True)
    gd_session_note(control_repo, run, provider, "training", deadline)
    rc = subprocess.run(cmd, env=env).returncode
    gd_session_note(control_repo, run, provider, "ended", deadline, rc)
    return rc
"""
