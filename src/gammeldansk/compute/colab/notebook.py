# ruff: noqa: E501  (notebook text and cells keep their own line lengths)
"""Build notebooks/colab_worker.ipynb from code, so the bootstrap has one source.

`gd colab notebook` writes the file; tests/test_colab_notebook.py fails if
the committed notebook differs from build(). The bootstrap cell is
compute.code.BOOTSTRAP verbatim.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..code import BOOTSTRAP, CLOUD_LEASE_SECONDS

INTRO = """# Gammeldansk worker (Colab)

Trains one segment of a run on this GPU, then stops before the session limit with a final checkpoint and a lease release.

1. Runtime > Change runtime type > T4 GPU (or better) > Save.
2. Runtime > Run all. Answer "Run anyway" to the warning and "Grant access" to the `HF_TOKEN` secret.

Leave `RUN` empty: the run comes from `next.json` in the control repo, written by `gd colab` or `gd orchestrate`. Set `RUN` only to override it. Never run two workers on one run.

The last cell prints `GD_EXIT <code>` when the worker ends. Runbook: `docs/runbooks/agent-babysitting.md`.
"""

SETTINGS = f"""#@title Run settings (leave RUN empty)
RUN = ""  #@param {{type:"string"}}
OWNER = "Juunge"  #@param {{type:"string"}}
MAX_HOURS = 11.0  #@param {{type:"number"}}
MARGIN_MINUTES = 15  #@param {{type:"integer"}}
WAIT_LEASE_MINUTES = 30  #@param {{type:"integer"}}
LEASE_SECONDS = {CLOUD_LEASE_SECONDS}  #@param {{type:"integer"}}
EXTRA_ARGS = []  # e.g. ["--trace"] for tests
WORK = "/content/gd"

import time
T0 = time.time()  # the session clock starts here
DEADLINE = T0 + MAX_HOURS * 3600 - MARGIN_MINUTES * 60
print("stops by", time.strftime("%H:%M UTC", time.gmtime(DEADLINE)))
"""

TOKEN = """#@title HF token from Colab secrets (never printed)
import os
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    IN_COLAB = True
except ImportError:
    IN_COLAB = False  # outside Colab: use HF_TOKEN or the cached login
from huggingface_hub import HfApi
print("HF user:", HfApi().whoami()["name"])
"""

GPU = """#@title GPU
import torch
if torch.cuda.is_available():
    major, _ = torch.cuda.get_device_capability()
    print("GD_GPU", torch.cuda.get_device_name(0), "->", "bf16" if major >= 8 else "fp16")
elif IN_COLAB:
    raise RuntimeError("GD_NO_GPU: Runtime > Change runtime type > T4 GPU, then Run all")
else:
    print("No CUDA GPU: the worker falls back to", "mps" if torch.backends.mps.is_available() else "cpu")
"""

BOOT = "#@title Bootstrap (compute/code.py BOOTSTRAP, same as the Kaggle kernel)\n" + \
    BOOTSTRAP.strip() + "\n"

RESOLVE = """#@title Which run
if RUN:
    RUN_REPO = f"{OWNER}/gd-run-{RUN}"
else:
    note = gd_next(CONTROL_REPO, WORK)
    RUN, RUN_REPO = note["run"], note["run_repo"]
HfApi().model_info(RUN_REPO)  # fails early if the token can't read the run
print("GD_RUN", RUN, RUN_REPO)
"""

TRAIN = """#@title Train until the deadline, then checkpoint and release
import shutil
rc = gd_worker(RUN_REPO, "colab", DEADLINE, WAIT_LEASE_MINUTES * 60, WORK, EXTRA_ARGS,
               lease_seconds=LEASE_SECONDS, run=RUN, control_repo=CONTROL_REPO)
shutil.rmtree(WORK, ignore_errors=True)
print("GD_EXIT", rc)
"""


def _cell(kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        cell.update(execution_count=None, outputs=[], metadata={"cellView": "form"})
    return cell


def build() -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "name": "colab_worker.ipynb"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [_cell("markdown", INTRO)] + [
            _cell("code", s) for s in (SETTINGS, TOKEN, GPU, BOOT, RESOLVE, TRAIN)],
    }


def render() -> str:
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


def write(path: str | Path) -> Path:
    path = Path(path)
    path.write_text(render(), encoding="utf-8")
    return path
