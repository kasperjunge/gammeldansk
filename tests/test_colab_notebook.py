"""The Colab notebook is generated from one source and needs no typing."""

import json
import re
from pathlib import Path

from gammeldansk.compute.code import BOOTSTRAP, CLOUD_LEASE_SECONDS
from gammeldansk.compute.colab.notebook import render
from gammeldansk.compute.kaggle import kernel_code

NB = Path(__file__).parents[1] / "notebooks" / "colab_worker.ipynb"


def code_cells():
    cells = json.loads(NB.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def test_committed_notebook_is_the_generated_one():
    # If this fails: `uv run gd colab notebook`, then `gd colab publish`.
    assert NB.read_text() == render()


def test_one_bootstrap_shared_with_kaggle():
    sources = code_cells()
    assert sum(BOOTSTRAP.strip() in s for s in sources) == 1
    assert BOOTSTRAP in kernel_code("o/gd-run-x", 3600, 600, 60, "S")
    assert f"lease_seconds={CLOUD_LEASE_SECONDS}" in kernel_code(
        "o/gd-run-x", 3600, 600, 60, "S")
    for s in sources:
        compile(s, "cell", "exec")


def test_no_typing_and_no_tokens():
    joined = "\n".join(code_cells())
    assert 'RUN = ""' in joined and "gd_next(" in joined
    assert 'userdata.get("HF_TOKEN")' in joined
    assert "print(os.environ" not in joined
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", joined)
