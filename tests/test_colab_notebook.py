"""The Colab notebook stays in step with the shared bootstrap."""

import json
from pathlib import Path

from gammeldansk.compute.code import BOOTSTRAP

NB = Path(__file__).parents[1] / "notebooks" / "colab_worker.ipynb"


def test_notebook_embeds_the_bootstrap():
    cells = json.loads(NB.read_text())["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert any(BOOTSTRAP.strip() in s for s in sources)
    for s in sources:
        compile(s, "cell", "exec")
    joined = "\n".join(sources)
    assert 'userdata.get("HF_TOKEN")' in joined and "print(os.environ" not in joined
