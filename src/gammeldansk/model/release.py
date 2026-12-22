"""Release a checkpoint as a standard Hugging Face model folder (gd release).

Weights only, never the AdamW moments. The folder holds config.json,
model.safetensors, the tokenizer and a model card (README.md), loads with
transformers AutoModelForCausalLM (Qwen3ForCausalLM), and is checked
against our own model before anything is uploaded.

Uploads are private. A public repo needs an explicit `public=True`
(`--public`): the repo is created private, filled, and only then opened.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.config import RunConfig
from . import card, parameter_shapes
from .hf import check_release, export

META_KEYS = ("run", "step", "targets", "val_loss", "code", "weights_sha256",
             "saved_at")


def check_weights(c: RunConfig, weights: dict[str, np.ndarray]) -> None:
    shapes = parameter_shapes(c.model)
    if weights.keys() != shapes.keys():
        diff = sorted(weights.keys() ^ shapes.keys())[:5]
        raise ValueError(f"Checkpoint names differ from the model spec: {diff}")
    for k, shape in shapes.items():
        if weights[k].shape != shape:
            raise ValueError(f"Shape of {k} differs from the model spec")


def build(c: RunConfig, weights: dict[str, np.ndarray], meta: dict, out: str | Path,
          tokenizer, *, repo_id: str | None = None,
          evaluation: dict | None = None) -> dict:
    """Write and check the release folder. Returns the check's measurements."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    check_weights(c, weights)
    export(c.model, weights, out, tokenizer.path,
           {k: meta[k] for k in META_KEYS if k in meta})
    (out / "README.md").write_text(
        card.render(c, meta, repo_id=repo_id, evaluation=evaluation),
        encoding="utf-8")
    return check_release(out, c.model, weights, tokenizer)


def push(folder: str | Path, repo: str, *, public: bool, api, message: str) -> str:
    """Upload a release folder. Private unless `public`; never flips a public
    repo back, and refuses to write to a public repo without `public`."""
    if api.repo_exists(repo):
        if not api.model_info(repo).private and not public:
            raise PermissionError(f"{repo} is public; pass --public to upload to it")
    else:
        api.create_repo(repo, private=True)
    api.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=message)
    if public:
        api.update_repo_settings(repo, private=False)
    return f"https://huggingface.co/{repo}"
