"""Hugging Face Transformers Qwen3: config and export. Needs the torch extra."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..core.config import ModelSpec


def qwen3_config(spec: ModelSpec):
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=spec.vocab,
        hidden_size=spec.width,
        intermediate_size=spec.ff,
        num_hidden_layers=spec.depth,
        num_attention_heads=spec.heads,
        num_key_value_heads=spec.kv_heads,
        head_dim=spec.head_dim,
        max_position_embeddings=spec.max_positions,
        rope_theta=spec.rope_theta,
        rms_norm_eps=spec.norm_eps,
        tie_word_embeddings=True,
        attention_bias=False,
        bos_token_id=None,
        eos_token_id=0,
        pad_token_id=0,
        use_cache=False,
    )


def build(spec: ModelSpec, weights: dict[str, np.ndarray] | None = None):
    import torch
    from transformers import Qwen3ForCausalLM

    with torch.device("cpu"):
        model = Qwen3ForCausalLM(qwen3_config(spec)).float()
    if weights is not None:
        load_weights(model, weights)
    return model


def load_weights(model, weights: dict[str, np.ndarray]) -> None:
    import torch

    params = dict(model.named_parameters())
    if params.keys() != weights.keys():
        missing = params.keys() ^ weights.keys()
        raise ValueError(f"Weight names differ from the model: {sorted(missing)[:5]}")
    with torch.no_grad():
        for name, p in params.items():
            src = torch.from_numpy(np.ascontiguousarray(weights[name], np.float32))
            if tuple(src.shape) != tuple(p.shape):
                raise ValueError(f"Shape of {name} differs")
            p.copy_(src.to(p.device))
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("Expected tied input and output embeddings")


def export(spec: ModelSpec, weights: dict[str, np.ndarray], out: str | Path,
           tokenizer_file: str | Path | None = None, meta: dict | None = None) -> Path:
    """Write a standard HF model folder that AutoModelForCausalLM can load."""
    out = Path(out)
    model = build(spec, weights)
    model.save_pretrained(out, safe_serialization=True)
    if tokenizer_file is not None:
        from transformers import PreTrainedTokenizerFast

        shutil.copy(tokenizer_file, out / "tokenizer.json")
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file),
                                      eos_token="<|endoftext|>",
                                      pad_token="<|endoftext|>")
        tok.save_pretrained(out)
    if meta is not None:
        (out / "gammeldansk.json").write_text(json.dumps(meta, indent=1))
    return out
