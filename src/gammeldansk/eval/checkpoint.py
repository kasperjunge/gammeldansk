"""Checkpoint evaluation (`gd eval`): period prompts and validation loss.

Runs on any model with this interface (model.hf.CausalLM on the CPU):

- token_losses(rows) -> [N, context] losses in nats;
- prefill(ids [N, T]) -> logits [N, vocab] at the last position;
- extend(ids [N]) -> logits [N, vocab] for the next position.

Each prompt gets a greedy and a sampled continuation in one batch of two
(same length, so no padding). Sampling uses the board's settings
(temperature 0.8, top-k 40) with fixed uniforms per prompt, so results
are comparable across checkpoints. Validation uses the first windows of
the run's validation panel, never the test split.
"""

from __future__ import annotations

import time
import tomllib
from pathlib import Path

import numpy as np

from . import panels
from .samples import TEMPERATURE, TOP_K, _choose

PROMPTS = Path(__file__).with_name("prompts-v1.toml")
NEW_TOKENS = 80
SEED = 20261222


def load_prompts(path: str | Path = PROMPTS) -> tuple[str, list[dict]]:
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    prompts = d["prompts"]
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids) or not all(p["text"].strip() for p in prompts):
        raise ValueError("Prompt ids must be unique and texts nonempty")
    return d["version"], prompts


def continue_prompts(lm, tokenizer, prompts: list[dict], new_tokens: int = NEW_TOKENS,
                     seed: int = SEED) -> list[dict]:
    out = []
    for k, p in enumerate(prompts):
        prefix = tokenizer.encode(p["text"])
        if not prefix:
            raise ValueError(f"Prompt {p['id']} has no tokens")
        uniforms = np.random.default_rng([seed, k]).random(new_tokens)
        z = lm.prefill(np.array([prefix, prefix], np.int64))
        made: list[list[int]] = [[], []]
        live = [True, True]
        for step in range(new_tokens):
            sampled = _choose(z[1:], uniforms[step : step + 1])[0]
            nxt = [int(np.argmax(z[0])), int(sampled)]
            for row in (0, 1):
                if live[row]:
                    if nxt[row] == tokenizer.eos_id:
                        live[row] = False
                    else:
                        made[row].append(nxt[row])
            if not any(live) or step == new_tokens - 1:
                break
            z = lm.extend(np.array(nxt, np.int64))
        if hasattr(lm, "reset"):
            lm.reset()
        out.append({"id": p["id"], "genre": p["genre"], "prompt": p["text"],
                    "greedy": tokenizer.decode(made[0]),
                    "sampled": tokenizer.decode(made[1])})
    return out


def evaluate(lm, tokenizer, *, rows: np.ndarray, labels: np.ndarray,
             genres: list[str], byte_widths: np.ndarray | None = None,
             prompts_path: str | Path = PROMPTS, new_tokens: int = NEW_TOKENS,
             seed: int = SEED) -> dict:
    """Validation loss on `rows` and continuations of the period prompts."""
    version, prompts = load_prompts(prompts_path)
    start = time.monotonic()
    val = panels.validate(lm, rows, labels, genres, byte_widths)
    t_val = time.monotonic() - start
    start = time.monotonic()
    samples = continue_prompts(lm, tokenizer, prompts, new_tokens, seed)
    t_gen = time.monotonic() - start
    validation = {"loss": val["val_loss"], "genres": val["val_genres"],
                  "rows": val["val_rows"], "context": int(rows.shape[1] - 1)}
    if "val_bpb" in val:
        validation["bpb"] = val["val_bpb"]
    return {
        "validation": validation,
        "prompts": {"version": version, "file": Path(prompts_path).name,
                    "new_tokens": new_tokens, "temperature": TEMPERATURE,
                    "top_k": TOP_K, "seed": seed},
        "samples": samples,
        "seconds": {"validation": round(t_val, 1), "generation": round(t_gen, 1)},
    }


def markdown(result: dict) -> str:
    """One board text entry: each prompt with its sampled and greedy text."""
    import html

    e = html.escape
    v = result["validation"]
    head = f"Validation loss {v['loss']:.4f}"
    if "bpb" in v:
        head += f", {v['bpb']:.4f} bits per byte"
    parts = [f"*{head} on {v['rows']} rows; prompts {result['prompts']['version']}*"]
    for k, s in enumerate(result["samples"], 1):
        parts.append(f"**{k}. {e(s['prompt'])}** {e(s['sampled'])}")
        parts.append(f"*greedy:* {e(s['greedy'])}")
    return "\n\n".join(parts)
