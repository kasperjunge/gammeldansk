"""Generation on six handwritten prompts. No held-out text is used.

Each prompt gets a greedy and a sampled continuation (temperature 0.8,
top-k 40, fixed uniforms), so checks are comparable across steps.
"""

from __future__ import annotations

import html

import numpy as np

PROMPTS = (
    "Han aabnede Døren og",
    "Kjøbenhavn, den 14de Juni.",
    "Den ærede Ordfører har",
    "Da vi kom til Byen,",
    "Til Salg ved offentlig Auction",
    "I Aaret 1848 blev",
)
TOTAL = 64
WIDTH = 128
TEMPERATURE = 0.8
TOP_K = 40


def _choose(scores: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    k = min(TOP_K, scores.shape[1])
    ids = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    cand = np.take_along_axis(scores, ids, axis=1)
    order = np.lexsort((ids, -cand), axis=1)
    ids = np.take_along_axis(ids, order, axis=1)
    z = np.take_along_axis(cand, order, axis=1).astype(np.float64)
    p = np.exp((z - z[:, :1]) / TEMPERATURE)
    cdf = np.cumsum(p / p.sum(axis=1, keepdims=True), axis=1)
    ranks = np.minimum(k - 1, (cdf < uniforms[:, None]).sum(axis=1))
    return ids[np.arange(len(ids)), ranks]


def generate(backend, tokenizer, total: int = TOTAL) -> list[dict]:
    start = [tokenizer.encode(q) for q in PROMPTS]
    n = len(start)
    prefixes = start + start
    lengths = np.array([len(p) for p in prefixes], np.int32)
    if lengths.min() < 1 or lengths.max() + total > WIDTH:
        raise ValueError("Unexpected prompt length")
    positions = lengths.copy()
    inputs = np.zeros((2 * n, WIDTH), np.int32)
    for row, prefix in zip(inputs, prefixes, strict=True):
        row[: len(prefix)] = prefix
    uniform = np.random.default_rng(20261221).random((total, n))
    live = np.ones(2 * n, bool)
    for step in range(total):
        z = backend.next_logits(inputs, positions - 1)
        nxt = np.concatenate([np.argmax(z[:n], axis=1), _choose(z[n:], uniform[step])])
        live &= nxt != tokenizer.eos_id
        inputs[live, positions[live]] = nxt[live]
        positions[live] += 1
        if not live.any():
            break
    return [{"prompt": PROMPTS[i % n], "mode": "greedy" if i < n else "sampled",
             "completion": tokenizer.decode(row[lengths[i]:positions[i]].tolist())}
            for i, row in enumerate(inputs)]


def markdown(samples: list[dict]) -> str:
    """One board entry: each prompt with its sampled and greedy text."""
    by_prompt: dict[str, dict[str, str]] = {}
    for s in samples:
        by_prompt.setdefault(s["prompt"], {})[s["mode"]] = s["completion"]
    parts = []
    for k, (prompt, modes) in enumerate(by_prompt.items(), 1):
        e = html.escape
        parts.append(f"**{k}. {e(prompt)}** {e(modes.get('sampled', ''))}")
        parts.append(f"*greedy:* {e(modes.get('greedy', ''))}")
    return "\n\n".join(parts)
