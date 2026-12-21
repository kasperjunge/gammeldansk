"""Objective adapters: NumPy batch transforms behind core.objectives.

- next_token: plain next-token prediction. Leaves the batch unchanged.
- input_noise: replace a fraction `rate` of non-EOS input tokens, keep
  every target clean.
- span_corruption: replace contiguous input spans (mean length `span`,
  about `rate` of the row), keep every target clean.

Replacement IDs (`mode`):

- uniform: a different non-EOS ID, uniformly at random;
- unigram: an input token drawn from the same batch, so replacements
  follow the batch's token frequencies.

Why span corruption keeps the row and its targets: the tokenizer has no
spare IDs (32,768 tokens, all used), so there is no mask or sentinel
token for T5-style reconstruction or fill-in-the-middle. Corrupting the
input in place keeps fixed-length rows, needs no repacking, loses no
target positions and needs no loss mask. The model must then predict the
true next token from damaged recent context, which pushes it to use the
wider context, the same pressure span masking gives a decoder.
"""

from __future__ import annotations

import numpy as np

from ..core.config import ObjectiveSpec
from ..core.objectives import Batch, ObjectiveStack

EOS = 0
MODES = ("uniform", "unigram")


def _replacements(inputs: np.ndarray, where: np.ndarray, mode: str, vocab: int,
                  rng: np.random.Generator) -> np.ndarray:
    n = int(where.sum())
    original = inputs[where]
    if mode == "uniform":
        shift = rng.integers(1, vocab - 1, size=n)
        return (1 + (original.astype(np.int64) - 1 + shift) % (vocab - 1)).astype(
            inputs.dtype)
    pool = inputs[inputs != EOS]
    if len(pool) == 0:
        return original
    return pool[rng.integers(0, len(pool), size=n)]


class NextToken:
    def __init__(self, spec: ObjectiveSpec, vocab: int):
        self.spec = spec

    def apply(self, batch: Batch, active: np.ndarray, rng) -> Batch:
        return batch


class InputNoise:
    def __init__(self, spec: ObjectiveSpec, vocab: int):
        if spec.rate <= 0 or spec.mode not in MODES:
            raise ValueError(f"input_noise needs rate > 0 and mode in {MODES}")
        self.spec, self.vocab = spec, vocab

    def apply(self, batch: Batch, active: np.ndarray, rng) -> Batch:
        x = batch.inputs
        where = (rng.random(x.shape) < self.spec.rate) & active[:, None] & (x != EOS)
        x[where] = _replacements(x, where, self.spec.mode, self.vocab, rng)
        return batch


class SpanCorruption:
    def __init__(self, spec: ObjectiveSpec, vocab: int):
        if spec.rate <= 0 or spec.mode not in MODES:
            raise ValueError(f"span_corruption needs rate > 0 and mode in {MODES}")
        self.spec, self.vocab = spec, vocab

    def spans(self, shape: tuple[int, int], active: np.ndarray, rng) -> np.ndarray:
        """Boolean [N, T]: spans with geometric lengths (mean `span`) at uniform
        starts, about rate * T / span of them per row. Overlaps merge."""
        n, t = shape
        k = max(1, round(self.spec.rate * t / self.spec.span))
        starts = rng.integers(0, t, size=(n, k))
        ends = np.minimum(starts + rng.geometric(1 / self.spec.span, size=(n, k)), t)
        diff = np.zeros((n, t + 1), np.int32)
        r = np.repeat(np.arange(n), k)
        np.add.at(diff, (r, starts.ravel()), 1)
        np.add.at(diff, (r, ends.ravel()), -1)
        return (np.cumsum(diff, axis=1)[:, :t] > 0) & active[:, None]

    def apply(self, batch: Batch, active: np.ndarray, rng) -> Batch:
        x = batch.inputs
        where = self.spans(x.shape, active, rng) & (x != EOS)
        x[where] = _replacements(x, where, self.spec.mode, self.vocab, rng)
        return batch


KINDS = {"next_token": NextToken, "input_noise": InputNoise,
         "span_corruption": SpanCorruption}


def build(specs: tuple[ObjectiveSpec, ...], vocab: int, seed: int,
          total_steps: int) -> ObjectiveStack | None:
    """The run's objective stack, or None for plain next-token training."""
    if not specs:
        return None
    unknown = {s.kind for s in specs} - KINDS.keys()
    if unknown:
        raise ValueError(
            f"Unknown objectives {sorted(unknown)}; known: {sorted(KINDS)}")
    return ObjectiveStack([KINDS[s.kind](s, vocab) for s in specs], seed, total_steps)
