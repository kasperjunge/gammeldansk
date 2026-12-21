"""Sampled output head: score the true labels plus uniform negatives.

Early in training the loss uses only a subset of the vocabulary: every
target in the step, plus negatives drawn uniformly without replacement
from the rest, up to `width` IDs. With `correct`, each negative gets the
inclusion correction log((V - P) / K), which makes the partition estimate
unbiased. Later the run switches to the full vocabulary.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from .objectives import Batch, targets_of


@dataclass
class HeadSample:
    ids: np.ndarray  # int32 [width]: candidate token IDs, positives first
    targets: np.ndarray  # int32 [rows, context]: index of each label in ids
    bias: np.ndarray | None  # float32 [width]: added to candidate logits


class SampledHead:
    def __init__(self, vocab: int, width: int, seed: int, correct: bool = True):
        if not 0 < width <= vocab:
            raise ValueError("Expected 0 < width <= vocab")
        self.vocab, self.width, self.correct = vocab, width, correct
        self.rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, 5]))
        )

    def draw(self, rows: np.ndarray | Batch) -> HeadSample | None:
        """A sample for this step, or None if the targets fill the head."""
        labels = targets_of(rows)
        positive, inverse = np.unique(labels, return_inverse=True)
        if len(positive) >= self.width:
            return None
        remaining = np.ones(self.vocab, dtype=bool)
        remaining[positive] = False
        k = self.width - len(positive)
        negatives = self.rng.choice(np.flatnonzero(remaining), size=k, replace=False)
        ids = np.concatenate([positive, negatives]).astype(np.int32)
        bias = None
        if self.correct:
            bias = np.zeros(self.width, np.float32)
            bias[len(positive):] = math.log((self.vocab - len(positive)) / k)
        return HeadSample(ids, inverse.reshape(labels.shape).astype(np.int32), bias)

    def state_dict(self) -> dict:
        return copy.deepcopy(self.rng.bit_generator.state)

    def load_state_dict(self, state: dict) -> None:
        self.rng.bit_generator.state = copy.deepcopy(state)
