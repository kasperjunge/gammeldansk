"""Objective port: transform a training batch before the backend sees it.

An objective is a pure function of the batch and a NumPy PCG64 stream.
The stream's state goes in the checkpoint, so a resumed run draws the
same corruptions. Transforms run in NumPy on token IDs, so MLX and torch
train on identical inputs. Backends only see a `Batch`: inputs, targets
and an optional loss mask.

Validation, eval and samples never pass through here: they read the
clean panel rows directly.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import ObjectiveSpec

_KEY = 6  # PCG64 key after the batch plan (1 to 4) and the sampled head (5)


@dataclass
class Batch:
    """One global training batch. Row i predicts targets[i] from inputs[i].

    mask: float32 [N, T] weights per target, or None for all ones. A masked
    loss is the weighted sum over the global batch divided by the mask sum.
    """

    inputs: np.ndarray  # int32 [N, T]
    targets: np.ndarray  # int32 [N, T]
    mask: np.ndarray | None = None

    @classmethod
    def from_rows(cls, rows: np.ndarray) -> Batch:
        return cls(rows[:, :-1].copy(), rows[:, 1:].copy())

    def copy(self) -> Batch:
        return Batch(self.inputs.copy(), self.targets.copy(),
                     None if self.mask is None else self.mask.copy())


def as_batch(rows: np.ndarray | Batch) -> Batch:
    return rows if isinstance(rows, Batch) else Batch.from_rows(rows)


def targets_of(rows: np.ndarray | Batch) -> np.ndarray:
    return rows.targets if isinstance(rows, Batch) else rows[:, 1:]


class Objective(Protocol):
    """An adapter. `apply` changes only the rows where `active` is True."""

    spec: ObjectiveSpec

    def apply(self, batch: Batch, active: np.ndarray,
              rng: np.random.Generator) -> Batch: ...


class ObjectiveStack:
    """Applies objectives in config order, each on its scheduled rows."""

    def __init__(self, objectives: list[Objective], seed: int, total_steps: int):
        self.objectives = objectives
        self.total = total_steps
        self.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            [seed, _KEY])))

    def _active(self, spec: ObjectiveSpec, step: int, passes: np.ndarray
                ) -> np.ndarray:
        until = spec.until_step or self.total
        if not spec.from_step <= step < until:
            return np.zeros(len(passes), bool)
        active = passes >= spec.from_pass
        if spec.rows < 1.0:
            active &= self.rng.random(len(passes)) < spec.rows
        return active

    def apply(self, rows: np.ndarray, passes: np.ndarray, step: int
              ) -> np.ndarray | Batch:
        """The batch for 0-based `step`. Returns `rows` itself, untouched, when
        no objective changes anything, so the default path stays bit-identical.
        """
        batch = None
        for o in self.objectives:
            active = self._active(o.spec, step, passes)
            if not active.any():
                continue
            batch = o.apply(batch.copy() if batch else Batch.from_rows(rows), active,
                            self.rng)
        return rows if batch is None else batch

    def state_dict(self) -> dict:
        return copy.deepcopy(self.rng.bit_generator.state)

    def load_state_dict(self, state: dict) -> None:
        self.rng.bit_generator.state = copy.deepcopy(state)
