"""Backend port: build a model from a ModelSpec and train it.

Adapters: backends.mlx (Apple Silicon) and backends.torch (CUDA, MPS, CPU).
Both run the same model, the same AdamW and the same loss, so a run can
move between them through the portable checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..core.config import ModelSpec, OptimConfig
from ..core.sampled_head import HeadSample


@dataclass
class StepResult:
    loss: float
    grad_norm: float


@dataclass
class TrainState:
    """Everything a backend holds that a checkpoint must carry."""

    weights: dict[str, np.ndarray]
    m: dict[str, np.ndarray]
    v: dict[str, np.ndarray]
    adam_step: int


class Backend(Protocol):
    name: str
    device: str
    precision: str
    micro_rows: int
    spec: ModelSpec

    def init(self, seed: int) -> None: ...

    def train_step(self, rows: np.ndarray, lr: float,
                   head: HeadSample | None = None) -> StepResult:
        """One optimizer update on the full global batch of rows.

        rows: int [N, context + 1]. The backend splits it into micro-batches
        and accumulates gradients, so N is fixed by the config, not the device.
        """
        ...

    def row_losses(self, rows: np.ndarray) -> np.ndarray:
        """Mean next-token loss per row, in nats, over the full vocabulary."""
        ...

    def token_losses(self, rows: np.ndarray) -> np.ndarray:
        """Loss per target, shape [N, context]."""
        ...

    def next_logits(self, inputs: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """FP32 logits at one position per row, for generation."""
        ...

    def get_state(self) -> TrainState: ...

    def set_state(self, state: TrainState) -> None: ...

    def memory(self) -> dict[str, float]: ...

    def close(self) -> None: ...


def default_micro_rows(device: str, context: int, rows: int) -> int:
    """Rows per micro-batch: a token budget per device class."""
    budget = {"mlx": 8192, "mps": 8192, "cuda": 16384, "cpu": 4096}.get(device, 4096)
    return max(1, min(rows, budget // context))


def check_rows(rows: np.ndarray, vocab: int) -> None:
    if rows.ndim != 2 or len(rows) == 0 or rows.shape[1] < 2:
        raise ValueError("Expected a nonempty batch with at least two tokens per row")
    if rows.min() < 0 or rows.max() >= vocab:
        raise ValueError("Token outside the vocabulary")


def check_optim(o: OptimConfig) -> None:
    if not (0 <= o.beta1 < 1 and 0 <= o.beta2 < 1 and o.eps > 0 and o.clip > 0):
        raise ValueError("Invalid AdamW settings")
