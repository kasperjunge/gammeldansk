"""Choose a backend adapter by name. Only cli.py and tests import this."""

from __future__ import annotations

from ..core.config import ModelSpec, OptimConfig
from .port import Backend


def create(name: str, spec: ModelSpec, optim: OptimConfig, *, rows: int,
           context: int, device: str | None = None, precision: str | None = None,
           micro_rows: int | None = None) -> Backend:
    if name == "mlx":
        from .mlx import MLXBackend

        return MLXBackend(spec, optim, rows=rows, context=context,
                          precision=precision, micro_rows=micro_rows)
    if name == "torch":
        from .torch import TorchBackend

        return TorchBackend(spec, optim, rows=rows, context=context, device=device,
                            precision=precision, micro_rows=micro_rows)
    raise ValueError(f"Unknown backend {name}")
