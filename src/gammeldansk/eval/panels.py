"""Validation on a fixed panel: overall and per-genre loss, bits per byte."""

from __future__ import annotations

import math
import time

import numpy as np


def validate(backend, rows: np.ndarray, labels: np.ndarray, genres: list[str],
             byte_widths: np.ndarray | None = None) -> dict:
    """Mean next-token loss in nats, overall and by genre.

    Bits per byte counts the raw bytes of every target; EOS has zero bytes.
    """
    start = time.monotonic()
    tokens = backend.token_losses(rows).astype(np.float64)
    per_row = tokens.mean(axis=1)
    if not np.isfinite(per_row).all():
        raise FloatingPointError("Nonfinite validation loss")
    out = {
        "val_loss": float(per_row.mean()),
        "val_genres": {g: float(per_row[labels == i].mean())
                       for i, g in enumerate(genres) if np.any(labels == i)},
        "val_rows": int(len(rows)),
    }
    if byte_widths is not None:
        nbytes = int(byte_widths[rows[:, 1:]].sum())
        out["val_bpb"] = float(tokens.sum() / nbytes / math.log(2))
    out["eval_seconds"] = time.monotonic() - start
    return out
