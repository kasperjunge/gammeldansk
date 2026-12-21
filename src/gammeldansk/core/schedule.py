"""Learning rate as a pure function of step: warmup, stable, cooldown."""

from __future__ import annotations

import math

from .config import ScheduleConfig


def learning_rate(step: int, total: int, peak: float, s: ScheduleConfig) -> float:
    """LR for the update that produces step `step` (1-based).

    - Warmup: linear from peak/warmup to peak over `warmup` steps.
    - Stable: peak.
    - Cooldown: the last `cooldown` fraction of `total` steps falls to
      `min_lr`, linearly or as 1 - sqrt(u). The last step lands on min_lr.
    """
    if step < 1 or total < 1:
        raise ValueError("Steps are 1-based and the total must be positive")
    lr = peak * min(1.0, step / s.warmup) if s.warmup else peak
    length = round(s.cooldown * total)
    if length:
        start = total - length
        u = min(1.0, max(0.0, (step - start) / length))
        factor = 1.0 - u if s.shape == "linear" else 1.0 - math.sqrt(u)
        lr = s.min_lr + (lr - s.min_lr) * factor
    return lr
