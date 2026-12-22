"""Monitor ports: Health guard, Board and Notifier.

Adapters: monitor.mac_health, monitor.tensorboard, and a log notifier here.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Protocol

# The only tags the board gets. Everything else stays in JSONL logs.
# TensorBoard sorts groups (the part before "/") and the charts inside a
# group by name, so the leading numbers set the order on the board:
# headline metric first, training loss right under validation loss.
VAL_BPB = "1 loss/1 validation bits per byte"
VAL_OVERALL = "1 loss/2 validation overall"
TRAIN_LOSS = "1 loss/3 training"
VALIDATION = "1 loss/4 validation "  # + genre
TRAIN_LR = "2 training/learning rate"
PERCENT = "3 progress/percent done"
SPEED = "3 progress/tokens per second"
PROVIDER = "4 provider/current"
SAMPLES = "samples"
# Checkpoint evaluations (gd eval), on CPU from eval/step-NNNNNN.json.
EVAL_LOSS = "5 checkpoint eval/validation loss"
EVAL_BPB = "5 checkpoint eval/bits per byte"
EVAL_SAMPLES = "5 checkpoint eval/period prompts"


def validation_values(m: dict) -> dict[str, float]:
    """Board scalars for one validation result (val_loss, val_genres, val_bpb)."""
    values = {VAL_OVERALL: m["val_loss"], VAL_BPB: m.get("val_bpb")}
    values.update({VALIDATION + g: v for g, v in m.get("val_genres", {}).items()})
    return values
PROVIDER_CODES = {"mac": 1, "kaggle": 2, "colab": 3}


class HealthStop(RuntimeError):
    """The machine is not safe to keep training on. Stop cleanly."""


class Health(Protocol):
    def check(self, force: bool = False) -> None:
        """Raise HealthStop if the machine is unsafe. Cheap when called often."""
        ...


class NullHealth:
    def check(self, force: bool = False) -> None:
        return None


class Board(Protocol):
    def layout(self, step: int) -> None: ...

    def restart(self, step: int) -> None:
        """Mark a resume: points after `step` from an earlier session are dropped."""
        ...

    def scalars(self, step: int, values: dict[str, float]) -> None: ...

    def text(self, step: int, tag: str, text: str) -> None: ...

    def close(self) -> None: ...


class NullBoard:
    def layout(self, step: int) -> None: ...

    def restart(self, step: int) -> None: ...

    def scalars(self, step: int, values: dict[str, float]) -> None: ...

    def text(self, step: int, tag: str, text: str) -> None: ...

    def close(self) -> None: ...


class Notifier(Protocol):
    def notify(self, event: str, message: str) -> None: ...


class LogNotifier:
    """Placeholder until a push service is chosen: one JSON line on stderr."""

    def notify(self, event: str, message: str) -> None:
        print(json.dumps({"notify": event, "message": message,
                          "time": round(time.time())}), file=sys.stderr, flush=True)


class FanOut:
    """Send each notification to several notifiers; one failing is ignored."""

    def __init__(self, *notifiers: Notifier):
        self.notifiers = notifiers

    def notify(self, event: str, message: str) -> None:
        for n in self.notifiers:
            try:
                n.notify(event, message)
            except Exception:
                pass
