"""Start a checkpoint evaluation when a new checkpoint appears.

Opt-in: `gd orchestrate --eval-every N` (off by default). After each
poll the orchestrator passes the latest checkpoint step here; when it is
at least N steps past the last launched eval and no eval is running, the
launcher starts one (`gd eval`, a separate low-priority CPU process).
`gd eval` skips steps that already have a result and holds a machine-wide
lock, so a restart of the orchestrator can't start two.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class EvalTrigger:
    def __init__(self, every: int, launch: Callable[[], Any], state: dict):
        self.every, self.launch, self.state = every, launch, state
        self.proc = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def check(self, step: int | None) -> bool:
        """Launch if due. True if an eval was started."""
        if self.every <= 0 or step is None or self.running():
            return False
        if step < self.state.get("eval_launched", 0) + self.every:
            return False
        self.proc = self.launch()
        self.state["eval_launched"] = step
        return True
