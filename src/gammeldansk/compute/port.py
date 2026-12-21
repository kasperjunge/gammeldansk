"""Provider port: start, stop and inspect a worker somewhere.

Adapters: compute.mac (launchd). Kaggle and Colab come later. A provider
only gets `gd worker --run <config>` running; the worker never knows
where it runs, except for the name it reports.
"""

from __future__ import annotations

from typing import Any, Protocol


class Provider(Protocol):
    name: str

    def start(self, config_path: str) -> None: ...

    def stop(self, run: str) -> None: ...

    def status(self, run: str) -> dict[str, Any]: ...

    def quota_seconds(self) -> float | None:
        """Remaining compute time, or None if unlimited."""
        ...
