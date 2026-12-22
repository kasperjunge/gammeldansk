"""Provider port: start, stop and inspect a worker somewhere.

Adapters: compute.mac (launchd), compute.kaggle (Kaggle API) and
compute.colab (one-click notebook). A provider only gets
`gd worker --run <config>` running; the worker never knows where it runs,
except for the name it reports.

Adding a provider: write one adapter with these four methods, register it
in providers() in cli/common.py, and add its name to [providers] order in
the config.
"""

from __future__ import annotations

from typing import Any, Protocol


class Provider(Protocol):
    name: str

    def start(self, config_path: str) -> dict[str, Any]:
        """Get a worker going. A manual provider returns {"link": ...}."""
        ...

    def stop(self, run: str) -> None: ...

    def status(self, run: str) -> dict[str, Any]:
        """{"state": "running" | "idle" | "done" | "error" | "quota", ...}"""
        ...

    def quota_seconds(self) -> float | None:
        """Remaining compute time, or None if unlimited."""
        ...
