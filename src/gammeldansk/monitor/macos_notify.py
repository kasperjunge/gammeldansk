"""macOS notification through osascript. A stand-in until a phone push
service is chosen; it only shows on the Mac's screen."""

from __future__ import annotations

import json
import subprocess


class MacNotifier:
    def __init__(self, title: str = "Gammeldansk"):
        self.title = title

    def notify(self, event: str, message: str) -> None:
        # json.dumps gives a quoted string AppleScript accepts as a literal.
        script = (f"display notification {json.dumps(message)} "
                  f"with title {json.dumps(self.title)} "
                  f"subtitle {json.dumps(event)}")
        subprocess.run(["osascript", "-e", script], capture_output=True,
                       timeout=10, check=False)
