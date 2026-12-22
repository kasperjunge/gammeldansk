"""Dashboard: one page with every run's status, behind Tailscale serve.

Tailscale serve maps https://<mac>.<tailnet>.ts.net:8446 to
127.0.0.1:6007 and adds the Tailscale-User-Login header. Like the board,
the server answers only the owner's login (GD_LOGIN) and refuses to start
without one.

The page reads /api/status. A thread refreshes it every `refresh_seconds`
by calling `collect`, which cli/views.py wires to `gd status` for each
run, the Mac's health and the recent notifications. The server itself only reads:
it starts, stops or writes nothing.

Routes:
- GET /             the page
- GET /api/status   the last snapshot, {"collected_at", "error", ...}
- POST /api/refresh collect now (at most once every 10 s)
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from .. import launchd
from .owner import DENIED, HEADER, require

LABEL = "tech.gammeldansk.dashboard"
PORT = 6007
MIN_REFRESH_GAP = 10.0


class Snapshots:
    """The latest result of `collect`, refreshed by a daemon thread."""

    def __init__(self, collect: Callable[[], dict], refresh_seconds: float = 60,
                 clock: Callable[[], float] = time.time):
        self.collect, self.every, self.clock = collect, refresh_seconds, clock
        self.data: dict[str, Any] = {"collected_at": None, "error": None}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.last_try = 0.0

    def refresh(self) -> dict:
        self.last_try = self.clock()
        start = time.monotonic()
        try:
            data = self.collect()
            data["error"] = None
        except Exception as exc:  # noqa: BLE001 - keep serving the last snapshot
            with self.lock:
                data = {**self.data, "error": f"{type(exc).__name__}: {exc}"}
        data["collected_at"] = self.clock()
        data["collect_seconds"] = round(time.monotonic() - start, 1)
        data["refresh_seconds"] = self.every
        with self.lock:
            self.data = data
        return data

    def get(self) -> dict:
        with self.lock:
            return self.data

    def poke(self) -> bool:
        """Ask the thread for a refresh now; False if one ran very recently."""
        if self.clock() - self.last_try < MIN_REFRESH_GAP:
            return False
        self.wake.set()
        return True

    def run(self) -> None:
        while True:
            self.refresh()
            self.wake.wait(self.every)
            self.wake.clear()

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run, name="dashboard-collect", daemon=True)
        t.start()
        return t


def tail_notes(paths: dict[str, Path], n: int = 6) -> dict[str, list[dict]]:
    """The last n notifications in each log ({source: path}), newest last."""
    out = {}
    for source, path in paths.items():
        notes = []
        if not path.exists():
            continue
        with open(path, "rb") as f:
            f.seek(max(path.stat().st_size - 65536, 0))
            lines = f.read().decode("utf-8", "replace").splitlines()
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "notify" in row:
                notes.append(row)
        out[source] = notes[-n:]
    return out


def page() -> bytes:
    return resources.files(__package__).joinpath("dashboard.html").read_bytes()


def handler(snapshots: Snapshots, login: str, html: bytes | None = None):
    html = html if html is not None else page()

    class Handler(BaseHTTPRequestHandler):
        server_version = "gd-dashboard"

        def log_message(self, *args) -> None:  # quiet; launchd logs stay small
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: Any) -> None:
            self._send(code, json.dumps(data).encode(), "application/json")

        def _allowed(self) -> bool:
            if self.headers.get(HEADER) == login:
                return True
            self._send(403, DENIED, "text/plain")
            return False

        def do_GET(self) -> None:  # noqa: N802
            if not self._allowed():
                return
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, html, "text/html; charset=utf-8")
            elif path == "/api/status":
                self._json(200, snapshots.get())
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if not self._allowed():
                return
            if self.path == "/api/refresh":
                self._json(202, {"refreshing": snapshots.poke()})
            else:
                self._send(404, b"Not found", "text/plain")

    return Handler


def serve(collect: Callable[[], dict], login: str, port: int = PORT,
          refresh_seconds: float = 60, log=print) -> None:
    require(login)
    snapshots = Snapshots(collect, refresh_seconds)
    snapshots.start()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler(snapshots, login))
    log(json.dumps({"event": "serve", "url": f"http://127.0.0.1:{port}/"}))
    httpd.serve_forever()


def plist(repo: Path, logs: Path, login: str, port: int = PORT,
          refresh_seconds: float = 60, uv: str | None = None) -> dict[str, Any]:
    return launchd.job(
        LABEL, repo,
        ["dashboard", "serve", "--port", str(port),
         "--refresh", str(int(refresh_seconds))],
        logs, "dashboard",
        env={"GD_LOGIN": login, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}, uv=uv)


def install(repo: Path, logs: Path, login: str, port: int = PORT,
            refresh_seconds: float = 60) -> Path:
    return launchd.install(plist(repo, logs, require(login), port, refresh_seconds))
