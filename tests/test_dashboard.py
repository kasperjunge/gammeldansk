"""Dashboard: snapshots, the owner check, routes, and the status curves."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from gammeldansk.compute.status import curves
from gammeldansk.monitor import dashboard

LOGIN = "owner@example.com"


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_snapshot_keeps_last_data_on_error():
    calls = {"n": 0}

    def collect():
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("hub down")
        return {"runs": [calls["n"]]}

    s = dashboard.Snapshots(collect, 60, clock=Clock())
    assert s.refresh()["runs"] == [1] and s.get()["error"] is None
    d = s.refresh()
    assert d["runs"] == [1] and d["error"] == "RuntimeError: hub down"
    assert s.refresh()["runs"] == [3] and s.get()["error"] is None


def test_poke_is_rate_limited():
    clock = Clock()
    s = dashboard.Snapshots(lambda: {}, 60, clock=clock)
    s.refresh()
    assert not s.poke()
    clock.t += dashboard.MIN_REFRESH_GAP + 1
    assert s.poke() and s.wake.is_set()


@pytest.fixture
def server():
    s = dashboard.Snapshots(lambda: {"runs": []}, 60, clock=Clock())
    s.refresh()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0),
                                dashboard.handler(s, LOGIN, html=b"<html>page</html>"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def get(url, login=None, method="GET"):
    headers = {"Tailscale-User-Login": login} if login else {}
    req = urllib.request.Request(url, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_only_the_owner_gets_in(server):
    assert get(server + "/")[0] == 403
    assert get(server + "/", "someone@example.com")[0] == 403
    assert get(server + "/api/status", "someone@example.com")[0] == 403
    assert get(server + "/api/refresh", None, "POST")[0] == 403
    assert get(server + "/", LOGIN) == (200, b"<html>page</html>")


def test_routes(server):
    code, body = get(server + "/api/status", LOGIN)
    assert code == 200 and json.loads(body)["runs"] == []
    assert get(server + "/nope", LOGIN)[0] == 404
    code, body = get(server + "/api/refresh", LOGIN, "POST")
    assert code == 202 and json.loads(body) == {"refreshing": False}


def test_page_ships_with_the_package():
    assert b"Gammeldansk runs" in dashboard.page()


def test_serve_needs_a_login():
    with pytest.raises(ValueError):
        dashboard.serve(lambda: {}, "")


def test_curves_keep_newest_row_per_step_and_thin():
    rows = [{"step": 1, "loss": 5.0}, {"step": 2, "loss": 4.0},
            {"step": 2, "loss": 3.5},  # a resume repeats step 2
            {"step": 2, "val_loss": 4.2, "val_bpb": 1.6}]
    c = curves(rows)
    assert c["train_loss"] == [[1, 5.0], [2, 3.5]]
    assert c["val_loss"] == [[2, 4.2]] and c["val_bpb"] == [[2, 1.6]]
    many = curves([{"step": i, "loss": float(i)} for i in range(1000)])["train_loss"]
    assert len(many) == 200 and many[0] == [0, 0.0] and many[-1] == [999, 999.0]
