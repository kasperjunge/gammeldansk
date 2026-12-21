"""Agent-driven cloud starts: the next.json handoff and fast fallback timing."""

from pathlib import Path

import huggingface_hub
import pytest

from fakes import FakeGist
from gammeldansk.compute import colab, control
from gammeldansk.compute.code import BOOTSTRAP, CLOUD_LEASE_SECONDS
from gammeldansk.compute.colab.notebook import RESOLVE, render
from gammeldansk.core import lease as L
from test_orchestrator import make


class FakeHub:
    """Just enough of HfApi and hf_hub_download for the control repo."""

    def __init__(self):
        self.files = {}

    def create_repo(self, repo, **kw):
        pass

    def create_commit(self, repo, ops, **kw):
        for op in ops:
            self.files[(repo, op.path_in_repo)] = op.path_or_fileobj

    def hf_hub_download(self, repo, path, revision=None, local_dir=None, **kw):
        from huggingface_hub.errors import EntryNotFoundError

        if (repo, path) not in self.files:
            raise EntryNotFoundError(path)
        out = Path(local_dir) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.files[(repo, path)])
        return str(out)


def test_next_json_round_trip():
    hub = FakeHub()
    assert control.read_next(repo="o/ctl", api=hub) is None
    control.write_next("big", "o/gd-run-big", "colab", "abc", repo="o/ctl",
                       api=hub, now=123.0)
    assert control.read_next(repo="o/ctl", api=hub) == {
        "run": "big", "run_repo": "o/gd-run-big", "provider": "colab",
        "requested_at": 123.0, "code": "abc"}


def test_notebook_reads_the_run_from_next_json(tmp_path, monkeypatch):
    hub = FakeHub()
    control.write_next("big", "o/gd-run-big", "colab", "abc", repo="o/ctl", api=hub)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.hf_hub_download)
    ns = {}
    exec(BOOTSTRAP, ns)  # the notebook's bootstrap cell
    seen = []
    api = type("A", (), {"model_info": lambda s, r: seen.append(r)})
    ns.update(RUN="", OWNER="Juunge", CONTROL_REPO="o/ctl", WORK=str(tmp_path),
              HfApi=api)
    exec(RESOLVE, ns)  # the notebook's "Which run" cell
    assert (ns["RUN"], ns["RUN_REPO"]) == ("big", "o/gd-run-big")
    assert seen == ["o/gd-run-big"]
    ns["RUN"] = "manual"  # the override still works
    exec(RESOLVE, ns)
    assert ns["RUN_REPO"] == "Juunge/gd-run-manual"


def test_colab_start_points_next_json_at_the_run(tmp_path, monkeypatch):
    cfg = tmp_path / "x.toml"
    cfg.write_text('name = "x"\n[store]\nkind = "hf"\n')
    import gammeldansk.compute.code as code

    monkeypatch.setattr(code, "publish", lambda *a, **k: {"commit": "c0ffee"})
    written = []
    gist = FakeGist({(colab.GIST_ID, colab.FILE): render()})
    p = colab.ColabProvider(tmp_path, write_next=lambda *a: written.append(a),
                            gist=gist)
    out = p.start(str(cfg))
    assert written == [("x", "Juunge/gd-run-x", "c0ffee")]
    assert out["link"].startswith("https://colab.research.google.com/gist/")
    assert out["gist"] == "current" and gist.writes == []


def test_colab_status_sees_a_lost_lease():
    lease = L.Lease("colab:h", "t", 0, 0, 300)
    p = colab.ColabProvider(Path("."), read_lease=lambda r: lease, clock=lambda: 100)
    assert p.status("x")["state"] == "running"
    p.clock = lambda: 301
    assert p.status("x")["state"] == "lost"


def test_cloud_lease_survives_missed_beats_and_frees_fast():
    beat = 60  # the hub-run minimum: each heartbeat is a commit
    assert CLOUD_LEASE_SECONDS >= 3 * beat  # a few missed beats or a slow upload
    assert CLOUD_LEASE_SECONDS <= 300  # a dead session frees the run in 5 min


@pytest.mark.parametrize("interval", [60, 120])
def test_orchestrator_falls_back_after_lost_colab_lease(tmp_path, interval):
    o, store, provs, notes, clock = make(tmp_path, order=("colab", "mac"))
    t0 = clock[0]
    lease = L.acquire(store, "colab:host", CLOUD_LEASE_SECONDS, t0)
    provs["colab"].state = "running"
    # Colab heartbeats every 60 s for ten minutes, then the session dies.
    died = t0 + 600
    started_mac = None
    while clock[0] < died + 3600 and started_mac is None:
        if clock[0] <= died and clock[0] - lease.heartbeat_at >= 60:
            lease = L.heartbeat(store, lease, CLOUD_LEASE_SECONDS, clock[0])
        if clock[0] > died:
            provs["colab"].state = "lost"
        d = o.poll()
        if d.action == "start":
            assert d.provider == "mac"
            started_mac = clock[0]
        clock[0] += interval
    last_beat = lease.heartbeat_at
    assert started_mac is not None
    assert started_mac - last_beat <= CLOUD_LEASE_SECONDS + interval
    assert "colab" in o.state["blocked"]
    assert provs["colab"].started == 0  # no new link for the dead provider
    assert sum(e == "lost" for e, _ in notes.events) == 1
    o.poll()  # the next poll does not notify again
    assert sum(e == "lost" for e, _ in notes.events) == 1


def test_lost_colab_cooldown_expires(tmp_path):
    o, store, provs, notes, clock = make(tmp_path, order=("colab", "mac"))
    L.acquire(store, "colab:host", CLOUD_LEASE_SECONDS, clock[0])
    clock[0] += CLOUD_LEASE_SECONDS + 1
    assert o.poll().provider == "mac"
    provs["mac"].state = "running"
    L.acquire(store, "mac:host", 7200, clock[0])
    clock[0] += 3601
    # Colab is preferred again once the cooldown is over: mac yields to it.
    assert o.poll().provider == "colab"
