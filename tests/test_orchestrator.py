"""Orchestrator policy with fake providers and an in-memory lease store."""

from gammeldansk.compute.orchestrator import Orchestrator
from gammeldansk.core import config
from gammeldansk.core import lease as L
from gammeldansk.runs.port import CheckpointRef


class Store:
    def __init__(self):
        self.value, self.version, self.step = None, 0, 0

    def read_lease(self):
        return self.value, str(self.version)

    def write_lease(self, lease, expected):
        if expected != str(self.version):
            return None
        self.value, self.version = lease, self.version + 1
        return str(self.version)

    def latest_checkpoint(self):
        return CheckpointRef(self.step, 1.0, "x", "x") if self.step else None


class Fake:
    def __init__(self, name, quota=None, manual=False):
        self.name, self.quota, self.manual = name, quota, manual
        self.state, self.started = "idle", 0

    def start(self, path):
        self.started += 1
        return {"link": "https://example"} if self.manual else {}

    def stop(self, run):
        pass

    def status(self, run):
        return {"state": self.state}

    def quota_seconds(self):
        return self.quota


class Notes:
    def __init__(self):
        self.events = []

    def notify(self, event, message):
        self.events.append((event, message))


def make(tmp_path, order=("kaggle", "mac"), dry=False, **quotas):
    c = config.from_dict({"name": "r", "budget": {"steps": 1000},
                          "providers": {"order": list(order)}})
    store, notes = Store(), Notes()
    provs = {n: Fake(n, quotas.get(n), manual=(n == "colab")) for n in order}
    clock = [1000.0]
    o = Orchestrator(c, "r.toml", store, provs, notes, tmp_path / "s.json",
                     dry_run=dry, clock=lambda: clock[0], log=lambda s: None)
    return o, store, provs, notes, clock


def test_starts_best_provider_when_no_lease(tmp_path):
    o, store, provs, notes, clock = make(tmp_path, kaggle=30 * 3600)
    d = o.poll()
    assert (d.action, d.provider) == ("start", "kaggle")
    assert provs["kaggle"].started == 1
    # While it starts, nothing else is started.
    provs["kaggle"].state = "running"
    assert o.poll().action == "none" and provs["mac"].started == 0
    assert any(e == "start" for e, _ in notes.events)


def test_skips_provider_without_quota(tmp_path):
    o, store, provs, *_ = make(tmp_path, kaggle=600)
    d = o.poll()
    assert (d.action, d.provider) == ("start", "mac")


def test_better_provider_takes_over_from_mac(tmp_path):
    o, store, provs, notes, clock = make(tmp_path, kaggle=30 * 3600)
    L.acquire(store, "mac:host", 600, clock[0])
    provs["mac"].state = "running"
    d = o.poll()
    assert (d.action, d.provider) == ("start", "kaggle")  # its worker asks mac
    provs["kaggle"].state = "running"
    assert o.poll().action == "none"  # no second start while it starts


def test_error_blocks_until_reset(tmp_path):
    o, store, provs, notes, clock = make(tmp_path, kaggle=30 * 3600)
    o.poll()
    provs["kaggle"].state = "error"
    d = o.poll()
    assert (d.action, d.provider) == ("start", "mac")  # falls back, no retry
    assert "kaggle" in o.state["blocked"]
    assert any(e == "blocked" for e, _ in notes.events)
    o.reset("kaggle")
    assert "kaggle" not in o.state["blocked"]


def test_manual_link_times_out(tmp_path):
    o, store, provs, notes, clock = make(tmp_path, order=("colab", "mac"))
    d = o.poll()
    assert d.provider == "colab" and any(e == "click" for e, _ in notes.events)
    clock[0] += 3600  # nobody clicked
    d = o.poll()
    assert "colab" in o.state["blocked"]
    assert (d.action, d.provider) == ("start", "mac")


def test_done_and_dry_run(tmp_path):
    o, store, provs, notes, clock = make(tmp_path, dry=True)
    d = o.poll()
    assert d.action == "start" and provs["kaggle"].started == 0  # dry run
    assert any(e == "dry-run" for e, _ in notes.events)
    store.step = 1000
    assert o.poll().reason == "run done"


def test_mac_gpu_lock_makes_mac_unavailable(tmp_path):
    import os

    o, store, provs, notes, clock = make(tmp_path, order=("mac", "kaggle"))
    o.runs_dir = tmp_path
    lock = tmp_path / ".gpu.lock"
    lock.write_text(f"pid {os.getpid()}\n")  # another live process holds it
    d = o.poll()
    assert provs["mac"].started == 0
    assert (d.action, d.provider) == ("start", "kaggle")
    assert d.info["why_not"]["mac"] == f"GPU busy (pid {os.getpid()})"


def test_mac_gpu_lock_alone_leaves_no_usable_provider(tmp_path):
    import os

    o, store, provs, notes, clock = make(tmp_path, order=("mac",))
    o.runs_dir = tmp_path
    (tmp_path / ".gpu.lock").write_text(f"pid {os.getpid()}\n")
    d = o.poll()
    assert d.action == "none" and "mac GPU busy" in d.reason
    assert provs["mac"].started == 0
    (tmp_path / ".gpu.lock").write_text("")  # released
    clock[0] += 10
    d = o.poll()
    assert (d.action, d.provider) == ("start", "mac") and "mac" not in d.info[
        "why_not"]
