"""gd status: verdicts, progress fields and provider availability, offline."""

import json

from gammeldansk.compute.status import report
from gammeldansk.core import config
from gammeldansk.core import lease as L
from gammeldansk.runs.local import LocalRunStore

NOW = 1_800_000_000.0


class Prov:
    def __init__(self, state="idle", quota=None, ready=True):
        self.state, self.quota, self._ready = state, quota, ready

    def status(self, run):
        return {"state": self.state}

    def quota_seconds(self):
        return self.quota

    def ready(self):
        return self._ready


def setup(tmp_path, steps=1000):
    c = config.from_dict({"name": "r", "budget": {"steps": steps, "rows": 4},
                          "checks": {"heartbeat_seconds": 60, "lease_seconds": 300},
                          "providers": {"order": ["colab", "kaggle", "mac"]}})
    store = LocalRunStore(tmp_path, "r")
    provs = {"colab": Prov(), "kaggle": Prov(quota=20 * 3600.0), "mac": Prov()}
    return c, store, provs


def run(c, store, provs, now=NOW, **kw):
    r = report(c, store, provs, now=now, **kw)
    json.dumps(r)  # always serialisable
    return r


def hold(store, holder, at, ttl=300):
    lease = L.acquire(store, holder, ttl, at)
    assert lease is not None
    return lease


def test_healthy_with_progress_fields(tmp_path):
    c, store, provs = setup(tmp_path)
    store.append_metrics([
        {"step": 490, "time": "2027-01-15T08:00:00+00:00", "val_loss": 4.2},
        {"step": 500, "time": "2027-01-15T08:00:00+00:00", "loss": 4.0,
         "tokens_per_s": 12345.6}])
    hold(store, "colab:abc", NOW - 30)
    provs["colab"].state = "running"
    r = run(c, store, provs, read_session=lambda p: {
        "provider": "colab", "state": "training", "at": NOW - 600,
        "deadline": NOW + 3600} if p == "colab" else None)
    assert r["verdict"] == "healthy"
    assert r["lease"]["provider"] == "colab" and r["lease"]["heartbeat_age_s"] == 30
    assert r["step"] == 500 and r["tokens_per_s"] == 12345.6
    assert r["targets"] == 500 * c.tokens_per_step
    assert r["val_loss"] == {"value": 4.2, "step": 490}
    assert r["deadline"]["in_s"] == 3600
    assert r["providers"]["colab"]["available"] is False  # it runs
    assert r["next_provider"] == "kaggle"


def test_stalled_then_lost(tmp_path):
    c, store, provs = setup(tmp_path)
    hold(store, "colab:abc", NOW - 200)  # beat 200 s ago, ttl 300
    r = run(c, store, provs)
    assert r["verdict"] == "stalled" and "expires in 100 s" in r["reason"]
    r = run(c, store, provs, now=NOW + 150)
    assert r["verdict"] == "lost" and r["lease"]["alive"] is False


def test_stall_threshold_is_configurable(tmp_path):
    c, store, provs = setup(tmp_path)
    hold(store, "mac:host", NOW - 200)
    assert run(c, store, provs, stall_seconds=250)["verdict"] == "healthy"


def test_done(tmp_path):
    c, store, provs = setup(tmp_path, steps=1000)
    (store.root / "slots.json").write_text(json.dumps(
        {"latest": {"step": 1000, "score": 3.0, "sha256": "x"},
         "best": {"step": 1000, "score": 3.0, "sha256": "x"}}))
    r = run(c, store, provs)
    assert r["verdict"] == "done" and r["checkpoint"]["step"] == 1000


def test_needs_action_and_starting(tmp_path):
    c, store, provs = setup(tmp_path)
    r = run(c, store, provs)
    assert r["verdict"] == "needs-action" and "start colab" in r["reason"]
    r = run(c, store, provs, read_session=lambda p: {
        "provider": "colab", "state": "starting", "at": NOW - 120,
        "deadline": NOW + 9 * 3600} if p == "colab" else None)
    assert r["verdict"] == "starting"
    # An old note no longer counts.
    r = run(c, store, provs, read_session=lambda p: {
        "provider": "colab", "state": "starting", "at": NOW - 7200})
    assert r["verdict"] == "needs-action"


def test_provider_availability(tmp_path):
    c, store, provs = setup(tmp_path)
    provs["kaggle"].quota = 600.0  # under min_quota_seconds
    (tmp_path / "orchestrator").mkdir()
    state = tmp_path / "orchestrator" / "r.json"
    state.write_text(json.dumps({"blocked": {"colab": NOW + 3600}, "pending": {}}))
    r = run(c, store, provs, orchestrator_state=state)
    p = r["providers"]
    assert p["colab"]["quota"] == "unknown" and "blocked" in p["colab"]["why_not"]
    assert p["kaggle"]["why_not"] == "quota exhausted"
    assert p["mac"]["available"] and r["next_provider"] == "mac"
    provs["kaggle"]._ready = False
    assert "preflight" in run(c, store, provs)["providers"]["kaggle"]["why_not"]


def test_gpu_lock_marks_mac_busy(tmp_path):
    import os

    c, store, provs = setup(tmp_path)
    (tmp_path / ".gpu.lock").write_text(f"pid {os.getpid()}\n")
    r = run(c, store, provs, runs_dir=tmp_path)
    assert "GPU busy" in r["providers"]["mac"]["why_not"]
    (tmp_path / ".gpu.lock").write_text("")
    assert run(c, store, provs, runs_dir=tmp_path)["providers"]["mac"]["available"]


def test_status_is_read_only(tmp_path):
    c, store, provs = setup(tmp_path)
    hold(store, "colab:abc", NOW - 30)
    before = sorted((p.name, p.stat().st_mtime_ns) for p in store.root.rglob("*"))
    run(c, store, provs, runs_dir=tmp_path)
    after = sorted((p.name, p.stat().st_mtime_ns) for p in store.root.rglob("*"))
    assert before == after


def test_eta_bpb_and_history(tmp_path):
    c, store, provs = setup(tmp_path)
    store.append_metrics([
        {"step": 400, "time": "2027-01-15T08:00:00+00:00", "val_loss": 4.2,
         "val_bpb": 1.55},
        {"step": 500, "time": "2027-01-15T08:00:00+00:00", "loss": 4.0,
         "tokens_per_s": 1000.0}])
    r = run(c, store, provs, history=True)
    assert r["val_loss"]["bpb"] == 1.55
    assert r["eta_s"] == round(500 * c.tokens_per_step / 1000.0)
    assert r["history"]["val_bpb"] == [[400, 1.55]]
    assert "history" not in run(c, store, provs)
