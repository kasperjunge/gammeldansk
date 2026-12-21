"""The published gist always matches the generated notebook."""

import pytest

from fakes import FakeGist
from gammeldansk.compute import colab
from gammeldansk.compute.colab.notebook import render
from test_orchestrator import Notes, Store

KEY = (colab.GIST_ID, colab.FILE)


def test_sync_skips_a_current_gist():
    gist = FakeGist({KEY: render()})
    assert colab.sync_gist(gist) is False and gist.writes == []


@pytest.mark.parametrize("old", [None, "stale notebook"])
def test_sync_republishes_a_missing_or_stale_gist(old):
    gist = FakeGist({KEY: old} if old else {})
    assert colab.sync_gist(gist) is True
    assert gist.writes == [KEY] and gist.files[KEY] == render()
    assert colab.sync_gist(gist) is False  # now current


def test_sync_fails_if_the_write_does_not_take():
    class Stuck(FakeGist):
        def write(self, gist_id, filename, content):
            self.writes.append((gist_id, filename))

    with pytest.raises(RuntimeError):
        colab.sync_gist(Stuck({KEY: "stale"}))


def colab_start(tmp_path, monkeypatch, gist):
    import gammeldansk.compute.code as code

    cfg = tmp_path / "x.toml"
    cfg.write_text('name = "x"\n[store]\nkind = "hf"\n')
    monkeypatch.setattr(code, "publish", lambda *a, **k: {"commit": "c0ffee"})
    return colab.ColabProvider(tmp_path, write_next=lambda *a: None, gist=gist), cfg


def test_gd_colab_start_republishes_a_stale_gist(tmp_path, monkeypatch):
    gist = FakeGist({KEY: "stale"})
    p, cfg = colab_start(tmp_path, monkeypatch, gist)
    out = p.start(str(cfg))
    assert out["gist"] == "republished" and gist.files[KEY] == render()


def test_orchestrator_handoff_to_colab_syncs_the_gist(tmp_path, monkeypatch):
    from gammeldansk.compute.orchestrator import Orchestrator
    from gammeldansk.core import config

    gist = FakeGist({KEY: "stale"})
    p, cfg = colab_start(tmp_path, monkeypatch, gist)
    c = config.from_dict({"name": "x", "budget": {"steps": 1000},
                          "providers": {"order": ["colab"]}})
    notes = Notes()
    o = Orchestrator(c, str(cfg), Store(), {"colab": p}, notes, tmp_path / "s.json",
                     clock=lambda: 1000.0, log=lambda s: None)
    d = o.poll()
    assert (d.action, d.provider) == ("start", "colab")
    assert d.info["started"]["gist"] == "republished"
    assert gist.files[KEY] == render()
    assert any(e == "click" for e, _ in notes.events)


def test_publish_notebook_writes_the_file_and_syncs(tmp_path):
    gist = FakeGist()
    (tmp_path / "notebooks").mkdir()
    assert colab.publish_notebook(tmp_path, gist) == colab.NOTEBOOK
    assert (tmp_path / "notebooks" / colab.FILE).read_text() == render()
    assert gist.files[KEY] == render()
