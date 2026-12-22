"""Local RunStore slots, GPU lock, launchd plist and the TensorBoard writer."""

import plistlib

import numpy as np
import pytest

from gammeldansk.compute.lock import Busy, gpu_lock
from gammeldansk.compute.mac import plist
from gammeldansk.core import checkpoint as ck
from gammeldansk.runs.local import LocalRunStore


def stage(store, step):
    w = {"model.norm.weight": np.full(4, step, np.float32)}
    z = {"model.norm.weight": np.zeros(4, np.float32)}
    path = store.scratch_dir() / f"step-{step}"
    ck.save(ck.Checkpoint(w, z, dict(z), {"step": step}), path)
    return path


def test_store_keeps_only_latest_and_best(tmp_path):
    s = LocalRunStore(tmp_path, "r")
    for step, score in [(1, 3.0), (2, 2.0), (3, 2.5), (4, 2.6)]:
        s.put_checkpoint(stage(s, step), step, score)
    assert s.latest_checkpoint().step == 4 and s.best_checkpoint().step == 2
    assert {p.name for p in (s.root / "checkpoints").iterdir()} == {"step-2", "step-4"}
    with pytest.raises(ValueError):
        s.put_checkpoint(stage(s, 3), 3, 1.0)
    got = ck.load(s.fetch_checkpoint(s.latest_checkpoint()))
    assert got.weights["model.norm.weight"][0] == 4


def test_gpu_lock_is_exclusive(tmp_path):
    with gpu_lock(tmp_path):
        with pytest.raises(Busy):
            with gpu_lock(tmp_path):
                pass
    with gpu_lock(tmp_path):
        pass


def test_plist_restarts_only_after_crash(tmp_path):
    p = plist("tiny", "configs/tiny-local.toml", tmp_path, tmp_path / "runs",
              uv="/usr/bin/uv")
    assert p["KeepAlive"] == {"SuccessfulExit": False}
    assert p["ThrottleInterval"] >= 60
    args = p["ProgramArguments"]
    assert args[0] == "/usr/bin/uv" and "worker" in args and "--run" in args
    plistlib.loads(plistlib.dumps(p))


def test_tensorboard_events(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    from gammeldansk.monitor.port import TRAIN_LOSS, VAL_BPB, validation_values
    from gammeldansk.monitor.tensorboard import TensorBoard

    b = TensorBoard(tmp_path)
    b.layout(1)
    b.scalars(1, {TRAIN_LOSS: 5.0, **validation_values(
        {"val_loss": 6.0, "val_bpb": 2.0, "val_genres": {"books": 5.5}})})
    b.scalars(2, {TRAIN_LOSS: 4.0, **validation_values({"val_loss": 5.0})})
    b.text(2, "samples", "**1. Han** gik")
    b.close()
    acc = EventAccumulator(str(tmp_path))
    acc.Reload()
    assert [e.value for e in acc.Scalars(TRAIN_LOSS)] == [5.0, 4.0]
    assert [e.value for e in acc.Scalars(VAL_BPB)] == [2.0]  # missing bpb skipped
    assert "samples" in acc.Tags()["tensors"]


def test_board_order():
    """TensorBoard sorts by tag name: headline first, training loss under
    validation loss overall, then genres, learning rate, progress, provider."""
    from gammeldansk.monitor import port

    order = [port.VAL_BPB, port.VAL_OVERALL, port.TRAIN_LOSS,
             port.VALIDATION + "books", port.VALIDATION + "newspapers",
             port.TRAIN_LR, port.PERCENT, port.SPEED, port.PROVIDER,
             port.EVAL_BPB, port.EVAL_LOSS]
    assert sorted(order) == order
