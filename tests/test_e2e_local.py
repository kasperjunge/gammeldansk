"""End to end on the Mac: tiny model, real streamed data, kill, resume, switch.

Run with: uv run pytest -m e2e -s tests/test_e2e_local.py
Needs the HF token for the private dataset, MLX and torch with MPS.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from gammeldansk.core import checkpoint as ck

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "tiny-local.toml"


def gd(runs, *args):
    return [sys.executable, "-m", "gammeldansk.cli", "worker", "--run", str(CONFIG),
            "--runs-dir", str(runs), "--trace", *args]


def trace(runs):
    path = runs / "tiny-local" / "logs" / "trace.jsonl"
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        rows[r["step"]] = r  # a resumed step overwrites the crashed one
    return rows


def latest(runs):
    slots = json.loads((runs / "tiny-local" / "slots.json").read_text())
    step = slots["latest"]["step"]
    return ck.load(runs / "tiny-local" / "checkpoints" / f"step-{step}")


def report(name, value):
    print(f"E2E {name}: {value}")


def test_kill_resume_switch(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    try:
        subprocess.run(gd(a, "--stop-at-step", "200"), check=True, capture_output=True)

        # B: kill -9 between the checkpoints at 100 and 200.
        proc = subprocess.Popen(gd(b), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        path = b / "tiny-local" / "logs" / "trace.jsonl"
        deadline = time.time() + 300
        while time.time() < deadline:
            if path.exists() and len(path.read_text().splitlines()) >= 150:
                break
            time.sleep(0.05)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait()
        killed_at = len(path.read_text().splitlines())
        report("killed at step", killed_at)
        assert 100 < killed_at < 200
        assert latest(b).step == 100

        out = subprocess.run(gd(b, "--stop-at-step", "200"), check=True,
                             capture_output=True, text=True).stdout
        resume = next(json.loads(x) for x in out.splitlines() if '"resume"' in x)
        report("resume", resume)
        ta, tb = trace(a), trace(b)
        for s in range(101, 201):
            assert tb[s]["batch"] == ta[s]["batch"], f"data order differs at {s}"
            assert tb[s]["lr"] == ta[s]["lr"]
            assert tb[s]["head"] == ta[s]["head"]
        diffs = [abs(tb[s]["loss"] - ta[s]["loss"]) for s in range(101, 201)]
        report("max loss diff, resumed vs uninterrupted (steps 101-200)", max(diffs))
        assert max(diffs) < 1e-3

        ca, cb = latest(a), latest(b)
        assert ca.step == cb.step == 200
        assert ca.meta["adam_step"] == cb.meta["adam_step"] == 200
        assert ca.meta["data_cursor"] == cb.meta["data_cursor"]
        assert ca.meta["rng"] == cb.meta["rng"]
        worst = {}
        for part in ("weights", "m", "v"):
            x, y = getattr(ca, part), getattr(cb, part)
            worst[part] = max(float(np.abs(x[k] - y[k]).max()) for k in x)
        report("max abs state diff at step 200", worst)
        assert worst["weights"] < 1e-4

        # A continues on MLX as the reference; B switches to torch on MPS.
        subprocess.run(gd(a), check=True, capture_output=True)
        out = subprocess.run(gd(b, "--backend", "torch", "--device", "mps"),
                             check=True, capture_output=True, text=True).stdout
        resume = next(json.loads(x) for x in out.splitlines() if '"resume"' in x)
        report("switch", resume)
        ta, tb = trace(a), trace(b)
        assert all(tb[s]["backend"] == "torch" for s in range(201, 301))
        for s in range(201, 301):
            assert tb[s]["batch"] == ta[s]["batch"], f"data order differs at {s}"
            assert tb[s]["lr"] == ta[s]["lr"]
        la = np.array([ta[s]["loss"] for s in range(201, 301)])
        lb = np.array([tb[s]["loss"] for s in range(201, 301)])
        report("loss MLX steps 191-200", round(float(np.mean(
            [tb[s]["loss"] for s in range(191, 201)])), 4))
        report("loss torch steps 201-210 vs MLX reference",
               (round(float(lb[:10].mean()), 4), round(float(la[:10].mean()), 4)))
        report("loss torch steps 291-300 vs MLX reference",
               (round(float(lb[-10:].mean()), 4), round(float(la[-10:].mean()), 4)))
        assert abs(lb[:10].mean() - la[:10].mean()) < 0.03 * la[:10].mean()
        assert abs(lb[-10:].mean() - la[-10:].mean()) < 0.03 * la[-10:].mean()
        assert lb[-10:].mean() < lb[:10].mean() + 0.05
        fa, fb = latest(a), latest(b)
        report("val loss at 300 (MLX ref, switched)",
               (fa.meta["val_loss"], fb.meta["val_loss"]))
        assert fb.meta["backend"] == "torch" and fb.step == 300
        assert abs(fa.meta["val_loss"] - fb.meta["val_loss"]) < 0.05
        kept = list((b / "tiny-local" / "checkpoints").iterdir())
        report("checkpoints kept", sorted(p.name for p in kept))
        assert len(kept) <= 2
        assert not (b / "tiny-local" / "scratch").exists()
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
