"""Backend parity, portable checkpoint round trip and HF export."""

import numpy as np
import pytest

from gammeldansk.core import checkpoint as ck
from gammeldansk.core.config import ModelSpec, OptimConfig
from gammeldansk.core.sampled_head import SampledHead

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from gammeldansk.backends.port import TrainState  # noqa: E402
from gammeldansk.backends.registry import create  # noqa: E402

SPEC = ModelSpec(vocab=512, width=128, depth=2, heads=2, kv_heads=1, head_dim=64,
                 ff=256)
OPT = OptimConfig(lr=1e-3)
ROWS, CONTEXT = 4, 32
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def batch(seed=0):
    return np.random.default_rng(seed).integers(
        0, SPEC.vocab, size=(ROWS, CONTEXT + 1)).astype(np.int32)


def make(name, precision="fp32", device=None, micro_rows=None):
    return create(name, SPEC, OPT, rows=ROWS, context=CONTEXT, device=device,
                  precision=precision, micro_rows=micro_rows)


def close_updates(a, b, lr, atol=2e-5, frac=1e-3):
    """Weights after AdamW agree, allowing near-zero gradients to flip.

    In early steps AdamW moves each weight by about lr * sign(g). Where g is
    close to zero, float rounding can flip the sign, so a few elements may
    differ by up to 2 * lr.
    """
    diff = np.abs(a - b)
    assert diff.max() <= 2 * lr + 1e-6
    assert (diff > atol).mean() <= frac


def same_state(a: TrainState, b: TrainState):
    assert a.adam_step == b.adam_step
    for part in ("weights", "m", "v"):
        x, y = getattr(a, part), getattr(b, part)
        assert x.keys() == y.keys()
        for k in x:
            assert np.array_equal(x[k], y[k]), (part, k)


@pytest.mark.parametrize("device", DEVICES)
def test_parity_fp32_loss_and_update(device):
    m, t = make("mlx"), make("torch", device=device)
    m.init(7)
    t.init(7)
    rows = batch()
    lm, lt = m.row_losses(rows), t.row_losses(rows)
    np.testing.assert_allclose(lm, lt, rtol=1e-4)
    assert abs(lm.mean() - np.log(SPEC.vocab)) < 0.1
    # One full-vocab step and one sampled-head step agree too.
    head = SampledHead(SPEC.vocab, 256, seed=1).draw(rows)
    for h in (None, head):
        rm, rt = m.train_step(rows, 1e-3, h), t.train_step(rows, 1e-3, h)
        assert rm.loss == pytest.approx(rt.loss, rel=1e-4)
        assert rm.grad_norm == pytest.approx(rt.grad_norm, rel=1e-3)
    sm, st = m.get_state(), t.get_state()
    assert sm.adam_step == st.adam_step == 2
    for k in sm.weights:
        close_updates(sm.weights[k], st.weights[k], 1e-3)
        np.testing.assert_allclose(sm.m[k], st.m[k], atol=2e-6)


def test_parity_bf16_mlx_vs_mps():
    if "mps" not in DEVICES:
        pytest.skip("no MPS")
    m, t = make("mlx", "bf16"), make("torch", "bf16", device="mps")
    m.init(3)
    t.init(3)
    rows = batch(1)
    np.testing.assert_allclose(m.row_losses(rows), t.row_losses(rows), rtol=1e-2)


def test_micro_batches_match_full_batch():
    a, b = make("mlx", micro_rows=4), make("mlx", micro_rows=1)
    a.init(1)
    b.init(1)
    rows = batch(2)
    assert a.train_step(rows, 1e-3).loss == pytest.approx(
        b.train_step(rows, 1e-3).loss, rel=1e-5)
    for k, x in a.get_state().weights.items():
        close_updates(x, b.get_state().weights[k], 1e-3, atol=1e-6)


def to_ckpt(state: TrainState, step: int) -> ck.Checkpoint:
    return ck.Checkpoint(state.weights, state.m, state.v,
                         {"step": step, "adam_step": state.adam_step})


def from_ckpt(c: ck.Checkpoint) -> TrainState:
    return TrainState(c.weights, c.m, c.v, c.meta["adam_step"])


def test_mlx_state_views_save_like_copies(tmp_path):
    """get_state gives read-only views that keep their values and save the
    same bytes as the FP32 copies it used to return."""
    m = make("mlx", "bf16")
    m.init(5)
    m.train_step(batch(0), 1e-3)
    s = m.get_state()
    copies = TrainState(*({k: np.array(x) for k, x in getattr(s, p).items()}
                          for p in ("weights", "m", "v")), s.adam_step)
    for x in s.weights.values():
        assert not x.flags.writeable and x.dtype == np.float32
    m.train_step(batch(1), 1e-3)
    m.train_step(batch(2), 1e-3)
    same_state(s, copies)
    ck.save(to_ckpt(s, 1), tmp_path / "views")
    ck.save(to_ckpt(copies, 1), tmp_path / "copies")
    ck.verify_saved(to_ckpt(copies, 1), tmp_path / "views")
    assert ((tmp_path / "views" / ck.WEIGHTS).read_bytes()
            == (tmp_path / "copies" / ck.WEIGHTS).read_bytes())
    t = make("torch")
    t.set_state(from_ckpt(ck.load(tmp_path / "views")))
    same_state(t.get_state(), copies)


@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_round_trip_mlx_torch_mlx(tmp_path, device):
    m = make("mlx", "bf16")
    m.init(5)
    for i in range(3):
        m.train_step(batch(i), 1e-3)
    s1 = m.get_state()
    ck.save(to_ckpt(s1, 3), tmp_path / "a")

    t = make("torch", device=device)
    t.set_state(from_ckpt(ck.load(tmp_path / "a")))
    same_state(t.get_state(), s1)
    for i in range(3, 5):
        r = t.train_step(batch(i), 1e-3)
        assert np.isfinite(r.loss)
    s2 = t.get_state()
    ck.save(to_ckpt(s2, 5), tmp_path / "b")

    m2 = make("mlx", "bf16")
    m2.set_state(from_ckpt(ck.load(tmp_path / "b")))
    same_state(m2.get_state(), s2)
    assert m2.get_state().adam_step == 5
    # The resumed optimizer behaves like the original: compare next step.
    rt = t.train_step(batch(5), 1e-3)
    m3 = make("mlx", "fp32")
    m3.set_state(from_ckpt(ck.load(tmp_path / "b")))
    rm = m3.train_step(batch(5), 1e-3)
    assert rm.loss == pytest.approx(rt.loss, rel=1e-4)
    for k, x in m3.get_state().weights.items():
        close_updates(x, t.get_state().weights[k], 1e-3, frac=1e-2)


def test_hf_export_matches_logits(tmp_path):
    transformers = pytest.importorskip("transformers")
    from gammeldansk.model.hf import export

    m = make("mlx", "fp32")
    m.init(11)
    m.train_step(batch(), 1e-3)
    export(SPEC, m.get_state().weights, tmp_path / "hf")
    model = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "hf").eval()
    rows = batch(4)
    with torch.no_grad():
        logits = model(input_ids=torch.as_tensor(rows[:, :-1], dtype=torch.long)
                       ).logits.numpy()
    positions = np.full(ROWS, CONTEXT - 1)
    ours = m.next_logits(rows[:, :-1], positions)
    np.testing.assert_allclose(ours, logits[:, -1], atol=2e-3, rtol=1e-3)
