"""MLX backend for Apple Silicon.

FP32 master weights and AdamW moments. Matrix products run in BF16 by
default. Parameters are a flat dict keyed by Hugging Face Qwen3 names, so
the portable checkpoint needs no renaming.
"""

from __future__ import annotations

import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...core.config import ModelSpec, OptimConfig
from ...core.objectives import Batch, as_batch
from ...core.sampled_head import HeadSample
from ...model import init_weights, parameter_shapes
from ..port import (
    StepResult,
    TrainState,
    check_batch,
    check_optim,
    check_rows,
    default_micro_rows,
)

EMBED = "model.embed_tokens.weight"


def _norm(x, w, eps):
    return mx.fast.rms_norm(x, w.astype(x.dtype), eps)


def hidden(p, tokens, spec: ModelSpec, dtype):
    b, n = tokens.shape
    h_, kv, d, eps = spec.heads, spec.kv_heads, spec.head_dim, spec.norm_eps
    x = p[EMBED][tokens].astype(dtype)

    def lin(t, name):
        return t @ p[name].astype(dtype).T

    def rope(t):
        return mx.fast.rope(t, d, traditional=False, base=spec.rope_theta, scale=1.0,
                            offset=0)

    for i in range(spec.depth):
        pre = f"model.layers.{i}."
        a = _norm(x, p[pre + "input_layernorm.weight"], eps)
        q = lin(a, pre + "self_attn.q_proj.weight").reshape(b, n, h_, d)
        k = lin(a, pre + "self_attn.k_proj.weight").reshape(b, n, kv, d)
        v = lin(a, pre + "self_attn.v_proj.weight").reshape(b, n, kv, d)
        q = _norm(q, p[pre + "self_attn.q_norm.weight"], eps).transpose(0, 2, 1, 3)
        k = _norm(k, p[pre + "self_attn.k_norm.weight"], eps).transpose(0, 2, 1, 3)
        att = mx.fast.scaled_dot_product_attention(
            rope(q), rope(k), v.transpose(0, 2, 1, 3), scale=d**-0.5, mask="causal"
        )
        att = att.transpose(0, 2, 1, 3).reshape(b, n, h_ * d)
        x = x + lin(att, pre + "self_attn.o_proj.weight")
        a = _norm(x, p[pre + "post_attention_layernorm.weight"], eps)
        gate = lin(a, pre + "mlp.gate_proj.weight")
        up = lin(a, pre + "mlp.up_proj.weight")
        x = x + lin(nn.silu(gate) * up, pre + "mlp.down_proj.weight")
    return _norm(x, p["model.norm.weight"], eps)


def _ce(logits, targets):
    # Metal's fused cross entropy accumulates in FP32; the CPU path does not.
    if mx.default_device() == mx.cpu:
        logits = logits.astype(mx.float32)
    return mx.fast.cross_entropy(logits, targets)


def token_losses(p, inputs, targets, spec, dtype):
    h = hidden(p, inputs, spec, dtype)
    return _ce(h @ p[EMBED].astype(dtype).T, targets).astype(mx.float32)


def full_loss(p, inputs, targets, spec, dtype):
    return token_losses(p, inputs, targets, spec, dtype).mean()


def sampled_losses(p, inputs, ids, targets, bias, spec, dtype):
    h = hidden(p, inputs, spec, dtype)
    z = h @ p[EMBED][ids].astype(dtype).T + bias.astype(dtype)
    return _ce(z, targets).astype(mx.float32)


def sampled_loss(p, inputs, ids, targets, bias, spec, dtype):
    return sampled_losses(p, inputs, ids, targets, bias, spec, dtype).mean()


def masked_full_loss(p, inputs, targets, mask, spec, dtype):
    """Weighted sum of a micro-batch; the caller divides by the global mask sum."""
    return (token_losses(p, inputs, targets, spec, dtype) * mask).sum()


def masked_sampled_loss(p, inputs, ids, targets, bias, mask, spec, dtype):
    return (sampled_losses(p, inputs, ids, targets, bias, spec, dtype) * mask).sum()


def adamw(p, m, v, grads, lr, t, o: OptimConfig):
    """Clip by global norm, then AdamW with bias correction and decoupled decay.

    Same arithmetic as torch.optim.AdamW, so moments are portable.
    """
    sq = sum(mx.sum(mx.square(g)) for g in grads.values())
    norm = mx.sqrt(sq)
    scale = mx.minimum(1.0, o.clip / (norm + 1e-6))
    bc1 = 1 - o.beta1**t
    bc2 = 1 - o.beta2**t
    np_, nm, nv = {}, {}, {}
    for k in p:
        g = grads[k] * scale
        nm[k] = o.beta1 * m[k] + (1 - o.beta1) * g
        nv[k] = o.beta2 * v[k] + (1 - o.beta2) * mx.square(g)
        denom = mx.sqrt(nv[k]) / mx.sqrt(bc2) + o.eps
        w = p[k] * (1 - lr * o.weight_decay)
        np_[k] = w - (lr / bc1) * nm[k] / denom
    return np_, nm, nv, norm


class MLXBackend:
    name = "mlx"

    def __init__(self, spec: ModelSpec, optim: OptimConfig, *, rows: int, context: int,
                 precision: str | None = None, micro_rows: int | None = None):
        check_optim(optim)
        self.spec, self.optim = spec, optim
        self.device = "gpu" if mx.default_device() == mx.gpu else "cpu"
        self.precision = precision or "bf16"
        if self.precision not in ("bf16", "fp32"):
            raise ValueError(f"MLX precision must be bf16 or fp32: {self.precision}")
        self.dtype = mx.bfloat16 if self.precision == "bf16" else mx.float32
        self.micro_rows = micro_rows or default_micro_rows("mlx", context, rows)
        self.params = self.m = self.v = None
        self.adam_step = 0
        d = self.dtype
        self._full = mx.compile(
            mx.value_and_grad(partial(full_loss, spec=spec, dtype=d)))
        self._sampled = mx.compile(
            mx.value_and_grad(partial(sampled_loss, spec=spec, dtype=d)))
        self._masked_full = mx.compile(
            mx.value_and_grad(partial(masked_full_loss, spec=spec, dtype=d)))
        self._masked_sampled = mx.compile(
            mx.value_and_grad(partial(masked_sampled_loss, spec=spec, dtype=d)))
        self._update = mx.compile(partial(adamw, o=optim))
        self._tokens = mx.compile(partial(token_losses, spec=spec, dtype=d))
        self._hidden = mx.compile(partial(hidden, spec=spec, dtype=d))

    # State

    def init(self, seed: int) -> None:
        w = init_weights(self.spec, seed)
        zeros = {k: np.zeros_like(x) for k, x in w.items()}
        self.set_state(TrainState(w, zeros, dict(zeros), 0))

    def set_state(self, state: TrainState) -> None:
        shapes = parameter_shapes(self.spec)
        for part in (state.weights, state.m, state.v):
            if part.keys() != shapes.keys():
                raise ValueError("State names differ from the model spec")
            for k, x in part.items():
                if tuple(x.shape) != shapes[k]:
                    raise ValueError(f"Shape of {k} differs from the model spec")

        def conv(d):
            return {k: mx.array(np.asarray(x, np.float32)) for k, x in d.items()}

        self.params, self.m, self.v = conv(state.weights), conv(state.m), conv(state.v)
        self.adam_step = int(state.adam_step)
        mx.eval(self.params, self.m, self.v)

    def get_state(self) -> TrainState:
        """Read-only NumPy views of the FP32 state, not copies.

        Each view holds its MLX array, and MLX arrays are never changed in
        place, so a view keeps the values it was taken with after more
        training steps. Copying would add 1.3 GB (108M parameters) to a
        checkpoint save. Cached buffers are freed first.
        """
        mx.eval(self.params, self.m, self.v)
        mx.clear_cache()

        def view(x):
            a = np.asarray(x)
            if a.dtype != np.float32:
                a = a.astype(np.float32)
            a.flags.writeable = False
            return a

        def conv(d):
            return {k: view(x) for k, x in d.items()}

        return TrainState(conv(self.params), conv(self.m), conv(self.v), self.adam_step)

    # Training

    def train_step(self, rows: np.ndarray | Batch, lr: float,
                   head: HeadSample | None = None) -> StepResult:
        b = as_batch(rows)
        check_batch(b, self.spec.vocab)
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("Expected a finite nonnegative learning rate")
        inputs = mx.array(b.inputs, dtype=mx.int32)
        labels = mx.array(b.targets, dtype=mx.int32)
        mask = None
        if b.mask is not None:
            mask = mx.array(b.mask / b.mask.sum(), dtype=mx.float32)
        if head is not None:
            ids = mx.array(head.ids, dtype=mx.int32)
            targets = mx.array(head.targets, dtype=mx.int32)
            bias = mx.array(head.bias if head.bias is not None
                            else np.zeros(len(head.ids), np.float32))
        n = len(b.inputs)
        loss, grads = mx.array(0.0), None
        for start in range(0, n, self.micro_rows):
            cut = slice(start, start + self.micro_rows)
            part = inputs[cut]
            share = part.shape[0] / n
            if mask is not None:
                share = 1.0  # the mask already carries the global normalisation
                if head is None:
                    value, g = self._masked_full(self.params, part, labels[cut],
                                                 mask[cut])
                else:
                    value, g = self._masked_sampled(self.params, part, ids,
                                                    targets[cut], bias, mask[cut])
            elif head is None:
                value, g = self._full(self.params, part, labels[cut])
            else:
                value, g = self._sampled(self.params, part, ids, targets[cut], bias)
            loss = loss + share * value
            if grads is None:
                grads = {k: share * t for k, t in g.items()}
            else:
                grads = {k: grads[k] + share * t for k, t in g.items()}
            mx.async_eval(loss, grads)
        self.adam_step += 1
        self.params, self.m, self.v, norm = self._update(
            self.params, self.m, self.v, grads, mx.array(lr, dtype=mx.float32),
            mx.array(self.adam_step, dtype=mx.float32))
        mx.eval(self.params, self.m, self.v, loss, norm)
        result = StepResult(loss.item(), norm.item())
        if not (math.isfinite(result.loss) and math.isfinite(result.grad_norm)):
            raise FloatingPointError("Nonfinite loss or gradient norm")
        return result

    # Evaluation

    def token_losses(self, rows: np.ndarray) -> np.ndarray:
        check_rows(rows, self.spec.vocab)
        x = mx.array(rows, dtype=mx.int32)
        parts = []
        for start in range(0, len(rows), self.micro_rows):
            part = x[start : start + self.micro_rows]
            out = self._tokens(self.params, part[:, :-1], part[:, 1:])
            mx.async_eval(out)
            parts.append(out)
        return np.array(mx.concatenate(parts), dtype=np.float32)

    def row_losses(self, rows: np.ndarray) -> np.ndarray:
        return self.token_losses(rows).mean(axis=1)

    def next_logits(self, inputs: np.ndarray, positions: np.ndarray) -> np.ndarray:
        check_rows(np.concatenate([inputs, inputs[:, :1]], axis=1), self.spec.vocab)
        h = self._hidden(self.params, mx.array(inputs, dtype=mx.int32))
        last = h[mx.arange(len(inputs)), mx.array(positions, dtype=mx.int32)]
        z = (last @ self.params[EMBED].astype(last.dtype).T).astype(mx.float32)
        return np.array(z)

    def memory(self) -> dict[str, float]:
        return {"active_gib": mx.get_active_memory() / 2**30,
                "peak_gib": mx.get_peak_memory() / 2**30}

    def close(self) -> None:
        self.params = self.m = self.v = None
        mx.clear_cache()
