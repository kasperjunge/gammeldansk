"""PyTorch backend: CUDA for real runs, MPS and CPU for tests and fallback.

The network is Hugging Face Transformers' Qwen3ForCausalLM, so parameter
names match the portable checkpoint and the export directly. Master
weights stay FP32. Precision follows the device:

- CUDA with native BF16 (Ampere and newer, compute capability 8+): BF16
  autocast.
- Older CUDA (T4 is 7.5, P100 is 6.0): FP16 autocast with a dynamic loss
  scaler. torch.cuda.is_bf16_supported() is not used: it reports emulated
  BF16 as supported on a T4, which is slow.
- One GPU. On a Kaggle T4 x2 the worker uses the first GPU only; DDP
  would change the step math and isn't worth it for these model sizes.
- MPS: BF16 autocast.
- CPU: FP32.
"""

from __future__ import annotations

import contextlib
import gc
import math

import numpy as np
import torch
import torch.nn.functional as F

from ...core.config import ModelSpec, OptimConfig
from ...core.objectives import Batch, as_batch
from ...core.sampled_head import HeadSample
from ...model import init_weights, parameter_shapes
from ...model.hf import build
from ..port import (
    StepResult,
    TrainState,
    check_batch,
    check_optim,
    check_rows,
    default_micro_rows,
)


def pick_device(device: str | None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_precision(device: str) -> str:
    if device == "cuda":
        return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    if device == "mps":
        return "bf16"
    return "fp32"


class TorchBackend:
    name = "torch"

    def __init__(self, spec: ModelSpec, optim: OptimConfig, *, rows: int, context: int,
                 device: str | None = None, precision: str | None = None,
                 micro_rows: int | None = None):
        check_optim(optim)
        self.spec, self.optim = spec, optim
        self.device = pick_device(device)
        self.precision = precision or pick_precision(self.device)
        if self.precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unknown precision {self.precision}")
        self.micro_rows = micro_rows or default_micro_rows(self.device, context, rows)
        self.net = build(spec).to(self.device)
        self.params = dict(self.net.named_parameters())
        if self.params.keys() != parameter_shapes(spec).keys():
            raise RuntimeError("Transformers Qwen3 names differ from the model spec")
        self.opt = torch.optim.AdamW(
            self.params.values(), lr=optim.lr, betas=(optim.beta1, optim.beta2),
            eps=optim.eps, weight_decay=optim.weight_decay, foreach=False,
        )
        self.scaler = (torch.amp.GradScaler(self.device)
                       if self.precision == "fp16" else None)
        self.adam_step = 0

    def _amp(self):
        if self.precision == "fp32":
            return contextlib.nullcontext()
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        return torch.autocast(self.device, dtype=dtype)

    def _tensor(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), device=self.device,
                               dtype=torch.long)

    def _sync(self) -> None:
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()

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
        with torch.no_grad():
            for k, p in self.params.items():
                p.copy_(torch.from_numpy(np.asarray(state.weights[k], np.float32)))
        self.opt.state.clear()
        self.adam_step = int(state.adam_step)
        if self.adam_step:
            for k, p in self.params.items():
                self.opt.state[p] = {
                    "step": torch.tensor(float(self.adam_step)),
                    "exp_avg": torch.from_numpy(
                        np.asarray(state.m[k], np.float32).copy()).to(self.device),
                    "exp_avg_sq": torch.from_numpy(
                        np.asarray(state.v[k], np.float32).copy()).to(self.device),
                }

    def get_state(self) -> TrainState:
        self._sync()

        def host(t):
            return t.detach().to("cpu", torch.float32).numpy().copy()

        w = {k: host(p) for k, p in self.params.items()}
        if self.adam_step:
            m = {k: host(self.opt.state[p]["exp_avg"]) for k, p in self.params.items()}
            v = {k: host(self.opt.state[p]["exp_avg_sq"])
                 for k, p in self.params.items()}
        else:
            m = {k: np.zeros_like(x) for k, x in w.items()}
            v = {k: np.zeros_like(x) for k, x in w.items()}
        return TrainState(w, m, v, self.adam_step)

    # Training

    def _loss(self, part, labels, head, ids, bias, mask=None):
        h = self.net.model(input_ids=part).last_hidden_state
        weight = self.net.model.embed_tokens.weight
        if head is None:
            logits = h @ weight.to(h.dtype).T
        else:
            logits = h @ weight[ids].to(h.dtype).T + bias.to(h.dtype)
        if mask is None:
            return F.cross_entropy(logits.float().flatten(0, 1), labels.reshape(-1))
        ce = F.cross_entropy(logits.float().flatten(0, 1), labels.reshape(-1),
                             reduction="none")
        return (ce * mask.reshape(-1)).sum()

    def train_step(self, rows: np.ndarray | Batch, lr: float,
                   head: HeadSample | None = None) -> StepResult:
        b = as_batch(rows)
        check_batch(b, self.spec.vocab)
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("Expected a finite nonnegative learning rate")
        self.net.train()
        x, y = self._tensor(b.inputs), self._tensor(b.targets)
        mask = None
        if b.mask is not None:
            mask = torch.as_tensor(b.mask / b.mask.sum(), dtype=torch.float32,
                                   device=self.device)
        ids = bias = None
        if head is not None:
            ids = self._tensor(head.ids)
            targets = self._tensor(head.targets)
            b = head.bias if head.bias is not None else np.zeros(len(head.ids))
            bias = torch.as_tensor(b, dtype=torch.float32, device=self.device)
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        n, total = len(x), torch.zeros((), device=self.device)
        for start in range(0, n, self.micro_rows):
            cut = slice(start, start + self.micro_rows)
            part = x[cut]
            labels = y[cut] if head is None else targets[cut]
            with self._amp():
                loss = self._loss(part, labels, head, ids, bias,
                                  None if mask is None else mask[cut])
            if mask is None:
                loss = loss * (len(part) / n)
            (self.scaler.scale(loss) if self.scaler else loss).backward()
            total = total + loss.detach()
        if self.scaler:
            self.scaler.unscale_(self.opt)
        norm = torch.nn.utils.clip_grad_norm_(self.params.values(), self.optim.clip,
                                              foreach=False)
        loss_v, norm_v = torch.stack([total.float(), norm.float()]).tolist()
        if self.scaler:
            # An overflow skips the update; the scaler lowers its scale.
            scale = self.scaler.get_scale()
            self.scaler.step(self.opt)
            self.scaler.update()
            if self.scaler.get_scale() >= scale:
                self.adam_step += 1
        else:
            if not (math.isfinite(loss_v) and math.isfinite(norm_v)):
                raise FloatingPointError("Nonfinite loss or gradient norm")
            self.opt.step()
            self.adam_step += 1
        self._sync()
        return StepResult(loss_v, norm_v)

    # Evaluation

    @torch.no_grad()
    def token_losses(self, rows: np.ndarray) -> np.ndarray:
        check_rows(rows, self.spec.vocab)
        self.net.eval()
        x = self._tensor(rows)
        out = []
        for start in range(0, len(rows), self.micro_rows):
            part = x[start : start + self.micro_rows]
            with self._amp():
                h = self.net.model(input_ids=part[:, :-1]).last_hidden_state
                logits = h @ self.net.model.embed_tokens.weight.to(h.dtype).T
            loss = F.cross_entropy(logits.float().flatten(0, 1),
                                   part[:, 1:].reshape(-1), reduction="none")
            out.append(loss.view(len(part), -1).cpu())
        return torch.cat(out).numpy().astype(np.float32)

    def row_losses(self, rows: np.ndarray) -> np.ndarray:
        return self.token_losses(rows).mean(axis=1)

    @torch.no_grad()
    def next_logits(self, inputs: np.ndarray, positions: np.ndarray) -> np.ndarray:
        self.net.eval()
        x = self._tensor(inputs)
        with self._amp():
            h = self.net.model(input_ids=x).last_hidden_state
            last = h[torch.arange(len(x), device=self.device),
                     self._tensor(positions)]
            z = last @ self.net.model.embed_tokens.weight.to(last.dtype).T
        return z.float().cpu().numpy()

    def memory(self) -> dict[str, float]:
        if self.device == "mps":
            return {"active_gib": torch.mps.current_allocated_memory() / 2**30}
        if self.device == "cuda":
            return {"active_gib": torch.cuda.memory_allocated() / 2**30,
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        return {}

    def close(self) -> None:
        del self.opt, self.net, self.params
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
