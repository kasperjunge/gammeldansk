"""Hugging Face Transformers Qwen3: config and export. Needs the torch extra."""

from __future__ import annotations

import inspect
import json
import shutil
from pathlib import Path

import numpy as np

from ..core.config import ModelSpec


def qwen3_config(spec: ModelSpec):
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=spec.vocab,
        hidden_size=spec.width,
        intermediate_size=spec.ff,
        num_hidden_layers=spec.depth,
        num_attention_heads=spec.heads,
        num_key_value_heads=spec.kv_heads,
        head_dim=spec.head_dim,
        max_position_embeddings=spec.max_positions,
        rope_theta=spec.rope_theta,
        rms_norm_eps=spec.norm_eps,
        tie_word_embeddings=True,
        attention_bias=False,
        bos_token_id=None,
        eos_token_id=0,
        pad_token_id=0,
        use_cache=False,
    )


def build(spec: ModelSpec, weights: dict[str, np.ndarray] | None = None):
    import torch
    from transformers import Qwen3ForCausalLM

    with torch.device("cpu"):
        model = Qwen3ForCausalLM(qwen3_config(spec)).float()
    if weights is not None:
        load_weights(model, weights)
    return model


def load_weights(model, weights: dict[str, np.ndarray]) -> None:
    import torch

    params = dict(model.named_parameters())
    if params.keys() != weights.keys():
        missing = params.keys() ^ weights.keys()
        raise ValueError(f"Weight names differ from the model: {sorted(missing)[:5]}")
    with torch.no_grad():
        for name, p in params.items():
            src = torch.from_numpy(np.ascontiguousarray(weights[name], np.float32))
            if tuple(src.shape) != tuple(p.shape):
                raise ValueError(f"Shape of {name} differs")
            p.copy_(src.to(p.device))
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("Expected tied input and output embeddings")


def export(spec: ModelSpec, weights: dict[str, np.ndarray], out: str | Path,
           tokenizer_file: str | Path | None = None, meta: dict | None = None) -> Path:
    """Write a standard HF model folder that AutoModelForCausalLM can load."""
    out = Path(out)
    model = build(spec, weights)
    # Training runs without a KV cache; users generating text want one.
    model.config.use_cache = True
    model.generation_config.use_cache = True
    model.save_pretrained(out, safe_serialization=True)
    if tokenizer_file is not None:
        from transformers import PreTrainedTokenizerFast

        shutil.copy(tokenizer_file, out / "tokenizer.json")
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file),
                                      eos_token="<|endoftext|>",
                                      pad_token="<|endoftext|>")
        tok.save_pretrained(out)
        # transformers 5 writes its own class name; 4.x only knows this one.
        cfg_path = out / "tokenizer_config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        cfg.pop("backend", None)
        cfg["model_max_length"] = spec.max_positions
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    if meta is not None:
        (out / "gammeldansk.json").write_text(json.dumps(meta, indent=1))
    return out


class CausalLM:
    """A Qwen3ForCausalLM on the CPU, for evaluation and release checks.

    The same network the torch backend trains and the release folder holds,
    in FP32. Validation loss uses token_losses (as backends do);
    generation uses a KV cache through prefill and extend.
    """

    def __init__(self, spec: ModelSpec, weights: dict[str, np.ndarray] | None = None,
                 *, model=None, micro_rows: int = 2, threads: int | None = None):
        import torch

        if threads:
            torch.set_num_threads(threads)
        self.spec = spec
        self.net = (model if model is not None else build(spec, weights)).eval()
        self.micro_rows = micro_rows
        self._past = None
        # transformers renamed past_key_values to cache (5.x deprecation).
        params = inspect.signature(self.net.forward).parameters
        self._cache_arg = "cache" if "cache" in params else "past_key_values"

    def arrays(self) -> dict[str, np.ndarray]:
        """The parameters as NumPy views, to load weights into without a copy."""
        return {k: p.detach().numpy() for k, p in self.net.named_parameters()}

    def token_losses(self, rows: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        out = []
        with torch.inference_mode():
            x = torch.as_tensor(np.ascontiguousarray(rows), dtype=torch.long)
            for start in range(0, len(x), self.micro_rows):
                part = x[start : start + self.micro_rows]
                h = self.net.model(input_ids=part[:, :-1]).last_hidden_state
                logits = h @ self.net.model.embed_tokens.weight.T
                loss = F.cross_entropy(logits.flatten(0, 1), part[:, 1:].reshape(-1),
                                       reduction="none")
                out.append(loss.view(len(part), -1))
                del h, logits
        return torch.cat(out).numpy().astype(np.float32)

    def logits(self, ids: np.ndarray) -> np.ndarray:
        """Full FP32 logits [N, T, vocab] for comparison tests."""
        import torch

        with torch.inference_mode():
            x = torch.as_tensor(np.ascontiguousarray(ids), dtype=torch.long)
            return self.net(input_ids=x).logits.float().numpy()

    def prefill(self, ids: np.ndarray) -> np.ndarray:
        """Start rows of equal length; logits at the last position [N, vocab]."""
        import torch

        with torch.inference_mode():
            x = torch.as_tensor(np.ascontiguousarray(ids), dtype=torch.long)
            out = self.net(input_ids=x, use_cache=True, logits_to_keep=1)
        self._past = out.past_key_values
        return out.logits[:, -1].float().numpy()

    def extend(self, ids: np.ndarray) -> np.ndarray:
        """Append one token per row; logits for the next position [N, vocab]."""
        import torch

        if self._past is None:
            raise RuntimeError("Call prefill first")
        with torch.inference_mode():
            x = torch.as_tensor(np.asarray(ids).reshape(-1, 1), dtype=torch.long)
            out = self.net(input_ids=x, use_cache=True, **{self._cache_arg: self._past})
        self._past = out.past_key_values
        return out.logits[:, -1].float().numpy()

    def reset(self) -> None:
        self._past = None


def load_release(folder: str | Path):
    """The released model and tokenizer, the way a historian loads them."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    return model, AutoTokenizer.from_pretrained(folder)


def check_release(folder: str | Path, spec: ModelSpec, weights: dict[str, np.ndarray],
                  tokenizer=None, text: str = "Kjøbenhavn, den 14de Juni.",
                  new_tokens: int = 8, atol: float = 1e-4) -> dict:
    """Load a release folder with transformers and compare it with our model.

    Checks: the class is Qwen3ForCausalLM, logits on `text` match the model
    built from the checkpoint weights, the tokenizer encodes like ours (if
    given), and generate() runs. Returns what was measured.
    """
    import torch

    model, tok = load_release(folder)
    if type(model).__name__ != "Qwen3ForCausalLM":
        raise ValueError(f"Release loads as {type(model).__name__}")
    ids = tok(text, return_tensors="pt", add_special_tokens=True).input_ids
    if tokenizer is not None and ids[0].tolist() != tokenizer.encode(text):
        raise ValueError("Release tokenizer encodes differently from training")
    with torch.inference_mode():
        theirs = model(input_ids=ids).logits.float().numpy()
    ours = CausalLM(spec, weights).logits(ids.numpy())
    diff = float(np.abs(theirs - ours).max())
    if not diff <= atol:
        raise ValueError(f"Release logits differ from ours by {diff:.2e}")
    with torch.inference_mode():
        out = model.generate(ids, max_new_tokens=new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return {"model_class": type(model).__name__, "max_logit_diff": diff,
            "prompt": text, "greedy": tok.decode(out[0, ids.shape[1]:])}
