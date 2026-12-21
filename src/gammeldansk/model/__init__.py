"""Model definition shared by the backends: ModelSpec and HF naming."""

from ..core.config import ModelSpec

__all__ = ["ModelSpec", "parameter_shapes"]


def parameter_shapes(spec: ModelSpec) -> dict[str, tuple[int, ...]]:
    """Every trainable tensor, by Hugging Face Transformers Qwen3 name.

    The output head is tied to model.embed_tokens.weight and has no entry.
    """
    w, d, f = spec.width, spec.head_dim, spec.ff
    shapes = {"model.embed_tokens.weight": (spec.vocab, w)}
    for i in range(spec.depth):
        p = f"model.layers.{i}."
        shapes.update({
            p + "input_layernorm.weight": (w,),
            p + "self_attn.q_proj.weight": (spec.heads * d, w),
            p + "self_attn.k_proj.weight": (spec.kv_heads * d, w),
            p + "self_attn.v_proj.weight": (spec.kv_heads * d, w),
            p + "self_attn.o_proj.weight": (w, spec.heads * d),
            p + "self_attn.q_norm.weight": (d,),
            p + "self_attn.k_norm.weight": (d,),
            p + "post_attention_layernorm.weight": (w,),
            p + "mlp.gate_proj.weight": (f, w),
            p + "mlp.up_proj.weight": (f, w),
            p + "mlp.down_proj.weight": (w, f),
        })
    shapes["model.norm.weight"] = (w,)
    return shapes


def init_weights(spec: ModelSpec, seed: int):
    """Initial FP32 weights as NumPy arrays, identical for every backend.

    Norms start at one. Matrices are normal(0, init_std); output
    projections are scaled by 1/sqrt(2 * depth).
    """
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 6])))
    out = {}
    residual = (2 * spec.depth) ** -0.5
    for name, shape in parameter_shapes(spec).items():
        if len(shape) == 1:
            out[name] = np.ones(shape, np.float32)
            continue
        std = spec.init_std
        if name.endswith(("o_proj.weight", "down_proj.weight")):
            std *= residual
        out[name] = rng.normal(0.0, std, size=shape).astype(np.float32)
    return out
