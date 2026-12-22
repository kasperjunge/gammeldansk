"""Portable checkpoint: one directory that either backend can load.

- model.safetensors: weights, then AdamW moments as `optimizer.m.<name>`
  and `optimizer.v.<name>`. All FP32, keyed by Hugging Face Transformers
  parameter names. Tied embeddings are stored once, as
  model.embed_tokens.weight.
- meta.json: step, targets seen, data cursor, RNG states, config hash,
  code version, and the SHA-256 of model.safetensors.

Writes go to a temporary directory that is renamed into place, and a
save can be verified by reading it back one tensor at a time
(`verify_saved`), so a save never holds a second copy of the state.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

FORMAT = 1
WEIGHTS = "model.safetensors"
META = "meta.json"
M, V = "optimizer.m.", "optimizer.v."


@dataclass
class Checkpoint:
    weights: dict[str, np.ndarray]
    m: dict[str, np.ndarray]
    v: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def step(self) -> int:
        return int(self.meta["step"])

    def tensors(self) -> dict[str, np.ndarray]:
        out = {k: _fp32(x, k) for k, x in self.weights.items()}
        out.update({M + k: _fp32(x, M + k) for k, x in self.m.items()})
        out.update({V + k: _fp32(x, V + k) for k, x in self.v.items()})
        return out


def _fp32(x: np.ndarray, name: str) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite tensor {name}")
    return x


def file_sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git_commit(root: Path | None = None) -> str:
    """The code version. GD_CODE_VERSION wins: set where there is no git."""
    if os.environ.get("GD_CODE_VERSION"):
        return os.environ["GD_CODE_VERSION"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root or Path(__file__).parent,
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root or Path(__file__).parent,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def save(ckpt: Checkpoint, directory: str | Path) -> Path:
    """Write atomically. Fails if the directory already exists."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    if ckpt.weights.keys() != ckpt.m.keys() or ckpt.m.keys() != ckpt.v.keys():
        raise ValueError("Weights and both moments must have the same keys")
    temp = directory.with_name(directory.name + ".partial")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    try:
        save_file(ckpt.tensors(), str(temp / WEIGHTS))
        meta = {**ckpt.meta, "format": FORMAT,
                "weights_sha256": file_sha256(temp / WEIGHTS)}
        (temp / META).write_text(json.dumps(meta, indent=1, sort_keys=True,
                                            allow_nan=False))
        for p in temp.iterdir():
            with open(p, "rb") as f:
                os.fsync(f.fileno())
        temp.rename(directory)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return directory


def read_meta(directory: str | Path) -> dict[str, Any]:
    return json.loads((Path(directory) / META).read_text())


def load(directory: str | Path, verify: bool = True) -> Checkpoint:
    directory = Path(directory)
    meta = read_meta(directory)
    if meta.get("format") != FORMAT:
        raise ValueError(f"Unsupported checkpoint format {meta.get('format')}")
    if verify and file_sha256(directory / WEIGHTS) != meta["weights_sha256"]:
        raise ValueError(f"Damaged checkpoint {directory}")
    flat = load_file(str(directory / WEIGHTS))
    weights, m, v = {}, {}, {}
    for k, x in flat.items():
        if k.startswith(M):
            m[k[len(M):]] = x
        elif k.startswith(V):
            v[k[len(V):]] = x
        else:
            weights[k] = x
    if weights.keys() != m.keys() or m.keys() != v.keys():
        raise ValueError("Checkpoint weights and moments do not match")
    return Checkpoint(weights, m, v, meta)


def read_weights(f: BinaryIO,
                 into: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Weights only from an open model.safetensors, skipping the AdamW moments.

    `f` needs seek and readinto, so a ranged remote file works: the moments
    (two thirds of the file) are never read. Each tensor is read into its
    own writable FP32 array, or straight into the matching array of `into`
    (for example a model's parameters), so no second copy is made.
    """
    f.seek(0)
    size = int.from_bytes(f.read(8), "little")
    if not 2 <= size <= 100_000_000:
        raise ValueError("Not a safetensors file")
    header = json.loads(f.read(size))
    base = 8 + size
    out = {}
    for name, entry in sorted(header.items(),
                              key=lambda kv: kv[1]["data_offsets"][0]
                              if kv[0] != "__metadata__" else -1):
        if name == "__metadata__" or name.startswith((M, V)):
            continue
        if entry["dtype"] != "F32":
            raise ValueError(f"Expected FP32 for {name}")
        start, end = entry["data_offsets"]
        if into is None:
            x = np.empty(entry["shape"], np.float32)
        else:
            if name not in into:
                raise ValueError(f"No destination for {name}")
            x = into[name]
            if (x.dtype != np.float32 or list(x.shape) != entry["shape"]
                    or not x.flags.c_contiguous or not x.flags.writeable):
                raise ValueError(f"Destination for {name} does not fit")
        if x.nbytes != end - start:
            raise ValueError(f"Size of {name} differs from its shape")
        f.seek(base + start)
        view = memoryview(x.reshape(-1)).cast("B")
        got = 0
        while got < len(view):
            n = f.readinto(view[got:])
            if not n:
                raise ValueError(f"File ends inside {name}")
            got += n
        out[name] = _fp32(x, name)
    if not out:
        raise ValueError("No weights in the file")
    if into is not None and into.keys() != out.keys():
        raise ValueError(f"Weights missing: {sorted(into.keys() - out.keys())[:5]}")
    return out


def verify_saved(ckpt: Checkpoint, directory: str | Path) -> None:
    """Raise unless the saved directory holds `ckpt` exactly.

    Like verify_equal(ckpt, load(directory)), but reads one tensor at a
    time, so the peak is one tensor rather than a second copy of the state.
    """
    directory = Path(directory)
    meta = read_meta(directory)
    if meta.get("format") != FORMAT:
        raise ValueError(f"Unsupported checkpoint format {meta.get('format')}")
    if file_sha256(directory / WEIGHTS) != meta["weights_sha256"]:
        raise ValueError(f"Damaged checkpoint {directory}")
    names = [(k, x) for k, x in ckpt.weights.items()]
    names += [(M + k, x) for k, x in ckpt.m.items()]
    names += [(V + k, x) for k, x in ckpt.v.items()]
    with safe_open(str(directory / WEIGHTS), framework="numpy") as f:
        if set(f.keys()) != {k for k, _ in names}:
            raise ValueError("Different tensor names")
        for k, x in names:
            got = f.get_tensor(k)
            x = _fp32(x, k)
            if got.shape != x.shape or not np.array_equal(got, x):
                raise ValueError(f"Tensor {k} changed")
            del got
    _same_meta(ckpt.meta, meta)


def _same_meta(a: dict[str, Any], b: dict[str, Any]) -> None:
    strip = ("format", "weights_sha256")
    ma = {k: v for k, v in a.items() if k not in strip}
    mb = {k: v for k, v in b.items() if k not in strip}
    if json.loads(json.dumps(ma)) != json.loads(json.dumps(mb)):
        raise ValueError("Metadata changed")


def verify_equal(a: Checkpoint, b: Checkpoint) -> None:
    """Raise unless both hold identical tensors and metadata."""
    ta, tb = a.tensors(), b.tensors()
    if ta.keys() != tb.keys():
        raise ValueError("Different tensor names")
    for k in ta:
        if ta[k].shape != tb[k].shape or not np.array_equal(ta[k], tb[k]):
            raise ValueError(f"Tensor {k} changed")
    _same_meta(a.meta, b.meta)
