"""Run configuration, loaded from a TOML file in configs/.

A run is one config file. Every value that changes the trained model is
part of the config hash, so a resume can refuse a changed recipe.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Qwen3-style decoder. Both backends build exactly this model."""

    vocab: int = 32768
    width: int = 192
    depth: int = 6
    heads: int = 3
    kv_heads: int = 1
    head_dim: int = 64
    ff: int = 576
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    max_positions: int = 2048
    init_std: float = 0.02

    def __post_init__(self) -> None:
        dims = (self.vocab, self.width, self.depth, self.heads, self.kv_heads)
        if min(dims + (self.head_dim, self.ff)) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.heads % self.kv_heads:
            raise ValueError("Query heads must be a multiple of KV heads")

    def parameter_count(self) -> int:
        w, h, kv, d = self.width, self.heads, self.kv_heads, self.head_dim
        block = (
            2 * w  # input and post-attention norms
            + w * h * d  # q
            + 2 * w * kv * d  # k, v
            + h * d * w  # o
            + 2 * d  # q and k norms
            + 3 * w * self.ff  # gate, up, down
        )
        return self.vocab * w + self.depth * block + w


@dataclass(frozen=True)
class GenreSpec:
    """A genre: its weight in the mix and the shards it reads.

    train: optional fixed training subset, as "shard" or "shard#group"
    entries. Validation still uses `shards`, so the panel stays the same.
    Used to simulate repeated passes over a small text.
    """

    name: str
    weight: int
    shards: tuple[str, ...]
    train: tuple[str, ...] = ()


@dataclass(frozen=True)
class DataConfig:
    repo: str = "Juunge/gammeldansk-development"
    revision: str = "879989feed47a83b63a0f05f6df15707b6d4e58d"
    tokenizer_repo: str = "Juunge/gammeldansk-tokenizer"
    tokenizer_revision: str = "d548e5a435a6769a833de2e842fceeb463b4a068"
    tokenizer_sha256: str = (
        "1906dfb13eb18d7b65a2a9c9fc1391ebaf2b6e4f7a1a2c91c9eb6be329017573"
    )
    catalog: str = "v014"
    context: int = 512
    lanes: int = 8
    docs_per_block: int = 512
    shuffle_block: int = 2048
    passes: int = 4
    val_windows: int = 512
    genres: tuple[GenreSpec, ...] = ()


@dataclass(frozen=True)
class OptimConfig:
    lr: float = 6e-4
    beta1: float = 0.9
    beta2: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 0.1
    clip: float = 1.0


@dataclass(frozen=True)
class ScheduleConfig:
    warmup: int = 24
    cooldown: float = 0.0
    shape: str = "linear"
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        if self.shape not in ("linear", "1-sqrt"):
            raise ValueError(f"Unknown cooldown shape {self.shape}")
        if not 0.0 <= self.cooldown <= 1.0 or self.warmup < 0:
            raise ValueError("Expected warmup >= 0 and cooldown in [0, 1]")


@dataclass(frozen=True)
class HeadConfig:
    sampled: int = 8192
    until: float = 0.75
    correct: bool = True


@dataclass(frozen=True)
class BudgetConfig:
    steps: int = 1000
    rows: int = 4
    session_seconds: float = 0.0


@dataclass(frozen=True)
class ChecksConfig:
    eval_every: int = 1024
    samples_every: int = 4096
    checkpoint_every: int = 1024
    heartbeat_seconds: float = 60.0
    lease_seconds: float = 600.0
    log_every: int = 10


@dataclass(frozen=True)
class ObjectiveSpec:
    """One training objective: a NumPy transform of the training batch.

    Validation and eval never see it. Which options apply depends on the
    kind (see gammeldansk.objectives). The schedule picks rows:

    - rows: fraction of rows the objective may touch (its weight);
    - from_step, until_step: active for steps in [from_step, until_step),
      until_step 0 meaning the end of the run;
    - from_pass: only rows whose genre is on this pass or later, so 2 means
      "once the text starts repeating".
    """

    kind: str
    rate: float = 0.0
    mode: str = "uniform"
    span: float = 3.0
    rows: float = 1.0
    from_step: int = 0
    until_step: int = 0
    from_pass: int = 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.rows <= 1.0 or not 0.0 <= self.rate < 1.0:
            raise ValueError("Expected rows in [0, 1] and rate in [0, 1)")
        if self.from_step < 0 or self.until_step < 0 or self.from_pass < 1:
            raise ValueError("Expected from_step, until_step >= 0, from_pass >= 1")
        if self.span < 1.0:
            raise ValueError("Expected span >= 1")


@dataclass(frozen=True)
class StoreConfig:
    """Where run state lives. Not part of the recipe."""

    kind: str = "local"
    repo: str = ""  # default for hf: Juunge/gd-run-<name>

    def __post_init__(self) -> None:
        if self.kind not in ("local", "hf"):
            raise ValueError(f"Unknown store kind {self.kind}")


@dataclass(frozen=True)
class ProvidersConfig:
    """Orchestrator policy and session limits. Not part of the recipe."""

    order: tuple[str, ...] = ("kaggle", "mac")
    session_seconds: float = 11 * 3600  # cloud session length we ask for
    margin_seconds: float = 900  # stop this long before a provider limit
    min_quota_seconds: float = 3600  # skip a provider with less left
    start_grace_seconds: float = 1800  # wait this long for a started worker
    kaggle_accelerator: str = "NvidiaTeslaT4"
    kaggle_token_secret: str = "HF_WRITE_TOKEN"


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int = 35021
    hypothesis: str = ""
    model: ModelSpec = field(default_factory=ModelSpec)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    checks: ChecksConfig = field(default_factory=ChecksConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    providers: ProvidersConfig = field(default_factory=ProvidersConfig)
    objectives: tuple[ObjectiveSpec, ...] = ()

    @property
    def store_repo(self) -> str:
        return self.store.repo or f"Juunge/gd-run-{self.name}"

    @property
    def tokens_per_step(self) -> int:
        return self.budget.rows * self.data.context

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    def recipe_hash(self) -> str:
        """Hash of everything that shapes the trained model.

        Budget, checks, store, providers and the hypothesis can change
        between segments without breaking resume. Steps stay in, since the
        schedule uses them. The tokenizer counts by its SHA-256, not by
        where it is stored.
        """
        d = self.to_dict()
        for key in ("hypothesis", "checks", "store", "providers"):
            d.pop(key)
        d["data"].pop("tokenizer_repo")
        d["data"].pop("tokenizer_revision")
        d["budget"].pop("session_seconds")
        for g in d["data"]["genres"]:
            if not g["train"]:
                g.pop("train")  # likewise for runs on every shard
        if not d["objectives"]:
            d.pop("objectives")  # plain next-token runs keep their old hash
        blob = json.dumps(d, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


_SECTIONS = {
    "model": ModelSpec,
    "data": DataConfig,
    "optim": OptimConfig,
    "schedule": ScheduleConfig,
    "head": HeadConfig,
    "budget": BudgetConfig,
    "checks": ChecksConfig,
    "store": StoreConfig,
    "providers": ProvidersConfig,
}


def _build(cls, values: dict[str, Any], where: str):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys in [{where}]: {sorted(unknown)}")
    return cls(**values)


def from_dict(raw: dict[str, Any]) -> RunConfig:
    raw = dict(raw)
    top: dict[str, Any] = {}
    for key in ("name", "seed", "hypothesis"):
        if key in raw:
            top[key] = raw.pop(key)
    if "name" not in top:
        raise ValueError("A run config needs a name")
    top["objectives"] = tuple(
        _build(ObjectiveSpec, dict(o), "objectives")
        for o in raw.pop("objectives", ()))
    for section, cls in _SECTIONS.items():
        values = dict(raw.pop(section, {}))
        if section == "data" and "genres" in values:
            values["genres"] = tuple(
                GenreSpec(g["name"], int(g["weight"]), tuple(g["shards"]),
                          tuple(g.get("train", ())))
                for g in values["genres"]
            )
        if section == "providers" and "order" in values:
            values["order"] = tuple(values["order"])
        top[section] = _build(cls, values, section)
    if raw:
        raise ValueError(f"Unknown sections: {sorted(raw)}")
    return RunConfig(**top)


def load(path: str | Path) -> RunConfig:
    with open(path, "rb") as f:
        return from_dict(tomllib.load(f))


def replace(config: Any, **changes: Any) -> Any:
    """dataclasses.replace that also accepts dotted keys like 'budget.steps'."""
    from dataclasses import replace as _replace

    direct = {k: v for k, v in changes.items() if "." not in k}
    nested: dict[str, dict[str, Any]] = {}
    for key, value in changes.items():
        if "." in key:
            head, rest = key.split(".", 1)
            nested.setdefault(head, {})[rest] = value
    for head, inner in nested.items():
        child = getattr(config, head)
        if not is_dataclass(child):
            raise ValueError(f"{head} is not a section")
        direct[head] = replace(child, **inner)
    return _replace(config, **direct)
