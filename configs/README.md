# Configs

Commands that accept a run name (`gd status`, `gd orchestrate` and
others using `resolve_config`) search all of `configs/`, so moving a
file does not break them. Commands that take a path need the new path.

- `main-100m.toml`: the long run.
- `gdmac-8.9m.toml`: the proven 8.9M Mac recipe, the reference for
  experiments.
- `tiny-local.toml`, `tiny-hub.toml`: 2.2M smoke runs (local store and
  HF store). Used by tests and the runbooks.
- `lr/`: LR screens at 100M and 135M, not run yet. See
  [main-100m-lessons.md](../docs/findings/main-100m-lessons.md).
- `objectives/`: objective arms; `base` and `noise3` have run, the rest
  are pending. See [objectives.md](../docs/findings/objectives.md).
- `archive/`: finished or dropped experiments, kept so findings
  reproduce. `step7/` is described in
  [recipe-and-sizing.md](../docs/findings/recipe-and-sizing.md).

Never edit an archived config: its name is the run's identity on
Hugging Face.
