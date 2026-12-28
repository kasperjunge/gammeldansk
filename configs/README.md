# Configs

Commands that accept a run name (`gd status`, `gd orchestrate` and
others using `resolve_config`) search all of `configs/`, so moving a
file does not break them. Commands that take a path need the new path.

These configs use earlier datasets that can include text through 1946.
Do not use them to start or resume training on the 1700–1899 corpus.
Create a fresh run with a new dataset pin and tokenizer.

- `gdmac-8.9m.toml`: the proven 8.9M Mac recipe, the reference for
  experiments.
- `tiny-local.toml`, `tiny-hub.toml`: 2.2M smoke runs (local store and
  HF store). Used by tests and the runbooks.
- `lr/`: learning rate experiments.
- `objectives/`: objective arms, not compared yet. See
  [objectives.md](../docs/findings/objectives.md).
- `archive/`: finished or dropped experiments, kept so findings
  reproduce. `step7/` is described in
  [recipe-and-sizing.md](../docs/findings/recipe-and-sizing.md).

## Dataset

- `catalog` and `revision` pin the dataset. Old configs keep `v014` so
  they reproduce.
- See [v016.md](../docs/corpus/v016.md) for the v0.16 pins.

Never edit an archived config: its name is the run's identity on
Hugging Face.
