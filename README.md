<p align="center">
  <img src="docs/assets/post-tidender-1749.jpg" alt="Front page of the first issue of Kiøbenhavnske Danske Post-Tidender, 3 January 1749" width="360">
</p>
<p align="center">
  <sub>Kiøbenhavnske Danske Post-Tidender, No. I, 3 January 1749 (today Berlingske).
  Public domain, via <a href="https://commons.wikimedia.org/wiki/File:Berlingske-tidende-1749-side1.jpg">Wikimedia Commons</a>.</sub>
</p>

<h1 align="center">Gammeldansk</h1>

<p align="center">
  An experiment with a language model trained only on Danish from the 1700s and 1800s.
</p>

<p align="center">
  <img alt="Built with uv" src="https://img.shields.io/badge/built%20with-uv-purple">
  <img alt="Backends: MLX and PyTorch" src="https://img.shields.io/badge/backends-MLX%20%7C%20PyTorch-orange">
</p>

## What is this

Gammeldansk ("Old Danish") is an experiment: what happens when a
language model is trained from scratch on Danish text from the 1700s and
1800s, and nothing else? No modern text goes in, so everything the model
knows about spelling, style and the world comes from those two
centuries. It writes Kjøbenhavn, not København.

The text comes from digitised newspapers, books, letters, pamphlets and
reference works from the period. See [sources.md](docs/corpus/sources.md)
for the full list.

The repo holds the whole experiment: the corpus pipeline that builds the
dataset, and a training setup that can move a run between a Mac, Kaggle
and Colab without losing its place.

## Running it

See [docs/requirements.md](docs/requirements.md) and
[docs/architecture.md](docs/architecture.md) first.

### Quick start

```
uv sync --all-extras
uv run pytest
uv run gd worker --run configs/tiny-local.toml
```

### Runbooks

- [local-run.md](docs/runbooks/local-run.md): local runs, launchd and the
  end-to-end check.
- [run-state.md](docs/runbooks/run-state.md): run state on HF, the lease,
  retention, the board and the tokenizer.
- [providers.md](docs/runbooks/providers.md): Kaggle, Colab, adding a
  provider, the orchestrator and the handover test.
- [release-and-eval.md](docs/runbooks/release-and-eval.md): `gd eval`
  (period prompts and validation loss on the CPU while a run trains) and
  `gd release` (HF model folder with a model card, private uploads).
- [agent-babysitting.md](docs/runbooks/agent-babysitting.md): for agents:
  start Colab in a browser, poll `gd status`, decide on each verdict.

### Findings

- [recipe-and-sizing.md](docs/findings/recipe-and-sizing.md): step 7
  findings (mixing, clip and LR, Mac throughput) and the long-run plan.
- [main-100m-lessons.md](docs/findings/main-100m-lessons.md): what the
  first main-100m run taught us and what changes for the next run.
- [objectives.md](docs/findings/objectives.md): input noise and span
  corruption experiments.
- [verification.md](docs/findings/verification.md): test results for
  resume, backend parity, handover, Colab, orchestrator and eval.

### Corpus

- [corpus](docs/corpus/README.md): the corpus pipeline (`gd corpus`),
  its sources, dedup, the decision to drop filters and the dataset
  revisions.

### Configs

See [configs/README.md](configs/README.md).
