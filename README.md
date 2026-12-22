<p align="center">
  <img src="docs/assets/post-tidender-1749.jpg" alt="Front page of the first issue of Kiøbenhavnske Danske Post-Tidender, 3 January 1749" width="360">
</p>
<p align="center">
  <sub>Kiøbenhavnske Danske Post-Tidender, No. I, 3 January 1749 (today Berlingske).
  Public domain, via <a href="https://commons.wikimedia.org/wiki/File:Berlingske-tidende-1749-side1.jpg">Wikimedia Commons</a>.</sub>
</p>

<h1 align="center">Gammeldansk</h1>

<p align="center">
  An open language model that reads and writes Danish the way it was printed between 1700 and 1920.
</p>

<p align="center">
  <img alt="Python 3.12 | 3.13" src="https://img.shields.io/badge/python-3.12%20%7C%203.13-blue">
  <img alt="Built with uv" src="https://img.shields.io/badge/built%20with-uv-purple">
  <img alt="Backends: MLX and PyTorch" src="https://img.shields.io/badge/backends-MLX%20%7C%20PyTorch-orange">
  <img alt="Status: first model in training" src="https://img.shields.io/badge/status-first%20model%20in%20training-yellow">
</p>

## What is this

Gammeldansk ("Old Danish") is a small language model for historians,
trained from scratch on historical Danish text only. No modern text goes
in, so the model learns the spelling, layout and world of its period:
Kjøbenhavn, not København.

It learns from more than two centuries of print:

- **Newspapers:** the Royal Danish Library's digitised papers from 1666
  to 1885, and Enevældens Nyheder Online.
- **Books:** Danske bøger On Demand (19,030 books, 1514 to 1880),
  Arkiv for Dansk Litteratur, MeMo novels (1870 to 1899), Project
  Gutenberg and Danish books from the Norwegian Colossal Corpus.
- **Letters and pamphlets:** Danmarks Breve and Trykkefrihedens
  Skrifter (1770 to 1773).
- **Reference and public records:** Salmonsens Konversationsleksikon,
  Dansk biografisk Lexikon, Rigsdag debates and Statistics Denmark
  reports.

The goals:

- **Base model:** read and continue historical Danish better than
  general models 5 to 10 times its size, repair OCR errors and score
  text quality.
- **Period voice (later):** a persona historians can talk to, writing
  with the language and knowledge of its time and nothing after it.

The repo also holds the corpus pipeline that builds the dataset, and a
training setup that moves one run between a Mac mini, Kaggle and Colab
without losing its place.

## Early results

The first long run, `main-100m` (108M parameters, 32K historical Danish
tokenizer), started on the Mac mini in December 2026. Validation loss in
the first 900 of 15,360 updates
([details](docs/findings/main-100m-lessons.md)):

| Step | Val loss | Bits per byte |
|---:|---:|---:|
| 100 | 6.34 | 2.34 |
| 500 | 4.76 | 1.76 |
| 900 | 4.41 | 1.63 |

Sampled text already keeps genre and period spelling (Kjøbenhavn,
havt, seet, capitalised nouns, ship reports), but the content is
still incoherent this early.

## Status and roadmap

- **Now:** `main-100m` is training on the Mac mini.
- **Next:** a second run with a larger books genre (dataset v0.16),
  full-text newspapers for 1878 to 1885, and the fixes in
  [main-100m-lessons.md](docs/findings/main-100m-lessons.md).
- **Release:** no model is public yet. The dataset is private, and
  each work needs a rights check before public release.
- **Later:** OCR correction, quality scoring and the period voice.

## For contributors: running it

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
  revisions. Full source list: [sources.md](docs/corpus/sources.md).

### Configs

See [configs/README.md](configs/README.md).
