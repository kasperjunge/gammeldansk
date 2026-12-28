# Requirements

## Goal

Build an open language model for Danish written from 1700 through 1899.
Train the model from scratch and fit its tokenizer on the same period's
training split. Exclude earlier checkpoints trained on later texts.

The model is useful in two ways:

- **As a base model:** it reads and continues historical Danish better
  than general models many times its size. It can repair OCR errors
  and score text quality.
- **As a period voice (later stage):** users can chat with a
  persona that writes in the language, world view and knowledge of
  its time. That persona knows nothing after its cutoff year.

## Success metrics

| Metric | Measured on | Target |
|---|---|---|
| Bits per byte, overall and by genre | Sealed test split | Lower than general models 5–10x larger (e.g. Qwen3-0.6B, open Danish models) |
| OCR correction: character error rate before and after | Small human-corrected set | Clear reduction |
| Quality scoring: rank correlation between model loss and human ratings | Human quality ratings, to be collected | Useful as a corpus filter |
| Period persona: anachronism rate and human ratings of period voice | Fixed set of questions about the period | Later stage, defined before the work starts |

Bits per byte is the headline metric, because it is comparable
across tokenizers. The test split stays sealed until a final model is
chosen.

## Model

- 100–135M parameters, decoder-only Transformer (Qwen3-style), 32K
  historical Danish tokenizer.
- Exports to Hugging Face Transformers for public release.
- The recipe is tested on small models first (5–15M). Proven so far:
  - Genre lanes for mixing.
  - Learning-rate cooldown at the end.
  - Sampled output vocabulary early in training.

## Compute

- **Providers:** training runs on the Mac mini (M4, 16 GB), Kaggle,
  Colab and future free GPU services.
- **Switching:** a run moves between providers when quota runs out
  and continues from the latest checkpoint.
- **New providers:** adding one means writing one adapter. No other
  code changes.
- **Decoupling:** training code knows nothing about which provider
  runs it.
- **Hardware tuning:** each backend is tuned for its hardware: MLX on
  Apple Silicon, PyTorch with CUDA elsewhere. Numerics follow the
  hardware: BF16 on the Mac and modern GPUs, FP16 on T4. The global
  batch and learning schedule stay the same everywhere.
- **Orchestration:** something on the Mac schedules and coordinates
  providers. Colab has no API, so a manual one-click notebook start is
  acceptable.

## Robustness

- **Long runs:** a run lasts weeks and survives crashes, reboots,
  network failures, provider preemption and quota exhaustion.
- **Exact resume:** resuming continues the same run with the same
  data position, optimizer state and schedule. Across different
  hardware, continuity is required but bit-identity is not.
- **One trainer at a time:** at most one provider trains a given run.
- **No data loss:** the run's state is never lost if one machine
  disappears.

## Data

- **Corpus pipeline:** sources go to the raw corpus, then through
  dedup (no quality filters, see
  [corpus/minimal-filtering.md](corpus/minimal-filtering.md)) to a
  versioned dataset on Hugging Face. It lives in this repo.
- **Streaming:** training streams from a pinned dataset revision.
  Nothing large lives on local disk.
- **Mixing:** genres are mixed well. Long works must not dominate a
  stretch of training.
- **Coverage:** the run logs how many times each genre has been seen.

## Disk

- **Mac:** keeps at most one checkpoint at a time, deleted once its
  upload is verified.
- **Experiments:** save results, not checkpoints, unless asked.
- **No accumulation:** caches, logs and workspaces don't pile up.
  Every artifact has an owner and a cleanup rule.

## Monitoring

- **Board:** a simple TensorBoard showing:
  - validation loss, overall and by genre;
  - training loss and learning rate;
  - progress and speed;
  - generated text.
- **Health:** stats go to logs, not the board.
- **Alerts:** a push notification when a run stops, fails or changes
  provider.

## Experiments

- **One config per experiment:** each experiment is a config file and
  one command.
- **Ledger:** each result goes in a ledger with hypothesis, settings
  and outcome.

## Conventions

- **Language:** English everywhere: code, docs, commits.
- **Dependencies:** one Python package with one lockfile.
- **History:** a fresh history. The old homerepo history stays
  archived there.
