# Gammeldansk

An open language model for historical Danish, and the corpus pipeline
behind it. See [docs/requirements.md](docs/requirements.md) and
[docs/architecture.md](docs/architecture.md).

## Quick start

```
uv sync --all-extras
uv run pytest
uv run gd worker --run configs/tiny-local.toml
```

Runbooks:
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

Findings:
- [recipe-and-sizing.md](docs/findings/recipe-and-sizing.md): step 7
  findings (mixing, clip and LR, Mac throughput) and the long-run plan.
- [main-100m-lessons.md](docs/findings/main-100m-lessons.md): what the
  first main-100m run taught us and what changes for the next run.
- [objectives.md](docs/findings/objectives.md): input noise and span
  corruption experiments.
- [verification.md](docs/findings/verification.md): test results for
  resume, backend parity, handover, Colab, orchestrator and eval.

Corpus:
- [corpus](docs/corpus/README.md): the corpus pipeline (`gd corpus`),
  its sources, dedup, the decision to drop filters and the dataset
  revisions.

Configs: see [configs/README.md](configs/README.md).
