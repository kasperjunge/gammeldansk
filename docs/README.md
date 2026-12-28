# Gammeldansk documentation

See [docs/requirements.md](requirements.md) and
[docs/architecture.md](architecture.md) first.

## Local smoke test

Training on the 1700–1899 dataset has yet to start. The tiny run below
checks the software using an older dataset.

Training requires Hugging Face access to the private dataset and tokenizer.
Configure your token before starting the worker.

```
uv sync --all-extras
uv run pytest
uv run gd worker --run configs/tiny-local.toml
```

## Runbooks

- [local-run.md](runbooks/local-run.md): local runs, launchd and the
  end-to-end check.
- [run-state.md](runbooks/run-state.md): run state on HF, the lease,
  retention, the board and the tokenizer.
- [providers.md](runbooks/providers.md): Kaggle, Colab, adding a
  provider, the orchestrator and the handover test.
- [release-and-eval.md](runbooks/release-and-eval.md): `gd eval`
  (period prompts and validation loss on the CPU while a run trains) and
  `gd release` (HF model folder with a model card, private uploads).
- [agent-babysitting.md](runbooks/agent-babysitting.md): for agents:
  start Colab in a browser, poll `gd status`, decide on each verdict.

## Research and engineering notes

- [recipe-and-sizing.md](findings/recipe-and-sizing.md): step 7
  findings (mixing, clip and LR, Mac throughput) on an earlier dataset.
- [objectives.md](findings/objectives.md): input noise and span
  corruption experiments.
- [verification.md](findings/verification.md): test results for
  resume, backend parity, handover, Colab, orchestrator and eval.

## Corpus

- [corpus](corpus/README.md): the corpus pipeline (`gd corpus`),
  its sources, dedup, the decision to drop filters and the dataset
  revisions.

## Configs

See [configs/README.md](../configs/README.md).
