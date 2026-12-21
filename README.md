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
- [corpus](docs/corpus/README.md): the corpus pipeline (`gd corpus`),
  its sources, filters, dedup and the next dataset revision.
