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

See [docs/runbooks/local-run.md](docs/runbooks/local-run.md) for local
runs, launchd, the board and the end-to-end check.
