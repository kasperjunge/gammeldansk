# Gammeldansk

An open language model for historical Danish (about 1700–1920), for
historians, trained from scratch on historical text. Also the corpus
pipeline that builds its dataset.

Read [docs/requirements.md](docs/requirements.md) and
[docs/architecture.md](docs/architecture.md) before changing code.

## Rules

- English everywhere: code, docs, commits.
- Ports and adapters: the training loop never imports an adapter.
  Adapters are wired in `cli.py`.
- Run state lives on Hugging Face. Local files are caches with a
  cleanup rule. The Mac mini is disk constrained: never leave more
  than one checkpoint locally, and delete it after a verified upload.
- The test split is sealed. Never evaluate on it without Kasper's
  approval.
- One package, one `uv.lock`. Run tests with `uv run pytest`.
- Writing: no em dashes; bullets start with `- `; concise.
- Commit small, working steps.
