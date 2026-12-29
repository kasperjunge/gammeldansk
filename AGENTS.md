# Gammeldansk

An open language model to be trained from scratch on historical Danish
(1700–1899) and the corpus pipeline that builds its dataset.

Read [docs/requirements.md](docs/requirements.md) and
[docs/architecture.md](docs/architecture.md) before changing code.

## Rules

- Train v1 from scratch. Use only the 1700–1899 training split for both
  model and tokenizer. Earlier experiments include data through 1946.
  Never reuse their weights or present their outputs as v1 results.
- English everywhere: code, docs, commits.
- Ports and adapters: the training loop never imports an adapter.
  Adapters are wired in `cli/`.
- Run state lives on Hugging Face. Local files are caches with a
  cleanup rule. The Mac mini is disk constrained: never leave more
  than one checkpoint locally, and delete it after a verified upload.
- The test split is sealed. Never evaluate on it without Kasper's
  approval.
- One package, one `uv.lock`. Run tests with `uv run pytest`.
- Writing: no em dashes; bullets start with `- `; concise.
- Commit small, working steps.

If `~/repos/forgejo/kasperjunge/homerepo/agents/research-startup.md` exists, read it at session start for team coordination.
