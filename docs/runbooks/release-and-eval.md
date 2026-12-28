# Release and checkpoint evaluation

`gd eval` checks a checkpoint on the CPU while the run trains. `gd release`
turns a checkpoint into a standard Hugging Face model folder with a model
card. Neither touches the worker, the lease or the GPU.

Set `RUN` to the name of a run with a checkpoint and `CONFIG` to its
TOML path. Set `REPO` to the destination Hugging Face model ID for uploads.
For v1, verify the run used only the 1700–1899 training split
before evaluating or releasing it.

## Evaluate a checkpoint

```sh
uv run --extra torch gd eval --run "${RUN:?Set RUN first}"            # latest checkpoint
uv run --extra torch gd eval --run "${RUN:?Set RUN first}" --checkpoint best --force
```

What it does:

- Reads the weights of the run's latest (or best) checkpoint from its HF
  repo by ranged reads: a third of `model.safetensors`, never the AdamW
  moments, nothing on disk.
- Builds the first `--windows` windows of 1,024 tokens of the run's
  validation panel (default 512, the worker's own panel), streamed into
  memory. Never the test split.
- On the CPU (`--threads`, default 4), in FP32: validation loss overall
  and by genre, bits per byte, then a greedy and a sampled continuation
  (temperature 0.8, top-k 40, fixed seed) of each prompt in
  `src/gammeldansk/eval/prompts-v1.toml` (18 openings: notices, reports,
  letters, a sermon, laws, a debate, an encyclopedia entry, fiction, a
  recipe, statistics).
- Writes `eval/step-NNNNNN.json` to the run's repo in one commit. The
  eval holds no lease; a worker heartbeat that races the commit retries.
  `--out file.json` writes locally instead.
- Deletes its temporary folder. A step that already has a result is
  skipped unless `--force`. A lock (`runs/eval.lock`) keeps it to one at
  a time.
- On macOS it does nothing (`eval_deferred`) while memory pressure is
  above normal, since the worker's health guard stops training at level 2.
  The weights are read straight into the model's parameters, so there is
  one copy in memory.

Run it right after a checkpoint lands, not near the next one: the
worker's checkpoint save is its own memory peak (see "First real eval"
in [findings/verification.md](../findings/verification.md)).

The board (`gd board sync`) shows each result as
`5 checkpoint eval/validation loss`, `5 checkpoint eval/bits per byte`
and a text entry `5 checkpoint eval/period prompts`.

Use `--windows 64` for a quick look (about
15 s of scoring instead of 110 s).

### Prompts

Never edit a released prompt file. Results are compared across
checkpoints by prompt id. Add `prompts-v2.toml` and point
`eval/checkpoint.py` at it.

### Automatic evals (off)

`gd orchestrate --eval-every N` starts `gd eval` (niced, detached, logs
in `runs/orchestrator/eval.log`) when the latest checkpoint is N steps
past the last launched eval. It is off by default. To enable it,
reinstall the orchestrator job with the flag. This restarts the
orchestrator (not the worker), so do it after pulling the code into the
main checkout and not during a provider change:

```sh
uv run gd orchestrate --run "${CONFIG:?Set CONFIG first}" --install --eval-every 500
```

Reinstall without `--eval-every` to turn it off. The trigger fires on the
poll after a new checkpoint, which is the safe time. Each eval adds the
CPU memory and time measured below next to the training.

## Release a checkpoint

```sh
uv run --extra torch gd release --run "${RUN:?Set RUN first}"
uv run --extra torch gd release --run "${RUN:?Set RUN first}" --out /tmp/gd-release
uv run --extra torch gd release --run "${RUN:?Set RUN first}" --push "${REPO:?Set REPO first}"            # private
uv run --extra torch gd release --run "${RUN:?Set RUN first}" --push "${REPO:?Set REPO first}" --public   # Kasper only
```

The folder holds `config.json` and `model.safetensors` (weights only,
FP32, tied embeddings), the tokenizer files, `gammeldansk.json`
(run, step, code commit, checkpoint SHA-256) and `README.md`.

- The card is built from the config (size, dataset revision, genre
  weights), `src/gammeldansk/model/sources.toml` (what each shard is and
  its years, read from the Parquet footers at v0.15) and the step's
  `gd eval` result if there is one. Update `sources.toml` when a run pins
  a new dataset revision; the card says so if they differ.
- Before anything is uploaded, the folder is loaded with transformers
  `AutoModelForCausalLM` and checked: the class is `Qwen3ForCausalLM`,
  its logits match the model built from the checkpoint (max difference
  1e-4), the tokenizer encodes like the training tokenizer, and
  `generate()` runs.
- `--push` creates the repo private, uploads, and only with `--public`
  opens it afterwards. It refuses to upload into a public repo without
  `--public`. Making the model public is Kasper's decision.
- Delete the local folder after a verified upload.
