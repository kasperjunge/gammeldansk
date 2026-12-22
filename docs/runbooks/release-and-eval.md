# Release and checkpoint evaluation

`gd eval` checks a checkpoint on the CPU while the run trains. `gd release`
turns a checkpoint into a standard Hugging Face model folder with a model
card for historians. Neither touches the worker, the lease or the GPU.

## Evaluate a checkpoint

```sh
uv run --extra torch gd eval --run main-100m            # latest checkpoint
uv run --extra torch gd eval --run main-100m --checkpoint best --force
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

The board (`gd board sync`) shows each result as
`checkpoint eval/validation loss`, `checkpoint eval/bits per byte` and a
text entry `checkpoint eval/period prompts`. The board service picks this
up after its next restart with the new code.

Measured on the Mac mini during the main-100m run, step 300: see
"First real eval" below. Use `--windows 64` for a quick look (about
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
uv run gd orchestrate --run configs/main-100m.toml --install --eval-every 500
```

Reinstall without `--eval-every` to turn it off. Each eval adds the CPU
memory and time measured below next to the training.

## Release a checkpoint

```sh
uv run --extra torch gd release --run main-100m                 # runs/releases/main-100m-step-N/
uv run --extra torch gd release --run main-100m --out /tmp/gd-release
uv run --extra torch gd release --run main-100m --push Juunge/<repo>            # private
uv run --extra torch gd release --run main-100m --push Juunge/<repo> --public   # Kasper only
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

## First real eval

main-100m, step 300 (39M tokens), 22 December 2026, on the Mac mini while
the worker trained on the GPU. 4 CPU threads, FP32.

| Windows | Val loss | Bits per byte | Fetch | Panel | Scoring | Prompts | Total | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 5.210 | 1.883 | 48 s | 3 s | 15 s | 36 s | 107 s | 1.7 GiB |
| 512 | 5.1654 | 1.904 | 31 s | 7 s | 106 s | 35 s | 184 s | 1.7 GiB |

- On the 512-window panel the CPU loss equals the worker's MLX BF16 value
  for the same checkpoint (5.1655), so the CPU path scores the model the
  worker trains.
- Peak memory 1.7 GiB, next to about 5 GiB for training on a 16 GiB
  Mac; memory pressure stayed normal (32 to 40 % free).
- At step 300 the continuations already read as period print (notices
  with Matr. Nr., Fag, Kjøkken, Spisekammer; "Kjøbenhavn den 13de Juli
  1871") but loop on greedy decoding and drift off topic.
