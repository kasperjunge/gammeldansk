# Architecture

Ports and adapters. The core defines what training needs as small
interfaces (ports). Each outside system is an adapter behind one of
them, such as a compute provider, a framework or Hugging Face. The
training loop never imports an adapter.

## Principles

- **A run is a config file.** One command starts or resumes it,
  wherever it runs.
- **Hugging Face holds the truth.** A run's state lives in a private
  HF repo, one per run (`Juunge/gd-run-<name>`): checkpoint, data
  cursor, lease, metrics and ledger. No machine owns a run. Any provider
  can pick it up. Details: [runbooks/run-state.md](runbooks/run-state.md).
- **Same run on every provider.** The global batch, schedule, data
  order and random streams don't depend on the hardware. Each backend
  tunes micro-batch, precision and kernels for its hardware, using
  gradient accumulation to reach the same global batch.
- **No accumulation on disk.** Local files are caches with a cleanup
  rule.

## Ports

| Port | Responsibility | Adapters |
|---|---|---|
| `Backend` | Build the model from a `ModelSpec`, run train and eval steps, convert state to and from the portable checkpoint | `mlx` (Apple Silicon), `torch` (CUDA; MPS and CPU for tests) |
| `TextSource` | Stream documents from a pinned dataset revision, from a cursor | `hf_parquet` |
| `RunStore` | Read and write run state: checkpoints, lease, metrics, samples, ledger, checkpoint evals; weights-only reads for eval and release | `hf_hub` (with a small local cache), `local` (tests and experiments) |
| `Provider` | Start, stop and inspect a worker somewhere, and report remaining quota | `mac` (launchd), `kaggle` (Kaggle API), `colab` (gist notebook, started by an agent), future services |
| `Board` | Show metrics and samples | `tensorboard` (on the Mac, synced from the RunStore) |
| `Notifier` | Tell Kasper when something happens | log line, macOS notification; phone push to be chosen |
| `Objective` | Transform a training batch (inputs, targets, optional loss mask) in NumPy from a checkpointed PCG64 stream; validation never sees it | `next_token`, `input_noise`, `span_corruption` (see [findings/objectives.md](findings/objectives.md)) |

## Core (pure Python and NumPy, no adapters)

- **`RunConfig`:** model spec, data revision and mixing, optimizer,
  schedule (warmup, stable, cooldown), budget, check cadence,
  retention.
- **Schedule:** the learning rate as a function of step only.
- **Batch plan:** genre lanes, shuffle and window packing, driven by
  NumPy random streams whose state goes in the checkpoint. The data
  order is identical on every backend.
- **Portable checkpoint:**
  - `safetensors`: weights and AdamW moments in FP32, keyed by
    Hugging Face Transformers parameter names.
  - JSON: step, targets seen, data cursor, RNG states, config hash,
    code version.
  - Either backend can load the other's checkpoint.
- **Lease:** a small file in the RunStore naming the holder,
  refreshed by heartbeat (also from a thread during evaluation and
  uploads). A worker may train only while it holds the lease. An expired
  lease that nobody took is renewed by its holder. Writes go through compare-and-swap on the HF
  revision, so two workers can't both win. A challenger can ask the
  holder to hand over (`yield_to`); the holder saves and releases at its
  next heartbeat.
- **Ledger:** one record per experiment or run segment, with
  hypothesis, config, provider, steps, result.

## Worker (runs on any provider)

```
gd worker --run <name>
  acquire lease (or exit)
  load latest checkpoint from RunStore (or initialise)
  pick backend for this hardware
  loop: train steps → heartbeat → checks (eval, samples, checkpoint)
  stop on: budget done, quota or time limit, lost lease, health stop
  final checkpoint → verify upload → release lease → delete local copy
```

The worker only sees the ports. Inside a Kaggle kernel, a Colab
notebook or launchd, the same command runs. The provider adapter's
only job is to get it running there.

## Orchestrator (on the Mac)

```
gd orchestrate
  poll: run lease, provider quotas, worker status
  policy: preferred provider order (configurable), e.g. free cloud
          GPU first, Mac as fallback
  act: start a worker on the best available provider when the run
       has no live lease; notify on every change
```

- A provider is unusable when it is blocked, holds the lease, is out of
  quota or already running, or (Mac) another process holds the GPU lock.
  The reason goes into `why_not`.
- Colab has no start API, so an agent with a browser starts it:
  - `gd colab --run <run>` (or the orchestrator) uploads the code,
    points the control file `next.json` in `Juunge/gd-control` at the
    run, republishes the notebook gist if it differs, and prints the
    gist link.
  - The agent opens the link, picks a GPU and clicks Run all. The
    notebook reads the run from `next.json`, so nothing is typed.
- The agent polls `gd status --run <run> --json` and acts on its
  verdict (`healthy`, `starting`, `stalled`, `lost`, `needs-action`,
  `done`). Steps:
  [runbooks/agent-babysitting.md](runbooks/agent-babysitting.md).
  Provider details: [runbooks/providers.md](runbooks/providers.md).

## Monitoring

- Workers write metrics and samples to the RunStore, wherever they
  run.
- The Mac syncs them into one TensorBoard run per training run, so
  the line continues across providers (`gd board serve`, a launchd job
  behind Tailscale).
- **The board shows, in this order:**
  - validation bits per byte (the headline metric);
  - validation loss overall, with training loss right under it;
  - validation loss by genre;
  - learning rate;
  - progress;
  - speed;
  - provider;
  - generated text.
- Health stats stay in logs.
- `gd dashboard serve` (launchd, behind Tailscale) shows every run's
  `gd status`, the Mac's health and recent notifications on one page.

## Evaluation and release

- **`gd eval`** (CPU, any time, no lease): reads a checkpoint's weights
  by ranged reads (no AdamW moments, nothing on disk), scores the
  worker's validation panel (512 windows) and continues 18 period prompts
  (`eval/prompts-v1.toml`). The result goes to `eval/step-NNNNNN.json`
  in the run's repo, and the board shows it as `checkpoint eval/*`.
  The orchestrator can start it on new checkpoints (`--eval-every`,
  off by default).
- **`gd release`**: the same weights as a standard HF folder
  (`Qwen3ForCausalLM`, tokenizer, model card for historians), checked
  against our model in transformers before an optional private upload.
  Public only with `--public`.
- Both use `model.hf.CausalLM`, the transformers network in FP32 on the
  CPU. Steps: [runbooks/release-and-eval.md](runbooks/release-and-eval.md).

## Corpus

Corpus code lives here too, as a pipeline of plain steps:

```
fetch sources → raw corpus → passages → dedup → publish dataset revision to HF
```

Each step reads and writes HF-backed artifacts with a manifest. The
training side only depends on the published dataset revision. One-off
studies don't go in the package. Their conclusions go in `docs/`.
Details, commands and the reproduction check:
[corpus/README.md](corpus/README.md).

## Layout

```
src/gammeldansk/
  core/       config, schedule, batch plan, checkpoint format, lease, ledger
  data/       TextSource port, HF adapter, tokenizer, genre lanes, packing
  model/      ModelSpec, HF export, CPU model, release and model card
  backends/   Backend port, mlx, torch
  train/      worker loop and checks
  eval/       panels, bits per byte, samples, checkpoint eval and prompts
  runs/       RunStore port, hf_hub and local adapters
  compute/    Provider port, mac, kaggle, colab/, orchestrator
  monitor/    Board, dashboard, owner check, health guard, Notifier
  objectives.py  objective adapters (input noise, span corruption)
  launchd.py  LaunchAgent plists and install, shared by every Mac job
  corpus/     sources, build, passages, dedup, publish
  cli/        gd: one module per command group, adapters wired here
              (training, orchestration, views, checkpoints; corpus has its own)
configs/      runs and experiments (see configs/README.md)
notebooks/    the Colab worker notebook
docs/         requirements, architecture, findings, runbooks
tests/
```

**Dependency rule:**

- `core` imports nothing else from the package.
- `train` imports `core` and the ports, never an adapter.
- Adapters are chosen in `cli/`.

## Build order

1. Skeleton: package, `uv.lock`, CLI, `core` with tests (config,
   schedule, batch plan, checkpoint format, lease).
2. Backends: MLX and PyTorch from one `ModelSpec`. Parity test: same
   weights give the same loss. Checkpoint round trip MLX → PyTorch →
   MLX.
3. Worker with `local` RunStore and Mac provider. Small run end to
   end, including a crash and resume.
4. `hf_hub` RunStore and lease. The board syncs from HF.
5. Kaggle and Colab providers, then the orchestrator. Test a handover:
   Mac → Kaggle → Mac on a small model.
6. Corpus port, once the active dataset work in homerepo reaches a
   stable point.
7. Recipe check at small scale, then sizing for 100–135M, then the
   long run.
