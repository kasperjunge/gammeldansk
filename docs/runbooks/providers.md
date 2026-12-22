# Providers and the orchestrator

How a run moves between the Mac, Kaggle and Colab, and how to set each
one up. Run state is described in [run-state.md](run-state.md). Test
results (handover, Colab, orchestrator):
[findings/verification.md](../findings/verification.md).

## How a cloud worker gets the code

The GitHub repo is private, so cloud sessions can't install it from
there. Before a cloud start the Mac builds a wheel and uploads it with
the run config to `code/` in the run repo (`compute/code.py`). The
session needs only an HF token: it downloads `code/`, installs the
wheel, and runs `gd worker --store hf --deadline <t> --wait-lease <s>`.
Kaggle and Colab run the same bootstrap.

## Adding a provider

1. Write an adapter in `compute/<name>.py` with `start(config_path)`,
   `stop(run)`, `status(run)` and `quota_seconds()` (see
   `compute/port.py`). `start` returns a dict; a manual provider returns
   `{"link": ...}` and sets `manual = True`.
2. Register it in `providers()` in `cli/common.py`, add a code in
   `monitor/port.PROVIDER_CODES` for the board, and add its module to the
   adapter list in `tests/test_dependency_rule.py`.
3. Add its name to `[providers] order` in the run config.

Nothing else changes. The worker, the store and the orchestrator don't
know which provider runs them.

## Kaggle

The adapter pushes a new version of one private kernel,
`kasperjunge/gammeldansk-worker`, with a T4, internet and a session
timeout (`[providers] session_seconds`, at most 12 h). The kernel stops
the worker `margin_seconds` before the timeout, with a final checkpoint
and a lease release.

- One GPU: `CUDA_VISIBLE_DEVICES=0`, also on T4 x2. DDP would change the
  step math and isn't worth it at these sizes.
- Precision: BF16 on compute capability 8+ (Ampere and newer), FP16 with
  a loss scaler on T4 (7.5) and P100 (6.0). `is_bf16_supported()` isn't
  used, because it reports emulated BF16 on a T4.
- Prefer T4 (`kaggle_accelerator = "NvidiaTeslaT4"`). Recent PyTorch
  wheels dropped P100 kernels.
- The kernel exits with an error if it has no CUDA GPU, so the
  orchestrator blocks Kaggle instead of training on CPU.
- Stop: the Kaggle API can't cancel a session, so `stop` writes a
  `"stop"` handover request to the lease. The timeout is the backstop.
- Quota: Kaggle's quota API (30 h a week). If that fails, an estimate
  from `runs/providers/kaggle-usage.jsonl`. Zero until a preflight has
  passed.
- No automatic retry. After an error the orchestrator blocks Kaggle
  until `gd orchestrate --run <x> --reset kaggle`.

### Setup (once)

1. Kaggle credentials: `~/.kaggle/access_token` (present on the Mac
   mini).
2. Verify a phone number in Kaggle settings. Without it, Kaggle runs API
   kernels with no GPU and no internet. That is the state on
   2026-12-21: the quota shows `hasEverRun: false`, and every test
   session ran on `torch 2.11.0+cpu` with DNS failing.
3. Upload the HF token (write access to Juunge) to the private dataset
   `kasperjunge/gd-worker-config`:
   `uv run --extra kaggle gd kaggle token --token-file <file>`. The kernel
   reads it as a dataset source. Kaggle secrets don't reach kernel
   versions pushed through the API (400 from the secrets service,
   2026-12-22), so the `HF_WRITE_TOKEN` secret is only a fallback.
4. Check: `uv run --extra kaggle gd kaggle preflight --run configs/<x>.toml`.
   It uses about a minute of GPU quota and must print
   `"gpu": "ok", "net": "ok", "secret": "present", "hf": "ok"`. The
   result is saved in `runs/providers/kaggle-preflight.json`; until it
   passes, the orchestrator skips Kaggle.

Other commands: `gd kaggle start|status|quota --run <x>`, `gd kaggle token`.

## Colab

Colab has no API to start a session, so its adapter's `start` publishes
the code, points `next.json` in the control repo `Juunge/gd-control` at
the run, and returns the notebook link:

`https://colab.research.google.com/gist/kasperjunge/90e3180c53e1a1884be7dee373a1dfad/colab_worker.ipynb`

- The notebook is generated from `compute/colab/notebook.py`, which embeds
  `compute/code.py` `BOOTSTRAP` verbatim (`gd colab notebook`). A test
  fails if `notebooks/colab_worker.ipynb` drifts from it.
- It is published as a secret GitHub gist, because
  Colab opens a gist without GitHub access, while the private repo needs
  Colab to have GitHub authorised. Drive would need a Drive upload step
  and sharing settings; a gist is one `gh` call and a stable link. The
  notebook holds no secrets: it reads `HF_TOKEN` from Colab secrets.
- Every Colab start (`gd colab --run`, the orchestrator) compares the
  SHA-256 of the gist's notebook with the generated one and republishes
  the gist if they differ. `gd colab publish` does it by hand.
- With `RUN` empty (the default) the notebook takes the run from
  `next.json`, so the person or agent who opens it types nothing. `RUN`
  still overrides it.
- The bootstrap writes `sessions/<run>/<provider>.json` to the control
  repo when it starts, trains and ends, with the deadline and exit code.
  `gd status` reads it. Kaggle runs the same bootstrap.

To run: open the link, Runtime > Change runtime type > a GPU, Runtime >
Run all, "Run anyway", "Grant access" to the `HF_TOKEN` secret. The
step-by-step version for browser agents is
[agent-babysitting.md](agent-babysitting.md).

The notebook stops `MARGIN_MINUTES` before `MAX_HOURS` (default 11 h,
under Colab's 12 h limit) with a final checkpoint and a lease release.
If another worker holds the run, it asks for a handover and waits up to
`WAIT_LEASE_MINUTES`. Without a CUDA GPU on Colab it stops at the GPU
cell. Status comes from the lease: Colab is "running" while a `colab:`
holder has a live lease, and "lost" when that lease expired.

## Lease timing for cloud workers

- Cloud workers run with `--lease-seconds 300` (`CLOUD_LEASE_SECONDS`).
  The worker refuses a lease shorter than three heartbeats.
- Heartbeats stay at `[checks] heartbeat_seconds` = 60 s or more on hub
  runs: each one is a commit.
- A lease that expires without a release means the worker died. The
  orchestrator notifies `lost` once, blocks a manual provider (Colab) for
  `--lost-cooldown` (3600 s), and starts the next provider in the order
  at its next poll. With a 120 s poll, that is at most about 7 minutes
  after the last heartbeat.
- Heartbeats run between training steps, and a thread keeps
  heartbeating during evaluation and checkpoint uploads. A worker that
  still loses its lease (for example a network outage longer than the
  lease) stops without a final checkpoint, and the next one resumes from
  the last.

## Babysitting

`gd status --run <config or name> [--json]` reports the lease, progress,
speed, checkpoint, validation loss, deadline, each provider's
availability and a verdict (`healthy`, `stalled`, `lost`, `starting`,
`done`, `needs-action`). It only reads. Procedures:
[agent-babysitting.md](agent-babysitting.md).

## Orchestrator

`uv run --extra kaggle gd orchestrate --run configs/<x>.toml` polls every
120 s:

- If no worker holds a live lease and none is starting, it starts the
  first usable provider in `[providers] order`.
- If a worker holds the lease but a provider earlier in the order is
  usable, it starts that one. The new worker asks for a handover and the
  holder yields.
- Usable: not blocked, quota unknown or at least `min_quota_seconds`,
  not already running.
- A started provider has `start_grace_seconds` to take the lease. An
  unused Colab link blocks Colab for 6 h. A provider that errors or
  never takes the lease is blocked until `--reset <provider>`.
- It notifies on every change: holder, provider states, starts, blocks,
  done, and a lost lease (see Lease timing above). Notifiers: the JSON
  log line and a macOS notification (osascript; `--quiet` turns it off). A phone push service comes later
  as one more `Notifier` adapter.

Flags: `--dry-run` (decide and notify, start nothing), `--once`,
`--interval S`, `--reset P`, `--lost-cooldown S`, `--install` (launchd job
`tech.gammeldansk.orchestrator.<run>`, logs in `runs/orchestrator/`).
State: `runs/orchestrator/<run>.json`.

## Kaggle smoke test

A short kernel with the wheel embedded and no secrets showed the Setup
problem: `torch 2.11.0+cpu`, no CUDA, no DNS. The CUDA path (FP16 on T4,
BF16 on Ampere) is therefore not yet run on a real GPU. Once the setup
above passes, run the real handover with the orchestrator:
`[providers] order = ["kaggle", "mac"]`, start a Mac worker, and let
`gd orchestrate` start Kaggle; it should take over with a handover, and
the Mac takes the run back when the Kaggle session ends.
