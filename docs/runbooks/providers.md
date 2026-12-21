# Providers and the orchestrator

How a run moves between the Mac, Kaggle and Colab, how to set each one
up, and what the handover test showed on 2026-12-21. Run state is
described in [run-state.md](run-state.md).

## How a cloud worker gets the code

The GitHub repo is private, so cloud sessions can't install it from
there. Before a cloud start the Mac builds a wheel and uploads it with
the run config to `code/` in the run repo (`compute/code.py`). The
session needs only an HF token: it downloads `code/`, installs the
wheel, and runs `gd worker --store hf --deadline <t> --wait-lease <s>`.
Kaggle and Colab run the same bootstrap.

## Adding a provider

1. Write an adapter in `compute/<name>/` with `start(config_path)`,
   `stop(run)`, `status(run)` and `quota_seconds()` (see
   `compute/port.py`). `start` returns a dict; a manual provider returns
   `{"link": ...}` and sets `manual = True`.
2. Register it in `cli.providers()`, add a code in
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
  until `gd orchestrate --run <x> --reset kaggle`. The old 350M retry
  job (`dk.gammeldansk.kaggle350`) stays disabled.

### Setup (once)

1. Kaggle credentials: `~/.kaggle/access_token` (present on the Mac
   mini).
2. Verify a phone number in Kaggle settings. Without it, Kaggle runs API
   kernels with no GPU and no internet. That is the state on
   2026-12-21: the quota shows `hasEverRun: false`, and every test
   session ran on `torch 2.11.0+cpu` with DNS failing.
3. Open `https://www.kaggle.com/code/kasperjunge/gammeldansk-worker/edit`,
   Add-ons > Secrets, and attach `HF_WRITE_TOKEN` (an HF token with
   write access to Juunge). Secrets attach per notebook; this one is new.
4. Check: `uv run --extra kaggle gd kaggle preflight --run configs/<x>.toml`.
   It uses about a minute of GPU quota and must print
   `"gpu": "ok", "net": "ok", "secret": "present", "hf": "ok"`. The
   result is saved in `runs/providers/kaggle-preflight.json`; until it
   passes, the orchestrator skips Kaggle.

Other commands: `gd kaggle start|status|quota --run <x>`.

## Colab

Colab has no API to start a session, so its adapter's `start` publishes
the code and returns the notebook link:

`https://colab.research.google.com/github/kasperjunge/gammeldansk/blob/main/notebooks/colab_worker.ipynb`

The orchestrator sends it as a notification. To run:

1. Open the link (Colab needs access to the private GitHub repo once).
2. Runtime > Change runtime type: a GPU.
3. Secrets (key icon): add `HF_TOKEN` and allow the notebook to use it.
4. Set `RUN` to the run name, then Runtime > Run all.

The notebook stops `MARGIN_MINUTES` before `MAX_HOURS` (default 11 h,
under Colab's 12 h limit) with a final checkpoint and a lease release.
If another worker holds the run, it asks for a handover and waits up to
`WAIT_LEASE_MINUTES`. Status comes from the lease: Colab is "running"
while a `colab:` holder has it. `gd colab --run <x>` publishes the code
and prints the link by hand.

The notebook was checked locally, not on Colab: its cells ran in a
throwaway venv on the Mac (no `google.colab`, so the token came from the
cached HF login, and the worker used torch on MPS). That run is the
middle segment of the handover test below.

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
  done. Notifiers: the JSON log line and a macOS notification
  (osascript; `--quiet` turns it off). A phone push service comes later
  as one more `Notifier` adapter.

Flags: `--dry-run` (decide and notify, start nothing), `--once`,
`--interval S`, `--reset P`, `--install` (launchd job
`tech.gammeldansk.orchestrator.<run>`, logs in `runs/orchestrator/`).
State: `runs/orchestrator/<run>.json`.

Checked on 2026-12-21:
- Unit tests with fake providers: start on no lease, quota floor, takeover
  from the Mac, error block and reset, Colab link timeout, dry run, done.
- Real run, Mac provider: one poll started the launchd worker, the next
  saw `mac` hold the lease, then `done at step 300`. The worker exited 0
  and launchd didn't restart it.
- `--install` ran under launchd and polled. A dry run on an unfinished
  run chose Kaggle before the Kaggle gate existed, then the Mac with it.

## Handover test, 2026-12-21

Kaggle couldn't run (no GPU, no internet, no secret; see Setup), so the
protocol was tested as the brief allows: two local workers through the
hf_hub store. Config `configs/tiny-hub.toml`: 2.2M parameters, real data
from `Juunge/gammeldansk-development@879989f`, 3,000 steps, heartbeat
5 s.

- Segment 1, `mac`, MLX BF16: steps 1 to 251. Handover requested by the
  notebook worker, final checkpoint at 251, release.
- Segment 2, `colab` (the Colab notebook run locally), torch MPS BF16:
  resumed at 251 (check loss 7.42447 vs 7.42417 saved by MLX), steps 252
  to 501. Yielded to the Mac.
- Segment 3, `mac`, MLX: resumed at 501 (7.02968 vs 7.02963), steps 502
  to 3,000.

Against an uninterrupted MLX run of the same config:

| Check | Result |
|---|---|
| Steps trained | 1 to 3,000, none missing or repeated |
| Batch hash (data order) | equal on 3,000 of 3,000 steps |
| Learning rate, head mode | equal on 3,000 of 3,000 steps |
| Loss, steps 1 to 251 (same backend) | identical |
| Mean loss 252 to 261 (torch) | 7.1872 vs 7.1874 |
| Mean loss 502 to 511 (back on MLX) | 6.6264 vs 6.6270 |
| Mean loss 2,991 to 3,000 | 5.5499 vs 5.5517 |
| Validation loss at 3,000 | 6.1941 vs 6.1923 |

Board after `gd board sync`: one `tiny-hub` run, 300 training-loss
points at steps 10 to 3,000 in order, provider 1 → 3 at step 260 and
3 → 1 at step 510. The run repo was deleted afterwards; its board
events stay in `runs/board/tiny-hub/`.

### Kaggle smoke test

A short kernel with the wheel embedded and no secrets showed the same
problem: `torch 2.11.0+cpu`, no CUDA, no DNS. The CUDA path (FP16 on T4,
BF16 on Ampere) is therefore not yet run on a real GPU. Once the setup
above passes, run the real handover with the orchestrator:
`[providers] order = ["kaggle", "mac"]`, start a Mac worker, and let
`gd orchestrate` start Kaggle; it should take over with a handover, and
the Mac takes the run back when the Kaggle session ends.
