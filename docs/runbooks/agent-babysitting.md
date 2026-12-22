# Babysitting a training run (for agents)

For an agent with a browser signed in to Kasper's Google and Kaggle
accounts, and a shell in this repo on the Mac mini. It covers starting
workers, watching a run, and what to do when a session ends. Background:
[providers.md](providers.md) and [run-state.md](run-state.md).

`<run>` below is a config path (`configs/x.toml`). `gd status`,
`gd colab`, `gd eval` and `gd release` also take a run name.

## Never

- Never start a worker while `gd status` says `healthy`, `stalled` or
  `starting`. Two workers on one run waste a session: the second asks the
  first to hand over.
- Never delete checkpoints, run repos, records or anything else on HF.
- Never evaluate on or open the test split.
- Never type or paste a token into a notebook, a cell, a log or a chat.
  Never print `HF_TOKEN`.
- Never edit the notebook in Colab. It is generated from
  `src/gammeldansk/compute/colab/notebook.py`.
- Never start the Mac worker when `providers.mac.available` is false.
  Other agents use the Mac GPU.

## Is an orchestrator running?

```
launchctl print gui/$(id -u)/tech.gammeldansk.orchestrator.<run name>
```

- Running: it starts Kaggle and the Mac itself and falls back on its own.
  You only do the Colab clicks it asks for (it writes `next.json` and
  notifies with the link). Don't start Kaggle or the Mac by hand.
- Not running: you start providers yourself, as below.

## Start a Colab session

Once per Google account: Colab's Secrets panel (key icon, left bar) holds
`HF_TOKEN`, an HF token with write access to Juunge. If it is missing,
stop and ask Kasper.

1. Shell: `uv run gd colab --run <run>`. It uploads the code to the run
   repo, points `next.json` in `Juunge/gd-control` at the run, and prints
   the link. Skip this if the orchestrator just sent the link.
2. Browser: open
   `https://colab.research.google.com/gist/kasperjunge/90e3180c53e1a1884be7dee373a1dfad/colab_worker.ipynb`.
   It opens from a secret gist, so no GitHub access is needed.
3. Menu Runtime > Change runtime type > Hardware accelerator: T4 GPU
   (L4 or A100 if offered) > Save.
4. Menu Runtime > Run all (Cmd+F9). Type nothing: `RUN` stays empty.
5. Dialog "Warning: This notebook was not authored by Google": click
   "Run anyway".
6. Dialog asking for access to the `HF_TOKEN` secret: click "Grant
   access". If it says the secret doesn't exist, stop and ask Kasper.
7. Read the cell outputs, top to bottom:
   - `HF user: Juunge`;
   - `GD_GPU Tesla T4 -> fp16` (any GPU name is fine);
   - `next.json: run <name> ... requested 0.0 h ago`. If the run is not
     the one you meant, or it was requested many hours ago, stop: run
     step 1 again, then Run all;
   - `GD_RUN <name>`, then `gd worker: <commit> colab`, then JSON lines
     with `"event": "train"`.
   - `GD_NO_GPU`: redo step 3, then Run all.
8. Within 10 minutes `gd status` shows `starting`, then `healthy` with
   `lease.provider` = `colab`.

Is the session still connected? Look at the top right of the page:
- RAM and Disk bars with a green check: connected;
- a "Connect" or "Reconnect" button: disconnected, the worker is gone;
- the last cell shows a spinning stop icon while training runs;
- "Cannot connect to GPU backend" or a usage-limit message: Colab is out
  of GPU time for now.

Keep the tab open. When the last cell prints `GD_EXIT 0`, the worker
stopped cleanly (deadline, budget or handover). Then use Runtime >
Disconnect and delete runtime.

## Start Kaggle

Kaggle has an API, so no browser is needed once it is set up. It is not
set up until its preflight passes ([providers.md](providers.md), Kaggle
setup: phone verification and the HF token dataset). Until
`providers.kaggle.preflight_ok` is true in `gd status`, skip Kaggle.

When it is ready:
- with an orchestrator, let it start Kaggle;
- without one: `uv run --extra kaggle gd kaggle start --run <run>`.

## Start the Mac

Only when `providers.mac.available` is true:
`uv run gd mac start --run <run>`.

## The loop

Poll `uv run gd status --run <run> --json`. It only reads (about 3 s, no
locks, no writes), so polling is always safe.

- Every 5 minutes while `healthy`.
- Every 2 minutes after a start, and while `starting` or `stalled`.
- Look at the Colab tab on each poll while Colab holds the run.

Fields:

| Field | Meaning |
|---|---|
| `verdict`, `reason` | What to do next (table below) |
| `lease.provider`, `lease.holder` | Who trains now |
| `lease.heartbeat_age_s`, `lease.expires_in_s` | Seconds since the last heartbeat; until the lease expires |
| `step`, `steps_total`, `progress`, `targets` | Progress |
| `tokens_per_s`, `metrics_age_s` | Speed in the last log row, and its age |
| `checkpoint.step`, `checkpoint.age_s` | Where a restart resumes |
| `val_loss.value`, `val_loss.step` | Latest validation loss |
| `deadline.in_s` | Seconds until the cloud session stops itself |
| `session` | The cloud session's own note: `starting`, `training`, `ended` and its exit code `rc` |
| `next` | What `next.json` points at, and its age |
| `providers.<name>` | `state`, `quota` (hours, `unknown` for Colab), `available`, `why_not` |
| `next_provider` | First available provider in the run's order |
| `orchestrator` | Its blocked and pending providers, if one runs |

Decisions:

| Verdict | Do |
|---|---|
| `healthy` | Nothing. A handover (`lease.yield_to`) finishes by itself. |
| `starting` | Wait. Installing and loading take up to 15 minutes. After 20, read the Colab cell output. |
| `stalled` | Start nothing. Look at the Colab tab. It turns `healthy` or `lost` within 5 minutes. |
| `lost` | The worker died. See "After a lost lease". |
| `needs-action` | No worker holds the run. Start `next_provider`. If it is null, notify Kasper. |
| `done` | Notify Kasper, disconnect the Colab runtime, stop polling. |
| error | `session.rc` is not 0, `GD_EXIT` is not 0, or a cell shows a traceback: don't restart that provider. Notify Kasper with the last 20 output lines (no tokens). |
| quota exhausted | `providers.<name>.why_not` says so: skip that provider. |

After a lost lease:
1. Look at the Colab tab. A usage-limit or "cannot connect to GPU"
   message means Colab is out: start the next available provider.
2. Only disconnected, no limit message: start one new Colab session.
3. Colab lost twice within 2 hours: stop using Colab today and start the
   next provider.
4. With an orchestrator running, it does steps 1 and 3 by itself: it
   blocks Colab for an hour and starts the next provider. You may do
   step 2 instead; then run `gd orchestrate --run <run> --reset colab`
   first.

Notify Kasper when the run is done, on any error, when no provider is
available, when Colab is lost twice in 2 hours, when `stalled` lasts more
than 15 minutes, or when you are unsure. Use the channel your task names.

## Timing

- Cloud workers hold a 300 s lease (`compute/code.py`
  `CLOUD_LEASE_SECONDS`; the notebook's `LEASE_SECONDS`) and heartbeat
  every `[checks] heartbeat_seconds`, 60 s on real runs. Each heartbeat
  is a hub commit, so keep it at 60 s or more.
- A dead session shows `stalled` after 150 s and `lost` after 300 s.
- The orchestrator polls every 120 s, so it starts the next provider
  within about 7 minutes of the last heartbeat.
- A restart resumes from `checkpoint.step`. Steps after it are trained
  again.
