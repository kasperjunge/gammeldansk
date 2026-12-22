# Local run on the Mac

How to train, resume and watch a run on the Mac mini. Test results
(end-to-end, backend parity, throughput):
[findings/verification.md](../findings/verification.md).

## Setup

```
uv sync --all-extras
uv run pytest            # unit tests, about 25 s
```

The HF token must already be configured through `huggingface_hub`. The
dataset and tokenizer revisions are pinned in the run config.

## Commands

- `uv run gd worker --run configs/<x>.toml`: train or resume. Run the
  same command again to continue from the latest checkpoint.
- `uv run gd experiment --run configs/<x>.toml --steps N`: short run with
  no checkpoints. Writes to `runs/experiments/<name>-<time>/` and appends
  to `runs/ledger.jsonl`.
- Board: local-store runs write TensorBoard events to
  `runs/<name>/board/`; view them with `uv run tensorboard --logdir runs`.
  Hub runs reach the shared board through `gd board sync`, see
  [run-state.md](run-state.md).
- `uv run gd mac plist|start|stop|status --run configs/<x>.toml`: run the
  worker under launchd.
- `uv run gd export --run configs/<x>.toml --out <dir>`: write the best
  checkpoint as a Hugging Face Transformers model.

Useful worker flags:

- `--backend mlx|torch`, `--device mps|cuda|cpu`, `--precision`.
- `--stop-at-step N`, `--max-seconds S`: end the session with a final
  checkpoint.
- `--trace`: write the batch hash, LR and loss of every step to
  `logs/trace.jsonl`.
- To stop a running worker cleanly, create `runs/<name>/STOP` or send
  SIGTERM. Both lead to a final checkpoint.

## What lives where

`runs/` is gitignored. For a run named `<name>`:

- `runs/<name>/checkpoints/`: local-store runs (tests, tiny, experiments
  with `--save-checkpoints`) keep at most two, latest and best. Older
  ones are deleted as soon as a newer one is stored and verified. Hub
  runs keep at most one checkpoint locally ([run-state.md](run-state.md)).
- `runs/<name>/scratch/`: staging for checkpoint writes. Cleared when a
  worker starts and when it exits.
- `runs/<name>/board/`: TensorBoard events.
- `runs/<name>/logs/`: `worker.jsonl`, `health.jsonl`, optional
  `trace.jsonl`, launchd logs.
- `runs/<name>/metrics.jsonl`, `samples.jsonl`, `ledger.jsonl`,
  `lease.json`, `slots.json`.
- `runs/cache/val-panel-*.npz`: the validation panel, under 1 MB.
- `runs/.gpu.lock`: one training process per machine.

Delete `runs/<name>/` when a run is finished and exported.

## launchd

The Mac provider writes `~/Library/LaunchAgents/tech.gammeldansk.worker.<name>.plist`
with `KeepAlive = {SuccessfulExit: false}` and a 600 s throttle. A crash
restarts the worker. Every clean stop exits 0, including a health stop
(memory pressure critical, or warn for two minutes; swap growth, heat,
under 10 GiB free disk), so launchd
never restarts into a resource failure.
