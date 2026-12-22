# Local run on the Mac

How to train, resume and watch a run on the Mac mini, and what the
end-to-end check showed on 2026-12-21.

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

## End-to-end check, 2026-12-21

`uv run pytest -m e2e -s tests/test_e2e_local.py`, 58 s on the Mac mini
M4 (16 GB). Config `configs/tiny-local.toml`: 2.2M parameters, context
256, 8 rows per step, 300 steps, checkpoints every 100, real data streamed
from `Juunge/gammeldansk-development@879989f`.

- Validation panel: the first 64 windows match the gd350 receipt
  (`fd98e62f…`), so the in-loop panel is the old block1 panel.
- Kill and resume: run B was killed with SIGKILL at step 150 and resumed
  from the step 100 checkpoint. Against an uninterrupted run A:
  - batch hash, LR and head mode equal for every step 101 to 200;
  - loss difference 0.0 on every step;
  - checkpoint at step 200: weights, AdamW m and v identical (max
    difference 0.0), same data cursor, RNG state and Adam step.
- Backend switch: B continued from step 200 on torch with MPS (BF16)
  while A continued on MLX.
  - Recovery check on load: 7.5497 on torch vs 7.5494 saved by MLX.
  - Same batches and LR on every step 201 to 300.
  - Mean loss, steps 201 to 210: 7.2942 (torch) vs 7.2942 (MLX).
  - Mean loss, steps 291 to 300: 7.0800 (torch) vs 7.0797 (MLX).
  - Validation loss at 300: 7.3094 (torch) vs 7.3092 (MLX).
- Disk: one checkpoint left at the end, scratch removed.

## Backend parity (unit tests)

Same weights, same batch, tiny model (vocab 512, width 128, 2 layers):

| Pair | Eval loss | Max relative row difference |
|---|---|---|
| MLX FP32 vs torch CPU FP32 | 6.293434 vs 6.293434 | 7.6e-8 |
| MLX FP32 vs torch MPS FP32 | 6.293434 vs 6.293434 | 0 |
| MLX BF16 vs torch MPS BF16 | 6.293524 vs 6.293427 | 9.7e-5 |
| MLX BF16 vs torch MPS FP16 + loss scaler | 6.293524 vs 6.293444 | 7.8e-5 |

The checkpoint round trip MLX → torch → MLX preserves weights, both AdamW
moments and the step exactly. The HF export loads with
`AutoModelForCausalLM` and matches MLX logits within 2e-3.

## Throughput, tiny model

2.2M parameters, 2,048 tokens per step, steady state:

| Backend | Sampled head (8,192 IDs) | Full vocabulary (32,768) |
|---|---|---|
| MLX, BF16 | 247k tokens/s (8.3 ms/step) | 134k tokens/s (15.3 ms/step) |
| torch MPS, BF16 | 120k tokens/s (17.0 ms/step) | 44k tokens/s (46.5 ms/step) |

The worker reaches the same rates once the first row groups are loaded.
The first 100 steps are slower while the lanes fetch and tokenize.
