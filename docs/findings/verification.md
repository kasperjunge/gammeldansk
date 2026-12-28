# Verification

These engineering notes cover earlier datasets that include text through
1946. They contain no results for the 1700–1899 model.

What the tests on real data and hardware showed. The runbooks say how to
do things; this file holds the evidence that they work. All runs
2026-12-21 unless dated otherwise. The test split stayed sealed.

## Local runs and backends

From [local-run.md](../runbooks/local-run.md).

### End-to-end check, 2026-12-21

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

### Backend parity (unit tests)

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

### Throughput, tiny model

2.2M parameters, 2,048 tokens per step, steady state:

| Backend | Sampled head (8,192 IDs) | Full vocabulary (32,768) |
|---|---|---|
| MLX, BF16 | 247k tokens/s (8.3 ms/step) | 134k tokens/s (15.3 ms/step) |
| torch MPS, BF16 | 120k tokens/s (17.0 ms/step) | 44k tokens/s (46.5 ms/step) |

The worker reaches the same rates once the first row groups are loaded.
The first 100 steps are slower while the lanes fetch and tokenize.

## Providers

From [providers.md](../runbooks/providers.md).

### Handover, 2026-12-21

Kaggle couldn't run (no GPU, no internet, no secret; see Kaggle setup
in [providers.md](../runbooks/providers.md)), so the protocol was
tested as the brief allows: two local workers through the hf_hub store.
Config `configs/tiny-hub.toml`: 2.2M parameters, real data from
`Juunge/gammeldansk-development@879989f`, 3,000 steps, heartbeat 5 s.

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

### Colab notebook

Run locally, not on Colab: the generated notebook's cells ran in a
throwaway venv on CPU against throwaway private run and
control repos. With `RUN` empty it took the run from `next.json` and
trained; killed mid-run, `gd status` showed `lost` 71 s after the last
heartbeat (60 s test lease); `gd orchestrate --dry-run` chose the Mac
and blocked Colab; a second start resumed from step 500 and finished at
3,000. The gist link answers 200 without a GitHub login.

### Orchestrator

- Unit tests with fake providers: start on no lease, quota floor, takeover
  from the Mac, error block and reset, Colab link timeout, dry run, done.
- Real run, Mac provider: one poll started the launchd worker, the next
  saw `mac` hold the lease, then `done at step 300`. The worker exited 0
  and launchd didn't restart it.
- `--install` ran under launchd and polled. A dry run on an unfinished
  run chose Kaggle before the Kaggle gate existed, then the Mac with it.

## Checkpoint eval

From [release-and-eval.md](../runbooks/release-and-eval.md).

### First real eval

main-100m, step 300 (39M tokens), 22 December 2026, on the Mac mini while
the worker trained on the GPU. 4 CPU threads, FP32.

| Step | Windows | Val loss (worker) | Bits per byte | Fetch | Scoring | Prompts | Total | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 64 | 5.210 | 1.883 | 48 s | 15 s | 36 s | 107 s | 1.7 GiB |
| 300 | 512 | 5.1654 (5.1655) | 1.904 | 34 s | 96 s | 25 s | 163 s | 1.7 GiB |
| 400 | 512 | 4.9187 (4.9188) | 1.813 | 52 s | 116 s | 35 s | 208 s | 1.3 GiB |

- On the 512-window panel the CPU loss equals the worker's MLX BF16 value
  for the same checkpoint, so the CPU path scores the model the worker
  trains.
- The step 400 row is with weights read into the model in place
  (1.3 GiB peak); the earlier rows held two copies.
- The worker stopped once on "Memory pressure level 2" at its step 400
  checkpoint save while an eval (two copies, 1.7 GiB) ran, and resumed
  from that checkpoint two minutes later. It stopped the same way at its
  step 300 checkpoint before any eval ran, so the save is the main peak.
  Fixed after step 400: the save held two extra FP32 copies of the state
  (about 2.6 GiB at 108M); it now uses views of the MLX arrays and
  verifies one tensor at a time, and the guard stops on warn only after
  two minutes.
  During the step 400 eval, between checkpoints, training went on at
  about 3,800 tokens per second (about 4,000 without).
- At step 300 the continuations already read as period print (notices
  with Matr. Nr., Fag, Kjøkken, Spisekammer; "Kjøbenhavn den 13de Juli
  1871") but loop on greedy decoding and drift off topic.
