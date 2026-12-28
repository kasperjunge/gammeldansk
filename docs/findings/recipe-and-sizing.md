# Recipe check and sizing (step 7), 2026-12-21

These engineering notes cover earlier datasets that include text through
1946. They contain no results for the 1700–1899 model.

What the Mac mini (M4, 16 GB) measured for the long-run recipe, and why
[configs/main-100m.toml](../../configs/main-100m.toml) looks the way it
does. Written before main-100m started; what the run showed since is
in [main-100m-lessons.md](main-100m-lessons.md). Configs for every
experiment below are in `configs/archive/step7/`; the unrun LR screens
are in `configs/lr/`. All runs used `gd experiment` (no checkpoints) on
MLX, BF16, dataset `879989f` (v0.14), the 512-window validation panel.
The test split stayed sealed.

Scope was cut midway: the LR screens at 100M and 135M and the 50M, 200M
and 250M probes were dropped. Size and LR for the long run come from
the literature plus the measurements below, not from sweeps.

## Summary

- **Mixing:** genre lanes win clearly, on both seeds. Keep `lanes = 8`.
- **Clipping:** clip 1.0 vs 2.0 made no difference at 9M. Keep 1.0.
- **LR at 9M:** 1.2e-3 beat 6e-4 by 0.07 nats; 2.4e-3 and 3e-4 were
  worse.
- **100M on the Mac:** 4,890 tokens/s with the sampled head, 4,230 with
  the full vocabulary, 8-row micro-batches, 4.8 GiB peak. 16 rows trips
  memory pressure.
- **Plan:** 108M parameters, 2.01B tokens, about 5.2 days on the Mac
  alone.

## 1. Mixing: genre lanes vs one group per genre

8.9M model (`gdmac-8.9m`), 8,192 updates of 2,048 targets (16.8M
targets), LR 6e-4, 24 warmup updates, constant, then a 25% 1-sqrt cooldown,
sampled head for the first 75%. "No lanes" is `lanes = 1`: each genre
reads one row group at a time, as the old gd350 stream did. Same genre
cycle and shuffle in both.

| Run | Val loss | Books | Newspapers | Val before cooldown (75%) |
|---|---:|---:|---:|---:|
| lanes, seed 1 | **5.140** | **4.848** | 5.284 | 5.346 |
| lanes, seed 2 | **5.172** | **4.925** | 5.284 | 5.384 |
| no lanes, seed 1 | 5.617 | 5.991 | 5.682 | 5.832 |
| no lanes, seed 2 | 5.350 | 4.988 | 5.571 | 5.699 |

Book validation loss at each check (every 512 updates):

| Run | Books, checks 1 to 16 |
|---|---|
| lanes, seed 1 | 6.28 5.88 5.68 5.51 5.39 5.30 5.22 5.18 5.15 5.12 5.07 5.06 4.97 4.89 4.86 4.85 |
| lanes, seed 2 | 6.32 5.95 5.71 5.58 5.46 5.39 5.30 5.27 5.22 5.18 5.15 5.15 5.02 4.98 4.94 4.92 |
| no lanes, seed 1 | 6.60 6.73 6.69 6.63 6.68 6.68 6.71 6.56 6.35 6.33 6.34 6.30 6.20 6.02 6.00 5.99 |
| no lanes, seed 2 | 6.13 5.78 5.57 5.48 5.34 5.26 5.24 5.20 5.17 5.11 5.11 5.10 4.96 4.94 4.99 4.99 |

- Lanes win overall by 0.48 (seed 1) and 0.18 (seed 2), and on books
  by 1.14 and 0.06.
- Lanes are stable: books fall at every check on both seeds. The seed
  spread is 0.03 overall.
- Without lanes the result depends on which row groups come first. Seed
  1 sat on unrepresentative book groups for 4,000 updates (books flat at
  6.6 to 6.7). The seed spread is 0.27.
- Speed is identical (54k targets/s sampled, 37k full).

## 2. Clipping and LR at 9M

Same model with lanes, seed 1, 4,096 updates (8.4M targets), 25% 1-sqrt
cooldown.

| LR | Clip | Val loss | Books | Clipped updates | Median grad norm |
|---:|---:|---:|---:|---:|---:|
| 3e-4 | 1.0 | 5.600 | 5.262 | 83% | 1.17 |
| 6e-4 | 1.0 | 5.443 | 5.121 | 5% | 0.87 |
| 6e-4 | 2.0 | 5.448 | 5.123 | 0% | 0.87 |
| **1.2e-3** | 1.0 | **5.368** | **5.064** | 2% | 0.65 |
| 1.2e-3 | 2.0 | 5.373 | 5.070 | 0% | 0.68 |
| 2.4e-3 | 1.0 | 5.664 | 5.333 | 1% | 0.39 |

- Clip 1.0 vs 2.0: within 0.005 at both LRs. The clip is not what
  holds the model back.
- The clip fraction depends on LR and on run length: grad norms rise as
  training goes on and are higher at low LR. Over 8,192 updates at 6e-4
  it was 23 to 65%, which matches the 92% seen late in the old block 1.
- 1.2e-3 is best. The gap to 6e-4 (0.075) is larger than the seed
  spread with lanes (0.03). One seed only.

## 3. Throughput and memory at 100M (MLX)

Config `configs/archive/step7/size-100m.toml`: width 768, depth 12, 12 query and
4 KV heads, head dim 64, FFN 2,304, 107.8M parameters. Context 512,
64 rows per update. Steady state is the median of the second half of a
180 s probe, with the GPU to ourselves and the health guard on.

| Head | Micro-batch (rows) | Tokens/s | Peak MLX memory | Memory pressure |
|---|---:|---:|---:|---|
| sampled (8,192) | 8 | **4,886** | 4.78 GiB | normal |
| full (32,768) | 8 | **4,230** | 4.78 GiB | normal |
| sampled (8,192) | 16 | stopped at step 1 | n/a | level 2 (health stop) |

- 8 rows is the largest safe micro-batch on the 16 GB Mac with the
  other jobs running. 16 rows tripped the health guard on the first
  update, with either head. `default_micro_rows` for MLX is now 4,096
  tokens (8 rows of 512), so the worker picks 8 without a flag.
- The sampled head is 16% faster at 100M (35% at 9M): the output layer
  is a smaller share of the compute.
- The Mac is compute-bound: about 2.7 to 3.2 TFLOP/s effective at both
  9M and 100M (6 FLOPs per parameter per token). Throughput scales as
  1/parameters, so tokens/s at other sizes can be estimated from this.

Probes taken while another thread was sharing the GPU (alternating
runs, short windows of 12 to 16 updates, higher swap). Treat as
indicative only:

| Config | Params | Head | Micro | Tokens/s | Peak |
|---|---:|---|---:|---:|---:|
| size-100m | 108M | sampled | 4 | 4,362 | 3.54 GiB |
| size-100m | 108M | full | 4 | 3,699 | 3.54 GiB |
| size-135m | 135M | sampled | 8 | 3,767 | 5.88 GiB |
| size-135m | 135M | full | 8 | 3,308 | 5.88 GiB |

- A first sweep run right after the 9M experiments hit memory pressure
  level 2 even at 50M with 8 rows (full head) while swap was growing
  from other jobs. Those results are discarded.
- 200M and 250M were not measured. Torch MPS was not compared; the
  homerepo result (MLX 54 to 71% faster) stands.

## 4. Plan

### Tokens per day on the Mac (100M, measured)

| Phase | Tokens/s | Tokens/day |
|---|---:|---:|
| sampled head | 4,886 | 422M |
| full vocabulary | 4,230 | 365M |
| 75/25 mix, with about 3% for evals and checkpoints | | about 395M |

### Compute-optimal size

With throughput r(N) ≈ 2.9e12 / (6N) tokens/s and Chinchilla's 20 tokens
per parameter, the size that fits a wall-clock budget T is
N ≈ sqrt(T × 2.4e10):

| Budget | Optimal size | Tokens | Passes over 1.14B unique |
|---|---:|---:|---:|
| 1 week | about 120M | about 2.4B | 2.1 |
| 2 weeks | about 170M | about 3.4B | 3.0 |

Both stay within 4 passes, where repetition costs little
(Muennighoff et al. 2023). The higher-weight genres repeat sooner; the
run logs coverage per genre.

### Recommendation: `configs/main-100m.toml`

| Setting | Value | Reason |
|---|---|---|
| Size | 107.8M: 768 x 12, GQA 12/4, head 64, FFN 2,304 | In the required 100 to 135M; finishes in about 5 days, leaving room for downtime inside one week |
| Batch | 256 rows x 512 = 131,072 tokens per update, micro-batch 8 on the Mac | Half the DeepSeek LLM compute-optimal batch for this compute (about 250K), so more updates per token |
| Updates and tokens | 15,360 updates = 2.01B tokens | About 19 tokens per parameter; 1.8 passes |
| Peak LR | 1e-3 | Between GPT-3 125M (6e-4 at 0.5M batch) and the DeepSeek LLM fit (about 1.7e-3); 9M preferred twice the old 6e-4 |
| Optimizer | AdamW, beta2 0.99, weight decay 0.1 | beta2 0.99 beat 0.95 at 9M; Muon was not better |
| Clip | 1.0 | 2.0 made no difference at 9M |
| Warmup | 150 updates (1%) | Standard for WSD |
| Schedule | WSD, 20% 1-sqrt cooldown to zero | Cooldown proven at 9M; 1-sqrt per Hägele et al. 2024 |
| Head | sampled 8,192 until 75%, then full | Faster early; the full head trains through the whole cooldown |
| Checks | eval every 50 updates, samples every 500, checkpoint every 100 | 100 updates is 45 to 52 min on the Mac, so a crash loses under 1 hour |
| Lease | heartbeat 60 s, lease 600 s | |
| Providers | mac, kaggle, colab | Mac first |
| Data | v0.15 (`0ffde66`, catalog `v015`) | Published 22 December 2026; see [v015.md](../corpus/v015.md) |

Expected duration on the Mac alone: 11,520 sampled updates at 26.8 s
plus 3,840 full updates at 31.0 s = 119 hours, plus about 3% for checks:
**about 5.2 days**.

### Cloud speedups (estimates, not measured)

| Provider | Expected vs the Mac | Basis |
|---|---:|---|
| Kaggle T4, one GPU, FP16 | about 2 to 3x | 65 TFLOP/s FP16 peak at 10 to 15% utilization for a 100M model at context 512 |
| Kaggle T4 x2 | same as one T4 today | The torch backend has no multi-GPU support; with DDP, about 4 to 5x |
| Kaggle P100, FP16 | about 1.5 to 2.5x | 19 TFLOP/s FP16, no tensor cores |

Checkpoints are by update count, so faster providers checkpoint more
often than hourly. That is fine.

## Open questions

- **LR at 100M** is not measured. If Kasper wants a check before the
  long run, the cheapest is the first 300 updates at 1e-3 vs 2e-3 (about
  2.5 hours each on the Mac); the configs are `configs/lr/lr-100m-*`.
- **3% input noise** when genres repeat: the objectives thread is
  testing noise variants. At 1.8 passes only the smallest genres repeat
  much. Decide from that thread's result.
- **Size:** 108M uses about 5 of 7 days. If the run is to use two weeks,
  135M at 2.7B tokens (about 9 days at the measured 135M rate) is the
  other candidate.
