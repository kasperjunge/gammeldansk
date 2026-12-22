# Training objectives

Status, 2026-12-21: the Objective port and three adapters are built and
tested. The experiments are deferred, so the GPU stays free for the 100M
throughput measurement. Plain next-token training is the default.

## What exists

- **Port** (`core/objectives.py`): an objective transforms the training
  batch before the backend sees it. It gets a `Batch` (inputs, targets,
  optional loss mask) and a NumPy PCG64 stream keyed `[seed, 6]`.
  - The stream's state goes in the checkpoint (`meta.rng.objectives`),
    so a resumed run draws the same corruptions.
  - Transforms run in NumPy on token IDs, so MLX and torch train on
    identical inputs.
  - Validation, the recovery check and samples read the clean panel
    directly. Validation stays clean next-token NLL.
- **Adapters** (`objectives.py`, wired in `cli/training.py`):
  - `next_token`: no change.
  - `input_noise`: replace `rate` of non-EOS input tokens; targets stay
    clean. `mode = "uniform"` (a different random ID) or `"unigram"` (a
    token drawn from the same batch, so frequencies match).
  - `span_corruption`: replace contiguous input spans, geometric length
    with mean `span`, about `rate` of each row; targets stay clean.
- **Schedule** per objective: `rows` (fraction of rows touched), `from_step`,
  `until_step`, and `from_pass`. The batch plan now reports each row's pass
  over its genre, so `from_pass = 2` means "once this genre repeats".
- **Backends** accept a `Batch` with an optional loss mask, normalised over
  the global batch. Plain rows train bit-identically to before.
- **Fixed training subsets**: `train = ["shard#group", ...]` on a genre
  limits training to those groups; validation keeps reading every shard.
  Used to simulate a second pass.
- **Recipe hash**: an empty objectives list and empty `train` lists hash
  as before, so existing runs resume.

### Not built

- **Span reconstruction (T5-style sentinels) and fill-in-the-middle**: the
  tokenizer has no spare IDs (32,768 tokens, all used, EOS is the only
  special token), and the model vocabulary must equal the tokenizer's.
  In-place span corruption fits a decoder-only LM without them: fixed rows,
  no repacking, no lost targets, no mask. The backends already take a loss
  mask, so a sentinel objective can be added once the tokenizer reserves IDs.
- **Token superposition**: needs backend changes (averaged input embeddings
  and a bag-of-tokens loss), not a batch transform. Its published gains
  came from consuming 2.5 times more tokens, and it lost at fixed data.
  That does not fit a 2 to 3B token run on about 1.14B unique tokens.

## How to enable

Off by default. To add 3% input noise on repeated passes only, add this to
a run config (a commented copy is in `configs/gdmac-8.9m.toml`):

```toml
[[objectives]]
kind = "input_noise"
rate = 0.03
from_pass = 2
```

Rows whose genre is on its first pass are untouched; rows on pass 2 or later
get 3% uniform replacements with clean targets. Objectives are part of the
recipe hash, so decide before the run starts.

## Tests

`tests/test_objectives.py` and `tests/test_objectives_train.py`:

- a `next_token` batch trains bit-identically to plain rows on MLX and torch;
- noise rate, EOS left alone, targets clean, span lengths, row and pass gates;
- determinism, and the RNG state round-trips through JSON and resumes;
- worker crash and resume with objectives on, then a switch to torch:
  same batches, same noisy inputs, same losses;
- MLX vs torch parity with objectives on, with and without a mask;
- validation and the recovery check only ever see the clean panel.

## What was measured before stopping

One arm finished: the baseline on two passes over a 6M-token subset
(gdmac-8.9m recipe, 5,888 steps of 2,048 tokens, about 40k tokens/s,
5 minutes). Clean validation at step 5,632, mid cooldown, was 5.485 nats
(books 4.930, newspapers 5.803). No challenger ran, so there is no
comparison yet. The prior evidence is still the homerepo result: 3% input
noise on a panel read four times improved validation by 0.018 and 0.045
nats at almost no time cost, and was untested as a win on fresh text.

## Runs so far

From `runs/ledger.jsonl`, 21 December 2026, MLX on the Mac, code
`ad38061`:

- `obj-base`: finished 5,888 steps, validation loss 5.485,
  34k tokens/s.
- `obj-noise3`: stopped by a stop file after 436 steps, no validation
  loss.

So there is no comparison yet; the experiments below are still open.

## Deferred experiments

Ready to run with `gd experiment --run configs/objectives/<arm>.toml`:

- Arms: `base`, `noise3`, `noise10`, `noise10u`, `span15` (mean span 3),
  `span15l` (mean span 8), `fresh-base` (fresh-text control).
- Setting: each genre's `train` subset is sized so 5,888 steps give
  newspapers 1.97, books 1.85, nonfiction 2.0, debates 1.46 and misc 0.97
  passes (79% of windows seen twice). Evaluation every 368 steps lands on
  the last step.
- Still to add: the best combination, `from_pass = 2` variants, a second
  seed for the top arms and a fresh-text arm for the winner. About an hour
  of GPU.
- Compare at equal time and equal tokens, overall and per genre (books
  especially), on the clean panel.

## Recommendation for now

Keep next-token only for the first pass. Consider the 3% repeat-noise switch
for the long run's second pass, but confirm it first with the deferred
`noise3` vs `base` pair and a second seed.
