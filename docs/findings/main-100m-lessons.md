# main-100m: lessons, and what to change in the next run

These engineering notes cover earlier datasets that include text through
1946. They contain no results for the 1700–1899 model.

A living note. Started 22 December 2026 at step 951 of 15,360, on the
Mac mini. Plan and recipe: [recipe-and-sizing.md](recipe-and-sizing.md).
Data: [v016.md](../corpus/v016.md). Add to it as the run goes.

## Where the run was when this was written

| Step | Val loss | Bits per byte | Books | Newspapers | Nonfiction | Debates | Misc |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 6.34 | 2.34 | 5.90 | 6.48 | 6.65 | 5.83 | 6.81 |
| 300 | 5.17 | 1.90 | 4.79 | 5.29 | 5.39 | 4.72 | 5.61 |
| 500 | 4.76 | 1.76 | 4.49 | 4.85 | 4.94 | 4.37 | 5.17 |
| 700 | 4.52 | 1.67 | 4.17 | 4.64 | 4.74 | 4.18 | 4.96 |
| 900 | 4.41 | 1.63 | 4.03 | 4.54 | 4.61 | 4.07 | 4.81 |

- Validation falls smoothly; the gain per 100 updates went from 0.10
  to 0.05, as expected on the constant LR. Train and val agree (4.38
  and 4.41); every genre is still in its first pass.
- Generated text (`eval/step-000900.json`): sampled continuations keep
  genre and period spelling (Kjøbenhavn, havt, seet, capitalised nouns,
  notice layouts, ship reports). Greedy decoding loops on almost every
  prompt. Content is incoherent ("Keiser Wilhelm af Baden", "fra
  Rostock til Rostock"), and prompts drift into the dominant genres (a
  recipe turns into a Rigsdag speech). OCR errors are reproduced
  ("vceret", "Kjokken", "Boge- varer").

## Lessons

### 1. The sampled head never engaged

The config asks for an 8,192-candidate head for the first 75 %. Every
metric row says `head: "full"`. `SampledHead.draw` returns `None` when
the batch's distinct targets fill the head (`core/sampled_head.py:41`),
and it draws once per update (`train/worker.py:358`). An update has
131,072 targets, which hold more than 8,192 distinct tokens. The 9M
experiments that justified the head had 2,048 targets per update, so it
worked there.

- The loss is exact, so the run is correct, only slower: about 4,100
  tokens/s against the 4,890 planned.
- The planning numbers came from a setup where the feature worked. A
  config setting that silently does nothing should fail loudly.

### 2. The run takes about 6.5 days, not 5.2

| | Plan | Measured |
|---|---:|---:|
| Update | 26.8 s sampled, 31.0 s full | about 32 s |
| Pauses | about 3 % | 84 min over 945 updates, about 5 s per update |
| Whole run on the Mac | about 5.2 days | about 6.5 days, done about 28 to 29 December |

- Checkpoint saves cost 2 to 6 minutes per 100 updates.
- Updates 835 to 863 lost about 45 minutes to memory guard stops at
  checkpoint saves, fixed in `f26a9e6` and `21c5e37`.
- A `gd eval` beside training (3.5 min, 1.3 GiB) cut training speed by
  about 15 % while it ran. Acceptable.

### 3. A short instability at the end of warmup

Updates 147 to 165, as the LR reached 1e-3: grad norm up to 6.8, every
update clipped, loss up about 0.3. It settled within 20 updates and
has not come back (grad norm about 0.24 since). LR at 100M was never
screened (open question in recipe-and-sizing.md).

### 4. Books repeat most

Books are planned at about 3.9 passes (496M tokens from 127M). Books
also have the lowest validation loss, so the run leans on its smallest
clean genre.

### 5. Samples are too sparse to follow the run

`samples_every = 500` gave one sample set in the first ten hours. The
`gd eval` prompts (18 prompts, greedy and sampled) were more useful.

## What to change in the next run

### Recipe

- **Sampled head:** draw per micro-batch (8 rows, about 4,000 targets)
  instead of per update, or drop the feature. Either way, fail at start
  when the head cannot engage, and log how often it fell back.
- **Warmup:** 300 updates instead of 150, or run the cheap LR screen
  first (`configs/lr/lr-100m-*`, about 2.5 hours each).
- **Planning:** budget time from the measured 37 s per update on the
  Mac, pauses included.
- **Checkpoints:** every 200 updates, or upload in the background, to
  cut the 5 to 10 % spent on saves.

### Data

- **v0.16:** add `16/ncc` to the books genre. Books go from 127M to
  about 200M tokens, about 2.5 passes instead of 3.9.
- **Newspapers 1878-1885:** replace the truncated `6/press` and
  `8/press` with KB Labs full text, built unfiltered like v0.15. That
  also ends the mix of filtered and unfiltered newspaper shards.
- **Dedup `16/ncc` against the newspapers** in that same revision.
- **Genre drift:** with books and NCC larger, revisit the genre weights
  so newspapers are not 64 % of updates by default.

### Monitoring

- `samples_every = 250`, or run `gd eval` every 500 updates.
- Add a repetition score to `gd eval` (share of repeated 4-grams in the
  greedy output), so looping is tracked as a number, not read by eye.
- Report the head mode and the share of clipped updates on the board.

## Open questions

- Is the OCR noise in the output a reason to filter, or to let
  post-correction handle it? The minimal-filtering decision
  ([minimal-filtering.md](../corpus/minimal-filtering.md)) still stands;
  the cooldown results should decide.
- Should the next run be larger instead of longer, once Kaggle or Colab
  is set up?
