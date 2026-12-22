# Decision: no filtering

Decided 21 December 2026. Background: [lessons.md](lessons.md).

## What changes

- All filters go: the press criteria and lexicon, the language screen,
  the training row gate and the learned quality filters.
- Kept: extraction from the best layer per source, dedup and splits by
  `work_id`. These are not filters. They keep copies out and the test
  split clean.
- The corpus keeps text up to 1946. Each run chooses its period in its
  config.

Why: the filters kept a clean minority of the OCR and threw away most
of it, with rules that fit the 19th century badly (see
[lessons.md](lessons.md)). Dropping them keeps the pipeline simple.

## Code

The filter code was removed on 22 December 2026, after v0.15 was built:
the press criteria and ADL lexicon (`filters/press.py`), the language
screen (`filters/language.py`), the `screen.parquet` stage output and
the `kb-csv` stage. `gd corpus filter kblabs --unfiltered` became
`gd corpus stage`; it gives the same rows (`gd corpus reproduce`).

Still applied, since they are not quality filters:

- Dates must parse, since IDs and work IDs use them.
- Reserved issues (about 5 %, salt `v0.6:press`) stay out.
- Passages have at least 20 words, the release row contract.
- Passages without a 5-gram stay out, since dedup cannot check them.
- Pre-1850 KB records on issues ENO has stay out (`dedup/overlap.py`).

The training row gate stays in `data/catalog.py` for catalog `v014`, so
earlier runs reproduce. Catalogs `v015` and `v016` have no gate.

## Older revisions were filtered

- Every shard up to v0.14 was built with the filters of its release.
- In v0.15 only `15/early` and `15/older` are unfiltered. `6/eno`,
  `6/press`, `8/press`, `10/briefs`, `10/sections` and the other genres
  are the v0.14 shards with their filters (see
  [known-issues.md](known-issues.md)).
- The filter code that built them is in the Git history before this
  change and in homerepo `releases/v0.*`.

## Unchanged

- Old configs keep v0.14 at `879989f`; main-100m pins v0.15.
- The v0.14 test rows stay sealed.
