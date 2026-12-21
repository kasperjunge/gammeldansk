# Plan: dataset revision v0.15 (for approval)

Status: proposal, 21 December 2026. Nothing here has run yet.

## Goal

Replace the truncated newspaper text with the full KB Labs text:

- `6/early` (1850-1877, first blocks of kb-v1) becomes `15/early`, built
  from the KB Labs export (11.75 M records, 2.30 B words).
- `9/older` (before 1850, first blocks of the pre-1850 archive) becomes
  `15/older`, built from the pre-1850 export (4.28 M records, 0.94 B
  words).

All other shards stay as they are. The published files at revision
`879989f` are never changed.

## Estimates

Measured on four months: the press criteria run at about 3.3 M words/s
and keep 12 to 14 % of words for 1850-1877, 9 % for 1849 and under 1 %
for 1780.

| | Now | v0.15 estimate |
|---|---:|---:|
| 1850-1877 | 104 M words (`6/early`) | 270 to 310 M words, about 2 M passages |
| Before 1850, KB | 5.9 M words (`9/older`) | 30 to 60 M words before ENO handling; about 20 to 40 M if issues ENO has are left out |
| Whole dataset | 935 M words | 1.10 to 1.20 B words |

- **Time:** about 2 to 3 hours wall clock, mostly I/O, 1 to 2 CPU cores,
  no GPU. Filtering about 45 min (8.5 GB of month files, fetched one year
  at a time). Indexing the 29 reference shards about 20 min. Dedup about
  20 to 40 min in 9 chronological stages. Upload about 1.2 GB.
- **Disk:** peak about 12 GB (posting indexes 7 to 9 GB, stages and the
  release folder about 2.5 GB, one year of month files and one reference
  shard at a time). All deleted after a verified publish.
- **Memory:** under 1 GB per dedup stage with 4-year stages.

## Steps

1. **Small code changes** (about half a day):
   - `gd corpus filter kblabs --from-store PREFIX --years A-B`: fetch a
     year's months, stage them, delete them.
   - ENO handling for pre-1850, if decided (decision 1): port the ENO
     code to KB `familyId` map from homerepo `raw_press_kb77.py` and skip
     KB records on issues ENO has.
   - Training side (with the training agent): a `v015` entry in
     `data/catalog.py` (row group counts) and configs listing `15/early`
     and `15/older` instead of `6/early` and `9/older`.
2. **Pre-check before 1850:** count records of the pre-1850 archive that
   have no KB Labs record (restricted articles). Stop if it is large.
3. **Stage 1850-1877** per year with source `early`. Check the yield per
   year against the estimate and against the first-block relations from
   `kbrebuild` before going on.
4. **Stage 1666-1849** with source `older`, grouped by decade.
5. **Dedup** (`gd corpus dedup --engine native`): references are the 29
   published shards in release order, without `6/early` and `9/older`.
   Otherwise each full passage would be removed as a copy of its own
   first block. Stages run in chronological order, 4 years per stage.
6. **Review** counts and removal reasons by decade (hashes and counts
   only), and check that every new `work_id` has the same split as the
   same issue in `6/early` or `9/older`.
7. **Publish** `releases/v0.15/` (`early.parquet`, `older.parquet`,
   `removed.parquet`, `manifest.json`) as a new revision. Record it in
   `pins.json`. Training changes only when a config pins it.
8. **Optional, later:** add the KB Labs exports to the raw corpus, and
   rebuild 1666-1849 as a Parquet layer like 1850-1877.

## Training contract

- **Genres:** both new shards replace their predecessors in the
  newspapers lane. Lanes mix by weight, so more newspaper text means
  fewer repeats, not a larger newspaper share.
- **Splits:** the split is by `work_id`, which is `<source>:<issue>`.
  Keeping the sources `early` and `older` puts each issue in the same
  split as before, so no issue moves from test to train. Val and test
  stay at 2 % each for newspapers.
- **Sealed test split:** the v0.14 test rows at revision `879989f` stay
  the sealed set (recommended). v0.15 adds new test rows for the same
  issues; they are not used until Kasper decides.
- **Filters:** the training row gate (years 1500 to 1946, junk regex, 12
  words, type/token ratio) is unchanged. All new rows are dated 1666 to
  1877 by KB's timestamp. The OCR criteria are the press criteria,
  unchanged. Reserved issues stay out (same salt).
- **Pinned revision:** runs keep `879989f` until a config pins v0.15. The
  recipe and sizing experiments should finish on v0.14 so their results
  compare.

## Decisions for Kasper

1. **ENO overlap before 1850.** About three quarters of the pre-1850 KB
   words sit on issues ENO also has, with different OCR, which dedup
   cannot catch. Recommended: keep ENO and add only issues ENO lacks.
   Alternatives: add both, or pick the better OCR per issue after a
   study.
2. **Replace, not add.** Recommended: `15/early` and `15/older` replace
   `6/early` and `9/older` in training configs. Keeping both would train
   twice on first blocks.
3. **Sealed test set.** Recommended: stays the v0.14 test rows.
4. **When to switch.** Recommended: for the long run only, after the
   recipe and sizing experiments.
5. **Raw corpus v2** with the KB Labs exports: now or later.

## Not in scope

- The 534 unexplained kb-v1 relations (0.005 % of records): the KB Labs
  text is used for them like for every other record.
- A period lexicon for pre-1800 text, which would raise its yield above
  1 %. Worth a separate study.
