# Proposal: minimal filtering (for approval)

Status: proposal, 21 December 2026. Nothing here has run yet. It
replaces the filtering part of [next-revision.md](next-revision.md) if
approved. Background: [lessons.md](lessons.md).

## Why

- The press criteria keep 12 to 14 % of newspaper words for 1850-1877
  and under 1 % before 1800. They mostly measure modern spelling, not
  quality.
- The learned quality filters were never validated by humans, and
  nothing uses them.
- Most bad text we found was an extraction problem. Fixing extraction
  keeps text that a filter would throw away.

## Principle

Remove only what is clearly not period Danish text. Treat quality as a
weight, not a gate, and measure it before acting on it.

## The pipeline

```
sources → extraction → gates → dedup → splits → release
```

1. **Extraction.** Use the best available layer per source: KB Labs full
   text for newspapers, position layers for parliament, one layer per
   page. No text-level cleaning.
2. **Gates.** A passage is removed only for one of these reasons, logged
   in `removed.parquet`:
   - `modern`: a year after 1946, ISBN or ISSN, a URL, kb.dk or a
     digitisation notice (the current rule);
   - `foreign`: the passage as a whole is not Danish, by Danish function
     word share. Danish passages with a foreign quotation stay. This
     replaces the `mixed_<lang>` rule, which removes a passage for three
     foreign words in 12;
   - `junk`: the current training row gate (replacement characters, 100
     non-space characters, 10 repeated characters, 7 isolated letters,
     under 12 words, type/token ratio under 0.2), moved into the corpus
     so the release says what training sees;
   - `date`: no usable year, or outside the period.
3. **Dedup.** Unchanged: the v0.11 rule, release order, the native
   engine. ENO and KB before 1850 are handled by issue, since the OCR
   differs.
4. **Splits.** Unchanged: by `work_id` hash, with the same sources and
   salt, so no issue or book moves between splits. The reserved issues
   (about 5 %) stay out.
5. **Passages.** Cut into passages of 90 to 150 words at sentence ends,
   as now, but without the per-passage quality checks.

Removed: the press criteria (`coverage`, `local_coverage`, `language`,
`symbols`, `case`, `repetition`, `marker`), the lexicon, and the learned
filters in homerepo.

## Quality as a weight (later)

- Train on the minimal release first.
- Score every passage with a small trained model (loss per byte).
- Down-weight the worst passages in the batch plan instead of removing
  them, and only if the human sample below shows the score tracks
  readability.

## The human sample

Without it, we cannot tell whether any filter helps.

- 300 to 500 passages, stratified by source and decade, drawn from the
  new release and from what the gates removed.
- No passages from earlier studies.
- Three labels: `usable`, `usable after re-extraction`, `not usable`,
  plus a free-text note.
- Two human readers on 100 of them, to measure human agreement.
- Used to check the gates, the loss score and the `requirements.md`
  quality metric. Not used for training.

## What this changes

| | Now (v0.14) | Minimal |
|---|---|---|
| Newspapers 1850-1877 | 104 M words | most of 2.27 B before dedup |
| Newspapers before 1850 | 5.9 M words (KB) | most of 0.94 B before ENO handling and dedup |
| Pre-1800 yield | under 1 % | most of the text |

- **More noise.** Much of the new text is poor OCR. Lanes mix by weight,
  so newspapers will not grow as a share of training, but the newspaper
  lane will hold more noisy text. The loss weighting is the answer if
  this hurts.
- **Comparability.** The new release does not compare with v0.14. The
  recipe and sizing experiments finish on v0.14 first.
- **Sealed test split.** The v0.14 test rows at `879989f` stay sealed.
  The new release has its own test rows for the same works, unused until
  Kasper decides.
- **Code.** `filters/press.py` and its lexicon are deleted. v0.6 to v0.14
  stay reproducible from the homerepo history, but `gd corpus reproduce`
  loses its `6/early` check.

## Decisions for Kasper

1. **Approve the gates** above, or keep a light OCR gate (for example
   share of alphabetic tokens) from the start.
2. **Period.** The goal is about 1700-1920, the gates allow 1500-1946.
   Recommended: keep 1946 in the corpus and choose the period per run.
3. **Who reads the human sample**, and how many hours it may take.
4. **Order.** Recommended: write the new gates, build one year of
   newspapers and look at it, then the human sample, then the full
   release.
