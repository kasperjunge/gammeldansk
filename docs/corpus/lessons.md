# Lessons from the data work

What two years of corpus and quality studies in homerepo taught us,
kept short. The studies themselves stay in the homerepo history.

## Sources

- **KB newspaper files are truncated.** The 2017 LOAR files for
  1850-1877 and the pre-1850 archive (file 77) keep only the first text
  block of many segments, often just the headline. 65 % of kb-v1 rows
  for 1850-1877 are cut, and 3.16 M articles have no kb-v1 row at all.
  The KB Labs export has the full text (2.27 B words against 0.68 B).
  Check any KB layer for this before trusting it.
- **ENO and KB before 1850 overlap.** About three quarters of the
  pre-1850 KB words are on issues ENO also has, with different OCR.
  5-gram dedup does not catch this, so it must be handled by issue.
- **Restricted KB articles** are missing from the public KB Labs export.
  Nothing is lost for 1850-1877 or before 1850 (checked 22 December
  2026, [known-issues.md](known-issues.md)).
- **Parliament text breaks on columns.** Interleaved columns were the
  largest single cause of unreadable Rigsdag text. Re-extraction with
  position layers fixed most of it: 92 of 165 checked pages already had
  such a layer in the raw corpus. In 85 of 88 earlier Rigsdag removals,
  readers found usable text once the page was re-extracted.
- **Fix extraction before filtering.** Most "bad text" we found was an
  extraction problem (truncation, column order, page layers), not bad
  source text. A filter on top of a broken extraction throws away
  readable text.

## Filtering

- **A dictionary coverage filter does not fit this period.** The press
  lexicon (19 ADL volumes) keeps 12 to 14 % of newspaper words for
  1850-1877, 9 % for 1849 and under 1 % before 1800. Historical
  spelling and Fraktur OCR look like noise to it.
- **Cheap rules for modern text work.** Years after 1946, ISBN, URLs and
  digitisation notices are easy to find and clearly not period text.
- **Removal needs a counter-argument.** Before removing a passage, try to
  find the best usable part. Shortness alone is never a reason. Historical
  spelling, adverts and period opinions are the point of the corpus.
- **Never guess corrections.** Names, numbers, dates and historical forms
  must not be "fixed" without the original.
- **Tables and short newspaper notices are the hard cases.** Readers
  disagreed most on them. Tables need their column headers to mean
  anything.

## Labelling

- **Model annotators of one family agree without being right.** filter25
  (28,927 labels), the boundary set and eval500 were all read by models
  of the same family. Agreement measured consistency, not correctness.
  We have no human quality labels apart from 70 calibration decisions.
- **Labels inherit extraction bugs.** 13,466 filter25 examples came from
  the truncated KB files, so "fragment" often meant "truncated by KB".
- **A complex protocol does not buy agreement.** 17 codes, word-span
  evidence and eight protocol versions did not settle the hard cases. On
  short notices, two readers chose the same action on 2 of 12 posts.
- **Classifier scores did not transfer.** The quality ensemble reached
  0.94 average precision for REMOVE on a test set chosen for high
  agreement. Holding out one newspaper year dropped precision at the
  same threshold to 85 %.

## Dedup and splits

- **Newspapers reprint each other.** Near-copy dedup is necessary, and
  quotations need a coverage rule, not only Jaccard (the v0.11 rule).
- **Dedup order matters.** The earlier passage survives. A full-text
  layer must not be deduped against the truncated layer it replaces.
- **Split by work, not by row.** `work_id` hashing keeps an issue or a
  book in one split, so near copies don't leak into the test split.

## Engineering

- kb-v1 CSV escapes quotes as `\"` in about 20 % of 1850 rows. Retry
  with that escape.
- PDF text depends on the PyMuPDF version. Pin it.
- Keep originals immutable and content-addressed (bucket keys by SHA-256),
  with a catalog and a manifest per step. This made every port check
  possible.
- Fetch large exports one month per request with a receipt (URL, hit
  count, SHA-256). Every KB Labs month matched its hit count.
