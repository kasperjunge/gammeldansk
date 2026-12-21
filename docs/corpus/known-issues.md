# Known issues

## In the published dataset

- **Truncated newspaper text.** `6/early` (1850-1877) and `9/older`
  (before 1850) come from KB files that keep only the first text block
  of many segments: 65 % of kb-v1 rows for 1850-1877. kb-v1 also lacks
  whole pages: 3.16 million KB Labs records for 1850-1877 have no kb-v1
  row. The KB Labs export fixes both (not yet in a release).
- **ENO and the KB pre-1850 archive overlap.** The same issues exist in
  both with different OCR. About three quarters of the pre-1850 KB words
  are on issues ENO also has. Different OCR defeats the 5-gram rule, so
  both copies would reach training.
- **Low yield before 1800.** The press lexicon has 19th and 20th century
  spellings, and Fraktur OCR is poor, so under 1 % of words pass.
- **Two dedup rules.** Shards up to v0.10 used the Jaccard-only rule.
  Cross-shard near copies that only the v0.11 coverage clause would
  catch can remain between old shards.
- **Language-screened passages still suppress.** See [dedup.md](dedup.md).

## In the sources

- **KB "restricted" articles** are missing from the public KB Labs
  export. Nothing is lost to them: every kb-v1 row for 1850-1877 has a
  KB Labs record, and so do all 3,870,210 rows of the pre-1850 archive
  (`older09/kb-pre1850.zip`), matched by recordID against the 4,283,990
  records of `sources/kblabs-press-1666-1849/` (checked 22 December 2026).
- **534 unexplained relations.** For 1850-1877, 534 kb-v1 rows are
  neither the full KB Labs text nor its first block, even after
  stripping whitespace or taking several leading blocks.
- **445 KB Labs records** for 1850-1877 have no `fulltext_org`.
- **Malformed kb-v1 CSV quoting.** About 20 % of 1850 rows escape quotes
  as `\"`. The press reader retries them; 5 lines in 1850 stay
  unreadable and are skipped.
- **PDF text depends on PyMuPDF.** The raw corpus PDF parts match only
  with `pymupdf==2.3`, pinned in the `corpus` extra.

## In the port

- `kbrebuild` links each KB Labs record to kb-v1 only. The links to the
  long press files (80, 81) and the pre-1850 archive (77) needed the
  homerepo study register and were not ported.
- Fetchers for assembled originals were not ported. Those originals
  exist only in the bucket.
