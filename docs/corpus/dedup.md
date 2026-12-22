# Dedup

## The rule

- Text is case-folded. Tokens are runs of ASCII digits, a-z and Latin
  letters U+00C0 to U+017F (not × or ÷). Every run of five tokens is one
  64-bit gram, and a passage is its set of distinct grams.
- Two passages with `n` and `m` grams, `c` shared, match when:
  - v0.6 rule: Jaccard at least 4/5 (`5c >= 4(n + m - c)`);
  - v0.11 rule, current: the v0.6 rule, or at least 16 shared grams
    that cover half the smaller set. This also catches a quotation of
    a passage inside a longer one.
- Rows are compared in release order. A candidate is removed when it
  matches an earlier survivor; the earliest such survivor is recorded
  as `matched_id`. Published shards are references and always survive.
  Held rows neither match nor suppress.
- The reason is `exact` when the text hashes are equal, else `near`.

Why: newspapers reprint each other and the same text sits in several
sources (kb-v1, ENO, the long press files). Near copies would let a few
texts dominate and leak between splits.

## Code

- `dedup/grams.py`: the rule in Python. The reference, used in tests
  and for small batches.
- `dedup/native/`: `posting_index` (immutable posting blocks per
  reference shard) and `query_index` (candidates against the blocks,
  then against each other), with the gram extractor in `grams.hpp`.
  Compiled on first use (C++17). A test checks that both give identical
  decisions.
- `release.decide` runs one stage at a time. After each stage, its
  survivors are indexed as a reference for the next. This gives the same
  decisions as one pass with memory bounded by one stage.

## Quirks kept for reproducibility

- Up to v0.14 the language screen was applied after dedup. A passage it
  removed was still a survivor for dedup and can suppress a later copy.
- Shards up to v0.10 were deduped with the v0.6 rule, later ones with
  the v0.11 rule.
- The reference order is the release order. A later superset of an
  earlier passage is the one removed. So a full-text layer must not be
  deduped against the truncated layer it replaces (see
  [next-revision.md](next-revision.md)).
