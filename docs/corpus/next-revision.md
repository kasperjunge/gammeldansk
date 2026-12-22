# Dataset revision v0.15

Published 22 December 2026 at revision `0ffde66b30c32aea0feb7954ad570849aa52387a` of
`Juunge/gammeldansk-development` (`releases/v0.15/`). Built without
filters ([minimal-filtering.md](minimal-filtering.md)). Runs keep v0.14
(`879989f`) until a config pins v0.15 (`catalog = "v015"`).

## What changed

- `15/early` (1850-1877) replaces `6/early`, and `15/older` (before 1850)
  replaces `9/older`. Both come from the full KB Labs text, not the
  truncated kb-v1 and pre-1850 archive files. Every other shard is as in
  v0.14 and still carries its old filters (see
  [known-issues.md](known-issues.md)).
- No press criteria, lexicon or language screen. Each dated, unreserved
  KB segment of 20 words or more is cut into passages of 90 to 150 words.
  Passages without a 5-gram (6 in all) stay out, since dedup cannot
  check them.
- ENO first: a pre-1850 KB record is left out when ENO has the same
  issue (title pair and date, or month for monthly series and rows
  dated by month). Code: `dedup/overlap.py`. Also left out, as in v0.9:
  the Forposten supplement and the eight dates in the v0.4 byte samples.
- Reserved issues stay out (same salt as v0.6).
- Dedup with the v0.11 rule against the 29 v0.14 training shards
  (without `6/early` and `9/older`), then 39 stages in chronological
  order. The ledger is `releases/v0.15/removed.parquet`.
- The catalog entry `v015` in `data/catalog.py` has no row gate. `v014`
  keeps its gate so earlier runs reproduce.

## Counts

| Shard | Rows | Words | Removed by dedup |
|---|---:|---:|---:|
| `15/early` | 19,356,874 | 2,128,432,266 | 548,246 rows (240,058 exact) |
| `15/older` | 3,803,011 | 441,867,351 | 29,594 rows (557 exact) |
| `6/early` (v0.14) | 794,429 | 104 M | |
| `9/older` (v0.14) | 45,974 | 5.9 M | |

- 1850-1877: 2.30 B raw words, 116 M on reserved issues.
- 1666-1849: 937 M raw words, 461 M on issues ENO has, 25 M reserved.
  Almost nothing before 1760 is outside ENO, so `15/older` starts in 1765.

Estimated tokens with the pinned tokenizer (`d548e5a`), from a sample of
train rows. v0.15 has no row gate; v0.14 is shown with its gate.

| Genre | v0.14 words | v0.14 tokens | v0.15 words | v0.15 tokens | v0.15 train tokens |
|---|---:|---:|---:|---:|---:|
| newspapers | 703 M | 988 M | 3,164 M | 5,485 M | 5,290 M |
| books | 98 M | 127 M | 98 M | 127 M | 124 M |
| nonfiction | 23 M | 35 M | 23 M | 35 M | 33 M |
| debates | 14 M | 17 M | 14 M | 17 M | 16 M |
| misc | 8 M | 12 M | 8 M | 12 M | 10 M |
| total | 847 M | 1,178 M | 3,308 M | 5,675 M | 5,474 M |

Unfiltered OCR costs 1.73 tokens per word against 1.41 for the filtered
v0.14 newspapers.

## Checks

- Splits: all 114,428 `6/early` and 8,363 `9/older` work IDs are in the
  new shards, and all 2,532 of their test issues are still test. The
  sealed test set stays the v0.14 test rows at `879989f`.
- Eight random rows re-read from the bucket give the same text hash.
- Every pre-1850 archive record has a KB Labs record (no restricted
  articles lost).
- Logs hold counts only.

## How it was built

The build ran `gd corpus filter kblabs --unfiltered`, since renamed
`gd corpus stage` with the same output rows.

```sh
gd corpus eno --out eno.json
gd corpus stage --from-store sources/kblabs-press-1850-1877 \
  --years 1850 --source early --out stages/early-1850       # one per year
gd corpus stage --older eno.json \
  --from-store sources/kblabs-press-1666-1849 --years 1760-1769 \
  --source older --out stages/older-1760                     # by decade
gd corpus dedup --reference <29 shards> --stage <older..., early...> \
  --out release --delete-stages
gd corpus publish release --path-in-repo releases/v0.15 --message "..."
```

About 3.5 hours on the Mac mini, mostly dedup. Peak scratch was about
26 GB: posting indexes take 7.8 bytes per word.
