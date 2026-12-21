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

## Unchanged

- v0.14 at `879989f` stays pinned until a config pins a new revision.
- The v0.14 test rows stay sealed.
