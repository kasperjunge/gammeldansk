# Filters

Three layers decide what reaches training. Only the first two are corpus
code. All are rule-based; no learned quality filter is in use.

## 1. Press criteria (`filters/press.py`)

Used for every newspaper shard (`6/press`, `6/early`, `8/press`,
`9/older`) and ported unchanged, so the same input gives the same
passages. Per KB segment:

- The date must parse, fall in the file's year and match the issue name.
- Issues whose `sha256("v0.6:press:" + issue)` starts with a byte below
  13 (about 5 %) are reserved and left out.
- The record must be a page segment with a numeric page, and have at
  least 50 words.

Each segment is cut into passages of 90 to 150 words, preferring a
sentence end, with a tail of at least 50. A passage is rejected for the
first failing check:

- `coverage`: under 76 % of tokens in the lexicon;
- `local_coverage`: a 25-word window with under 13 known tokens;
- `language`: Danish function words under 15 % or fewer than 6 distinct;
- `symbols`: over 8 % non-alphabetic tokens;
- `case`: over 2 % mixed-case words (an OCR artefact);
- `repetition`: under 45 % distinct tokens;
- `marker`: a URL, odd glyph or a year after 1946.

The lexicon is the word forms of 19 Archive for Danish Literature
volumes chosen in v0.4, lower case and capitalised. It never learns
from OCR. Why: the OCR is noisy and the corpus is large, so a strict,
explainable rule that keeps a clean minority beats a permissive one.
`coverage` removes most words (about 70 % in 1850). Before 1800 the
yield is under 1 %, since the lexicon has modern spellings and the
Fraktur OCR is poor.

## 2. Language screen (`filters/language.py`)

`reason(text)` from v0.6, applied to every release from v0.6 to v0.14:

- `modern`: a year after 1946, ISBN or ISSN, a URL, kb.dk or a
  digitisation notice;
- `mixed_<lang>`: three distinct marker words of English, German,
  French, Latin or Swedish within 12 words.

Flagged passages go to `removed.parquet`. Why: foreign quotations and
modern notes are short and common in otherwise good passages, so they
are cheap to find and costly to train on.

## 3. Training row gate (`data/catalog.py`, not corpus code)

Applied when streaming, for both tokenizer and model: years 1500 to 1946
for `year` and `edition_year`, a junk regex (replacement characters, 100
non-space characters, 10 repeated characters, 7 isolated letters), at
least 12 words and a type/token ratio of at least 0.2. The split
(train, val, test) is by `work_id` hash, so the same issue always gets
the same split. The test split is sealed.

## Not in use

- filter25 (GPT-labelled KEEP/CLEAN/PARTIAL/REMOVE) and the five-model
  quality ensemble: research only, nothing reads their output.
- The per-source cleaners in `releases/v0.7` to `v0.14` (books, prose,
  biography, chamber): they built frozen shards and stay in homerepo.
