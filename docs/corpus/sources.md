# Sources

## Originals

The catalog (`45ae893c...`, 6,315 entries) lists:

| Prefix | Files | Size | What |
|---|---:|---:|---|
| `raw/` | 1,356 | 18.9 GB | Originals in 22 groups (1,268 are small DST statistics files) |
| `raw-corpus/` | 721 | 16.2 GB | The raw corpus, in the dataset repo |
| `releases/` | 71 | | Release shards v0.1 to v0.14, in the dataset repo |
| `sources/kblabs-press-1850-1877/` | 673 | 5.9 GB | KB Labs export, 336 months, 11,752,379 records, 2.30 billion words |
| `sources/kblabs-press-1666-1849/` | 3,155 | 2.6 GB | KB Labs export, 1,577 months, 4,283,990 records, 0.94 billion words |
| `reconstruction/raatal/aviser/kbrebuild/` | 339 | 7.2 GB | The 1850-1877 export as Parquet (`kbrebuild`) |

`sources/registry.json` records each of the 88 non-statistics originals
under `raw/` with its publisher URL and kind:

- `direct` (20): the URL serves the exact bytes, for example the LOAR
  ZIP files (`adl.zip`, `dod.zip`, `letters.zip`) and Project Gutenberg
  texts. `gd corpus fetch get` checks the SHA-256.
- `recompressed` (37): the URL serves a CSV that was stored
  zstd-compressed (kb-v1 newspapers 1850-1885, ENO). A refetch gives the
  same content under a new SHA-256.
- `assembled` (31): built by a one-off homerepo script from many
  requests (Rigsdag and Landsting sessions, Salmonsen, BHL journals,
  statistics reports, the pre-1850 archive). Only the bucket has them.

## KB Labs newspaper export

The kb-v1 newspaper files for 1850-1877 and the pre-1850 archive
(`older09/kb-pre1850.zip`) keep only the first text block of many
segments. The cut is already in KB's 2017 LOAR files. The full text
comes from the KB Labs `export/fields` API, fetched one month per
request (`gd corpus kblabs`). Each month file has a receipt with the
URL, hit count, record count and SHA-256 of both streams. Every month
matched its hit count.

For 1850-1877, each of the 8,594,212 kb-v1 rows has exactly one KB Labs
record. 65 % of them are cut to the first block. 3,158,167 records have
no kb-v1 row at all, almost all on pages kb-v1 lacks. KB Labs has 2.27
billion words for the period against 0.68 billion in kb-v1.

## Release shards

Training reads 31 shards from `releases/v0.N/`. The newspaper genre is
`6/eno`, `8/press`, `6/press`, `6/early`, `9/older`, `10/briefs`,
`10/sections`.

| Shard | Source | Years | Passages | Words |
|---|---|---|---:|---:|
| `6/eno` | ENO (Heinsen), via `kb-v1/eno.csv.zst` | 1666-1849 | 2,186,745 | 296 M |
| `6/press` | kb-v1 newspapers | 1878-1881 | 993,720 | 131 M |
| `6/early` | kb-v1 newspapers, first blocks only | 1850-1877 | 794,429 | 104 M |
| `8/press` | kb-v1 and press08 newspapers | 1882-1885 | 1,226,171 | 162 M |
| `9/older` | `older09/kb-pre1850.zip`, first blocks only | 1666-1849 | 45,974 | 5.9 M |

v0.14 in total: 7,727,708 passages, 934,934,243 words.
