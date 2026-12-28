# Sources

This inventory covers the full archive, including material through 1946.
Only texts from 1700 through 1899 are eligible for v1 training.

## Originals

The catalog (`5396848a...`, 6,318 entries) lists:

| Prefix | Files | Size | What |
|---|---:|---:|---|
| `raw/` | 1,359 | 19.9 GB | Originals in 23 groups (1,268 are small DST statistics files) |
| `raw-corpus/` | 721 | 16.2 GB | The raw corpus, in the dataset repo |
| `releases/` | | | Release shards v0.1 to v0.16, in the dataset repo |
| `sources/kblabs-press-1850-1877/` | 673 | 5.9 GB | KB Labs export, 336 months, 11,752,379 records, 2.30 billion words |
| `sources/kblabs-press-1666-1849/` | 3,155 | 2.6 GB | KB Labs export, 1,577 months, 4,283,990 records, 0.94 billion words |
| `reconstruction/raatal/aviser/kbrebuild/` | 339 | 7.2 GB | The 1850-1877 export as Parquet (`kbrebuild`) |

`sources/registry.json` records each of the 91 non-statistics originals
under `raw/` with its publisher URL and kind:

- `direct` (22): the URL serves the exact bytes, for example the LOAR
  ZIP files (`adl.zip`, `dod.zip`, `letters.zip`) and Project Gutenberg
  texts. `gd corpus fetch get` checks the SHA-256.
- `recompressed` (37): the URL serves a CSV that was stored
  zstd-compressed (kb-v1 newspapers 1850-1885, ENO). A refetch gives the
  same content under a new SHA-256.
- `assembled` (32): built by a one-off homerepo script from many
  requests (Rigsdag and Landsting sessions, Salmonsen, BHL journals,
  statistics reports, the pre-1850 archive). Only the bucket has them.

## What each original is

Groups under `raw/`, from the bucket catalog and the homerepo source
notes (`docs/sources/` and the release reports there). Terms are as
recorded when fetched. Each work still needs its own rights check
before public release.

| Group and file | What | Years | Publisher | Terms |
|---|---|---|---|---|
| `kb-v1/newspapers-1850..1883`, `press08/newspapers-1884, 1885` | KB newspaper OCR, one CSV per year. Up to 1877 many segments keep only their first block | 1850-1885 | KB, [LOAR](https://loar.kb.dk/handle/1902/283) | PDM 1.0 to 1877, CC0 after |
| `older09/kb-pre1850.zip` | KB newspaper OCR before 1850 (file 77), also cut to first blocks | 1666-1849 | KB, [LOAR](https://loar.kb.dk/handle/1902/157) | PDM 1.0 |
| `kb-v1/eno.csv.zst` | Enevældens Nyheder Online: Danish and Norwegian newspapers, re-OCR'd in Transkribus | 1660s-1849 | Heinsen and Bøgeskov, Aalborg University | CC BY-SA 4.0 |
| `kb-v1/adl.zip` | Arkiv for Dansk Litteratur, TEI, 35 authors | 1851-1945 | KB and DSL | PDM 1.0 |
| `kb-v1/letters.zip` | Danmarks Breve: 13,516 letters from printed editions | 1500s-1900s | KB | PDM 1.0 |
| `kb-v1/tfs.zip` | Trykkefrihedens Skrifter: pamphlets, page text with hyphens joined | 1770-1773 | KB, [LOAR](https://loar.kb.dk/handle/1902/7792) | PDM 1.0 |
| `kb-v1/dod.zip` | Danske bøger On Demand (`DOD_OCR_korpus_20220107.zip`): 19,030 OCR books with MARC records | 1514-1880 | KB, [LOAR](https://loar.kb.dk/handle/1902/7801) | CC0 |
| `kb-v1/memo.zip` | MeMo 1.1: 858 novels, original spelling | 1870-1899 | University of Copenhagen | CC BY 4.0 |
| `kb-v1/historical-danish-handwriting.parquet` | Proofread transcriptions of town and parish council minutes, 11,292 pages | 1841-1939 | Aarhus City Archives and others, via Dynaword | CC BY 4.0 |
| `kb-v1/parliament-1945-46.parquet` | Folketingets dokumenter for session 1945-46. Personal names are pseudonymised | 1945-46 | Rigsarkivet delivery 14004, via Dynaword | CC BY 4.0 |
| `kb-v1/debates-*`, `debates07/`, `debates08/` | Rigsdagstidende, Folketinget's proceedings, page text from the e-book reader | 1905-06 to 1945-46, some sessions | Folketingstidende | Free copying of public documents |
| `parliament11/`, `parliament12/` | Rigsdag sessions, re-extracted with position layers | 1930s-1940s | Folketingstidende | As above |
| `chamber14/sessions.zip.zst` | Landstinget's proceedings, seven sessions | 1930-1946 | Folketingstidende | As above |
| `chamber-audit14/scans.zip` | 27 page scans for the OCR audit of `chamber14`. Images only, left out of the raw corpus | 1930-1946 | Folketingstidende | As above |
| `books/pelle-1..4.txt` | Nexø, *Pelle Erobreren*, four volumes | 1906-1910 | Project Gutenberg | Gutenberg license |
| `books/jensen.parquet`, `prose14/jensen.zip` | Johannes V. Jensen: 7 editions from Dynaword, 28 volumes from CLARIN-DK | Up to 1946 | Johannes V. Jensen Centre, Aarhus University | CC BY-SA 4.0 |
| `books/windmill-1900.pdf` | Poul la Cour, *Forsøgsmøllen* | 1900 | DTU Library, Teknisk Kulturarv | Author died 1908 |
| `books/automobiles-review.pdf` | Alfred Nervø, *100 Vink og Raad for Automobilister*. Edition year unconfirmed | About 1920 | DTU Library, Teknisk Kulturarv | Author died 1921 |
| `gutenberg07/` | Nine Danish Project Gutenberg texts | Various | Project Gutenberg | Gutenberg license |
| `science11/danese_pd_*.parquet` | PleIAs Danish-PD, first two of three files | Before 1884 | PleIAs | Model training allowed by PleIAs |
| `science11/catalog.json` | Internet Archive search for Danish texts, used to check Danish-PD | 1666-1883 | Internet Archive | |
| `technical13/books.zip` | Danish technical books | 1900-1946 | Internet Archive | Per item |
| `journals07/`, `journals08/`, `journals13/` | Danish natural history journals | 1800s-1946 | Biodiversity Heritage Library | Per item |
| `encyclopedia13/salmonsen.zip.zst` | *Salmonsens Konversationsleksikon*, 2nd edition | 1915-1930 | Project Runeberg | Some contributors still protected |
| `biography14/bricka.zip` | Bricka, *Dansk biografisk Lexikon* | 1887-1905 | Slægtsforskernes Bibliotek | |
| `statistics13/reports.zip` | Statistics Denmark, *Statistiske Efterretninger* | 1909-1946 | Statistics Denmark | Reuse with attribution |
| `statistics/` (634 PDF, 634 JSON) | Statistics Denmark, *Statistiske Meddelelser*, one metadata JSON per PDF | 1900-1946 | Statistics Denmark | Reuse with attribution |
| `ncc16/ncc_books.parquet`, `ncc16/nbcatalog.jsonl` | NCC books via Dynaword (4,902 OCR books, mostly Norwegian), and one NB catalog record per book. `16/ncc` keeps the 685 printed in Denmark and catalogued as Danish ([v016.md](v016.md)) | 1810s-2020s | Nasjonalbiblioteket, via [Dynaword](https://huggingface.co/datasets/danish-foundation-models/danish-dynaword) | CC0 1.0 |
| `laws14/eli.zip` | Lovtidende A XML from Retsinformation. 260 of 264 files hold only metadata; left out of v0.14 | 1930-1946 | Civilstyrelsen | Reuse allowed |

New sources and the gaps they would fill: [gaps.md](gaps.md).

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

Training reads the shards of a catalog entry in `data/catalog.py`
from `releases/v0.N/`: 31 for `v014` and `v015`, 32 for `v016`. In
`v015` and `v016` the newspaper genre is `6/eno`, `8/press`, `6/press`,
`15/early`, `15/older`, `10/briefs`, `10/sections`.

| Shard | Source | Years | Passages | Words |
|---|---|---|---:|---:|
| `6/eno` | ENO (Heinsen), via `kb-v1/eno.csv.zst` | 1666-1849 | 2,186,745 | 296 M |
| `6/press` | kb-v1 newspapers | 1878-1881 | 993,720 | 131 M |
| `8/press` | kb-v1 and press08 newspapers | 1882-1885 | 1,226,171 | 162 M |
| `15/early` | KB Labs full text | 1850-1877 | 19,356,874 | 2,128 M |
| `15/older` | KB Labs full text, issues ENO lacks | 1765-1849 | 3,803,011 | 442 M |

`15/early` and `15/older` replaced `6/early` and `9/older` (kb-v1 first
blocks only) in v0.15 ([v015.md](v015.md)). v0.16 adds `16/ncc` to the
books ([v016.md](v016.md)). v0.14 in total: 7,727,708 passages,
934,934,243 words.
