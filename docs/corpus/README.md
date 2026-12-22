# Corpus

The corpus pipeline builds the private dataset that training streams
from (`Juunge/gammeldansk-development`, pinned revision in
`src/gammeldansk/corpus/pins.json`). It was ported from
`homerepo/projects/gammeldansk` in December 2026.

```
fetch sources → raw corpus → filters → dedup → publish dataset revision
```

- [sources.md](sources.md): what is in the bucket and where it came from.
- [filters.md](filters.md): the press criteria and the language screen, and why.
- [dedup.md](dedup.md): the 5-gram near-copy rule.
- [known-issues.md](known-issues.md): what is wrong or unresolved in the data.
- [next-revision.md](next-revision.md): dataset revision v0.15: what changed, counts, checks.
- [lessons.md](lessons.md): what the corpus and quality studies taught us.
- [minimal-filtering.md](minimal-filtering.md): the decision to drop all filters.

## Where things live

- **Bucket** `Juunge/gammeldansk-raw` (private): originals and derived
  layers, keyed `raw/<group>/<sha256>/<name>`.
- **Catalog** `catalog/<sha256>/catalog.json` in the bucket: maps paths
  such as `raw/kb-v1/adl.zip` to size, SHA-256 and a bucket key, or to
  the dataset repo. The pin is in `pins.json`. Adding files chains a new
  catalog. Never delete old catalogs or objects.
- **Dataset** `Juunge/gammeldansk-development` (private):
  `raw-corpus/` (720 Parquet parts and `manifest.json`) and
  `releases/v0.N/` (release shards, `removed.parquet`, `manifest.json`).
  Training reads `releases/v0.N/<source>.parquet` at a pinned revision.
- Private text never goes into Git or public repos.

## Package

`src/gammeldansk/corpus/`:

- `store.py`, `store_hf.py`: the catalog-pinned bucket (list, fetch,
  verify, add). Replaces `cloud_data.py` and `bucket_add.py`.
- `manifest.py`: every step writes `manifest.json` with inputs and
  outputs by size and SHA-256.
- `sources/`: `kblabs.py` (KB Labs month export), `registry.json` and
  `registry.py` (publisher URL and kind of each original).
- `build/`: `raw.py` with `members.py` and `tabular.py` (the raw corpus),
  `kbrebuild.py` (the full-text newspaper layer).
- `filters/`: `press.py`, `language.py`, `stage.py` (release columns).
- `dedup/`: `grams.py` (Python reference), `native/` (C++ indexes).
- `release.py`, `publish.py`, `reproduce.py`, `cli.py`.

## Commands

```sh
uv run gd corpus store list raw/kb-v1          # catalog entries
uv run gd corpus store fetch raw/kb-v1/adl.zip --root data
uv run gd corpus raw build raw/kb-v1/letters.zip --out data/raw-corpus
uv run gd corpus kblabs plan --dir D --years 1850-1877
uv run gd corpus kblabs fetch --dir D          # resumable
uv run gd corpus rebuild --dir D --years 1850 --out O --kbv1
uv run gd corpus filter kb-csv --year 1850 --source early --out stages/1850
uv run gd corpus eno --out eno.json            # ENO issue dates, for --older
uv run gd corpus filter kblabs --unfiltered --from-store PREFIX --years A-B \
  --source early --out stages/early-A          # v0.15: no filters
uv run gd corpus dedup --reference ref1.parquet ... --stage stages/* --out rel \
  --delete-stages                              # stream; delete stages once written
uv run gd corpus publish rel --path-in-repo releases/v0.15 --message "..."
uv run gd corpus reproduce                     # about one minute
```

Scratch goes to a temporary folder (or `--work`) and is deleted.
`store materialized` deletes fetched copies after use unless they changed.

## Reproduction check

`gd corpus reproduce` (21 December 2026, 55 s, scratch deleted) compares
the port with the published revision `879989f`. All passed:

| Check | Result |
|---|---|
| Raw corpus: kb-v1 1850 CSV, letters ZIP (TEI), Gutenberg text, PDF | 4 of 4 parts equal in rows, characters and content hash; manifest entries equal |
| `6/early` for 1850: press criteria, language screen, v0.6 rule | 11,464 of 11,464 published rows equal (ID, text hash, work ID, locator); 12 removed rows equal `removed.parquet` (5 `mixed_en`, 5 `mixed_de`, 2 `mixed_fr`) |
| KB Labs layer, 1850-01 | 11,982 records; all 24 record columns and every kb-v1 relation equal |
| Dedup: `14/biography`, `14/prose`, `14/chamber` through the C++ tools, v0.11 rule | 30,069 rows, none suppressed, as expected for survivors |

## Left behind in homerepo

- The one-off studies: almost all of `quality/` (`rig_*`, `raw_press_*`
  investigations, filter25 and the classifier ensemble), `analysis/`,
  `reports/`. Their conclusions are in these docs.
- `releases/v0.*` code: frozen, reproducible from the bucket and the
  homerepo history. Per-source cleaners for books, prose, debates and so
  on stay there. Only the shared rules (press criteria, language screen,
  near-copy rule, release columns) were ported.
- The one-off fetchers for assembled originals (debates, parliament,
  statistics, encyclopedia and others). The bucket copy is the only copy;
  `registry.json` names the publisher.
- The flat-copy `.work` mechanism and the per-script PEP 723 lockfiles.
