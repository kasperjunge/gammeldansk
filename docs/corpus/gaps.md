# Gaps and candidate sources

What the corpus lacks, and where more text could come from. Noted
22 December 2026. Nothing here is fetched or checked yet. Sizes are
the publishers' figures; Dynaword figures are Llama 3 tokens, not words.

## What we lack

- **Genre balance.** Newspapers are about 96 % of v0.15 words. Books,
  debates, letters and nonfiction are small, and poetry, drama,
  sermons and law are almost absent.
- **Newspapers after 1885.** KB releases newspapers only when they are
  over 140 years old, including for research. The limit moves one year
  a year. 1886-1920 is closed for now.
- **Full text for 1878-1885.** `6/press` and `8/press` come from the
  kb-v1 files. The KB Labs layer for 1850-1877 showed those files are
  often truncated. 1878-1885 is not checked yet.
- **Before 1760.** Almost all of it is ENO. Books, letters and law from
  the early 1700s are thin.
- **Books 1881-1920.** DOD stops at 1880 and Danish-PD at 1884. ADL,
  MeMo and Gutenberg cover only a part of the later period.
- **Rigsdag 1849-1904.** Parliament text starts with the 1905-06
  session.

## Candidate sources

| Source | What | Years | Size | Terms | Fills |
|---|---|---|---:|---|---|
| KB Labs export (`gd corpus kblabs`) | Full text of KB newspapers | 1878-1885 | Unknown; 1850-1877 gave 3x kb-v1 | PDM 1.0 / CC0 | Truncated press |
| [Folketingets dokumenter](https://sprogteknologi.dk/dataset/folketingets-dokumenter-traeningsdata) (Rigsarkivet 14004, also in Dynaword) | Rigsdag and Folketing records | 1848/49-2026 | 2.81B tokens in all; 1,442 Dynaword rows end by 1946 | CC BY 4.0 | Rigsdag 1849-1904. Names are pseudonymised, also in old volumes |
| [NCC books](https://huggingface.co/datasets/NbAiLab/NCC), Danish part in Dynaword `ncc_books` | OCR books in Danish from the National Library of Norway | Mostly 1800s | 532M tokens | CC0 | Books 1800-1920 |
| NCC parliament, Dynaword `ncc_parliament` | Storting proceedings written in Danish | Before about 1907 | 339M tokens | NLOD 2.0 | Debates |
| [Chronicling America](https://www.loc.gov/collections/chronicling-america/about-this-collection/) | Danish-American newspapers, for example *Den Danske Pioneer* and *Danskeren* | About 1870-1922 | Unknown | Public domain | Newspapers after 1885 |
| Internet Archive | Danish texts; `science11/catalog.json` stopped at 1883 | 1884-1929 | Unknown | Public domain in the US; check Danish rights per work | Books 1881-1920 |
| [Kalliope](https://kalliope.org/en/about/kalliope), Dynaword `kalliope` | Older Danish poetry | 1500s-1900s | 14M tokens | Public domain | Poetry |
| [Søren Kierkegaards Skrifter](https://sprogteknologi.dk/dataset/soren-kierkegaards-skrifter-traeningsdata) | Works, journals and letters from the modern edition | 1829-1855 | 3.9M words | CC0 | Philosophy |
| [Grundtvigs Værker](https://sprogteknologi.dk/dataset/grundtvigs-vaerker) | Collected works, TEI | 1783-1872 | 10.5M tokens | Conflicting: CC BY-NC 4.0 on sprogteknologi.dk, CC0 in Dynaword | Theology, hymns |
| [Danish Wikisource](https://dumps.wikimedia.org/dawikisource/latest/) | Proofread transcriptions, for example laws | Various | 6M tokens | CC BY-SA 4.0 | Law, clean text |
| [DiEm HTR](https://huggingface.co/datasets/RA-Data-Science/DiEm_HTR) | Church book transcriptions with images | 1600s-1814 | 383K words | CC BY 4.0 | Before 1760; HTR error test |
| [Georg Brandes, *Hovedstrømninger*](https://sprogteknologi.dk/dataset/georg-brandes-hovedstromninger-i-det-19-aarhundredes-litteratur-1872-1890) | Literary criticism | 1872-1890 | Small | CC BY-NC-SA 4.0 | Criticism; non-commercial only |
| [tidsskrift.dk](https://tidsskrift.dk/index/om_tidsskriftdk) | KB journal portal; some older volumes are digitised | Unknown | Unknown | Per journal | Nonfiction |
| ENO, newer release | v1.0 from August 2025; ours is revision `d719223` | 1660s-1849 | | CC BY-SA 4.0 | Check which is newer |

## Decisions needed

- **Danish written in Norway.** Until about 1907 Norway wrote Danish.
  NCC adds much text, with Norwegian subjects, words and names. A
  separate genre lane would keep its share under control.
- **Non-commercial licences.** Grundtvig and Brandes may be
  non-commercial only. Decide whether the model and dataset can carry
  that.
- **Pseudonymised names.** Folketingets dokumenter replaces personal
  names. Prefer the original scans or another text layer where they
  exist.
