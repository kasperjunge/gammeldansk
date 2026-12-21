"""Which pre-1850 KB records to leave out before the press criteria.

ENO (`raw/kb-v1/eno.csv.zst`, shard `6/eno`) and the KB newspaper
archive hold many of the same issues with different OCR. The 5-gram rule
cannot catch that, so the KB copy of an issue ENO has is left out and
ENO is kept. ENO has no KB IDs: an issue is matched by title and date.

- `PAIRS` maps each ENO code to the KB title codes (first word of
  `editionId`) for the same title or its predecessor in the same town.
  From homerepo `quality/raw_press_kb77.py`, extended with the titles
  KB Labs has but the pre-1850 archive lacked. A pairing by date alone
  does not work: daily papers share nearly all dates.
- Monthly series (`MONTHLY`) are matched by year and month, since ENO
  and KB date the same issue differently.
- ENO rows with only a year and month match KB issues by month. An ENO
  code without any parseable month excludes its KB titles whole.

The guards from v0.9 (`releases/v0.9/code/v09_older.py`) stay:

- `SUPPLEMENTS`: Forposten is a supplement to Kiøbenhavnsposten under
  another code, which would get round the reservation by issue.
- `SEPARATE`: the two Danish West Indies titles need their own language
  check.
- `SAMPLED`: every early date in the v0.4 byte samples of the mixed
  1884/1885 files.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

PAIRS = {
    "berlingske": ("berlingsketidende",),
    "adresseavisen": ("adresseavisen1759",),
    "odense": ("fyensstiftstidende",),
    "viborg": ("viborgstiftstidende",),
    "aarhus": ("aarhusstiftstidende",),
    "ribe": ("ribestiftstidende",),
    "aalborg1767": ("aalborgstiftstidende",),
    "aalborg1818": ("aalborgstiftstidende", "aalborgstiftsadresseavis"),
    "aalborg1827": ("aalborgstiftstidende",),
    "maribo": ("lollandfalstersstiftstidende",),
    "thisted": ("thistedamtsavis",),
    "danske_mercurius": ("dendanskemercurius1666",),
    # Titles in KB Labs that the pre-1850 archive does not have.
    "slagelse": ("sjaellandstidendeslagelse",),
    "jp1838": ("jyllandsposten1838",),
    "almuevennen": ("almuevennen1842",),
    "corsaren": ("corsaren1840",),
    "extraordinaire_maanedlige_relationer": ("extraordinairesmaanedligerelationer",),
}
MONTHLY = {"danske_mercurius", "extraordinaire_maanedlige_relationer"}
SUPPLEMENTS = {"forposten1827"}
SEPARATE = {"stcroixavisdvi", "sanctthomaetidendedvi"}
SAMPLED = {"1686-12-01", "1763-08-22", "1767-01-02", "1837-07-13", "1837-07-15",
           "1837-07-17", "1837-07-18", "1837-07-20"}
ENO_HEADER = ["text", "date", "id", "pwa", "newspaper"]


def _full_date(day: str) -> bool:
    return (len(day) == 10 and day[4] == day[7] == "-"
            and day.replace("-", "").isdigit() and not day.endswith("-00"))


def eno_issues(path: Path) -> dict:
    """ENO codes with their issue dates and months. Reads only metadata.

    The code is the part of the row ID before `_<date>_`, as in the
    homerepo study. Rows without a full date count under `undated`.
    """
    import zstandard

    limit = csv.field_size_limit(sys.maxsize)
    dates, months, undated, rows = (defaultdict(set), defaultdict(set),
                                    defaultdict(int), defaultdict(int))
    try:
        with Path(path).open("rb") as f, zstandard.open(f, "rb") as z:
            reader = csv.reader(io.TextIOWrapper(z, encoding="utf-8", newline=""),
                                strict=True)
            if next(reader) != ENO_HEADER:
                raise ValueError("Unexpected ENO columns")
            for _, day, rid, _, _ in reader:
                code, sep, _ = rid.rpartition(f"_{day}_")
                if not sep or not _full_date(day):
                    code = code if sep else rid.split("_")[0]
                    undated[code] += 1
                    if len(day) >= 7 and day[:4].isdigit() and day[5:7].isdigit():
                        months[code].add(day[:7])
                else:
                    dates[code].add(day)
                    months[code].add(day[:7])
                rows[code] += 1
    finally:
        csv.field_size_limit(limit)
    return {code: {"rows": rows[code], "undated": undated[code],
                   "dates": sorted(dates[code]), "months": sorted(months[code])}
            for code in sorted(rows)}


def save(issues: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(issues, sort_keys=True) + "\n")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_bytes())


def eno_keys(issues: dict) -> tuple[set, set, set]:
    """(title, date) and (title, month) keys ENO covers, and whole titles."""
    days, months, whole = set(), set(), set()
    for code, titles in PAIRS.items():
        info = issues.get(code)
        if info is None:
            continue
        for title in titles:
            if not info["months"]:
                whole.add(title)
            days.update((title, d) for d in info["dates"])
            # Undated rows with a month, and monthly series, match by month.
            if code in MONTHLY or info["undated"]:
                undated_months = info["months"] if code in MONTHLY else {
                    m for m in info["months"]
                    if not any(d.startswith(m) for d in info["dates"])}
                months.update((title, m) for m in undated_months)
    return days, months, whole


def older_skip(issues: dict) -> Callable[[dict], str | None]:
    """A reason to leave a pre-1850 KB Labs record out, or None."""
    days, months, whole = eno_keys(issues)

    def skip(doc: dict) -> str | None:
        parts = (doc.get("editionId") or "").split()
        title = parts[0] if parts else ""
        day = parts[1] if len(parts) > 1 else ""
        if title in SUPPLEMENTS:
            return "supplement"
        if title in SEPARATE:
            return "separate_title"
        if day in SAMPLED:
            return "sampled"
        if (title in whole or (title, day) in days or (title, day[:7]) in months):
            return "eno"
        return None

    return skip
