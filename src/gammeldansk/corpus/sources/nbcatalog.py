"""Nasjonalbiblioteket catalog records for NCC books, and the Danish rule.

NCC books (Dynaword `ncc_books`) are Danish by fastText, which cannot
tell Danish from the Danish written in Norway before about 1907. The NB
catalog gives each book a place of publication and a catalogued language.

- `lookup` fetches one record per book ID into a resumable JSON Lines
  file (`gd corpus ncc meta`). The result is an assembled original.
- `danish` is the selection rule: printed in Denmark and catalogued as
  Danish. Place alone would keep Ibsen and Bjørnson (Gyldendal,
  Copenhagen); language alone would keep Norwegian law books.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

API = "https://api.nb.no/catalog/v1/items?q="
AGENT = {"User-Agent": "gammeldansk-research-fetch/1.0"}
PART = re.compile(r"_part\d+$")
DK = re.compile(
    r"K[ij]?[øöo]benhavn|København|Kbh|Odense|Aarhus|Århus|Rønne|Rudkjøbing|"
    r"Kolding|Danmark|Aalborg|Randers|Viborg|Ribe|Horsens|Vejle|Fredericia|"
    r"Haderslev|Helsingør|Roskilde|Slagelse|Svendborg|Nyk[jø]+bing|Sorø|"
    r"Gyldendalske", re.I)
NO = re.compile(
    r"Kristiania|Christiania|Kristiana|^Kra?$|^Chra?$|Oslo|Bergen|Tr[oh]+nd|Thjem|"
    r"Stavanger|Norge|Drammen|Skien|Høvik|Hamar|Horten|Arendal|Kristian|Christian|"
    r"Porsgrun|Tromsø|Moss|Mandal|Laurvik|Tønsberg|Sandefjord|Molde|Aalesund|"
    r"Gjøvik|Volda|Volden|Elverum|Fredrikshald|Risør|Kongsberg|Steinkjær|Asker|"
    r"Brevi[gk]|Farsund|Tvedestrand|Eegseth|Fagerstrand|Hardanger|Kvitseid|"
    r"Svorkmo|Rykkinn|Modum|Holmestrand|Norheimsund|Stvg", re.I)


def book(doc_id: str) -> str:
    """The NB item of a Dynaword ID (long books are split into parts)."""
    return PART.sub("", doc_id)


def item_url(doc_id: str) -> str:
    return f"https://www.nb.no/items/URN:NBN:no-nb_{book(doc_id)}"


def parse(doc_id: str, answer: dict) -> dict:
    items = answer.get("_embedded", {}).get("items", [])
    if not items:
        return {"id": doc_id, "found": False}
    m = items[0]["metadata"]
    origin = m.get("originInfo") or {}
    return {"id": doc_id, "found": True, "title": m.get("title"),
            "creators": m.get("creators") or [],
            "city": (m.get("geographic") or {}).get("city"),
            "publisher": origin.get("publisher"), "issued": origin.get("issued"),
            "langs": [x.get("code") for x in m.get("languages", [])]}


def _get(url: str) -> dict:
    with urlopen(Request(url, headers=AGENT), timeout=30) as r:
        return json.load(r)


def lookup(ids: Iterable[str], out: Path, get: Callable[[str], dict] = _get,
           workers: int = 4, tries: int = 4, pause: float = 2.0) -> int:
    """Append one record per NB item to `out`, skipping items already there.
    Returns the number fetched. A record that keeps failing raises."""
    out = Path(out)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open()}
    todo = sorted({book(i) for i in ids} - done)

    def one(doc_id: str) -> dict:
        q = urllib.parse.quote(f'urn:"URN:NBN:no-nb_{doc_id}"')
        for attempt in range(tries):
            try:
                return parse(doc_id, get(API + q))
            except (OSError, ValueError):
                if attempt == tries - 1:
                    raise
                time.sleep(pause * (attempt + 1))
        raise AssertionError

    with out.open("a") as f, ThreadPoolExecutor(workers) as ex:
        for n, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            if n % 500 == 0:
                print(f"{n} of {len(todo)}", flush=True)
    return len(todo)


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, Path(path).open())}


def place(city: str | None) -> str:
    """dk, no, joint (both, e.g. 'Kristiania og Kjøbenhavn') or other."""
    city = city or ""
    dk, no = bool(DK.search(city)), bool(NO.search(city))
    return "joint" if dk and no else "dk" if dk else "no" if no else "other"


def danish(record: dict | None) -> bool:
    return bool(record and record.get("found") and place(record.get("city")) == "dk"
                and "dan" in record.get("langs", []))
