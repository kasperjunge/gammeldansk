"""Decode the text layers of source files, without quality decisions.

Ported unchanged in behaviour from homerepo sources/raw_members.py.
"""

import io
import json
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from itertools import accumulate
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

# Text encodings of the Project Gutenberg originals, from homerepo
# releases/v0.7/reports/v07-gutenberg.csv.
GUTENBERG_ENCODINGS = {
    "34747": "utf-8-sig", "35886": "iso-8859-1", "36871": "iso-8859-1",
    "36942": "utf-8-sig", "38080": "iso-8859-1", "40291": "utf-8-sig",
    "43275": "utf-8-sig", "43290": "utf-8-sig", "51384": "utf-8-sig",
}


def _tag(node) -> str:
    return node.tag.rsplit("}", 1)[-1]


# Physical line breaks and paragraph boundaries are structure, not OCR edits.
BREAKS = {"lb", "pb", "cb"}
BLOCKS = {"address", "addrLine", "Argument", "back", "body", "cell", "div", "front",
          "head", "l", "p", "P", "Pkt", "row", "speaker", "titlePart"}
GUTTER_POSITIONS = [i / 1000 for i in range(450, 565)]
TEXT_SIDECARS = {
    ("kb-v1/adl.zip", "adl_dataset_stopwords.txt"),
    ("kb-v1/dod.zip", "readme.txt"),
    ("kb-v1/letters.zip", "danish_stopwords_18_19_20c.txt"),
}


def _xml_text(node, parts: list[str]) -> None:
    if _tag(node) in BREAKS:
        parts.append("\n")
    if _tag(node) == "c" and node.get("type") == "s" and not node.text:
        parts.append(" ")
    if node.text:
        parts.append(node.text)
    for child in node:
        _xml_text(child, parts)
        if child.tail:
            parts.append(child.tail)
    if _tag(node) in BLOCKS:
        parts.append("\n")


def _xml(read: Callable[[], bytes]) -> Iterator[tuple[str, str]] | None:
    doc = ET.fromstring(read())
    kind = _tag(doc)
    if kind in {"recordData", "record", "collection", "urlset", "sitemapindex"}:
        # Catalogue records and web sitemaps have no source text layer.
        return None
    if kind in {"TEI", "teiCorpus"}:
        path = "./{*}text" if kind == "TEI" else "./{*}TEI/{*}text"
        texts = doc.findall(path)
    elif kind == "Dokument":
        texts = doc.findall(".//{*}DokumentIndhold")
    else:
        texts = [doc]
    parts = []
    for node in texts:
        _xml_text(node, parts)
    return iter([("", "".join(parts))])


def _pages(read: Callable[[], bytes]) -> Iterator[tuple[str, str]]:
    for number, text in enumerate(json.loads(read()), 1):
        if not isinstance(text, str):
            raise ValueError(f"OCR page {number} is not text")
        yield f"page:{number}", text


def _coordinate_pages(read: Callable[[], bytes]) -> Iterator[tuple[str, str]]:
    """Use OCR geometry for ordering. Carry every supplied word into the text."""
    for page, groups in json.loads(read()).items():
        # Some archives store geometry alone here, with the text in pageTexts.
        words = [word for group in groups.values() for word in group if "t" in word]
        # Count how many body-word boxes cross each candidate column boundary.
        changes = [0] * (len(GUTTER_POSITIONS) + 1)
        for word in words:
            if word["y"] > .065:
                start = bisect_right(GUTTER_POSITIONS, word["x"] - .003)
                end = bisect_left(GUTTER_POSITIONS, word["x"] + word["w"] + .003)
                changes[start] += 1
                changes[end] -= 1
        _, gutter = min(zip(accumulate(changes), GUTTER_POSITIONS, strict=False),
                        key=lambda candidate: (candidate[0], abs(candidate[1] - .50)))
        lines = {}
        for word in sorted(words, key=lambda w: w["x"]):
            side = word["x"] + word["w"] / 2 >= gutter
            lines.setdefault((side, word["y"]), []).append(word["t"])
        text = "\n".join(" ".join(line) for _, line in sorted(lines.items()))
        yield f"page:{page}", text


def _articles(read: Callable[[], bytes]) -> Iterator[tuple[str, str]]:
    with io.TextIOWrapper(io.BytesIO(read()), encoding="utf-8", newline="") as stream:
        for index, line in enumerate(stream, 1):
            values = line.rstrip("\r\n").split("|")
            if len(values) == 4:
                page, title, body, signature = values
                yield f"row:{index};page:{page}", "\n".join((title, body, signature))
            else:
                yield f"row:{index}", line


def _pdf(read: Callable[[], bytes]) -> Iterator[tuple[str, str]]:
    import pymupdf

    with pymupdf.open(stream=read(), filetype="pdf") as document:
        for number, page in enumerate(document, 1):
            yield f"page:{number}", page.get_text()


def member(root: Path, source: str, name: str,
           read: Callable[[], bytes]) -> Iterator[tuple[str, str]] | None:
    """Return one or more text records, or None for formats with no text layer.

    A locator is relative to the given member name. Empty text layers such as
    scanned PDF pages and metadata-only law documents count as empty records.
    """
    filename = PurePosixPath(name)
    if "__MACOSX" in filename.parts or filename.name.startswith("._"):
        return None
    if filename.suffix == ".pdf":
        return _pdf(read)
    if filename.suffix == ".xml":
        if filename.name.endswith(".marc.xml"):
            return None
        return _xml(read)
    if filename.name == "pageTexts.json":
        return _pages(read)
    if filename.name == "WordsMetadata.json":
        return _coordinate_pages(read)
    if filename.name == "salmonsen-2.lst":
        return _articles(read)
    if filename.suffix == ".txt":
        if (source, filename.name) in TEXT_SIDECARS:
            return None
        encoding = "utf-8-sig"
        if PurePosixPath(source).parts[0] == "gutenberg07":
            encoding = GUTENBERG_ENCODINGS[filename.stem]
        return iter([("", read().decode(encoding))])
    return None
