"""The raw corpus build: decoders, parts, manifest and content digest."""

import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
import pytest

zstandard = pytest.importorskip("zstandard")

from gammeldansk.corpus.build import raw  # noqa: E402
from gammeldansk.corpus.build.members import member  # noqa: E402
from gammeldansk.corpus.build.tabular import newspaper_field  # noqa: E402


def test_geometry_without_text_is_an_empty_page():
    coords = b'{"1": {"0": [{"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.04, "p": 0}]}}'
    rows = member(None, "debates.zip", "1/WordsMetadata.json", lambda: coords)
    assert list(rows) == [("page:1", "")]


def test_tei_text_keeps_line_breaks_and_skips_catalogue_records():
    tei = (b'<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader>skip</teiHeader>'
           b"<text><body><p>Een<lb/>To</p></body></text></TEI>")
    assert list(member(None, "x.zip", "a.xml", lambda: tei)) == [("", "Een\nTo\n\n")]
    assert member(None, "x.zip", "a.marc.xml", lambda: b"<r/>") is None
    assert member(None, "x.zip", "r.xml", lambda: b"<record/>") is None


def test_newspaper_field_recovers_bad_quoting():
    assert newspaper_field('"a","b","c","1","tekst"') == ("", "tekst")
    note, text = newspaper_field(r'"a","b","c","1","han sagde \"ja\""')
    assert note == ":recovered-field" and text == 'han sagde "ja"'
    assert newspaper_field("garbage")[0] == ":raw-row"


def test_build_preserves_duplicates_and_blank_rows(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    with ZipFile(src / "source.zip", "w") as archive:
        archive.writestr("texts/sample.txt", "   Aand!\nISBN 2001\n")
        archive.writestr("texts/copy.txt", "   Aand!\nISBN 2001\n")
        archive.writestr("archive.csv", "id,text\n1,\n2,English title\n")
        archive.writestr("meta.csv", "id,year\n1,2001\n")
        newspaper = (b"recordID,timestamp,editionId,newspaper_page,fulltext_org\n"
                     b"test,1800,edition,1,\"Aand! \\\\n\"\n")
        archive.writestr("newspapers-1800.csv.zst", zstandard.compress(newspaper))
    (src / "book.txt").write_text("Tekst.", encoding="utf-8")
    out = tmp_path / "raw-corpus"
    m = raw.build(src, [Path("source.zip"), Path("book.txt")], out, workers=1)
    assert raw.verify(out, src) == 2
    shard = out / "text/source.zip.parquet"
    assert pq.read_table(shard, columns=["text"])["text"].to_pylist() == [
        "   Aand!\nISBN 2001\n", "   Aand!\nISBN 2001\n", "", "English title",
        "Aand! \\\\n"]
    assert m["sources"]["source.zip"]["data_without_text"] == ["meta.csv"]
    assert m["totals"]["empty"] == 1 and m["totals"]["text_files"] == 2
    rows, chars, digest = raw.content_digest(shard)
    assert rows == 5 and chars == m["sources"]["source.zip"]["characters"]
    shard.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Output changed"):
        raw.verify(out)


def test_a_broken_original_fails_the_build(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    (src / "page.xml").write_text("<p>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="1 originals failed"):
        raw.build(src, [Path("page.xml")], tmp_path / "out", workers=1)


def test_build_from_store_fetches_one_original_at_a_time(tmp_path):
    class OneFileStore:
        def __init__(self):
            self.live = 0

        from contextlib import contextmanager

        @contextmanager
        def materialized(self, names, root):
            (name,) = names
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"Text of {name}.", encoding="utf-8")
            self.live += 1
            assert self.live == 1
            yield root
            path.unlink()
            self.live -= 1

    out = tmp_path / "out"
    m = raw.build_from_store(OneFileStore(), ["raw/a/x.txt", "raw/b/y.txt"], out,
                             tmp_path / "work")
    assert sorted(m["sources"]) == ["a/x.txt", "b/y.txt"]
    assert raw.verify(out) == 2
    assert json.loads((out / "manifest.json").read_text())["totals"]["rows"] == 2
