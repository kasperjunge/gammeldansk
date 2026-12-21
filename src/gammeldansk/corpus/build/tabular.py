"""Decode text fields from source tables, keeping row order and text.

Ported unchanged in behaviour from homerepo sources/raw_tabular.py.
"""

import csv
import io
import sys

import pyarrow.parquet as pq
import zstandard

NEWSPAPER_HEADERS = (
    ["recordID", "sort_year_asc", "editionId", "newspaper_page", "fulltext_org"],
    ["recordID", "timestamp", "editionId", "newspaper_page", "fulltext_org"],
)
TEXT_COLUMNS = ("fulltext_org", "raw_text", "text")


def has_text_column(stream):
    """Read a binary CSV header and report whether it names a source text column."""
    header = stream.readline().decode("utf-8-sig", errors="surrogateescape")
    return any(name in TEXT_COLUMNS for name in next(csv.reader([header]), ()))


def newspaper_field(line):
    """Read the final field, tolerating the KB export's inconsistent quote escaping."""
    def parse(value):
        try:
            row = next(csv.reader([value], strict=True), ())
            if len(row) == 5:
                return row[-1]
        except csv.Error:
            pass
        return None

    text = parse(line)
    if text is not None:
        return "", text
    if r'\"' in line:
        text = parse(line.replace(r'\"', '""'))
        if text is not None:
            return ":recovered-field", text

    # These exports have one physical data row per line. Even in malformed
    # rows the leading metadata fields usually frame the original text field.
    lead = line.split('","', 3)
    if len(lead) == 4:
        _, separator, field = lead[-1].partition('",')
        if separator and field.startswith('"') and field.endswith('"'):
            return ":verbatim-field", field[1:-1]
    return ":raw-row", line


def newspaper_text(stream, name):
    """Yield every physical row of a KB newspaper CSV after its schema header."""
    header = next(stream, b"").decode("utf-8-sig")
    if next(csv.reader([header]), None) not in NEWSPAPER_HEADERS:
        raise ValueError(f"Unknown KB newspaper schema in {name}")
    limit = csv.field_size_limit(sys.maxsize)
    try:
        for index, raw in enumerate(stream, 1):
            # Remove the record terminator only. Source text whitespace remains.
            line = raw.removesuffix(b"\n").removesuffix(b"\r").decode("utf-8")
            note, text = newspaper_field(line)
            yield f"row:{index}{note}", text
    finally:
        csv.field_size_limit(limit)


def csv_text(stream, name):
    """Yield a source CSV's text column, including empty cells and multiline fields."""
    limit = csv.field_size_limit(sys.maxsize)
    source = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        reader = csv.reader(source, strict=True)
        header = next(reader, ())
        field = next((name for name in TEXT_COLUMNS if name in header), None)
        if field is None:
            raise ValueError(f"No text column in source CSV {name}")
        column = header.index(field)
        for index, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"Unexpected columns in {name}, row {index}")
            yield f"row:{index}", row[column]
    finally:
        source.detach()
        csv.field_size_limit(limit)


def parquet_text(path):
    """Yield the original text column from every Parquet row, including nulls."""
    with pq.ParquetFile(path) as source:
        offset = 0
        for batch in source.iter_batches(batch_size=64, columns=["text"]):
            if not batch.num_columns:
                raise ValueError(f"No text column in {path.name}")
            for row, text in enumerate(batch.column(0).to_pylist(), offset + 1):
                yield f"row:{row}", "" if text is None else text
            offset += batch.num_rows


def _csv_file(path):
    opener = zstandard.open if path.suffix == ".zst" else open
    with opener(path, "rb") as source:
        if path.name.startswith("newspapers-"):
            with io.BufferedReader(source, 1 << 20) as buffer:
                yield from newspaper_text(buffer, path.name)
        else:
            yield from csv_text(source, path.name)


def tabular(root, path):
    """Return a text iterator for a standalone source table, or None."""
    if path.suffix == ".parquet":
        return parquet_text(path)
    if path.name.endswith((".csv", ".csv.zst")):
        return _csv_file(path)
    return None
