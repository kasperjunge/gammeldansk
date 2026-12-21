"""The rebuilt KB Labs layer on small fixtures."""

from collections import Counter

import pytest

pytest.importorskip("zstandard")

from gammeldansk.corpus.build import kbrebuild as kr  # noqa: E402

UUID = "0123abcd-0000-1111-2222-333344445555"


def doc(seg, text, **extra):
    return {"recordID": f"doms_newspaperCollection:uuid:{UUID}-segment_{seg}",
            "pageUUID": f"doms_aviser_page:uuid:{UUID}",
            "timestamp": "1850-01-02T00:00:00Z", "fulltext_org": text, **extra}


def test_convention_round_trips():
    for s in ["a\nb", "back\\slash\n", "\\n literal", ""]:
        assert kr.kb_text(kr.convention(s)) == s


def test_month_table_relations_and_columns():
    full = "Første blok.\nAnden blok."
    links = {
        doc(1, "")["recordID"]: [(2, kr.digest(kr.convention(full)))],
        doc(2, "")["recordID"]: [(3, kr.digest("Første blok."))],
        doc(3, "")["recordID"]: [(4, kr.digest("noget andet"))],
    }
    docs = [(1, doc(1, full)), (2, doc(2, full)), (3, doc(3, full)), (4, doc(4, full)),
            (5, {**doc(5, None), "recordID": doc(5, "")["recordID"]})]
    del docs[4][1]["fulltext_org"]
    stats = Counter()
    t = kr.month_table(docs, 1850, 1, links, stats)
    assert t["kbv1_relation"].to_pylist() == [
        "identical", "first_block", "other", "no_kbv1", "no_kbv1"]
    assert t["kbv1_row"].to_pylist() == [2, 3, 4, None, None]
    assert t["text"].to_pylist()[0] == "Første blok.\\nAnden blok."
    assert t["text"].to_pylist()[4] is None and stats["records_without_text"] == 1
    assert t["blocks"].to_pylist() == [2, 2, 2, 2, 0]
    assert t["segment"].to_pylist() == [1, 2, 3, 4, 5]
    assert t.schema.equals(kr.SCHEMA)


def test_month_table_refuses_bad_records():
    with pytest.raises(ValueError, match="month"):
        kr.month_table([(1, doc(1, "x", timestamp="1850-02-01T00:00:00Z"))], 1850, 1,
                       None, Counter())
    with pytest.raises(ValueError, match="Repeated"):
        kr.month_table([(1, doc(1, "x")), (2, doc(1, "y"))], 1850, 1, None, Counter())
    with pytest.raises(ValueError, match="Unknown field"):
        kr.month_table([(1, doc(1, "x", surprise=1))], 1850, 1, None, Counter())
