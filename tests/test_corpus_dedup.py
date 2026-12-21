"""The near-copy rule: grams, both rules, order, holds and the C++ tools."""

import random
import shutil

import pytest

from gammeldansk.corpus.dedup import grams
from gammeldansk.corpus.dedup.grams import Deduper, extract, qualifies

WORDS = ("hus skib mand kone barn by land konge kirke præst bonde gaard mark skov "
         "vand søen havn sø æble øl år kro vej bro dør port tag").split()


def passage(seed: int, n: int = 60) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) + str(rng.randrange(50)) for _ in range(n))


def test_extract_is_case_insensitive_and_splits_on_punctuation():
    a, letters = extract("Det var en KOLD morgen, da skibet kom.")
    b, _ = extract("det var en kold morgen da skibet kom")
    assert a == b and len(a) == 4 and letters == 8
    assert extract("et to tre fire")[0] == []
    # × is not a letter, ø is.
    assert extract("a×b c d e f")[0] != extract("axb c d e f")[0]
    assert len(extract("aø b c d e")[0]) == 1


def test_known_gram_value_is_stable():
    # Pins the hash so a refactor cannot silently change every decision.
    assert extract("en to tre fire fem")[0] == [extract("EN TO TRE FIRE FEM")[0][0]]
    assert grams.mix(1) == 6238072747940578789
    assert extract("en to tre fire fem")[0] == [3658779841581283493]


def test_rules():
    assert qualifies(100, 100, 89) and not qualifies(100, 100, 88, "v06")
    assert qualifies(40, 400, 20) and not qualifies(40, 400, 20, "v06")
    assert not qualifies(40, 400, 15)


def test_earliest_survivor_wins_and_copies_do_not_suppress():
    base = passage(1)
    d = Deduper()
    assert d.add(base, "A").previous == 0
    assert d.add(passage(2)).previous == 0
    assert d.add(base).previous == 1
    near = base.split()
    near[30] = "ændret"
    assert d.add(" ".join(near)).previous == 1
    # A held row is neither suppressed nor indexed.
    assert d.add(passage(3), "X").previous == 0
    assert d.add(passage(3)).previous == 0
    assert d.add(passage(3)).previous == 6


def test_coverage_clause_catches_a_quoted_passage():
    long = passage(5, 400)
    quote = " ".join(long.split()[100:140])
    v011, v06 = Deduper(), Deduper("v06")
    for d in (v011, v06):
        d.add(long, "A")
    assert v011.add(quote).previous == 1
    assert v06.add(quote).previous == 0


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++17 compiler")
def test_native_tools_agree_with_python(tmp_path):
    from gammeldansk.corpus.dedup import native

    tools = native.compile_tools(tmp_path / "cache")
    refs = [passage(i) for i in range(20)]
    rng = random.Random(7)
    rows = []
    for i in range(200):
        if rng.random() < 0.3:
            words = rng.choice(refs + [r for r, _ in rows] or refs).split()
            words[rng.randrange(len(words))] = "x"
            text = " ".join(words)
        elif rng.random() < 0.1:
            text = " ".join(rng.choice(refs).split()[10:45])
        else:
            text = passage(1000 + i)
        rows.append((text, rng.random() < 0.05))
    index = tmp_path / "ref.bin"
    assert native.build_index(tools, refs, index) == 20
    got = native.query(tools, [index], rows, tmp_path / "decisions.bin")
    py = Deduper()
    for t in refs:
        py.add(t, "A")
    want = [py.add(t, "X" if held else "N") for t, held in rows]
    assert [g.previous for g in got] == [w.previous for w in want]
    assert got == want
    assert sum(1 for g in got if g.previous) > 30


def test_has_grams_matches_extract():
    from gammeldansk.corpus.dedup import grams

    for text in ["a b c d e", "a b c d", "— . , ; : ! ? 1 2 3", "1 2 3 4 5 6",
                 "Æble Øl år × ÷ x"]:
        assert grams.has_grams(text) == bool(grams.extract(text)[0])
