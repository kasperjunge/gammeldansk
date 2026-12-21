"""The 5-gram near-copy rule, in Python. The reference for the C++ tools.

Ported from homerepo releases/v0.11/code/v011_overlap.cpp (gram
extraction) and deduplication/query_index.cpp (the decision rule).

- Text is case-folded. Tokens are maximal runs of ASCII digits, a-z and
  Latin letters U+00C0 to U+017F (except × and ÷). Everything else
  separates tokens.
- Each token is hashed, and each run of five consecutive tokens gives
  one 64-bit gram. A passage is its set of distinct grams.
- Two passages match when they share `c` grams out of `n` and `m`:
  - v0.6 rule: Jaccard at least 4/5, 5c >= 4(n + m - c);
  - v0.11 rule (current): the v0.6 rule, or at least 16 shared grams
    that cover half of the smaller set.
- Rows are compared in input order. A candidate is suppressed by the
  earliest earlier survivor it matches. Reference rows always survive.
  Held rows are neither suppressed nor able to suppress.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

M64 = (1 << 64) - 1
TOKEN = re.compile("[a-z0-9\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f]+")
LETTER = re.compile("[a-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f]")
GOLDEN = 0x9E3779B97F4A7C15


def mix(value: int) -> int:
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & M64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & M64
    return value ^ (value >> 31)


def _token(word: str) -> int:
    h = 0
    for ch in word:
        h = (h * 1000003 + ord(ch)) & M64
    return h


def extract(text: str) -> tuple[list[int], int]:
    """Sorted distinct grams of case-folded `text`, and its count of
    space-separated fields that contain a letter."""
    folded = text.casefold()
    window = [mix(_token(t)) for t in TOKEN.findall(folded)]
    grams = set()
    for i in range(4, len(window)):
        h = 0
        for w in window[i - 4:i + 1]:
            h = (h * GOLDEN + w) & M64
        grams.add(mix(h))
    letters = sum(1 for field in folded.split(" ") if LETTER.search(field))
    return sorted(grams), letters


def has_grams(text: str) -> bool:
    """At least one 5-gram, so the near-copy rule can check the text."""
    found = TOKEN.finditer(text.casefold())
    return sum(1 for _ in zip(range(5), found, strict=False)) == 5


def qualifies(n: int, m: int, common: int, rule: str = "v011") -> bool:
    jaccard = 5 * common >= 4 * (n + m - common)
    if rule == "v06":
        return jaccard
    return jaccard or (common >= 16 and 2 * common >= min(n, m))


@dataclass(frozen=True)
class Decision:
    previous: int  # 1-based row this one copies, 0 for none
    shared: int
    total: int
    letters: int


class Deduper:
    """In-memory index over survivors. Fine for tests and small batches;
    use `native` for whole releases."""

    def __init__(self, rule: str = "v011"):
        self.rule = rule
        self.postings: dict[int, list[int]] = defaultdict(list)
        self.sizes: list[int] = [0]

    def add(self, text: str, mode: str = "N") -> Decision:
        """mode: A reference, N candidate, X held."""
        if mode not in "ANX" or len(mode) != 1:
            raise ValueError(f"Bad mode {mode!r}")
        grams, letters = extract(text)
        if not grams or len(grams) > 10000:
            raise ValueError("Invalid gram count")
        row = len(self.sizes)
        self.sizes.append(len(grams))
        if mode == "X":
            return Decision(0, 0, 0, letters)
        if mode == "N":
            hits = Counter(j for g in grams for j in self.postings.get(g, ()))
            for j in sorted(hits):
                common = hits[j]
                if qualifies(len(grams), self.sizes[j], common, self.rule):
                    total = len(grams) + self.sizes[j] - common
                    return Decision(j, common, total, letters)
        for g in grams:
            self.postings[g].append(row)
        return Decision(0, 0, 0, letters)
