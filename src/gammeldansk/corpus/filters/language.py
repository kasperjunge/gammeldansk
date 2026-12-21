"""The language and modern-text screen applied to every release since v0.6.

Ported from homerepo releases/v0.6/code/v06_language.py, with the word
lists from quality.py and clean.py. `reason(text)` returns:

- `modern`: a year after 1946, ISBN or ISSN, a URL, kb.dk, or a
  digitisation notice;
- `mixed_<lang>`: three distinct marker words of one foreign language
  (en, de, fr, la, sv) within 12 words;
- None: keep.

A passage with a reason is left out of the release and logged in
`removed.parquet`. Dedup runs before this screen is applied, so a passage
dropped here may still suppress a later near copy, as in v0.6 to v0.14.
"""

from __future__ import annotations

import re


def _words(text: str) -> set[str]:
    return set(text.split())


# Small Danish word list (clean.DANSK). A single word like "The" is ambiguous.
DANISH = _words("""
    ad af alle at blev blive da de dem den der deres det dig dog du eller en er
    et for fra han har havde have her hos hun hvad hvor ikke ind jeg kan kunde
    man med men mig min mit naar nu og om os paa saa sig sin skal skulde som
    til ud var ved vi vil vilde være
""")
_EN = _words("""
    and are as be by from he his in is it my of on that the this to was
    were with you your
""") - DANISH
_FR = _words("""
    au aux avec ce cette dans des du elle en est et il je la le les leur
    lui ma me mon ne nous pas pour que qui se son sur un une vous
""") - DANISH
_DE = _words("""
    aber als am auf aus bin das dem den der des die ein eine einer er es
    habe ich im in ist mit nicht sich sie sind und von war wie zu
""") - DANISH
# quality.LANGUAGES. Note the set operator precedence of the original.
LANGUAGES = {
    "en": _EN | _words("at our but who their which when") - DANISH,
    "de": _DE | _words("bei ohne wenn mich seine mein ihrem noch über haben"),
    "fr": _FR | _words("votre notre leurs dans sous pour chez même aux"),
    "la": _words("autem cum enim est ex etiam non per quae qui quod sed sunt ut vel "
                 "atque eius ab"),
}
MARKERS = {
    **LANGUAGES,
    "la": LANGUAGES["la"] | _words("si sed sunt ut sit erat habet fuit nec quam qui "
                                   "cum vel"),
    "sv": _words("och är att ett för till från inom icke inte jag mig hon vad dennes "
                 "skall också"),
}
# Leave out uninformative Danish forms in older texts and personal names.
MARKERS["sv"] -= {"mig", "dennes", "icke", "hon"}
VOCAB = set.union(*MARKERS.values())
PUNCT = """.,!?;:«»„“”’-()[]*"'”—–"""
NEW = re.compile(
    r"\b(?:194[7-9]|19[5-9][0-9]|20[0-9]{2}|isbn|issn)\b|kb\.dk|www\.|https?://|"
    r"digitaliseret af|digitised by|digitized by|kommerciel udnyttelse|"
    r"project gutenberg")
HINTS = ("19", "20", "isbn", "issn", "kb.dk", "www.", "http", "digit", "kommerciel",
         "gutenberg")


def reason(text: str) -> str | None:
    lower = text.lower()
    if any(s in lower for s in HINTS) and NEW.search(lower):
        return "modern"
    words = [w.strip(PUNCT) for w in lower.split()]
    hits = VOCAB.intersection(words)
    if len(hits) >= 3:
        for lang, forms in MARKERS.items():
            present = hits & forms
            if len(present) >= 3:
                for index, word in enumerate(words):
                    if word in present and len(
                            present.intersection(words[index:index + 12])) >= 3:
                        return "mixed_" + lang
    return None
