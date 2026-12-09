"""Small extractors for the pieces of a message: ordinals, product nouns, colour, rating, audience."""
from __future__ import annotations

import re

from .lexicon import COLORS, EN_NOUNS, GLOSSARY, MODIFIERS


_ORD_WORDS = {
    "dau tien": 1, "thu nhat": 1, "first": 1, "thu hai": 2, "second": 2, "thu ba": 3, "third": 3, "thu tu": 4, "fourth": 4, "thu nam": 5, "fifth": 5,
}


def parse_ordinals(folded: str) -> tuple[list[int], bool]:
    """Result numbers the message points at ("sản phẩm 2", "#3", "1 và 3", "cái đầu tiên") and whether it means the last one."""
    found: list[int] = []
    for m in re.finditer(r"#\s*(\d{1,2})", folded):
        found.append(int(m.group(1)))
    for m in re.finditer(r"\b(?:san pham|sp|mon|cai|mau|item|product|number|so|thu|option|lua chon)\s*(?:so|thu|#)?\s*(\d{1,2})\b", folded):
        found.append(int(m.group(1)))
    for m in re.finditer(r"\b(\d{1,2})\s*(?:va|voi|and|vs|&|,)\s*(\d{1,2})\b", folded):
        found += [int(m.group(1)), int(m.group(2))]
    for word, n in _ORD_WORDS.items():
        if re.search(rf"\b(?:cai|san pham|mon|mau|the)?\s*{word}\b", folded):
            found.append(n)
    seen: list[int] = []
    for n in found:
        if 1 <= n <= 50 and n not in seen:
            seen.append(n)
    last = bool(re.search(r"\b(?:cai cuoi|cuoi cung|the last|last one)\b", folded))
    return seen, last


def find_product_terms(folded: str) -> tuple[list[str], bool]:
    """English glosses of the Vietnamese product words/modifiers in the message, and whether a product noun was named."""
    terms: list[str] = []
    has_noun = False
    work = f" {folded} "
    for table, is_noun in ((GLOSSARY, True), (MODIFIERS, False)):
        for key in sorted(table, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(key)}(?![a-z])", work):
                terms.append(table[key])
                work = re.sub(rf"(?<![a-z]){re.escape(key)}(?![a-z])", " ", work)
                has_noun = has_noun or is_noun
    if set(re.findall(r"[a-z\-]+", folded)) & EN_NOUNS:
        has_noun = True
    return terms, has_noun


def strip_spans(original: str, spans: list[tuple[int, int]]) -> str:
    """`original` without the character ranges `spans` (found on its folded twin, which has the same length)."""
    keep = [True] * len(original)
    for a, b in spans:
        for i in range(a, min(b, len(keep))):
            keep[i] = False
    return "".join(c for c, k in zip(original, keep) if k)


_AUD_BABY = re.compile(r"\b(?:em be|so sinh|baby|babies|infant|newborn|toddler)\b")
_AUD_KIDS = re.compile(r"\b(?:tre em|tre con|be gai|be trai|con trai nho|kids?|children|child|boys?|girls?)\b")
_AUD_MEN = re.compile(r"\b(?:nam gioi|dan ong|dang nam|nam|men|mens|man|male|guys?|gentlemen)\b")
_AUD_WOMEN = re.compile(r"\b(?:nu gioi|phu nu|con gai|nu|women|womens|woman|ladies|lady|female)\b")


def parse_audiences(folded: str) -> tuple[str, ...]:
    """Who the clothes are for, from the folded message: ('men',), ('women',), ('kids',), ('baby',) -- or both
    genders when both are named. Kids/baby win over gender words ('be gai' is a girl child, not a woman)."""
    if _AUD_BABY.search(folded):
        return ("baby",)
    if _AUD_KIDS.search(folded):
        return ("kids",)
    out: list[str] = []
    if _AUD_MEN.search(folded):
        out.append("men")
    if _AUD_WOMEN.search(folded):
        out.append("women")
    return tuple(out)


_RATING = re.compile(r"(?:danh gia|rating|stars?)\s*(?:tren|tu|>=?|cao hon|at least|over)?\s*(\d(?:[.,]\d)?)\b|\b(\d(?:[.,]\d)?)\s*(?:sao|stars?)\b(?:\s*(?:tro len|\+|and up))?")
HIGH_RATED = re.compile(r"\b(?:danh gia cao|highly rated|best rated|top rated|nhieu sao)\b")
# Colour words that are also everyday Vietnamese words: they only count as a colour next to "màu"/"color".
_AMBIGUOUS_COLOURS = {"do", "be", "tim", "cam", "kem", "bac", "vang"}


def parse_rating(folded: str) -> tuple[float | None, tuple[int, int] | None]:
    """(minimum star rating, the span of text that expressed it) -- "đánh giá cao" means 4 stars."""
    if HIGH_RATED.search(folded):
        return 4.0, None
    m = _RATING.search(folded)
    if m:
        try:
            value = float((m.group(1) or m.group(2)).replace(",", "."))
        except ValueError:
            return None, None
        if 1 <= value <= 5:
            return value, m.span()
    return None, None


def parse_colour(folded: str, lang: str) -> str | None:
    """The base colour named in the message ("màu đen", "red"), longest colour word first."""
    for key in sorted(COLORS, key=len, reverse=True):
        if not re.search(rf"(?:\bmau\s+)?(?<![a-z]){re.escape(key)}(?![a-z])", folded):
            continue
        if key in _AMBIGUOUS_COLOURS and lang != "en" and not re.search(rf"\bmau\s+{key}\b|\b{key}\s+(?:color|colour)\b", folded):
            continue
        return COLORS[key]
    return None

