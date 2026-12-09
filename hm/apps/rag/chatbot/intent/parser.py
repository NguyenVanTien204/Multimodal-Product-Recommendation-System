"""Rule-based NLU for the shop assistant (Vietnamese + English): one message -> an `Intent`.

Deterministic on purpose: the conversational state machine (refine vs new search, ordinal references, price constraints)
must behave identically with or without an LLM, and is unit-tested. The LLM is only consulted for the residual
`unknown` cases and to phrase answers. The small extractors live in `entities.py`, `price.py` and `lexicon.py`.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .entities import (
    HIGH_RATED,
    find_product_terms,
    parse_audiences,
    parse_colour,
    parse_ordinals,
    parse_rating,
    strip_spans,
)
from .lexicon import FILLERS
from .price import parse_price
from .text import detect_lang, fold


@dataclass
class Intent:
    action: str = "search"  # search | refine | recommend | similar | explain | compare | greet | help | reset | unknown
    query: str = ""  # semantic text for the encoder (EN gloss + original words)
    display_query: str = ""  # cleaned user words
    min_price: float | None = None
    max_price: float | None = None
    price_mode: str | None = None
    colors: tuple[str, ...] = ()
    audiences: tuple[str, ...] = ()  # H&M: women | men | divided | kids | baby
    min_rating: float | None = None
    ordinals: tuple[int, ...] = ()
    refers_last: bool = False  # "cái cuối", "the last one"
    clear_filters: bool = False
    exclude_shown: bool = False
    explicit_product_ids: tuple[int, ...] = ()  # set by UI buttons, bypasses ordinal parsing
    feedback: str | None = None  # "like" | "dislike" about the referenced result(s)
    has_product_noun: bool = False
    lang: str = "vi"

    @property
    def has_constraints(self) -> bool:
        return any(
            v is not None for v in (self.min_price, self.max_price, self.price_mode, self.min_rating)
        ) or bool(self.colors or self.audiences)


# ---- message patterns (folded text) ----
_GREET = re.compile(r"^\s*(?:xin chao|chao|hello|hi|hey|alo|good (?:morning|afternoon|evening))\b[\s!.,]*(?:ban|shop|bot|ai|assistant)?\W*$")
_HELP = re.compile(r"\b(?:ban lam duoc gi|ban giup duoc gi|huong dan|help|what can you do|cach su dung|ban la ai|who are you)\b")
_RESET = re.compile(r"\b(?:bo loc|xoa loc|bo het loc|tim lai|bat dau lai|lam lai|reset|clear filters?|start over|new search)\b")
_COMPARE = re.compile(r"\b(?:so sanh|compare|khac nhau|khac gi|nen chon|chon cai nao|cai nao tot hon|cai nao hon|which is better|versus|vs)\b")
_EXPLAIN = re.compile(
    r"\b(?:tai sao|vi sao|giai thich|why|review|danh gia|nhan xet|co tot khong|tot khong|ben khong|chi tiet|thong tin|chat lieu|how good|is it good|"
    r"ly do|explain|nguoi mua|feedback|co nen mua)\b"
)
_SIMILAR = re.compile(r"\b(?:giong|tuong tu|similar|kieu nay|mau nay|nhu cai|like this|more like|nhung cai giong)\b")
_RECOMMEND = re.compile(
    r"\b(?:goi y|de xuat|recommend|danh cho toi|danh cho minh|hop voi toi|toi co the thich|co the toi se thich|for me|suggest|"
    r"san pham hot|ban chay|pho bien|trending|popular)\b"
)
_DISLIKE = re.compile(
    r"\b(?:(?:khong|ko|chang|dung|chua)\s+(?:thich|ung|hop|muon|quan tam|dep)|(?:xau|te|chan)\s+qua|bo qua|loai bo|bo cai|"
    r"dislike|(?:don'?t|do not|didn'?t)\s+like|not (?:a fan|interested)|hate|skip|no thanks|nope)\b"
)
_LIKE = re.compile(
    r"\b(?:thich|ung y|ung qua|dep qua|dep do|xinh qua|yeu thich|like|love|nice|beautiful|great|perfect|lay cai|chon cai|quan tam)\b"
)
_MORE = re.compile(r"\b(?:cai khac|mau khac|san pham khac|khac di|xem them|them nua|more options|something else|others?|another)\b")
_REFINE_WORDS = re.compile(r"\b(?:re hon|dat hon|cao cap hon|gia thap hon|cheaper|more expensive|premium|mau sac|mau|color|colour|rating|stars?)\b")


def parse_intent(
    message: str,
    *,
    has_image: bool = False,
    has_results: bool = False,
    default_lang: str = "vi",
) -> Intent:
    text = unicodedata.normalize("NFC", message).strip()
    f = fold(text)
    intent = Intent(lang=detect_lang(text, default_lang))

    if _GREET.match(f):
        intent.action = "greet"
        return intent
    if _HELP.search(f):
        intent.action = "help"
        return intent

    ords, last = parse_ordinals(f)
    intent.ordinals, intent.refers_last = tuple(ords), last

    price = parse_price(f, intent.lang)
    intent.min_price, intent.max_price, intent.price_mode = price.min_price, price.max_price, price.mode
    spans = list(price.spans)

    intent.min_rating, rating_span = parse_rating(f)
    if rating_span:
        spans.append(rating_span)

    colour = parse_colour(f, intent.lang)
    intent.colors = (colour,) if colour else ()
    intent.audiences = parse_audiences(f)

    terms, intent.has_product_noun = find_product_terms(f)
    intent.clear_filters = bool(_RESET.search(f))
    intent.exclude_shown = bool(_MORE.search(f))

    # Feedback needs an explicit reference to a shown result ("không thích sản phẩm 2", "thích cái cuối"); without
    # one the same words are a catalogue preference ("không thích màu đỏ") and keep their normal routing.
    if has_results and (ords or last):
        if _DISLIKE.search(f):
            intent.feedback = "dislike"
        elif _LIKE.search(f):
            intent.feedback = "like"

    intent.action = _route(intent, f, has_image=has_image, has_results=has_results)
    _build_query(intent, text, spans, terms)
    return intent


def _route(intent: Intent, f: str, *, has_image: bool, has_results: bool) -> str:
    """Which action the message asks for. Order matters: the first matching rule wins."""
    noun, ords = intent.has_product_noun, intent.ordinals
    refers = bool(ords or intent.refers_last)
    if intent.clear_filters and not noun:
        return "reset"
    if _COMPARE.search(f) and (len(ords) >= 2 or has_results):
        return "compare"
    if _EXPLAIN.search(f) and (refers or (has_results and not noun)):
        return "explain"
    if _SIMILAR.search(f) and (refers or has_results) and not noun:
        return "similar"
    if intent.feedback:
        return "feedback"
    if has_image and not noun and not intent.has_constraints:
        return "search"
    if _RECOMMEND.search(f) and not noun:
        return "recommend"
    if has_results and not noun and (intent.has_constraints or intent.exclude_shown):
        return "refine"
    if noun or has_image or len(f.split()) >= 2:
        return "search"
    return "unknown"


def _build_query(intent: Intent, text: str, spans: list[tuple[int, int]], terms: list[str]) -> None:
    """Fill `display_query` (the user's own words minus filters/commands) and `query` (English gloss + those words)."""
    f = fold(text)
    colour_spans = [m.span() for m in re.finditer(r"\bmau\s+\w+(?:\s+(?:duong|la|da troi|navy))?", f)]
    cleaned = strip_spans(text, spans + colour_spans)
    for rx in (FILLERS, HIGH_RATED, _RECOMMEND, _MORE, _SIMILAR, _EXPLAIN, _COMPARE, _RESET, _REFINE_WORDS):
        cleaned = _blank(cleaned, rx)
    cleaned = re.sub(
        r"\b(?:duoi|tren|khoang|under|over|below|above|around|voi|va|nhung|cua|nhu|the nao)\b", " ", cleaned, flags=re.IGNORECASE
    )
    if intent.action in {"similar", "explain", "compare"}:
        cleaned = re.sub(r"[#\d]+", " ", cleaned)
    cleaned = re.sub(r"[?!,.;:]+", " ", cleaned)
    intent.display_query = re.sub(r"\s+", " ", cleaned).strip()

    gloss = " ".join(dict.fromkeys(" ".join(terms).split()))
    if intent.lang == "en" or not gloss:
        intent.query = intent.display_query
    else:
        intent.query = f"{gloss}. {intent.display_query}".strip(". ").strip()
    missing = [c for c in intent.colors if c not in intent.query.lower()]
    if missing:
        intent.query = f"{' '.join(missing)} {intent.query}".strip()


def _blank(text: str, pattern: re.Pattern) -> str:
    """`text` with every match of `pattern` (found on its folded twin, same length) replaced by a space."""
    folded = fold(text)
    for m in reversed(list(pattern.finditer(folded))):
        text = text[: m.start()] + " " + text[m.end() :]
        folded = folded[: m.start()] + " " + folded[m.end() :]
    return text
