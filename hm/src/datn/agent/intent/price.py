"""Price constraints in a message ("dưới 500k", "from $20 to $50", "rẻ hơn") -> VND bounds."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ...retrieval.schema import USD_TO_VND

_NUM = r"\d+(?:[.,]\d+)*"
_UNIT = r"(?:k|nghin|ngan|tr|trieu|m|usd|\$|do|dollars?|dong|d|vnd|vnđ)"
_AMOUNT = rf"(?P<n>{_NUM})\s*(?P<u>{_UNIT})?\b"


def _to_number(raw: str) -> float:
    # "1.500.000" / "1,500,000" thousands separators vs "1.5" / "1,5" decimals
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", raw):
        return float(re.sub(r"[.,]", "", raw))
    return float(raw.replace(",", "."))


def _amount_vnd(raw: str, unit: str | None, lang: str, dollar_prefix: bool = False) -> float:
    value = _to_number(raw)
    unit = (unit or "").lower()
    if dollar_prefix or unit in {"usd", "$", "do", "dollar", "dollars"}:
        return value * USD_TO_VND
    if unit in {"k", "nghin", "ngan"}:
        return value * 1_000
    if unit in {"tr", "trieu", "m"}:
        return value * 1_000_000
    if unit in {"dong", "d", "vnd", "vnđ"}:
        return value
    # Unit-less: an English message is almost certainly dollars ("under 100"),
    # a Vietnamese one almost certainly thousands of dong ("dưới 500").
    if lang == "en":
        return value * USD_TO_VND
    return value * 1_000 if value < 10_000 else value


@dataclass
class PriceSpec:
    min_price: float | None = None
    max_price: float | None = None
    mode: str | None = None  # "cheaper" | "pricier" | None (relative to what was shown)
    spans: list[tuple[int, int]] = field(default_factory=list)


_P = r"(?P<d>\$)?\s*" + _AMOUNT


def parse_price(folded: str, lang: str) -> PriceSpec:
    spec = PriceSpec()

    def grab(pattern: str) -> re.Match | None:
        return re.search(pattern, folded)

    rng = grab(rf"(?:tu|from|between)\s*(?P<d1>\$)?\s*(?P<n1>{_NUM})\s*(?P<u1>{_UNIT})?\s*(?:den|toi|-|to|and)\s*(?P<d2>\$)?\s*(?P<n2>{_NUM})\s*(?P<u2>{_UNIT})?\b") or grab(
        rf"(?P<d1>\$)?(?P<n1>{_NUM})\s*(?P<u1>{_UNIT})\s*(?:-|den|to)\s*(?P<d2>\$)?(?P<n2>{_NUM})\s*(?P<u2>{_UNIT})\b"
    )
    if rng:
        u1 = rng.group("u1") or rng.group("u2")
        lo = _amount_vnd(rng.group("n1"), u1, lang, bool(rng.group("d1")))
        hi = _amount_vnd(rng.group("n2"), rng.group("u2") or u1, lang, bool(rng.group("d2")))
        spec.min_price, spec.max_price = sorted((lo, hi))
        spec.spans.append(rng.span())
        return spec

    m = grab(rf"(?:duoi|under|below|less than|toi da|khong qua|khong vuot qua|max|re hon|<=?|nho hon|it hon)\s*{_P}")
    if m and m.group("n"):
        spec.max_price = _amount_vnd(m.group("n"), m.group("u"), lang, bool(m.group("d")))
        spec.spans.append(m.span())
    m = grab(rf"(?:tren|over|above|more than|toi thieu|it nhat|min|>=?|lon hon|cao hon)\s*{_P}")
    if m and m.group("n"):
        spec.min_price = _amount_vnd(m.group("n"), m.group("u"), lang, bool(m.group("d")))
        spec.spans.append(m.span())
    m = grab(rf"(?:khoang|tam|around|about|approximately)\s*{_P}")
    if m and m.group("n") and spec.min_price is None and spec.max_price is None:
        center = _amount_vnd(m.group("n"), m.group("u"), lang, bool(m.group("d")))
        spec.min_price, spec.max_price = center * 0.75, center * 1.25
        spec.spans.append(m.span())
    if spec.min_price is None and spec.max_price is None:
        m = grab(rf"\$\s*(?P<n>{_NUM})|(?P<n2>{_NUM})\s*(?:usd|dollars?)\b")
        # a bare "$50" with no direction keyword is treated as an upper bound
        if m:
            n = m.group("n") or m.group("n2")
            spec.max_price = _to_number(n) * USD_TO_VND
            spec.spans.append(m.span())
    if re.search(r"\b(?:re hon|cheaper|gia thap hon|binh dan hon|tiet kiem hon|it tien hon)\b", folded) and spec.max_price is None:
        spec.mode = "cheaper"
    elif re.search(r"\b(?:dat hon|cao cap hon|sang hon|pricier|more expensive|premium|xin hon)\b", folded) and spec.min_price is None:
        spec.mode = "pricier"
    return spec
