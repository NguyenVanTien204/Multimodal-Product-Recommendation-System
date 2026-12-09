"""Turning what the shopper said into search filters, and deciding when a cached candidate pool can be reused."""
from __future__ import annotations

import statistics
from typing import Any, Iterable, Sequence

from shared import schema as S
from ..retrieval.filters import SearchFilters
from ..intent import Intent
from ..memory.session import Session
from .types import ChatRequest


_COLOUR_ALIASES = {"gray": "grey", "navy blue": "dark blue", "navy": "dark blue"}


def colour_groups(base_colours: Iterable[str], known: Sequence[str]) -> tuple[str, ...]:
    """Map the base colours the user named ("red", "gray") onto the catalog's colour groups ("Red", "Dark Red",
    "Light Red", ...). Empty when no colour facet is loaded, so nothing is filtered."""
    if not known:
        return ()
    out: list[str] = []
    for base in base_colours:
        want = _COLOUR_ALIASES.get(base.lower(), base.lower())
        if want == "dark blue":  # "navy" means a dark blue only
            hits = [k for k in known if k.lower() == "dark blue"]
        else:
            hits = [k for k in known if want in k.lower().split() and k.lower() != "off white" or k.lower() == want]
        out.extend(h for h in hits if h not in out)
    return tuple(out)


def is_stricter(new: SearchFilters, old: SearchFilters) -> bool:
    """True when every product allowed by `new` was already allowed by `old`, i.e.
    a pool retrieved under `old` still contains everything `new` could return."""
    if old.min_price is not None and (new.min_price is None or new.min_price < old.min_price):
        return False
    if old.max_price is not None and (new.max_price is None or new.max_price > old.max_price):
        return False
    if old.category_slugs and not (new.category_slugs and set(new.category_slugs) <= set(old.category_slugs)):
        return False
    if old.min_rating is not None and (new.min_rating is None or new.min_rating < old.min_rating):
        return False
    if old.audiences and not (new.audiences and set(new.audiences) <= set(old.audiences)):
        return False
    if old.colours and not (new.colours and {c.lower() for c in new.colours} <= {c.lower() for c in old.colours}):
        return False
    return True


def filters_from(known_colours: Sequence[str], intent: Intent, req: ChatRequest, base: SearchFilters | None = None) -> SearchFilters:
    f = base or SearchFilters()
    updates: dict[str, Any] = {}
    if intent.min_price is not None:
        updates["min_price"] = intent.min_price
    if intent.max_price is not None:
        updates["max_price"] = intent.max_price
    if intent.min_rating is not None:
        updates["min_rating"] = intent.min_rating
    if intent.audiences:
        updates["audiences"] = tuple(intent.audiences)
    colours = colour_groups(intent.colors, known_colours)
    if colours:
        updates["colours"] = colours
    f = f.with_(**updates)
    if req.filters:
        explicit = {k: v for k, v in req.filters.to_dict().items() if v not in (None, [], ())}
        f = SearchFilters.from_dict({**f.to_dict(), **explicit})
    return f


def relative_price(session: Session, intent: Intent) -> float | None:
    pool = session.resolve(list(intent.ordinals)) or session.last_results
    prices = [p.payload.get(S.P_PRICE) for p in pool if p.payload.get(S.P_PRICE)]
    return statistics.median(prices) if prices else None
