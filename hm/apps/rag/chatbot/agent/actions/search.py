"""Search and refine: hybrid retrieval over a candidate pool, then the model's personal ranking and the taste memory on top."""
from __future__ import annotations

import asyncio
import hashlib
import re
import time
from typing import TYPE_CHECKING, Any

from ...retrieval.filters import Hit, SearchFilters
from ...retrieval.search import RRF_K
from ..answering import answer_hits
from ..filters import filters_from, is_stricter, relative_price
from ...intent import Intent
from ...memory.personalization import history_of, negatives, penalise, preference_meta, profile_of
from ...memory.session import Session, ShownProduct
from ..timing import mark
from ..types import ChatRequest, ChatResponse

if TYPE_CHECKING:
    from ..orchestrator import ChatAgent

POOL = 60  # candidates kept per vector search (and reused by refinements)
PERSONAL_WEIGHT = 0.6  # weight of the model's rank vs. the semantic rank in the fused score


async def search(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
    """1) work out the query and filters  2) fetch candidates  3) re-rank with the model  4) apply likes/dislikes  5) answer."""
    prefs = session.prefs
    refining = intent.action == "refine"

    filters = _query_and_filters(agent, session, intent, req)
    profile = profile_of(session, req)
    neg_ids, neg_maps = await negatives(agent.searcher, session, profile)
    exclude = tuple(session.seen_product_ids) if intent.exclude_shown else filters.exclude_product_ids
    filters = filters.with_(exclude_product_ids=tuple(dict.fromkeys([*exclude, *neg_ids])))
    prefs.filters = filters

    text = prefs.query.strip() or None
    pool_hits, text_vec, meta = await _candidates(agent, session, req, filters, text, refining)

    history = history_of(session, req, profile)
    pool_hits, personalized = await _rank_with_model(agent, pool_hits, history, meta)

    penalised = penalise(pool_hits, neg_maps, profile.positives())
    pref_meta = preference_meta(profile, history, len(neg_ids), penalised)
    if pref_meta:
        meta["preferences"] = pref_meta

    return await answer_hits(agent, session, intent, req, pool_hits[: req.k], text_vec, prefs, personalized, meta, task="search")


def _query_and_filters(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> SearchFilters:
    """Update the session's standing query (a refinement edits it, a new search replaces it) and return the filters."""
    prefs = session.prefs
    if intent.action != "refine":
        prefs.query, prefs.display_query, prefs.colors = intent.query, intent.display_query, intent.colors
        return SearchFilters() if intent.clear_filters else filters_from(agent.known_colours, intent, req)

    filters = filters_from(agent.known_colours, intent, req, prefs.filters)
    if intent.price_mode:  # "rẻ hơn" / "đắt hơn" are relative to the prices just shown
        ref = relative_price(session, intent)
        if ref:
            if intent.price_mode == "cheaper":
                filters = filters.with_(max_price=ref * 0.8, min_price=filters.min_price if (filters.min_price or 0) < ref * 0.8 else None)
            else:
                filters = filters.with_(min_price=ref * 1.2, max_price=None)
    colors = {c.lower() for c in intent.colors}
    if intent.colors:
        for old in prefs.colors:  # a new colour replaces the previous one instead of piling up
            prefs.query = re.sub(rf"\b{re.escape(old)}\b", " ", prefs.query, flags=re.IGNORECASE)
        prefs.query = " ".join(prefs.query.split())
        prefs.colors = intent.colors
    # leftover words after removing constraints extend the semantic query ("màu đỏ vải cotton")
    extra = " ".join(w for w in intent.query.split() if w.lower() not in colors)
    if extra:
        prefs.query = f"{prefs.query} {extra}".strip()
        prefs.display_query = f"{prefs.display_query} {extra}".strip()
    for c in prefs.colors:
        if c.lower() not in prefs.query.lower():
            prefs.query = f"{c} {prefs.query}".strip()
    return SearchFilters() if intent.clear_filters else filters


async def _candidates(
    agent: ChatAgent, session: Session, req: ChatRequest, filters: SearchFilters, text: str | None, refining: bool
) -> tuple[list[Hit], Any, dict[str, Any]]:
    """The candidate pool for this query: reused from the previous search when a refinement only tightened the filters,
    otherwise a new vector search (falling back to keywords, then popularity, when there is no encoder)."""
    image = req.image
    pool_key = (text, _digest(image))
    meta: dict[str, Any] = {"retrieval": "hybrid"}

    if refining and session.candidate_pool and session.pool_key == pool_key and is_stricter(filters.without_exclusions(), session.pool_filters):
        kept = [
            Hit(p.product_id, p.payload, score=p.payload.get("_score", 0.0))
            for p in session.candidate_pool
            if filters.matches(p.payload, p.product_id)
        ]
        if len(kept) >= req.k:
            meta["retrieval"] = "cached_pool_refine"
            return kept, None, meta

    text_vec, img_vec = await agent.query_vectors(text, image)
    t_ret = time.perf_counter()
    if text_vec is None and img_vec is None:
        if text:
            hits = await asyncio.to_thread(agent.searcher.lexical_search, text, filters, POOL)
            meta["retrieval"] = "lexical_fallback"
        else:
            hits = await asyncio.to_thread(agent.searcher.popular, filters, POOL)
            meta["retrieval"] = "popularity"
    else:
        hits = await asyncio.to_thread(agent.searcher.search, text_vec, img_vec, filters, POOL, 100)
        meta["query_modalities"] = [m for m, v in (("text", text_vec), ("image", img_vec)) if v is not None]
    session.candidate_pool = [ShownProduct(h.product_id, {**h.payload, "_score": h.score}) for h in hits]
    session.pool_key, session.pool_filters = pool_key, filters.without_exclusions()
    mark("retrieval_ms", t_ret)
    return hits, text_vec, meta


async def _rank_with_model(agent: ChatAgent, hits: list[Hit], history: list[str], meta: dict[str, Any]) -> tuple[list[Hit], bool]:
    """Fuse the semantic rank with the checkpointed model's rank: score += PERSONAL_WEIGHT / (RRF_K + model_rank)."""
    ranking = await agent.personal(history) if history else None
    if ranking and ranking.source == "reranker":
        rank_of = ranking.rank_of()
        boosted = False
        for h in hits:
            r = rank_of.get(h.sku)
            if r is not None:
                h.score += PERSONAL_WEIGHT / (RRF_K + r)
                h.ranks["personal"] = r
                boosted = True
        meta["personalization"] = {"model": ranking.model_version, "hits_boosted": sum("personal" in h.ranks for h in hits)}
        return sorted(hits, key=lambda h: h.score, reverse=True), boosted
    if history:
        meta["personalization"] = "unavailable"
    return hits, False


def _digest(image: Any | None) -> str | None:
    """Cheap identity of the uploaded photo, so a refinement knows it is still about the same picture."""
    if image is None:
        return None
    return hashlib.md5(image.convert("RGB").resize((32, 32)).tobytes()).hexdigest()
