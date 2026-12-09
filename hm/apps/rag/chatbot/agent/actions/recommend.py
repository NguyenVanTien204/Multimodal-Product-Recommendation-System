"""Recommend: the model's ranking for the shopper's history, minus what they already own or rejected."""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from ...retrieval.filters import Hit
from ...retrieval.search import RRF_K
from ..answering import answer_hits
from ..filters import filters_from
from ...intent import Intent
from ...memory.personalization import history_of, negatives, penalise, preference_meta, profile_of
from ...memory.session import Session
from ..types import ChatRequest, ChatResponse
from .search import POOL

if TYPE_CHECKING:
    from ..orchestrator import ChatAgent


async def recommend(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
    prefs = session.prefs
    filters = filters_from(agent.known_colours, intent, req)
    profile = profile_of(session, req)
    neg_ids, neg_maps = await negatives(agent.searcher, session, profile)
    filters = filters.with_(exclude_product_ids=tuple(dict.fromkeys([*filters.exclude_product_ids, *neg_ids])))
    prefs.filters, prefs.query, prefs.display_query = filters, "", "gợi ý dành cho bạn"
    history = history_of(session, req, profile)
    meta: dict[str, Any] = {"retrieval": "personal"}
    hits: list[Hit] = []
    ranking = await agent.personal(history)
    penalised = 0
    if ranking and ranking.skus:
        by_sku = await asyncio.to_thread(agent.searcher.products_by_sku, ranking.skus)
        seen = set(history)
        for rank, (sku, score) in enumerate(zip(ranking.skus, ranking.scores), start=1):
            hit = by_sku.get(sku)
            if hit is None or sku in seen or not filters.matches(hit.payload, hit.product_id):
                continue
            hit.score = 1.0 / (RRF_K + rank)
            hit.scores["model"] = score
            hit.ranks["personal"] = rank
            hits.append(hit)
        penalised = penalise(hits, neg_maps, profile.positives())
        meta["personalization"] = {"model": ranking.model_version, "source": ranking.source}
        if ranking.source == "popularity_fallback":
            meta["cold_start"] = True
    if not hits and history:
        ids = [p.product_id for p in (await asyncio.to_thread(agent.searcher.products_by_sku, history)).values()]
        hits = await asyncio.to_thread(agent.searcher.similar, ids, filters, POOL) if ids else []
        meta["retrieval"] = "content_similarity_fallback"
    if not hits:
        hits = await asyncio.to_thread(agent.searcher.popular, filters, POOL)
        meta["retrieval"] = "popularity"
    pref_meta = preference_meta(profile, history, len(neg_ids), penalised)
    if pref_meta:
        meta["preferences"] = pref_meta
    top = hits[: req.k]
    personalized = any("personal" in h.ranks for h in top)
    return await answer_hits(agent, session, intent, req, top, None, prefs, personalized, meta, task="search")
