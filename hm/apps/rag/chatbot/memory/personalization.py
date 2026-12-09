"""The bridge from the shopper's long-term taste memory to this answer.

Positives (likes, purchases, engaged items) become the User Tower's input history; negatives (dislikes) are excluded
and their nearest neighbours get a soft penalty. The profile maths itself lives in `preferences.py`.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Iterable

from ..retrieval.filters import Hit
from ..retrieval.search import RRF_K, HybridSearcher
from shared.preferences import (
    NEGATIVE_NEIGHBOURS,
    NEIGHBOUR_POOL,
    NEGATIVE_WEIGHT,
    PreferenceProfile,
    merge_history,
    neighbour_penalty,
)
from .session import Session
from ..agent.timing import mark
from ..agent.types import ChatRequest

MAX_HISTORY = 30
MAX_EXCLUDED_NEGATIVES = 200


def profile_of(session: Session, req: ChatRequest) -> PreferenceProfile:
    """Durable events from the shop DB plus what happened in this session (deduplicated by event id)."""
    return PreferenceProfile.from_events([*req.events, *session.events])


def history_of(session: Session, req: ChatRequest, profile: PreferenceProfile | None = None) -> list[str]:
    """The User Tower's input: shop cart/orders, then liked/engaged items; disliked items never appear."""
    profile = profile or profile_of(session, req)
    return merge_history(req.history_skus, profile.positives(MAX_HISTORY), profile.negatives(), MAX_HISTORY)


async def negatives(searcher: HybridSearcher, session: Session, profile: PreferenceProfile) -> tuple[list[int], list[dict[int, int]]]:
    """(product ids of every disliked item still in the catalogue, nearest-neighbour rank maps of the most recent few)."""
    skus = profile.negatives(MAX_EXCLUDED_NEGATIVES)
    if not skus:
        return [], []
    t = time.perf_counter()
    missing = [s for s in skus if s not in session.sku_product_ids]
    if missing:
        found = await asyncio.to_thread(searcher.products_by_sku, missing)
        for sku in missing:
            session.sku_product_ids[sku] = found[sku].product_id if sku in found else 0  # 0 = not in this catalogue
    pids = [pid for pid in (session.sku_product_ids.get(s, 0) for s in skus) if pid]
    maps: list[dict[int, int]] = []
    for pid in pids[:NEGATIVE_NEIGHBOURS]:
        if pid not in session.neighbour_cache:
            near = await asyncio.to_thread(searcher.similar, [pid], None, NEIGHBOUR_POOL)
            session.neighbour_cache[pid] = {h.product_id: rank for rank, h in enumerate(near, start=1)}
        maps.append(session.neighbour_cache[pid])
    mark("preferences_ms", t)
    return pids, maps


@staticmethod
def penalise(hits: list[Hit], neighbour_maps: list[dict[int, int]], protect: Iterable[str] = ()) -> int:
    """Subtract the neighbourhood penalty (same RRF scale as the personal boost) and re-sort. Returns #penalised.
    `protect` = SKUs the user liked/bought: sitting next to a disliked item must not demote what they asked for."""
    n = 0
    keep = set(protect)
    for h in hits:
        if h.sku in keep:
            continue
        p = neighbour_penalty(neighbour_maps, h.product_id, NEGATIVE_WEIGHT, RRF_K)
        if p:
            h.score -= p
            h.ranks["avoid"] = min(m[h.product_id] for m in neighbour_maps if h.product_id in m)
            n += 1
    if n:
        hits.sort(key=lambda h: h.score, reverse=True)
    return n


@staticmethod
def preference_meta(profile: PreferenceProfile, history: list[str], excluded: int, penalised: int) -> dict[str, Any] | None:
    if not profile.scores:
        return None
    return {**profile.summary(), "history_used": len(history), "excluded": excluded, "penalised": penalised}
