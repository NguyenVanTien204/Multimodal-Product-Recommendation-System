"""Which shown products a message or UI button refers to ("cái thứ 2", "the last one", an explicit product id)."""
from __future__ import annotations

import asyncio

from ..retrieval.search import HybridSearcher
from ..intent import Intent
from ..memory.session import Session, ShownProduct


def shown_targets(session: Session, intent: Intent, want: int | None = None) -> list[ShownProduct]:
    explicit = intent.explicit_product_ids
    if explicit:
        found = {p.product_id: p for p in session.last_results}
        return [found.get(pid) or ShownProduct(pid, {}) for pid in explicit]
    picked = session.resolve(list(intent.ordinals))
    if intent.refers_last and session.last_results:
        picked.append(session.last_results[-1])
    if not picked and session.last_results:
        picked = session.last_results[: want or 1]
    return picked


async def payloads(searcher: HybridSearcher, targets: list[ShownProduct]) -> list[ShownProduct]:
    missing = [t.product_id for t in targets if not t.payload]
    if missing:
        fetched = await asyncio.to_thread(searcher.get_products, missing)
        for t in targets:
            if not t.payload:
                t.payload = fetched.get(t.product_id, {})
    return [t for t in targets if t.payload]
