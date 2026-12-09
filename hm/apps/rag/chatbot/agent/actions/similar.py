"""Similar: items close to the ones the shopper points at (content similarity, no model)."""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from shared import schema as S
from ..answering import answer_hits, plain
from ..filters import filters_from
from ...intent import Intent
from ...memory.personalization import negatives, profile_of
from ...memory.session import Session
from ..targets import shown_targets
from ..types import ChatRequest, ChatResponse
from .search import POOL

if TYPE_CHECKING:
    from ..orchestrator import ChatAgent


async def similar(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
    targets = shown_targets(session, intent)
    if not targets:
        return plain(session, "similar", intent.lang, "Bạn muốn tìm sản phẩm giống cái nào? Hãy chọn một sản phẩm (ví dụ “giống cái đầu tiên”).")
    prefs = session.prefs
    filters = filters_from(agent.known_colours, intent, req)
    neg_ids, _ = await negatives(agent.searcher, session, profile_of(session, req))
    filters = filters.with_(exclude_product_ids=tuple(dict.fromkeys([*filters.exclude_product_ids, *neg_ids])))
    prefs.filters = filters
    for t in targets:  # "I like #2, find similar" is explicit feedback, a plain "similar to #2" only implicit interest
        session.record(str(t.payload.get(S.P_ITEM_ID, "")), "like" if intent.feedback == "like" else "click")
    ids = [t.product_id for t in targets]
    hits = await asyncio.to_thread(agent.searcher.similar, ids, filters, POOL)
    prefs.query, prefs.display_query = "", f"giống “{targets[0].payload.get(S.P_TITLE, '')[:50]}”"
    return await answer_hits(agent, session, intent, req, hits[: req.k], None, prefs, False, {"retrieval": "item_to_item"}, task="search")
