"""Like / dislike / forget: write the shopper's verdict into the session and refresh the list after a dislike."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from shared import schema as S
from ..answering import plain
from ...intent import Intent
from ...memory.session import Session
from ..targets import payloads, shown_targets
from ..types import ChatRequest, ChatResponse
from .recommend import recommend
from .search import search

if TYPE_CHECKING:
    from ..orchestrator import ChatAgent


async def feedback(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
    """Record like/dislike on shown items. A dislike immediately refreshes the list without them."""
    kind = intent.feedback or "like"
    vi = intent.lang == "vi"
    if intent.explicit_product_ids:
        targets = shown_targets(session, intent)
    else:  # never guess: "không thích 9" with 5 results must not be applied to #1
        targets = session.resolve(list(intent.ordinals))
        if intent.refers_last and session.last_results:
            targets.append(session.last_results[-1])
    targets = await payloads(agent.searcher, targets)
    if not targets:
        return plain(
            session, "feedback", intent.lang,
            "Bạn muốn nói về sản phẩm nào? Hãy chỉ rõ số thứ tự trong danh sách (ví dụ “không thích sản phẩm 2”)." if vi
            else "Which product do you mean? Please give its number (e.g. “not a fan of #2”).",
        )
    for t in targets:
        session.record(str(t.payload.get(S.P_ITEM_ID, "")), kind)
    names = ", ".join(f"“{str(t.payload.get(S.P_TITLE, ''))[:40]}”" for t in targets[:3])
    if kind == "like":
        ack = (f"Đã ghi nhận bạn thích {names}. Mình sẽ ưu tiên các sản phẩm gần gu này khi gợi ý." if vi
               else f"Noted, you like {names}. I'll favour items close to this taste.")
    else:
        ack = (f"Đã ghi nhận bạn không thích {names}. Mình sẽ không gợi ý lại và hạ ưu tiên các sản phẩm giống nó." if vi
               else f"Noted, you dislike {names}. I won't show it again and will rank similar items lower.")
    meta = {"feedback": {"kind": kind, "product_ids": [t.product_id for t in targets]}}

    quiet = replace(req, message="", action=None)  # the refresh answers the standing search, not the feedback sentence
    resp: ChatResponse | None = None
    if kind == "dislike":
        if session.prefs.query.strip():
            resp = await search(agent, session, Intent(action="refine", lang=intent.lang), quiet)
        elif session.last_results:
            resp = await recommend(agent, session, Intent(action="recommend", lang=intent.lang), quiet)
    if resp is None:
        resp = plain(session, "feedback", intent.lang, ack)
    else:
        resp.reply = f"{ack}\n\n{resp.reply}"
    resp.action = "feedback"
    resp.meta.update(meta)
    return resp


async def forget(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
    """UI "forget" button: drop remembered feedback from this session (the shop DB rows are deleted by the gateway)."""
    vi = intent.lang == "vi"
    prefs = session.prefs
    if intent.explicit_product_ids:
        targets = await payloads(agent.searcher, shown_targets(session, intent))
        skus = {str(t.payload.get(S.P_ITEM_ID, "")) for t in targets}
        pids = {t.product_id for t in targets}
        session.events = [e for e in session.events if e.sku not in skus]
        session.pending_events = [e for e in session.pending_events if e.sku not in skus]
        for pid in pids:
            session.neighbour_cache.pop(pid, None)
        prefs.filters = prefs.filters.with_(exclude_product_ids=tuple(i for i in prefs.filters.exclude_product_ids if i not in pids))
        text = "Đã quên phản hồi của bạn về sản phẩm này." if vi else "Forgot your feedback on that product."
    else:
        session.events.clear()
        session.pending_events.clear()
        if session.notes:
            session.notes.clear()
            session.notes_changed = True
        session.neighbour_cache.clear()
        prefs.filters = prefs.filters.without_exclusions()
        text = "Đã xóa toàn bộ sở thích mình đã ghi nhớ." if vi else "Cleared everything I remembered about your taste."
    session.candidate_pool, session.pool_key = [], None  # the cached pool may have been built without the forgotten items
    resp = plain(session, "forget", intent.lang, text)
    resp.meta["forgot"] = sorted(intent.explicit_product_ids) or "all"
    return resp
