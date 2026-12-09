"""Explain (why this product, with review evidence) and compare (2-4 products side by side)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import asyncio

from ...generation.answer import template_compare, template_explain
from ...generation.context import EvidenceContext
from shared import schema as S
from ..answering import evidence_dicts, plain, suggestions
from ...intent import Intent
from ...memory.session import Session
from ..targets import payloads, shown_targets
from ..types import ChatRequest, ChatResponse, ProductResult

if TYPE_CHECKING:
    from ..orchestrator import ChatAgent


async def explain(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
    targets = await payloads(agent.searcher, shown_targets(session, intent, 1)[:1])
    if not targets:
        return plain(session, "explain", intent.lang, "Bạn muốn hỏi về sản phẩm nào? Hãy chọn một sản phẩm trong danh sách (ví dụ “tại sao sản phẩm 2?”).")
    target = targets[0]
    session.engage(str(target.payload.get(S.P_ITEM_ID, "")))
    question = req.message or "Vì sao nên chọn sản phẩm này?"
    qvec, _ = await agent.query_vectors(question, None)
    per = await agent.timed_thread("evidence_ms", agent.reviews.for_products, [target.product_id], qvec, 4)
    ctx = EvidenceContext.build(
        [(target.product_id, target.payload)],
        per,
        extras=[f"[WHY] {r}" for r in target.reasons],
        user_thresholds=[v for v in (session.prefs.filters.min_price, session.prefs.filters.max_price) if v],
    )
    fallback = template_explain(ctx, target.reasons, intent.lang)
    answer = await agent.generate("explain", question, ctx, fallback, intent.lang)
    result = ProductResult(target.product_id, str(target.payload.get(S.P_ITEM_ID, "")), 0.0, target.payload, target.reasons)
    result.evidence = evidence_dicts(per.get(target.product_id, []), [t for t, _ in ctx.reviews.get("P1", [])])
    resp = ChatResponse(
        session_id=session.session_id,
        reply=answer.text,
        action="explain",
        lang=intent.lang,
        products=[result],
        filters=session.prefs.filters.to_dict(),
        filter_chips=session.prefs.summary()["filter_chips"],
        suggestions=suggestions(session, intent.lang),
        citations=answer.citations,
        meta={"answer_source": answer.source, "evidence_count": len(result.evidence)},
        warnings=answer.warnings,
    )
    return resp


async def compare(agent: ChatAgent, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
    targets = await payloads(agent.searcher, shown_targets(session, intent, 2))
    if len(targets) < 2:
        return plain(session, "compare", intent.lang, "Mình cần ít nhất hai sản phẩm để so sánh. Hãy nói ví dụ “so sánh 1 và 2”.")
    targets = targets[:4]
    for t in targets:
        session.engage(str(t.payload.get(S.P_ITEM_ID, "")))
    question = req.message or "So sánh các sản phẩm này"
    qvec, _ = await agent.query_vectors(question, None)
    ids = [t.product_id for t in targets]
    per = await agent.timed_thread("evidence_ms", agent.reviews.for_products, ids, qvec, 2)
    crit = {pid: await asyncio.to_thread(agent.reviews.critical, pid, 1) for pid in ids}
    # fold the critical reviews into the context so [R#.#] tags exist for them too
    merged = {pid: list(per.get(pid, [])) + [r for r in crit[pid] if all(r.review_id != x.review_id for x in per.get(pid, []))] for pid in ids}
    ctx = EvidenceContext.build([(t.product_id, t.payload) for t in targets], merged)
    crit_tagged = {
        f"P{i + 1}": [(tag, r) for tag, r in ctx.reviews[f"P{i + 1}"] if any(r.review_id == c.review_id for c in crit[pid])]
        for i, pid in enumerate(ids)
    }
    fallback = template_compare(ctx, crit_tagged)
    answer = await agent.generate("compare", question, ctx, fallback, intent.lang)
    results = []
    for i, t in enumerate(targets):
        r = ProductResult(t.product_id, str(t.payload.get(S.P_ITEM_ID, "")), 0.0, t.payload, t.reasons)
        r.evidence = evidence_dicts(merged[t.product_id], [tag for tag, _ in ctx.reviews[f"P{i + 1}"]])
        results.append(r)
    return ChatResponse(
        session_id=session.session_id,
        reply=answer.text,
        action="compare",
        lang=intent.lang,
        products=results,
        filters=session.prefs.filters.to_dict(),
        filter_chips=session.prefs.summary()["filter_chips"],
        suggestions=suggestions(session, intent.lang),
        citations=answer.citations,
        meta={"answer_source": answer.source},
        warnings=answer.warnings,
    )
