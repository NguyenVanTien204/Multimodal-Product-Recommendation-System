"""Building the reply: evidence (reviews), reasons, the grounded answer text, and the response object."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..generation.answer import Answer, template_search
from ..generation.context import AUDIENCE_VI, EvidenceContext
from ..generation.evidence import Review
from shared import schema as S
from ..retrieval.filters import Hit
from ..intent import Intent
from ..memory.session import Preferences, Session, ShownProduct
from .types import ChatRequest, ChatResponse, ProductResult

if TYPE_CHECKING:
    from .orchestrator import ChatAgent


def plain(session: Session, action: str, lang: str, text: str) -> ChatResponse:
    return ChatResponse(
        session_id=session.session_id,
        reply=text,
        action=action,
        lang=lang,
        filters=session.prefs.filters.to_dict(),
        filter_chips=session.prefs.summary()["filter_chips"],
        suggestions=suggestions(session, lang),
    )


def suggestions(session: Session, lang: str) -> list[str]:
    if not session.last_results:
        return (
            ["Giày chạy bộ nam màu đen dưới 500k", "Áo sơ mi trắng công sở", "Túi xách nữ da thật", "Gợi ý cho tôi"]
            if lang == "vi"
            else ["Black casual shoes under $100", "White office shirt", "Women's leather handbag", "Recommend for me"]
        )
    n = len(session.last_results)
    base = ["Rẻ hơn", "Cái khác", "Tại sao sản phẩm 1?"]
    if n >= 2:
        base.append("So sánh 1 và 2")
    return base if lang == "vi" else ["Cheaper", "Show others", "Why #1?"] + (["Compare 1 and 2"] if n >= 2 else [])


def evidence_dicts(revs: list[Review], tags: list[str] | None = None) -> list[dict[str, Any]]:
    return [
        {
            "tag": tags[i] if tags else None,
            "review_id": r.review_id,
            "rating": r.rating,
            "helpful_vote": r.helpful_vote,
            "title": r.title,
            "text": r.snippet(360),
            "relevance": round(r.score, 3),
            "is_mock": r.is_mock,
        }
        for i, r in enumerate(revs)
    ]


def to_result(hit: Hit, session_reasons: list[str] | None = None) -> ProductResult:
    return ProductResult(
        product_id=hit.product_id,
        sku=hit.sku,
        score=round(hit.score, 5),
        payload=hit.payload,
        reasons=list(session_reasons or []),
        signals={**{k: round(v, 4) for k, v in hit.scores.items()}, **{f"rank[{k}]": v for k, v in hit.ranks.items()}},
    )


def reasons_for(h: Hit, prefs: Preferences, intent: Intent, req: ChatRequest, liked: int = 0) -> list[str]:
    reasons: list[str] = []
    s = h.scores
    text_sim = s.get("text_query->text")
    if text_sim is not None and prefs.display_query:
        reasons.append(f"Mô tả sản phẩm khớp với “{prefs.display_query}” (độ tương đồng {text_sim:.2f})")
    if s.get("text_query->image") is not None and h.ranks.get("text_query->image", 99) <= 20:
        reasons.append("Hình ảnh sản phẩm khớp với mô tả của bạn (tìm kiếm chéo văn bản → ảnh)")
    if s.get("image_query->image") is not None:
        reasons.append(f"Ngoại hình giống ảnh bạn gửi (độ tương đồng thị giác {s['image_query->image']:.2f})")
    f = prefs.filters
    if f.max_price is not None and h.payload.get(S.P_PRICE) is not None:
        reasons.append(f"Nằm trong ngân sách ≤ {int(f.max_price):,}₫".replace(",", "."))
    if f.colours and h.payload.get(S.P_COLOUR):
        reasons.append(f"Đúng màu bạn chọn ({h.payload[S.P_COLOUR]})")
    if f.audiences and h.payload.get(S.P_AUDIENCE):
        reasons.append(f"Dành cho {AUDIENCE_VI.get(h.payload[S.P_AUDIENCE], h.payload[S.P_AUDIENCE])} như bạn yêu cầu")
    if "personal" in h.ranks:
        basis = f"lịch sử và {liked} sản phẩm bạn đã thích/quan tâm" if liked else "lịch sử của bạn"
        reasons.append(f"Nằm trong top {h.ranks['personal']} gợi ý cá nhân hoá từ {basis} (User Tower + Reranker)")
    avg, n = h.payload.get(S.P_AVG_RATING), h.payload.get(S.P_REVIEW_COUNT, 0)
    if avg is not None and n:
        if h.payload.get(S.P_REVIEWS_MOCK):
            reasons.append(f"Điểm đánh giá minh hoạ {avg:.1f}/5 từ {n} đánh giá (dữ liệu mô phỏng, H&M không công bố đánh giá)")
        else:
            reasons.append(f"Được đánh giá {avg:.1f}/5 từ {n} người mua")
    for key in ("similar->image", "similar->text"):
        if key in s:
            reasons.append("Có nội dung/hình ảnh gần với sản phẩm bạn quan tâm")
            break
    return reasons


def finish(
    session: Session,
    intent: Intent,
    results: list[ProductResult],
    answer: Answer,
    meta: dict[str, Any],
) -> ChatResponse:
    session.last_results = [ShownProduct(r.product_id, r.payload, r.reasons) for r in results]
    session.seen_product_ids = (session.seen_product_ids + [r.product_id for r in results])[-200:]
    # tag <-> product mapping for the UI ([P1] == results[0])
    return ChatResponse(
        session_id=session.session_id,
        reply=answer.text,
        action=intent.action,
        lang=intent.lang,
        products=results,
        filters=session.prefs.filters.to_dict(),
        filter_chips=session.prefs.summary()["filter_chips"],
        suggestions=suggestions(session, intent.lang),
        citations=answer.citations,
        meta={"answer_source": answer.source, **meta},
        warnings=answer.warnings,
    )


async def answer_hits(
    agent: ChatAgent,
    session: Session,
    intent: Intent,
    req: ChatRequest,
    top: list[Hit],
    text_vec: np.ndarray | None,
    prefs: Preferences,
    personalized: bool,
    meta: dict[str, Any],
    task: str,
) -> ChatResponse:
    # evidence: review snippets scoped to the returned products, ranked against the query
    qvec = text_vec
    if qvec is None and agent.encoder_ok and prefs.query:
        qvec, _ = await agent.query_vectors(prefs.query, None)
    per = await agent.timed_thread("evidence_ms", agent.reviews.for_products, [h.product_id for h in top], qvec, 2)

    ctx = EvidenceContext.build(
        [(h.product_id, h.payload) for h in top],
        per,
        extras=[f"Bộ lọc đang áp dụng: {', '.join(prefs.summary()['filter_chips'])}"] if prefs.summary()["filter_chips"] else [],
        user_thresholds=[v for v in (prefs.filters.min_price, prefs.filters.max_price) if v],
    )
    results = []
    for i, h in enumerate(top):
        r = to_result(h, reasons_for(h, prefs, intent, req, liked=(meta.get("preferences") or {}).get("liked_or_engaged", 0)))
        revs = per.get(h.product_id, [])
        r.evidence = evidence_dicts(revs, [t for t, _ in ctx.reviews.get(f"P{i + 1}", [])])
        results.append(r)

    constraints = prefs.summary()["filter_chips"]
    display = prefs.display_query or ("ảnh bạn gửi" if req.image is not None else "")
    fallback = template_search(ctx, display or "sản phẩm", constraints, personalized, intent.lang)
    answer = await agent.generate(
        task, req.message or display, ctx, fallback, intent.lang
    )
    if not top:
        answer = Answer(fallback, "template")
    meta["personalized"] = personalized
    return finish(session, intent, results, answer, meta)
