"""Conversions between the HTTP schemas of this service and the objects of `chatbot.agent`."""
from __future__ import annotations

from chatbot.memory.notes import TasteNote
from chatbot.agent.orchestrator import ChatRequest, ChatResponse
from shared.preferences import PreferenceEvent
from shared import schema as S
from chatbot.retrieval.filters import SearchFilters
from PIL import Image

from .schemas import ChatIn, ChatOut, ProductOut


def to_agent_request(payload: ChatIn, image: Image.Image | None, k: int) -> ChatRequest:
    return ChatRequest(
        message=payload.message.strip(),
        session_id=payload.session_id,
        image=image,
        history_skus=payload.history_skus,
        events=[PreferenceEvent.from_dict(e.model_dump()) for e in payload.events],
        notes=None if payload.notes is None else [TasteNote.from_dict(n.model_dump(exclude_none=True)) for n in payload.notes],
        action=payload.action.model_dump(exclude_none=True) if payload.action else None,
        filters=SearchFilters.from_dict(payload.filters.model_dump()) if payload.filters else None,
        k=k,
    )


def to_chat_out(resp: ChatResponse) -> ChatOut:
    products = []
    for r in resp.products:
        p = r.payload
        products.append(
            ProductOut(
                product_id=r.product_id,
                sku=r.sku,
                title=str(p.get(S.P_TITLE, "")),
                price=p.get(S.P_PRICE),
                price_estimated=bool(p.get(S.P_PRICE_ESTIMATED, False)),
                image_url=p.get(S.P_IMAGE_URL),
                avg_rating=p.get(S.P_AVG_RATING),
                review_count=int(p.get(S.P_REVIEW_COUNT, 0) or 0),
                reviews_mock=bool(p.get(S.P_REVIEWS_MOCK, False)),
                audience=p.get(S.P_AUDIENCE),
                colour=p.get(S.P_COLOUR),
                product_type=p.get(S.P_PRODUCT_TYPE),
                score=r.score,
                reasons=r.reasons,
                evidence=r.evidence,
                signals=r.signals,
            )
        )
    return ChatOut(
        session_id=resp.session_id,
        reply=resp.reply,
        action=resp.action,
        lang=resp.lang,
        products=products,
        filters=resp.filters,
        filter_chips=resp.filter_chips,
        suggestions=resp.suggestions,
        citations=resp.citations,
        meta=resp.meta,
        warnings=resp.warnings,
        events=resp.events,
        notes=resp.notes,
        notes_changed=resp.notes_changed,
    )
