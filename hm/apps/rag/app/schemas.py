from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FiltersIn(BaseModel):
    min_price: float | None = Field(default=None, ge=0, description="VND")
    max_price: float | None = Field(default=None, ge=0, description="VND")
    category_slugs: list[str] = Field(default_factory=list)
    min_rating: float | None = Field(default=None, ge=1, le=5)
    exclude_product_ids: list[int] = Field(default_factory=list)
    audiences: list[str] = Field(default_factory=list, description="women|men|divided|kids|baby|other (H&M)")
    colours: list[str] = Field(default_factory=list, description="H&M colour_group_name values")


class ChatAction(BaseModel):
    type: str = Field(pattern="^(explain|compare|similar|recommend|feedback|forget)$")
    product_id: int | None = None
    product_ids: list[int] = Field(default_factory=list)
    kind: str | None = Field(default=None, pattern="^(like|dislike)$", description="feedback only")


class EventIn(BaseModel):
    sku: str = Field(min_length=1, max_length=64)
    kind: str = Field(pattern="^(view|click|like|cart|purchase|dislike)$")
    ts: float | None = Field(default=None, description="Unix seconds; defaults to now")
    event_id: str | None = Field(default=None, max_length=64, description="Idempotency key (same event relayed twice counts once)")
    source: str = Field(default="shop", max_length=16)


class EventOut(BaseModel):
    event_id: str
    sku: str
    kind: str
    ts: float
    source: str


class NoteIn(BaseModel):
    note_id: str | None = Field(default=None, max_length=32)
    text: str = Field(min_length=1, max_length=200)
    kind: str = Field(default="other", max_length=16)
    ts: float | None = None


class NoteOut(BaseModel):
    note_id: str
    text: str
    kind: str
    ts: float


class ChatIn(BaseModel):
    message: str = Field(default="", max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    image_base64: str | None = Field(default=None, description="Raw base64 or a data: URL of the uploaded photo")
    history_skus: list[str] = Field(default_factory=list, description="Shop cart/order SKUs, oldest first")
    events: list[EventIn] = Field(default_factory=list, max_length=400, description="Durable like/dislike/click events of this user")
    notes: list[NoteIn] | None = Field(default=None, max_length=40, description="Durable taste notes of a signed-in user; null = anonymous (session-only memory)")
    action: ChatAction | None = None
    filters: FiltersIn | None = None
    k: int | None = Field(default=None, ge=1, le=12)


class EvidenceOut(BaseModel):
    tag: str | None = None
    review_id: int
    rating: float
    helpful_vote: int
    title: str | None = None
    text: str
    relevance: float = 0.0
    is_mock: bool = False


class ProductOut(BaseModel):
    product_id: int
    sku: str
    title: str
    price: float | None = None
    price_estimated: bool = False
    image_url: str | None = None
    avg_rating: float | None = None
    review_count: int = 0
    reviews_mock: bool = False
    audience: str | None = None
    colour: str | None = None
    product_type: str | None = None
    score: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    evidence: list[EvidenceOut] = Field(default_factory=list)
    signals: dict[str, Any] = Field(default_factory=dict)


class ChatOut(BaseModel):
    session_id: str
    reply: str
    action: str
    lang: str
    products: list[ProductOut] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    filter_chips: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    events: list[EventOut] = Field(default_factory=list, description="Feedback recorded during this turn; the caller persists it")
    notes: list[NoteOut] = Field(default_factory=list, description="The shopper's taste notes after this turn")
    notes_changed: bool = Field(default=False, description="True when the caller should replace its stored notes with `notes`")


class HealthOut(BaseModel):
    status: str
    encoder_loaded: bool
    encoder_ok: bool
    llm: str
    agent_mode: str = ""
    llm_status: dict[str, Any] = Field(default_factory=dict)
    collections: dict[str, int]
    recommender: dict[str, Any]
    sessions: int
