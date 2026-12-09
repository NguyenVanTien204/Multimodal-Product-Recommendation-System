"""Request / response objects of the chat agent (what the RAG service hands in and gets back)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..retrieval.filters import SearchFilters
from ..memory.notes import TasteNote
from shared.preferences import PreferenceEvent


@dataclass
class ChatRequest:
    message: str = ""
    session_id: str | None = None
    image: Any | None = None  # PIL.Image
    history_skus: list[str] = field(default_factory=list)  # from the shop: cart/orders, oldest first
    events: list[PreferenceEvent] = field(default_factory=list)  # durable feedback from the shop DB (likes, dislikes, clicks)
    notes: list[TasteNote] | None = None  # durable taste notes from the shop DB; None = anonymous (session-only memory)
    action: dict[str, Any] | None = None  # UI button, e.g. {"type": "explain", "product_id": 12} or {"type": "feedback", "kind": "dislike", "product_id": 12}
    filters: SearchFilters | None = None  # explicit UI filters (merged with parsed ones)
    k: int = 5


@dataclass
class ProductResult:
    product_id: int
    sku: str
    score: float
    payload: dict[str, Any]
    reasons: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    signals: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResponse:
    session_id: str
    reply: str
    action: str
    lang: str
    products: list[ProductResult] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    filter_chips: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)  # feedback recorded this turn, for the shop DB to persist
    notes: list[dict[str, Any]] = field(default_factory=list)  # the shopper's taste notes after this turn
    notes_changed: bool = False  # True when the shop DB should replace its stored notes with `notes`
