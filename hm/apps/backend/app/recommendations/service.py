from __future__ import annotations

import httpx
from fastapi import HTTPException, status
from qdrant_client import QdrantClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..auth.models import User
from ..cart.models import Cart
from ..catalog.models import Product
from ..core.config import settings
from ..orders.models import Order
from ..preferences.service import explicit_state, load_events

PRODUCT_COLLECTION = settings.qdrant_product_collection


def qdrant_health() -> bool:
    try:
        QdrantClient(url=settings.qdrant_url, timeout=1).get_collections()
        return True
    except Exception:
        return False


async def recommender_health() -> bool:
    if not settings.datn_recommender_url:
        return False
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.get(f"{settings.datn_recommender_url.rstrip('/')}/health")
        return not response.is_error and bool(response.json().get("model_loaded"))
    except Exception:
        return False


def similar_product_ids(product_id: int, limit: int) -> list[tuple[int, float]]:
    """Nearest products by content vector (the 'Tương tự' list on a product page)."""
    client = QdrantClient(url=settings.qdrant_url, timeout=5)
    records = client.retrieve(PRODUCT_COLLECTION, ids=[product_id], with_vectors=True)
    if not records or records[0].vector is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product embedding is not indexed in Qdrant")
    query = client.query_points(PRODUCT_COLLECTION, query=records[0].vector, limit=limit + 1).points
    return [(int(point.id), float(point.score)) for point in query if int(point.id) != product_id][:limit]


async def _call_recommender(history_skus: list[str], k: int, events: list[dict] | None = None) -> list[tuple[str, float]] | None:
    """POST to the recommender service (hm/apps/recommender). Returns None (never raises) on any failure.
    `events` = the shopper's taste memory: the service treats liked items like cart items and never returns disliked ones."""
    if not settings.datn_recommender_url:
        return None
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            response = await client.post(
                f"{settings.datn_recommender_url.rstrip('/')}/recommend",
                json={"history": history_skus, "k": k, "events": events or []},
            )
        if response.is_error:
            return None
        data = response.json()
        return [(item["item_id"], float(item["score"])) for item in data.get("recommendations", [])]
    except Exception:
        return None


def recent_product_ids(db: Session, user: User, limit: int = 5) -> list[int]:
    """Oldest-first recent product ids: cart contents if any, else the last few orders' items. Oldest-first matters:
    the retrieval tower reads the *last* history position as "most recently interacted"."""
    cart = db.scalar(select(Cart).where(Cart.user_id == user.id))
    if cart and cart.items:
        return [item.product_id for item in cart.items][-limit:]

    orders = list(
        db.scalars(select(Order).where(Order.user_id == user.id).order_by(Order.created_at.desc()).limit(3))
    )
    recent_ids: list[int] = []
    for order in reversed(orders):  # oldest of the fetched orders first
        for order_item in order.items:
            recent_ids.append(order_item.product_id)
    return recent_ids[-limit:]


def skus_for_product_ids(db: Session, product_ids: list[int]) -> list[str]:
    if not product_ids:
        return []
    rows = db.execute(select(Product.id, Product.sku).where(Product.id.in_(product_ids))).all()
    sku_by_id = {row.id: row.sku for row in rows}
    return [sku_by_id[pid] for pid in product_ids if pid in sku_by_id]


async def get_ai_recommendations_for_user(db: Session, user: User | None = None, limit: int = 8) -> list[dict]:
    """The home-page 'for you' list: the recommender's ranking for the shopper's cart/orders, topped up with one
    product per category when the service is down or returns too few."""
    recent_ids = recent_product_ids(db, user) if user else []
    # Taste memory (shared with the chat agent): likes join the history like cart items, dislikes are never shown.
    events = load_events(db, user) if user else []
    seen_ids = set(recent_ids) | (set(explicit_state(db, user)) if user else set())
    # Called even for anonymous users: the model's own popularity ranking beats an arbitrary fill.
    model_result = await _call_recommender(skus_for_product_ids(db, recent_ids), limit, events)

    picked: list[dict] = []
    if model_result:
        skus = [sku for sku, _ in model_result]
        products = db.execute(select(Product).where(Product.sku.in_(skus), Product.is_active.is_(True))).scalars().all()
        by_sku = {p.sku: p for p in products}
        for sku, score in model_result:
            product = by_sku.get(sku)
            if product and product.id not in seen_ids:
                seen_ids.add(product.id)
                picked.append({"product": product, "score": score})
                if len(picked) >= limit:
                    return picked

    for category_id in db.scalars(select(Product.category_id).distinct()):
        if len(picked) >= limit:
            break
        product = db.scalar(
            select(Product)
            .where(Product.category_id == category_id, Product.is_active.is_(True), Product.id.not_in(seen_ids))
            .order_by(Product.id.asc())
        )
        if product:
            seen_ids.add(product.id)
            picked.append({"product": product, "score": round(0.92 - len(picked) * 0.02, 2)})
    return picked
