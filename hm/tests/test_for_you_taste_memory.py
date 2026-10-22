"""The home 'for you' list shares the chat agent's taste memory (likes = cart items, dislikes = never shown)."""

from __future__ import annotations

import asyncio
import importlib
import time

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("passlib")
pytest.importorskip("jose")
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from tests._apps import load_app_package  # noqa: E402

load_app_package("backend_app", "backend")
database = importlib.import_module("backend_app.core.database")
reco = importlib.import_module("backend_app.recommendations.service")
catalog_models = importlib.import_module("backend_app.catalog.models")
for module in ("auth", "cart", "orders", "preferences"):
    importlib.import_module(f"backend_app.{module}.models")
auth_models = importlib.import_module("backend_app.auth.models")
pref_models = importlib.import_module("backend_app.preferences.models")


@pytest.fixture
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    database.Base.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as session:
        for i in (1, 2, 3):  # one category each so the fallback fill can pick them
            cat = catalog_models.Category(name=f"c{i}", slug=f"c{i}")
            session.add(cat)
            session.flush()
            session.add(catalog_models.Product(id=i, sku=f"S{i}", name=f"p{i}", description="", price=1, stock_quantity=1, category_id=cat.id))
        session.add(auth_models.User(id=1, email="a@b.vn", password_hash="x", full_name="A"))
        session.commit()
        yield session


def _event(pid, kind, eid):
    return pref_models.PreferenceEvent(user_id=1, product_id=pid, event_id=eid, kind=kind, ts=time.time(), source="chat")


def test_taste_events_reach_the_recommender_and_rejected_items_leave_the_fallback(db, monkeypatch):
    db.add_all([_event(1, "like", "e1"), _event(2, "dislike", "e2")])
    db.commit()
    sent = {}

    async def fake_call(history_skus, k, events=None):
        sent.update(history=history_skus, events=events)
        return None  # recommender down -> category fallback

    monkeypatch.setattr(reco, "_call_recommender", fake_call)
    user = db.get(auth_models.User, 1)
    picked = asyncio.run(reco.get_ai_recommendations_for_user(db, user, limit=8))

    assert {(e["sku"], e["kind"]) for e in sent["events"]} == {("S1", "like"), ("S2", "dislike")}
    assert [p["product"].sku for p in picked] == ["S3"]  # neither the liked nor the disliked product is offered again


def test_anonymous_user_sends_no_events(db, monkeypatch):
    sent = {}

    async def fake_call(history_skus, k, events=None):
        sent["events"] = events
        return None

    monkeypatch.setattr(reco, "_call_recommender", fake_call)
    asyncio.run(reco.get_ai_recommendations_for_user(db, None, limit=3))
    assert sent["events"] == []


def test_recommender_endpoint_merges_likes_into_history_and_bans_dislikes():
    rec_main = importlib.import_module("recommender_app.main") if load_app_package("recommender_app", "recommender") else None
    seen = {}

    class StubPipeline:
        n_items = 3

        def recommend(self, history, k, **kw):
            seen.update(history=history, **kw)
            return type("R", (), {"recommendations": [], "source": "stub"})()

    rec_main.state["pipeline"] = StubPipeline()
    try:
        now = time.time()
        body = {
            "history": ["CART"],
            "k": 5,
            "events": [{"sku": "LIKED", "kind": "like", "ts": now}, {"sku": "HATED", "kind": "dislike", "ts": now}, {"sku": "CART", "kind": "dislike", "ts": now}],
        }
        out = rec_main.recommend(rec_main.RecommendIn(**body))
    finally:
        rec_main.state.clear()
    assert seen["history"] == ["LIKED"]  # liked item acts like a cart item; a disliked cart item is dropped
    assert set(seen["exclude_item_ids"]) == {"HATED", "CART"}
    assert out.history_used == 1 and out.excluded == 2
