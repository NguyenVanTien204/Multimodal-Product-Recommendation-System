"""Checkout (apps/backend/app/orders): the stock check must use the row read AFTER the lock, not the copy loaded with the cart."""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("passlib")
pytest.importorskip("jose")
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.orm import Session as OrmSession, sessionmaker  # noqa: E402

from tests._apps import load_app_package  # noqa: E402

load_app_package("backend_app", "backend")
main = importlib.import_module("backend_app.main")
database = importlib.import_module("backend_app.core.database")
catalog_models = importlib.import_module("backend_app.catalog.models")
for module in ("auth", "cart", "orders", "preferences"):  # register every table on Base.metadata
    importlib.import_module(f"backend_app.{module}.models")

ADDRESS = "1 Test Street, Test City"


@pytest.fixture
def shop(tmp_path):
    """File-backed SQLite so a second connection can commit while the request's session is mid-checkout."""
    engine = create_engine(f"sqlite:///{tmp_path / 'shop.db'}", connect_args={"check_same_thread": False})
    database.Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    state = {"before_lock": None}  # callable run once, just before the FOR UPDATE query of the checkout

    class HookedSession(OrmSession):
        def scalars(self, statement, *args, **kwargs):
            if getattr(statement, "_for_update_arg", None) is not None:  # the FOR UPDATE select of the checkout
                hook, state["before_lock"] = state["before_lock"], None
                if hook:
                    hook()
            return super().scalars(statement, *args, **kwargs)

    HookedFactory = sessionmaker(bind=engine, class_=HookedSession, autoflush=False, expire_on_commit=False)

    def override_db():
        db = HookedFactory()
        try:
            yield db
        finally:
            db.close()

    main.app.dependency_overrides[database.get_db] = override_db
    with Session() as db:
        db.add(catalog_models.Product(id=1, sku="S1", name="Last one", description="d", price=100000, stock_quantity=1, is_active=True))
        db.add(catalog_models.Product(id=2, sku="S2", name="Plenty", description="d", price=50000, stock_quantity=10, is_active=True))
        db.commit()
    client = TestClient(main.app)

    def login(name):
        email = f"{name}@example.com"
        assert client.post("/auth/register", json={"email": email, "password": "Passw0rd!x", "full_name": name.title() + " Tester"}).status_code == 201
        token = client.post("/auth/login", json={"email": email, "password": "Passw0rd!x"}).json()["access_token"]
        return {"authorization": f"Bearer {token}"}

    yield client, engine, state, login
    main.app.dependency_overrides.clear()


def stock(engine, product_id):
    with engine.connect() as conn:
        return conn.execute(text("select stock_quantity from products where id=:i"), {"i": product_id}).scalar_one()


def test_checkout_decrements_stock_and_empties_cart(shop):
    client, engine, _, login = shop
    headers = login("alice")
    client.post("/cart/items", json={"product_id": 2, "quantity": 3}, headers=headers)
    r = client.post("/orders/checkout", json={"shipping_address": ADDRESS}, headers=headers)
    assert r.status_code == 201 and float(r.json()["total_amount"]) == 150000
    assert stock(engine, 2) == 7
    assert client.get("/cart", headers=headers).json()["items"] == []


def test_checkout_with_empty_cart_or_bad_address_is_rejected(shop):
    client, _, _, login = shop
    headers = login("bob")
    assert client.post("/orders/checkout", json={"shipping_address": ADDRESS}, headers=headers).status_code == 409
    assert client.post("/orders/checkout", json={"shipping_address": "short"}, headers=headers).status_code == 422


def test_stock_taken_by_another_order_while_waiting_for_the_lock_is_not_sold_twice(shop):
    """Simulates the losing side of a race: another checkout commits (stock 1 -> 0) after this request read its cart
    but before it gets the row lock. The check must see stock 0 and answer 409; with a stale copy it would sell the item again."""
    client, engine, state, login = shop
    headers = login("carol")
    client.post("/cart/items", json={"product_id": 1, "quantity": 1}, headers=headers)

    def other_checkout_commits_first():
        with engine.begin() as conn:
            conn.execute(text("update products set stock_quantity=0 where id=1"))

    state["before_lock"] = other_checkout_commits_first
    r = client.post("/orders/checkout", json={"shipping_address": ADDRESS}, headers=headers)
    assert r.status_code == 409
    assert stock(engine, 1) == 0  # never negative, never "sold" twice
    with engine.connect() as conn:
        assert conn.execute(text("select count(*) from orders")).scalar_one() == 0
