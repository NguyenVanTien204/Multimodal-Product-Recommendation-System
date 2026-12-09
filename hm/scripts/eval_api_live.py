"""API / ordering evaluation of the deployed shop (chapter 3, section 3.5). Run ON the VM (stdlib only):
    ssh datn@<ip> python3 - < scripts/eval_api_live.py > api_eval.json   (API_URL overrides the backend address)
Creates throw-away users (eval-*@example.com), temporarily sets the stock of ONE product to 1 for the oversell test,
and removes/restores everything at the end (always, even on error). Prints one JSON document."""
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import os
URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
TAG = f"eval-{int(time.time())}"
EMAIL = lambda s: f"{TAG}-{s}@example.com"  # noqa: E731
PW = "EvalPass#2026"


def psql(sql):
    cmd = ["docker", "exec", "datn-postgres", "sh", "-c", "psql -U $POSTGRES_USER -d mini_market_hm -tAc \"$0\"", sql]
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60).stdout.strip()


def call(method, path, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"content-type": "application/json"}
    if token:
        headers["authorization"] = "Bearer " + token
    req = urllib.request.Request(URL + path, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        raw, code = e.read(), e.code
    ms = (time.perf_counter() - t0) * 1000
    try:
        js = json.loads(raw) if raw else None
    except ValueError:
        js = None
    return code, js, ms


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def lat(v):
    return {"n": len(v), "p50": round(statistics.median(v), 1), "p95": round(pct(v, 0.95), 1), "max": round(max(v), 1)}


out = {"checks": [], "latency": {}}


def check(name, expected, got, ok=None):
    ok = (expected == got) if ok is None else ok
    out["checks"].append({"name": name, "expected": expected, "got": got, "ok": bool(ok)})


stock_restore = {}
try:
    # ---- health
    for p in ("/health", "/chat/health", "/recommendations/health"):
        code, _, _ = call("GET", p)
        check(f"GET {p}", 200, code)

    # ---- auth
    code, _, _ = call("POST", "/auth/register", {"email": EMAIL("a"), "password": PW, "full_name": "Eval A"})
    check("register A", 201, code)
    code, _, _ = call("POST", "/auth/register", {"email": EMAIL("a"), "password": PW, "full_name": "Eval A"})
    check("register duplicate email", 409, code)
    code, _, _ = call("POST", "/auth/register", {"email": EMAIL("b"), "password": PW, "full_name": "Eval B"})
    check("register B", 201, code)
    code, _, _ = call("POST", "/auth/register", {"email": EMAIL("c"), "password": "short", "full_name": "Eval C"})
    check("register weak password", 422, code)
    code, tok_a, _ = call("POST", "/auth/login", {"email": EMAIL("a"), "password": PW})
    check("login A", 200, code)
    code, _, _ = call("POST", "/auth/login", {"email": EMAIL("a"), "password": "wrong-password"})
    check("login wrong password", 401, code)
    code, tok_b, _ = call("POST", "/auth/login", {"email": EMAIL("b"), "password": PW})
    TA, TB = tok_a["access_token"], tok_b["access_token"]
    code, _, _ = call("GET", "/cart")
    check("cart without token", 401, code)
    code, _, _ = call("GET", "/cart", token="not.a.token")
    check("cart with forged token", 401, code)
    code, me, _ = call("GET", "/auth/me", token=TA)
    check("GET /auth/me", 200, code)
    code, _, _ = call("PATCH", "/orders/1/status", {"status": "PAID"}, token=TA)
    check("non-admin changes order status", 403, code)

    # ---- catalog latency
    ms_list, ms_detail, ms_sim, ms_search = [], [], [], []
    ids = []
    for i in range(20):
        code, js, ms = call("GET", f"/catalog/products?page_size=24&page={i + 1}") if False else call("GET", f"/products?page_size=24&page={i + 1}")
        ms_list.append(ms)
        if i == 0:
            check("list products page_size=24", 24, len(js["items"]))
            ids = [p["id"] for p in js["items"]]
    for pid in ids[:10]:
        ms_detail.append(call("GET", f"/products/{pid}")[2])
        code, js, ms = call("GET", f"/recommendations/products/{pid}/similar?limit=10")
        ms_sim.append(ms)
    for q in ("dress", "shirt", "jeans", "hoodie", "sneaker"):
        code, js, ms = call("GET", f"/products?q={q}&page_size=24")
        ms_search.append(ms)
    check("keyword search returns rows", True, js is not None and js["total"] > 0)
    out["latency"].update({"list_24": lat(ms_list), "detail": lat(ms_detail), "similar_10": lat(ms_sim), "keyword_search": lat(ms_search)})
    code, js, _ = call("GET", "/products/999999999")
    check("unknown product", 404, code)

    # ---- cart + checkout of a normal order
    X = psql("select id from products where is_active and stock_quantity >= 20 order by id limit 1 offset 500")
    X = int(X)
    sx0 = int(psql(f"select stock_quantity from products where id={X}"))
    stock_restore[X] = sx0
    code, _, _ = call("POST", "/cart/items", {"product_id": X, "quantity": 2}, token=TA)
    check("add to cart", 200, code)
    code, cart, _ = call("GET", "/cart", token=TA)
    check("cart total = 2 x price", True, abs(float(cart["total_amount"]) - 2 * float(cart["items"][0]["product"]["price"])) < 0.01)
    code, _, _ = call("POST", "/orders/checkout", {"shipping_address": "short"}, token=TB)
    check("checkout with invalid address", 422, code)
    code, _, _ = call("POST", "/orders/checkout", {"shipping_address": "1 Eval Street, Test City"}, token=TB)
    check("checkout with empty cart", 409, code)
    code, order, ms_co = call("POST", "/orders/checkout", {"shipping_address": "1 Eval Street, Test City"}, token=TA)
    check("checkout", 201, code)
    out["latency"]["checkout"] = round(ms_co, 1)
    check("stock decreased by 2", sx0 - 2, int(psql(f"select stock_quantity from products where id={X}")))
    check("order total = 2 x unit price", True, abs(float(order["total_amount"]) - 2 * float(order["items"][0]["unit_price"])) < 0.01)
    code, cart, _ = call("GET", "/cart", token=TA)
    check("cart empty after checkout", 0, len(cart["items"]))
    code, orders, _ = call("GET", "/orders", token=TA)
    check("order history lists the order", 1, len(orders))
    code, orders_b, _ = call("GET", "/orders", token=TB)
    check("other user cannot see it", 0, len(orders_b))

    # ---- oversell: two users race for a product with stock = 1 (5 rounds)
    P = int(psql("select id from products where is_active and stock_quantity >= 20 order by id limit 1 offset 900"))
    sp0 = int(psql(f"select stock_quantity from products where id={P}"))
    stock_restore[P] = sp0
    rounds = []
    for r in range(5):
        psql(f"update products set stock_quantity=1 where id={P}")
        for t in (TA, TB):
            call("DELETE", f"/cart/items/{P}", token=t)
            call("POST", "/cart/items", {"product_id": P, "quantity": 1}, token=t)
        res = {}
        barrier = threading.Barrier(2)

        def go(name, tk):
            barrier.wait()
            res[name] = call("POST", "/orders/checkout", {"shipping_address": "1 Eval Street, Test City"}, token=tk)[0]

        th = [threading.Thread(target=go, args=("A", TA)), threading.Thread(target=go, args=("B", TB))]
        [t.start() for t in th]
        [t.join() for t in th]
        left = int(psql(f"select stock_quantity from products where id={P}"))
        rounds.append({"codes": sorted(res.values()), "stock_left": left})
    out["oversell_rounds"] = rounds
    check("oversell: exactly one 201 and one 409 in every round", True, all(x["codes"] == [201, 409] for x in rounds))
    check("oversell: stock never negative", True, all(x["stock_left"] == 0 for x in rounds))

    # ---- personalised recommendations
    ms_fy = []
    for _ in range(8):
        code, js, ms = call("GET", "/recommendations/for-you?limit=8", token=TA)
        ms_fy.append(ms)
    check("for-you returns 8 products", 8, len(js))
    code, js_anon, ms = call("GET", "/recommendations/for-you?limit=8")
    check("for-you anonymous", 200, code)
    out["latency"]["for_you_user"] = lat(ms_fy)
    out["latency"]["for_you_anonymous"] = round(ms, 1)
finally:
    # cleanup: always
    emails = f"{TAG}-%@example.com"
    uids = psql(f"select string_agg(id::text, ',') from users where email like '{emails}'")
    if uids:
        psql(f"delete from order_items where order_id in (select id from orders where user_id in ({uids}))")
        psql(f"delete from orders where user_id in ({uids})")
        psql(f"delete from cart_items where cart_id in (select id from carts where user_id in ({uids}))")
        psql(f"delete from carts where user_id in ({uids})")
        psql(f"delete from preference_events where user_id in ({uids})")
        psql(f"delete from taste_notes where user_id in ({uids})")
        psql(f"delete from users where id in ({uids})")
    for pid, s in stock_restore.items():
        psql(f"update products set stock_quantity={s} where id={pid}")
    out["cleanup"] = {"users_left": psql(f"select count(*) from users where email like '{emails}'"),
                      "total_users": psql("select count(*) from users"), "total_orders": psql("select count(*) from orders"),
                      "stock_restored": {str(k): psql(f"select stock_quantity from products where id={k}") for k in stock_restore}}
    json.dump(out, sys.stdout, ensure_ascii=False)
