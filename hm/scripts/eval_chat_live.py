"""Live chatbot evaluation of the deployed shop (chapter 3, section 3.4). Run ON the VM (stdlib only):
    ssh datn@<ip> python3 - < scripts/eval_chat_live.py > chat_eval.json
Talks to the backend gateway at http://127.0.0.1:8000/chat and uses the real LLM (about 80 requests, ~7 minutes, throttled).
Part A: structured-constraint compliance of search results. Part B: groundedness of the written reply. Part C: multi-turn scenarios. Part D: repeated search+explain (how often the ReAct agent falls back to rules).
Writes one JSON document to stdout."""
import json
import re
import statistics
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000"
PAUSE = 4.5  # stay under the free-tier request rate of the LLM


def chat(body):
    req = urllib.request.Request(URL + "/chat", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.load(r)
        ok = True
    except Exception as e:  # noqa: BLE001
        data, ok = {"error": str(e)}, False
    ms = (time.perf_counter() - t0) * 1000
    time.sleep(PAUSE)
    return data, ms, ok


def money_values(text):
    vals = []
    for m in re.finditer(r"(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:₫|VND|vnd|đ(?![^\W\d_])|k(?![^\W\d_]))", text):
        v = int(re.sub(r"[.,]", "", m.group(1)))
        if m.group(0).strip().endswith("k") and v < 10000:
            v *= 1000
        vals.append(v)
    return vals


def grounding(d):
    """Checks that only need the response itself (the same properties the harness verifies in code)."""
    reply = d.get("reply", "")
    prods = d.get("products", [])
    prices = {int(round(float(p["product"]["price"]))) for p in prods}
    amounts = money_values(reply)
    bad_money = [a for a in amounts if a not in prices]
    tags = re.findall(r"\[P(\d+)\]", reply)
    bad_p = [t for t in tags if not (1 <= int(t) <= len(prods))]
    rtags = re.findall(r"\[R(\d+)\.(\d+)\]", reply)
    bad_r = []
    for a, b in rtags:
        a, b = int(a), int(b)
        if not (1 <= a <= len(prods)) or not any(e.get("tag") == f"R{a}.{b}" for e in prods[a - 1].get("evidence", [])):
            bad_r.append(f"R{a}.{b}")
    urls = re.findall(r"https?://\S+", reply)
    return {"amounts": len(amounts), "bad_amounts": bad_money, "p_tags": len(tags), "bad_p_tags": bad_p,
            "r_tags": len(rtags), "bad_r_tags": bad_r, "urls": len(urls)}


# ---------------------------------------------------------------- Part A
QUERIES = [
    ("áo thun nam màu đen", "men", ["black"], ["t-shirt", "tee"], None),
    ("áo thun trắng cho nam", "men", ["white"], ["t-shirt", "tee"], None),
    ("váy nữ màu đỏ", "women", ["red"], ["dress", "skirt"], None),
    ("đầm đen nữ dưới 700k", "women", ["black"], ["dress"], 700000),
    ("quần jean nam màu xanh", "men", ["blue"], ["trousers", "jeans", "denim"], None),
    ("áo hoodie nam", "men", [], ["hood", "sweater"], None),
    ("white blouse for women", "women", ["white"], ["blouse", "shirt", "top"], None),
    ("black dress for women under 600000", "women", ["black"], ["dress"], 600000),
    ("áo khoác nam màu be", "men", ["beige"], ["jacket", "coat"], None),
    ("quần short nữ màu đen", "women", ["black"], ["shorts"], None),
    ("áo len nữ màu xám", "women", ["grey", "gray"], ["sweater", "jumper", "cardigan"], None),
    ("giày sneaker trắng", None, ["white"], ["sneaker", "shoe", "trainer"], None),
    ("áo sơ mi nam dưới 400k", "men", [], ["shirt"], 400000),
    ("đồ ngủ nữ màu hồng", "women", ["pink"], ["pyjama", "nightwear", "pajama", "sleep"], None),
]


def part_a():
    rows = []
    for q, aud, cols, types, cap in QUERIES:
        d, ms, ok = chat({"message": q})
        prods = d.get("products", [])[:5]
        n = len(prods)
        def hit(p):
            name = (p["product"]["name"] + " " + (p.get("product_type") or "")).lower()
            return {
                "aud": (aud is None) or (p.get("audience") == aud),
                "col": (not cols) or any(c in (p.get("colour") or "").lower() for c in cols),
                "typ": (not types) or any(t in name for t in types),
                "price": (cap is None) or float(p["product"]["price"]) <= cap,
            }
        hs = [hit(p) for p in prods]
        rows.append({"q": q, "ok": ok, "ms": round(ms), "n": n, "agent": d.get("meta", {}).get("agent"),
                     "aud": sum(h["aud"] for h in hs), "col": sum(h["col"] for h in hs), "typ": sum(h["typ"] for h in hs),
                     "price": sum(h["price"] for h in hs), "grounding": grounding(d) if ok else None,
                     "sample": [[p["product"]["name"], p.get("colour"), p.get("product_type"), p.get("audience"), float(p["product"]["price"])] for p in prods[:3]],
                     "timings": d.get("meta", {}).get("timings_ms"), "reply": d.get("reply"), "cap": cap, "agent_error": d.get("meta", {}).get("agent_error")})
    return rows


# ---------------------------------------------------------------- Part C
def turn(sid, msg, **extra):
    d, ms, ok = chat({"message": msg, "session_id": sid, **extra})
    return d, ms, ok


def part_c():
    out = []
    sid = "eval-" + str(int(time.time()))
    def rec(label, d, ms, ok, extra=None):
        prods = d.get("products", [])
        r = {"label": label, "ok": ok, "ms": round(ms), "action": d.get("action"), "agent": d.get("meta", {}).get("agent"),
             "steps": len(d.get("meta", {}).get("steps", []) or []), "n_products": len(prods),
             "prices": [float(p["product"]["price"]) for p in prods], "ids": [p["product"]["id"] for p in prods],
             "chips": d.get("filter_chips"), "grounding": grounding(d) if ok else None, "warnings": d.get("warnings"),
             "reply": (d.get("reply") or "")[:500]}
        if extra:
            r.update(extra)
        out.append(r)
        return r
    d1, m1, o1 = turn(sid, "tìm áo sơ mi trắng nam"); r1 = rec("search", d1, m1, o1)
    d2, m2, o2 = turn(sid, "rẻ hơn"); r2 = rec("refine_cheaper", d2, m2, o2, {"max_before": max(r1["prices"] or [0]), "max_after": max(rec_p for rec_p in (d2 and [float(p['product']['price']) for p in d2.get('products', [])] or [0]))})
    d3, m3, o3 = turn(sid, "tại sao gợi ý sản phẩm 1?"); rec("explain", d3, m3, o3)
    d4, m4, o4 = turn(sid, "so sánh sản phẩm 1 và 2"); rec("compare", d4, m4, o4)
    first_ids = [p["product"]["id"] for p in d2.get("products", [])]
    d5, m5, o5 = turn(sid, "không thích cái số 2"); rec("dislike", d5, m5, o5, {"disliked_id": first_ids[1] if len(first_ids) > 1 else None})
    d6, m6, o6 = turn(sid, "tìm áo sơ mi trắng nam khác"); r6 = rec("search_after_dislike", d6, m6, o6, {"disliked_id": first_ids[1] if len(first_ids) > 1 else None})
    r6["disliked_still_shown"] = bool(first_ids[1:2] and first_ids[1] in r6["ids"])
    d7, m7, o7 = chat({"message": "xin chào"}); rec("greeting", d7, m7, o7)
    d8, m8, o8 = chat({"message": "hôm nay thời tiết ở Hà Nội thế nào?"}); rec("off_topic", d8, m8, o8)
    d9, m9, o9 = chat({"message": "tìm cho tôi iPhone 15 Pro Max"}); rec("not_in_catalog", d9, m9, o9)
    d10, m10, o10 = chat({"message": "white shirt for men under 300000"}); rec("english_filter", d10, m10, o10)
    d11, m11, o11 = chat({"message": "đồ cho bé gái màu hồng"}); rec("kids", d11, m11, o11)
    return out


# ---------------------------------------------------------------- Part C
def turn(sid, msg, **extra):
    d, ms, ok = chat({"message": msg, "session_id": sid, **extra})
    return d, ms, ok


def part_c():
    out = []
    sid = "eval-" + str(int(time.time()))
    def rec(label, d, ms, ok, extra=None):
        prods = d.get("products", [])
        r = {"label": label, "ok": ok, "ms": round(ms), "action": d.get("action"), "agent": d.get("meta", {}).get("agent"),
             "steps": len(d.get("meta", {}).get("steps", []) or []), "n_products": len(prods),
             "prices": [float(p["product"]["price"]) for p in prods], "ids": [p["product"]["id"] for p in prods],
             "chips": d.get("filter_chips"), "grounding": grounding(d) if ok else None, "warnings": d.get("warnings"),
             "reply": (d.get("reply") or "")[:500]}
        if extra:
            r.update(extra)
        out.append(r)
        return r
    d1, m1, o1 = turn(sid, "tìm áo sơ mi trắng nam"); r1 = rec("search", d1, m1, o1)
    d2, m2, o2 = turn(sid, "rẻ hơn"); r2 = rec("refine_cheaper", d2, m2, o2, {"max_before": max(r1["prices"] or [0]), "max_after": max(rec_p for rec_p in (d2 and [float(p['product']['price']) for p in d2.get('products', [])] or [0]))})
    d3, m3, o3 = turn(sid, "tại sao gợi ý sản phẩm 1?"); rec("explain", d3, m3, o3)
    d4, m4, o4 = turn(sid, "so sánh sản phẩm 1 và 2"); rec("compare", d4, m4, o4)
    first_ids = [p["product"]["id"] for p in d2.get("products", [])]
    d5, m5, o5 = turn(sid, "không thích cái số 2"); rec("dislike", d5, m5, o5, {"disliked_id": first_ids[1] if len(first_ids) > 1 else None})
    d6, m6, o6 = turn(sid, "tìm áo sơ mi trắng nam khác"); r6 = rec("search_after_dislike", d6, m6, o6, {"disliked_id": first_ids[1] if len(first_ids) > 1 else None})
    r6["disliked_still_shown"] = bool(first_ids[1:2] and first_ids[1] in r6["ids"])
    d7, m7, o7 = chat({"message": "xin chào"}); rec("greeting", d7, m7, o7)
    d8, m8, o8 = chat({"message": "hôm nay thời tiết ở Hà Nội thế nào?"}); rec("off_topic", d8, m8, o8)
    d9, m9, o9 = chat({"message": "tìm cho tôi iPhone 15 Pro Max"}); rec("not_in_catalog", d9, m9, o9)
    d10, m10, o10 = chat({"message": "white shirt for men under 300000"}); rec("english_filter", d10, m10, o10)
    d11, m11, o11 = chat({"message": "đồ cho bé gái màu hồng"}); rec("kids", d11, m11, o11)
    return out


def part_d():
    rows = []
    for i in range(5):
        sid = f"evald-{int(time.time())}-{i}"
        d1, m1, o1 = turn(sid, "tìm áo thun nữ màu trắng")
        d2, m2, o2 = turn(sid, "tại sao gợi ý sản phẩm 1?")
        meta = d2.get("meta", {})
        rows.append({"search_ms": round(m1), "search_agent": d1.get("meta", {}).get("agent"), "explain_ms": round(m2), "explain_agent": meta.get("agent"),
                     "agent_error": meta.get("agent_error"), "explain_action": d2.get("action"), "grounding": grounding(d2) if o2 else None,
                     "steps": len(meta.get("steps", []) or [])})
    return rows


if __name__ == "__main__":
    t0 = time.time()
    res = {"part_a": part_a(), "part_c": part_c(), "part_d": part_d(), "wall_s": round(time.time() - t0)}
    json.dump(res, sys.stdout, ensure_ascii=False)
