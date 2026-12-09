"""Gửi bộ câu hỏi đánh giá (chat_eval_set.py) tới chatbot ĐANG CHẠY và lưu toàn bộ câu trả lời, để chấm sau.

Chạy trên máy cá nhân, qua đường hầm SSH tới máy ảo (bash deploy/azure/vm.sh tunnel), chỉ dùng thư viện chuẩn:
    python scripts/collect_chat_responses.py --out docs/results/live/chat_responses_2026-10-26.jsonl
Mỗi mục xong là ghi ngay một dòng JSON (có thể dừng giữa chừng, chạy lại sẽ bỏ qua mục đã có). Nghỉ giữa các lượt để không vượt hạn mức
miễn phí của dịch vụ ngôn ngữ.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_eval_set import SET  # noqa: E402


def post(url: str, body: dict, timeout: float = 120.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data, ok = json.load(r), True
    except Exception as e:  # noqa: BLE001
        data, ok = {"error": str(e)}, False
    return data, ok, (time.perf_counter() - t0) * 1000


def compact(d: dict) -> dict:
    prods = []
    for p in d.get("products", []):
        pr = p.get("product", {})
        at = pr.get("attributes") or {}
        prods.append({
            "id": pr.get("id"), "name": pr.get("name"), "price": pr.get("price"), "colour": p.get("colour"),
            "description": (pr.get("description") or "")[:400], "stock": pr.get("stock_quantity"), "price_estimated": p.get("price_estimated"),
            "attributes": {k: at.get(k) for k in ("appearance", "product_group", "section", "department") if at.get(k)},
            "product_type": p.get("product_type"), "audience": p.get("audience"), "avg_rating": p.get("avg_rating"),
            "review_count": p.get("review_count"), "reviews_mock": p.get("reviews_mock"), "reasons": (p.get("reasons") or [])[:3],
            "evidence": [{"tag": e.get("tag"), "rating": e.get("rating"), "text": (e.get("text") or "")[:300], "is_mock": e.get("is_mock")}
                         for e in (p.get("evidence") or [])[:3]],
        })
    meta = d.get("meta", {}) or {}
    return {"reply": d.get("reply"), "action": d.get("action"), "lang": d.get("lang"), "products": prods,
            "filter_chips": d.get("filter_chips"), "suggestions": d.get("suggestions"), "warnings": d.get("warnings"),
            "agent": meta.get("agent"), "agent_error": meta.get("agent_error"), "n_steps": len(meta.get("steps", []) or []),
            "timings_ms": meta.get("timings_ms")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pause", type=float, default=4.5, help="giây nghỉ giữa các lượt (giữ dưới hạn mức miễn phí)")
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N mục đầu (thử)")
    a = ap.parse_args()
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    items = SET[: a.limit] if a.limit else SET
    t_start = time.time()
    for k, item in enumerate(items, 1):
        if item["id"] in done:
            continue
        sid = f"judge-{item['id']}-{int(time.time())}"
        turns = []
        for q in item["turns"]:
            d, ok, ms = post(a.base + "/chat", {"message": q, "session_id": sid})
            turns.append({"user": q, "ok": ok, "ms": round(ms), **(compact(d) if ok else {"error": d.get("error")})})
            time.sleep(a.pause)
        row = {"id": item["id"], "cat": item["cat"], "expect": item["expect"], "check": item.get("check"), "session": sid, "turns": turns}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{k}/{len(items)}] {item['id']} {len(turns)} turns  ({time.time() - t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
