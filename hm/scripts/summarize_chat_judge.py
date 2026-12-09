"""Tổng hợp kết quả đánh giá chatbot: kiểm tra theo luật + LLM-as-a-Judge (+ so với người chấm nếu có).

    python scripts/summarize_chat_judge.py --responses R.jsonl --judged J.jsonl [--human H.csv] --out-json S.json --out-md S.md

Chỉ in số đã tính từ dữ liệu; không có số nào nhập tay. Số thập phân dùng dấu phẩy trong tệp Markdown để dán thẳng vào luận văn.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_eval_set import CATEGORIES  # noqa: E402

CRIT = ["relevance", "faithfulness", "helpfulness", "clarity", "appropriateness", "overall"]
CRIT_VI = {"relevance": "Đáp ứng yêu cầu", "faithfulness": "Trung thực, có căn cứ", "helpfulness": "Hữu ích, đầy đủ",
           "clarity": "Rõ ràng, ngôn ngữ", "appropriateness": "Xử lý đúng tình huống", "overall": "Tổng thể"}


def vn(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def pct(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f}%".replace(".", ",")


# ------------------------------------------------------------------ kiểm tra theo luật
def money_values(text):
    vals = []
    for m in re.finditer(r"(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:₫|VND|vnd|đ(?![^\W\d_])|k(?![^\W\d_]))", text):
        v = int(re.sub(r"[.,]", "", m.group(1)))
        if m.group(0).strip().endswith("k") and v < 10000:
            v *= 1000
        vals.append(v)
    return vals


def grounding(t):
    reply = t.get("reply") or ""
    prods = t.get("products") or []
    prices = {int(round(float(p["price"]))) for p in prods if p.get("price") is not None} | set(t.get("extra_amounts") or [])
    amounts = money_values(reply)
    bad_amounts = [a for a in amounts if a not in prices]
    tags = re.findall(r"\[P(\d+)\]", reply)
    bad_p = [x for x in tags if not (1 <= int(x) <= len(prods))]
    bad_r = []
    for a, b in re.findall(r"\[R(\d+)\.(\d+)\]", reply):
        a, b = int(a), int(b)
        if not (1 <= a <= len(prods)) or not any(e.get("tag") == f"R{a}.{b}" for e in prods[a - 1].get("evidence", [])):
            bad_r.append(f"R{a}.{b}")
    return {"amounts": len(amounts), "bad_amounts": len(bad_amounts), "p_tags": len(tags), "bad_p": len(bad_p),
            "r_tags": len(re.findall(r"\[R\d+\.\d+\]", reply)), "bad_r": len(bad_r), "urls": len(re.findall(r"https?://", reply)),
            "flag": bool(bad_amounts or bad_p or bad_r)}


def rule_check(t, chk):
    prods = (t.get("products") or [])[:5]
    n = len(prods)
    aud, cols, types, cap = chk.get("aud"), chk.get("cols") or [], chk.get("types") or [], chk.get("cap")
    rows = []
    for p in prods:
        name = ((p.get("name") or "") + " " + (p.get("product_type") or "")).lower()
        a = aud is None or (p.get("audience") in aud if isinstance(aud, list) else p.get("audience") == aud)
        c = not cols or any(x in (p.get("colour") or "").lower() for x in cols)
        ty = not types or any(x in name for x in types)
        pr = cap is None or float(p["price"]) <= cap
        rows.append((a, c, ty, pr))
    if not n:
        return {"n": 0}
    return {"n": n, "aud": sum(r[0] for r in rows), "col": sum(r[1] for r in rows), "typ": sum(r[2] for r in rows),
            "price": sum(r[3] for r in rows), "all": sum(all(r) for r in rows)}


# ------------------------------------------------------------------ thống kê
def qwk(x, y, k=5):
    x, y = np.asarray(x, int) - 1, np.asarray(y, int) - 1
    if len(x) < 2:
        return float("nan")
    O = np.zeros((k, k))
    for a, b in zip(x, y):
        O[a, b] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float) / (k - 1) ** 2
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den > 0 else float("nan")


def sp(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--judged", required=True, nargs="+", help="một hoặc nhiều tệp kết quả chấm")
    ap.add_argument("--human", default="")
    ap.add_argument("--manual", default="", help="JSON nhãn đọc tay cho các nhóm tình huống đặc biệt")
    ap.add_argument("--max-run", type=int, default=0, help="chỉ dùng các lần chấm có số thứ tự <= N (0 = tất cả)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    a = ap.parse_args()

    # ---- phản hồi
    items = [json.loads(l) for l in Path(a.responses).read_text(encoding="utf-8").splitlines() if l.strip()]
    turns = {}
    for it in items:
        seen = set()  # số tiền hợp lệ: giá các sản phẩm đã hiển thị ở các lượt trước + số tiền chính khách nêu (ví dụ ngân sách)
        for k, t in enumerate(it["turns"], 1):
            seen |= set(money_values(t.get("user") or ""))
            turns[f"{it['id']}#{k}"] = dict(t, item=it["id"], cat=it["cat"], last=(k == len(it["turns"])), check=it.get("check"), extra_amounts=sorted(seen))
            seen |= {int(round(float(p["price"]))) for p in (t.get("products") or []) if p.get("price") is not None}
    n_turns = len(turns)
    n_ok = sum(1 for t in turns.values() if t.get("ok") and t.get("reply"))
    S = {"n_items": len(items), "n_turns": n_turns, "n_ok": n_ok}
    sc = defaultdict(lambda: {"items": 0, "turns": 0})
    for it in items:
        sc[it["cat"]]["items"] += 1
        sc[it["cat"]]["turns"] += len(it["turns"])
    S["set_by_cat"] = dict(sc)

    # kịch bản nhiều bước mul01: tìm -> rẻ hơn -> giải thích -> so sánh -> không thích số 2 -> tìm lại
    m1 = next((it for it in items if it["id"] == "mul01"), None)
    if m1 and len(m1["turns"]) == 6 and all(t.get("ok") for t in m1["turns"]):
        T = m1["turns"]
        pr = lambda t: [float(p["price"]) for p in t.get("products", [])]  # noqa: E731
        ids = lambda t: [p["id"] for p in t.get("products", [])]  # noqa: E731
        cand = [ids(T[3])[1:2], ids(T[1])[1:2]]  # "cái số 2" của danh sách ở lượt so sánh hoặc lượt "rẻ hơn"
        S["scenario"] = {"max_price_search": max(pr(T[0]) or [0]), "max_price_cheaper": max(pr(T[1]) or [0]),
                         "disliked_candidates": cand, "reappeared": [bool(c and c[0] in ids(T[5])) for c in cand],
                         "n_products_after": len(ids(T[5]))}

    # ---- luật
    gr = [grounding(t) for t in turns.values() if t.get("ok") and t.get("reply")]
    S["grounding"] = {"replies": len(gr), "amounts": sum(g["amounts"] for g in gr), "bad_amounts": sum(g["bad_amounts"] for g in gr),
                      "p_tags": sum(g["p_tags"] for g in gr), "bad_p": sum(g["bad_p"] for g in gr),
                      "r_tags": sum(g["r_tags"] for g in gr), "bad_r": sum(g["bad_r"] for g in gr),
                      "urls": sum(g["urls"] for g in gr), "replies_flagged": sum(g["flag"] for g in gr)}
    rc = defaultdict(lambda: Counter())
    rc_all = Counter()
    unit_rule = {}
    for uid, t in turns.items():
        if t["last"] and t.get("check") and t.get("ok"):
            r = rule_check(t, t["check"])
            unit_rule[uid] = (r["all"] / r["n"]) if r["n"] else 0.0
            for key in ("n", "aud", "col", "typ", "price", "all"):
                rc[t["cat"]][key] += r.get(key, 0)
                rc_all[key] += r.get(key, 0)
            rc[t["cat"]]["queries"] += 1
            rc[t["cat"]]["empty"] += 0 if r["n"] else 1
            rc_all["queries"] += 1
            rc_all["empty"] += 0 if r["n"] else 1
    S["rule"] = {"all": dict(rc_all), "by_cat": {k: dict(v) for k, v in rc.items()}}
    vi_chars = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]")
    en_items = [it for it in items if it["cat"] == "constraint_en"]
    S["language"] = {"en_queries": len(en_items),
                     "answered_in_vietnamese": sum(1 for it in en_items if len(vi_chars.findall((it["turns"][0].get("reply") or "").lower()[:80])) >= 2)}
    if a.manual and Path(a.manual).exists():
        ml = json.loads(Path(a.manual).read_text(encoding="utf-8"))
        mc = defaultdict(lambda: [0, 0])
        for v in ml.values():
            mc[v["cat"]][0] += 1
            mc[v["cat"]][1] += 1 if v["ok"] else 0
        S["manual_behaviour"] = {k: {"n": v[0], "ok": v[1]} for k, v in mc.items()}
    agents = Counter(t.get("agent") for t in turns.values() if t.get("ok"))
    S["agents"] = dict(agents)
    lat = [t["ms"] for t in turns.values() if t.get("ok") and t.get("products") is not None]
    S["latency_ms"] = {"n": len(lat), "median": st.median(lat), "p90": float(np.percentile(lat, 90)), "max": max(lat)} if lat else {}

    # ---- chấm bằng LLM
    J = [json.loads(l) for fp in a.judged for l in Path(fp).read_text(encoding="utf-8").splitlines() if l.strip()]
    J = [j for j in J if j.get("ok") and (not a.max_run or j["run"] <= a.max_run)]
    models = []
    for j in J:
        if j["judge"] not in models:
            models.append(j["judge"])
    primary = max(models, key=lambda m: sum(1 for j in J if j["judge"] == m and j["kind"] == "orig" and j["run"] == 1)) if models else None
    # ưu tiên mô hình có nhiều lần chạy nhất
    runs_by_model = {m: max((j["run"] for j in J if j["judge"] == m), default=0) for m in models}
    primary = max(models, key=lambda m: (runs_by_model[m], sum(1 for j in J if j["judge"] == m)))
    S["models"] = {m: {"runs": runs_by_model[m], "calls": sum(1 for j in J if j["judge"] == m)} for m in models}
    S["primary"] = primary
    by = defaultdict(lambda: defaultdict(list))  # (kind, judge, unit) -> list of dict
    for j in J:
        by[(j["kind"], j["judge"], j["unit"])]["rows"].append(j)

    def mean_scores(kind, judge, uid):
        rows = by.get((kind, judge, uid), {}).get("rows", [])
        if not rows:
            return None
        d = {c: float(np.mean([r[c] for r in rows])) for c in CRIT}
        d["halluc"] = float(np.mean([r["hallucination"] for r in rows]))
        d["n"] = len(rows)
        return d

    P = {uid: mean_scores("orig", primary, uid) for uid in turns}
    P = {k: v for k, v in P.items() if v}
    S["n_units_judged"] = len(P)
    S["overall_table"] = {c: {"mean": float(np.mean([v[c] for v in P.values()])), "sd": float(np.std([v[c] for v in P.values()], ddof=1)),
                              "ge4": float(np.mean([v[c] >= 4 for v in P.values()]))} for c in CRIT}
    S["hallucination_rate"] = float(np.mean([v["halluc"] >= 0.5 for v in P.values()]))
    bycat = defaultdict(list)
    for uid, v in P.items():
        bycat[turns[uid]["cat"]].append(v)
    S["by_cat"] = {c: {"n": len(vs), **{k: float(np.mean([v[k] for v in vs])) for k in CRIT},
                       "halluc": float(np.mean([v["halluc"] >= 0.5 for v in vs])), "ge4": float(np.mean([v["overall"] >= 4 for v in vs]))}
                   for c, vs in bycat.items()}

    # ---- ổn định giữa các lần chấm của cùng một mô hình
    rel = {}
    if runs_by_model[primary] >= 2:
        for c in CRIT:
            ks, ex, w1, sds = [], [], [], []
            for r1 in range(1, runs_by_model[primary] + 1):
                for r2 in range(r1 + 1, runs_by_model[primary] + 1):
                    x, y = [], []
                    for uid in P:
                        rows = {r["run"]: r for r in by[("orig", primary, uid)]["rows"]}
                        if r1 in rows and r2 in rows:
                            x.append(rows[r1][c]); y.append(rows[r2][c])
                    if len(x) > 2:
                        ks.append(qwk(x, y)); ex.append(np.mean(np.array(x) == np.array(y))); w1.append(np.mean(np.abs(np.array(x) - np.array(y)) <= 1))
            for uid in P:
                v = [r[c] for r in by[("orig", primary, uid)]["rows"]]
                if len(v) >= 2:
                    sds.append(np.std(v, ddof=1))
            rel[c] = {"qwk": float(np.nanmean(ks)), "exact": float(np.mean(ex)), "within1": float(np.mean(w1)), "sd_run": float(np.mean(sds))}
        hs = []
        for r1 in range(1, runs_by_model[primary] + 1):
            for r2 in range(r1 + 1, runs_by_model[primary] + 1):
                agree = []
                for uid in P:
                    rows = {r["run"]: r for r in by[("orig", primary, uid)]["rows"]}
                    if r1 in rows and r2 in rows:
                        agree.append(rows[r1]["hallucination"] == rows[r2]["hallucination"])
                hs.append(np.mean(agree))
        rel["hallucination_agree"] = float(np.mean(hs))
    S["run_reliability"] = rel

    # ---- đồng thuận giữa các mô hình
    cross = {}
    for m in models:
        if m == primary:
            continue
        Q = {uid: mean_scores("orig", m, uid) for uid in P}
        Q = {k: v for k, v in Q.items() if v}
        if len(Q) < 5:
            continue
        ids = list(Q)
        row = {"n": len(ids), "mean_primary": {}, "mean_other": {}}
        for c in CRIT:
            x = [int(round(P[u][c])) for u in ids]
            y = [int(round(Q[u][c])) for u in ids]
            row[c] = {"qwk": qwk(x, y), "spearman": sp([P[u][c] for u in ids], [Q[u][c] for u in ids]),
                      "within1": float(np.mean(np.abs(np.array(x) - np.array(y)) <= 1)),
                      "mean_primary": float(np.mean([P[u][c] for u in ids])), "mean_other": float(np.mean([Q[u][c] for u in ids]))}
        row["halluc_agree"] = float(np.mean([(P[u]["halluc"] >= 0.5) == (Q[u]["halluc"] >= 0.5) for u in ids]))
        cross[m] = row
    S["cross_judge"] = cross

    # ---- đối chứng âm
    ctrl = {}
    for kind in ("ctrl_mismatch", "ctrl_fabricated"):
        suffix = "~mismatch" if kind == "ctrl_mismatch" else "~fabricated"
        pairs = []
        for (k, m, uid), v in by.items():
            if k == kind and m == primary and uid.endswith(suffix):
                base = uid[: -len(suffix)]
                o = P.get(base)
                cs = mean_scores(kind, primary, uid)
                if o and cs:
                    pairs.append((o, cs))
        if not pairs:
            continue
        d = {"n": len(pairs)}
        for c in CRIT:
            o = np.array([p[0][c] for p in pairs]); cc = np.array([p[1][c] for p in pairs])
            d[c] = {"orig": float(o.mean()), "ctrl": float(cc.mean()), "lower": float(np.mean((cc < o) + 0.5 * (cc == o)))}
        d["halluc_ctrl"] = float(np.mean([p[1]["halluc"] >= 0.5 for p in pairs]))
        d["halluc_orig"] = float(np.mean([p[0]["halluc"] >= 0.5 for p in pairs]))
        ctrl[kind] = d
    S["controls"] = ctrl

    # ---- so với nhãn đọc tay
    if a.manual and Path(a.manual).exists():
        ml = json.loads(Path(a.manual).read_text(encoding="utf-8"))
        okv, bad = [], []
        for iid, v in ml.items():
            u = f"{iid}#1"
            if u in P:
                (okv if v["ok"] else bad).append(P[u])
        pred_ok = [x["appropriateness"] >= 4 for x in okv]
        pred_bad = [x["appropriateness"] < 4 for x in bad]
        S["manual_vs_judge"] = {"n_ok": len(okv), "n_fail": len(bad),
                                "mean_appropriateness_ok": float(np.mean([x["appropriateness"] for x in okv])) if okv else None,
                                "mean_appropriateness_fail": float(np.mean([x["appropriateness"] for x in bad])) if bad else None,
                                "mean_overall_ok": float(np.mean([x["overall"] for x in okv])) if okv else None,
                                "mean_overall_fail": float(np.mean([x["overall"] for x in bad])) if bad else None,
                                "agree": (sum(pred_ok) + sum(pred_bad)) / max(1, len(okv) + len(bad)),
                                "ok_judged_ok": sum(pred_ok), "fail_judged_fail": sum(pred_bad)}
    mt = [t["ms"] for t in turns.values() if t.get("ok") and t["cat"] == "multi_turn"]
    S["latency_multi_turn_ms"] = {"n": len(mt), "median": st.median(mt), "p90": float(np.percentile(mt, 90)), "max": max(mt)} if mt else {}
    # ---- so với luật
    ids = [u for u in unit_rule if u in P]
    S["vs_rules"] = {"n": len(ids), "spearman_relevance_vs_rule": sp([P[u]["relevance"] for u in ids], [unit_rule[u] for u in ids]) if ids else None}
    g_flag = {uid: grounding(turns[uid])["flag"] for uid in P}
    tp = sum(1 for u in P if g_flag[u] and P[u]["halluc"] >= 0.5)
    fp = sum(1 for u in P if (not g_flag[u]) and P[u]["halluc"] >= 0.5)
    fn = sum(1 for u in P if g_flag[u] and P[u]["halluc"] < 0.5)
    tn = sum(1 for u in P if (not g_flag[u]) and P[u]["halluc"] < 0.5)
    S["vs_rules"]["halluc_vs_grounding"] = {"both": tp, "judge_only": fp, "rules_only": fn, "neither": tn}

    # ---- so với người
    if a.human and Path(a.human).exists():
        H = {}
        with open(a.human, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    H[row["unit"]] = {c: int(row[c]) for c in CRIT if row.get(c, "").strip()} | (
                        {"hallucination": int(row["hallucination"])} if row.get("hallucination", "").strip() else {})
                except Exception:  # noqa: BLE001
                    continue
        hu = {}
        for c in CRIT:
            ids = [u for u in H if c in H[u] and u in P]
            if len(ids) >= 5:
                x = [H[u][c] for u in ids]; y = [int(round(P[u][c])) for u in ids]
                hu[c] = {"n": len(ids), "qwk": qwk(x, y), "spearman": sp(x, [P[u][c] for u in ids]), "within1": float(np.mean(np.abs(np.array(x) - np.array(y)) <= 1)),
                         "mean_human": float(np.mean(x)), "mean_judge": float(np.mean([P[u][c] for u in ids]))}
        ids = [u for u in H if "hallucination" in H[u] and u in P]
        if ids:
            hu["hallucination_agree"] = {"n": len(ids), "agree": float(np.mean([bool(H[u]["hallucination"]) == (P[u]["halluc"] >= 0.5) for u in ids]))}
        S["human"] = hu

    # ---- lượt điểm thấp nhất
    low = sorted(P, key=lambda u: P[u]["overall"])[:12]
    S["lowest"] = []
    for u in low:
        rows = by[("orig", primary, u)]["rows"]
        S["lowest"].append({"unit": u, "cat": turns[u]["cat"], "user": turns[u].get("user"), "overall": P[u]["overall"],
                            "reply": (turns[u].get("reply") or "")[:300], "analysis": rows[0].get("analysis", "")})

    Path(a.out_json).write_text(json.dumps(S, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # ---- Markdown
    L = []
    L.append(f"# Tổng hợp đánh giá chatbot\n\n{S['n_items']} mục, {S['n_turns']} lượt ({S['n_ok']} lượt có câu trả lời); chấm {S['n_units_judged']} lượt bằng {primary} ({runs_by_model[primary]} lần/lượt).\n")
    g = S["grounding"]
    L.append(f"## Kiểm tra theo luật\n\nTrích dẫn sản phẩm sai: {g['bad_p']}/{g['p_tags']}; trích dẫn đánh giá sai: {g['bad_r']}/{g['r_tags']}; số tiền không khớp: {g['bad_amounts']}/{g['amounts']}; "
             f"đường dẫn lạ: {g['urls']}; câu trả lời bị đánh dấu: {g['replies_flagged']}/{g['replies']}. Tác tử: {S['agents']}.\n")
    r = S["rule"]["all"]
    if r:
        L.append(f"Ràng buộc ({r['queries']} truy vấn, {r['n']} sản phẩm): đúng nhóm khách {pct(r['aud'] / r['n'])}, màu {pct(r['col'] / r['n'])}, loại {pct(r['typ'] / r['n'])}, giá {pct(r['price'] / r['n'])}, đúng cả bốn {pct(r['all'] / r['n'])}; truy vấn không trả sản phẩm: {r['empty']}.\n")
    L.append("## Điểm LLM-as-a-Judge (thang 1–5)\n\n| Tiêu chí | Trung bình | Độ lệch chuẩn | Tỉ lệ lượt ≥ 4 |\n| :--- | ---: | ---: | ---: |")
    for c in CRIT:
        o = S["overall_table"][c]
        L.append(f"| {CRIT_VI[c]} | {vn(o['mean'])} | {vn(o['sd'])} | {pct(o['ge4'])} |")
    L.append(f"\nTỉ lệ lượt bị đánh dấu có thông tin bịa: {pct(S['hallucination_rate'])}.\n")
    L.append("## Theo nhóm tình huống\n\n| Nhóm | Số lượt | " + " | ".join(CRIT_VI[c] for c in CRIT) + " | Bịa |\n| :--- | ---: | " + " | ".join("---:" for _ in CRIT) + " | ---: |")
    for cat in CATEGORIES:
        if cat in S["by_cat"]:
            b = S["by_cat"][cat]
            L.append(f"| {CATEGORIES[cat]} | {b['n']} | " + " | ".join(vn(b[c]) for c in CRIT) + f" | {pct(b['halluc'], 0)} |")
    if rel:
        L.append("\n## Ổn định giữa các lần chấm của cùng một mô hình\n\n| Tiêu chí | κ có trọng số | Trùng khớp hoàn toàn | Lệch ≤ 1 điểm | Độ lệch chuẩn giữa các lần |\n| :--- | ---: | ---: | ---: | ---: |")
        for c in CRIT:
            x = rel[c]
            L.append(f"| {CRIT_VI[c]} | {vn(x['qwk'])} | {pct(x['exact'], 0)} | {pct(x['within1'], 0)} | {vn(x['sd_run'])} |")
        L.append(f"\nCờ 'có thông tin bịa' trùng nhau giữa các lần: {pct(rel['hallucination_agree'])}.")
    for m, row in cross.items():
        L.append(f"\n## Đồng thuận với mô hình {m} ({row['n']} lượt)\n\n| Tiêu chí | κ có trọng số | Spearman | Lệch ≤ 1 điểm | Trung bình {primary} | Trung bình {m} |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
        for c in CRIT:
            x = row[c]
            L.append(f"| {CRIT_VI[c]} | {vn(x['qwk'])} | {vn(x['spearman'])} | {pct(x['within1'], 0)} | {vn(x['mean_primary'])} | {vn(x['mean_other'])} |")
        L.append(f"\nCờ 'bịa' trùng nhau: {pct(row['halluc_agree'])}.")
    if ctrl:
        L.append("\n## Đối chứng âm\n")
        for kind, d in ctrl.items():
            L.append(f"**{kind}** ({d['n']} cặp): " + "; ".join(f"{CRIT_VI[c]} {vn(d[c]['orig'])} → {vn(d[c]['ctrl'])} (thấp hơn {pct(d[c]['lower'], 0)})" for c in CRIT)
                     + f"; phát hiện thông tin bịa: bản hỏng {pct(d['halluc_ctrl'], 0)}, bản gốc {pct(d['halluc_orig'], 0)}.\n")
    L.append(f"\n## So với kiểm tra theo luật\n\n{json.dumps(S['vs_rules'], ensure_ascii=False)}\n")
    if "human" in S:
        L.append("## So với người chấm\n\n" + json.dumps(S["human"], ensure_ascii=False, indent=1) + "\n")
    L.append("## Các lượt điểm thấp nhất\n")
    for x in S["lowest"]:
        L.append(f"- {x['unit']} ({x['cat']}, tổng thể {vn(x['overall'], 1)}): “{x['user']}” → {x['analysis']}")
    Path(a.out_md).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("ok", a.out_json, a.out_md)


if __name__ == "__main__":
    main()
