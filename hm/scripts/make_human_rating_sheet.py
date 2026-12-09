"""Tạo phiếu chấm tay (CSV mở bằng Excel) từ câu trả lời của chatbot, để người chấm độc lập với LLM.

    python scripts/make_human_rating_sheet.py --responses R.jsonl --out docs/results/live/human_rating_sheet.csv --n 40

* Chọn ngẫu nhiên có phân tầng theo nhóm tình huống (tối thiểu 2 lượt mỗi nhóm), trộn thứ tự, KHÔNG có điểm của LLM (chấm mù).
* Điền các cột relevance, faithfulness, helpfulness, clarity, appropriateness, overall (số nguyên 1–5) và hallucination (1 = có
  thông tin bịa, 0 = không). Thang điểm và cách chấm giống hệt LLM: xem human_rating_guide.md.
* Điền xong, đưa tệp vào summarize_chat_judge.py --human để tính mức đồng thuận giữa người và LLM.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_eval_set import CATEGORIES  # noqa: E402
from judge_chat_llm import RUBRIC, SHOP, products_block  # noqa: E402

GUIDE = """# Hướng dẫn chấm tay câu trả lời của chatbot

Bạn đóng vai một khách hàng khó tính đồng thời là người kiểm tra. Với mỗi dòng trong `human_rating_sheet.csv`, đọc câu khách hỏi, câu trả lời
của chatbot và danh sách sản phẩm mà hệ thống đã hiển thị, rồi điền điểm. Chấm theo từng dòng, không xem điểm của LLM (tệp này không có). Nên chấm
liền một mạch trong 40–60 phút để tiêu chuẩn không trôi.

## Bối cảnh của chatbot
{shop}

## Cách chấm
{rubric}

Trong tệp CSV: các cột relevance, faithfulness, helpfulness, clarity, appropriateness, overall điền số nguyên 1–5; cột hallucination điền 1 (có thông tin
bịa) hoặc 0 (không). Cột "ghi_chu" để trống hoặc ghi lý do ngắn nếu cho điểm rất thấp.

Mẹo kiểm tra tính trung thực: so từng con số (giá, màu, đánh giá) trong câu trả lời với dòng [P1], [P2]... ở cột "san_pham_hien_thi".
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261026)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    units = defaultdict(list)
    for line in Path(a.responses).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        hist = []
        for k, t in enumerate(row["turns"], 1):
            if t.get("ok") and t.get("reply"):
                units[row["cat"]].append({"unit": f"{row['id']}#{k}", "cat": row["cat"], "user": t["user"], "history": list(hist), "t": t})
            hist.append((t["user"], (t.get("reply") or "")[:300]))

    total = sum(len(v) for v in units.values())
    pick = []
    for cat, vs in units.items():
        k = max(2, round(a.n * len(vs) / total))
        pick += rng.sample(vs, min(k, len(vs)))
    rng.shuffle(pick)
    pick = pick[: a.n] if len(pick) > a.n else pick

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["unit", "nhom", "khach_hoi", "hoi_thoai_truoc", "chatbot_tra_loi", "san_pham_hien_thi",
            "relevance", "faithfulness", "helpfulness", "clarity", "appropriateness", "overall", "hallucination", "ghi_chu"]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for u in pick:
            hist = " || ".join(f"Khách: {x} / Chatbot: {y}" for x, y in u["history"][-2:])
            w.writerow([u["unit"], CATEGORIES[u["cat"]], u["user"], hist, u["t"]["reply"], products_block(u["t"].get("products") or []),
                        "", "", "", "", "", "", "", ""])
    guide = out.with_name("human_rating_guide.md")
    guide.write_text(GUIDE.format(shop=SHOP, rubric=RUBRIC), encoding="utf-8")
    print(f"{len(pick)} lượt -> {out}; hướng dẫn -> {guide}")


if __name__ == "__main__":
    main()
