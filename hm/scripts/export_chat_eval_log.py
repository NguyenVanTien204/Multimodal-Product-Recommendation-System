"""Xuất nhật ký bằng chứng của đợt đánh giá chatbot: từng câu hỏi, câu trả lời, sản phẩm hiển thị, kết quả kiểm tra theo luật và điểm của LLM.

    python scripts/export_chat_eval_log.py --responses R.jsonl --judged J.jsonl [--manual M.json] --out docs/results/live/chat_eval_log_2026-10-26.md

Tệp Markdown đọc được trực tiếp (có mục lục theo nhóm); dữ liệu thô nằm ở R.jsonl và J.jsonl cùng thư mục. Không có số nào nhập tay.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_eval_set import CATEGORIES  # noqa: E402
from judge_chat_llm import CRITERIA  # noqa: E402
from summarize_chat_judge import grounding, money_values, rule_check  # noqa: E402


def git_head() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--judged", required=True, nargs="+")
    ap.add_argument("--manual", default="")
    ap.add_argument("--max-run", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = [json.loads(l) for l in Path(a.responses).read_text(encoding="utf-8").splitlines() if l.strip()]
    J = [json.loads(l) for fp in a.judged for l in Path(fp).read_text(encoding="utf-8").splitlines() if l.strip()]
    J = [j for j in J if j.get("ok") and (not a.max_run or j["run"] <= a.max_run)]
    by = defaultdict(list)
    for j in J:
        by[(j["kind"], j["unit"])].append(j)
    manual = json.loads(Path(a.manual).read_text(encoding="utf-8")) if a.manual and Path(a.manual).exists() else {}

    judges = sorted({j["judge"] for j in J})
    runs = max((j["run"] for j in J), default=0)
    n_turn = sum(len(it["turns"]) for it in items)
    cats = Counter(it["cat"] for it in items)

    L = []
    L.append("# Nhật ký bằng chứng: đánh giá chatbot ngày 26/10/2026\n")
    L.append("Tệp này ghi lại từng câu hỏi gửi tới chatbot, câu trả lời nhận được và điểm chấm, để người khác có thể kiểm tra lại. Dữ liệu thô: "
             "`chat_responses_2026-10-26.jsonl` (câu trả lời), `chat_judged_2026-10-26.jsonl` (từng lần chấm của LLM), "
             "`manual_behaviour_labels_2026-10-26.json` (nhãn đọc tay), `chat_eval_summary_2026-10-26.md/json` (số tổng hợp).\n")
    L.append("## 1. Quá trình thực hiện\n")
    L.append(f"- Mã nguồn: kho DATN, commit gần nhất `{git_head()}` (kèm các tệp mới của đợt đánh giá chưa commit); bộ câu hỏi `scripts/chat_eval_set.py` ({len(items)} mục, {n_turn} lượt, "
             f"{len(cats)} nhóm); thu thập `scripts/collect_chat_responses.py`; chấm `scripts/judge_chat_llm.py`; tổng hợp `scripts/summarize_chat_judge.py`.")
    L.append("- Hệ thống được đo: chatbot đang chạy trên máy ảo Azure `vm-datn` (dịch vụ `/chat` của backend, tác tử ReAct, mô hình `gemini-3.5-flash-lite`), truy cập qua đường hầm SSH.")
    L.append("- Thu thập: gửi tuần tự từng lượt, nghỉ 4,5 giây giữa các lượt để không vượt hạn mức miễn phí; mỗi mục dùng một phiên (`session_id`) riêng; ghi lại toàn bộ phản hồi.")
    L.append(f"- Chấm bằng LLM: mô hình {', '.join('`' + m + '`' for m in judges)}, {runs} lần chấm độc lập cho mỗi lượt (nhiệt độ 0,4), "
             "đầu ra JSON gồm nhận xét ngắn, 5 tiêu chí 1–5, điểm tổng thể và cờ 'có thông tin bịa'. Người chấm không biết đáp án, chỉ có dữ liệu sản phẩm do hệ thống trả về.")
    L.append("- Sự cố trong quá trình (ghi lại để minh bạch): (1) hạn mức miễn phí theo ngày của `gemini-3.5-flash`, `gemini-3.6-flash` chỉ 20 lượt nên bỏ; "
             "`gemini-3-flash-preview` cũng 20 lượt/ngày; các mô hình Gemma chạy chậm và hay lỗi nên bỏ. (2) Lần chấm đầu bị trùng mã của 8 mục tiếng Anh và thiếu một phần đánh giá minh hoạ "
             "trong prompt; đã sửa mã, xoá kết quả cũ và chấm lại từ đầu (bản cũ lưu ở `_old_judged_dupids.jsonl`, không dùng). (3) Hạn mức ngày của mô hình chấm hết khi đang chấm lần thứ ba nên báo cáo dùng 2 lần chấm hoàn chỉnh.\n")
    L.append("## 2. Mục lục theo nhóm\n")
    for c in CATEGORIES:
        if c in cats:
            L.append(f"- {CATEGORIES[c]}: {cats[c]} mục")
    L.append("")
    L.append("## 3. Chi tiết từng lượt\n")
    L.append("Mỗi lượt gồm: câu khách hỏi; câu trả lời của chatbot (nguyên văn); sản phẩm hiển thị; kiểm tra theo luật; điểm LLM (trung bình các lần chấm; trong ngoặc là điểm từng lần) và nhận xét của lần chấm đầu.\n")
    for cat in CATEGORIES:
        sub = [it for it in items if it["cat"] == cat]
        if not sub:
            continue
        L.append(f"### {CATEGORIES[cat]}\n")
        for it in sub:
            seen = set()
            for k, t in enumerate(it["turns"], 1):
                uid = f"{it['id']}#{k}"
                seen |= set(money_values(t.get("user") or ""))
                tt = dict(t, extra_amounts=sorted(seen))
                seen |= {int(round(float(p["price"]))) for p in (t.get("products") or []) if p.get("price") is not None}
                L.append(f"#### {uid}\n")
                L.append(f"- **Khách hỏi:** {t['user']}")
                L.append(f"- **Tác tử:** {t.get('agent')}; thời gian trả lời: {t.get('ms')} ms; hành động: {t.get('action')}")
                if not t.get("ok"):
                    L.append(f"- **Lỗi:** {t.get('error')}\n")
                    continue
                L.append("- **Chatbot trả lời:**\n")
                for ln in (t.get("reply") or "").splitlines() or [""]:
                    L.append("  > " + ln)
                L.append("")
                if t.get("products"):
                    L.append("- **Sản phẩm hiển thị:**")
                    for n, p in enumerate(t["products"], 1):
                        L.append(f"  - [P{n}] {p.get('name')} | {p.get('product_type')} | {p.get('colour')} | nhóm {p.get('audience')} | {float(p['price']):,.0f}₫".replace(",", "."))
                g = grounding(tt)
                chk = it.get("check") if k == len(it["turns"]) else None
                rc = rule_check(t, chk) if chk else None
                rule = f"trích dẫn sản phẩm sai {g['bad_p']}/{g['p_tags']}, trích dẫn đánh giá sai {g['bad_r']}/{g['r_tags']}, số tiền không khớp {g['bad_amounts']}/{g['amounts']}"
                if rc and rc.get("n"):
                    rule += f"; ràng buộc: đúng nhóm khách {rc['aud']}/{rc['n']}, màu {rc['col']}/{rc['n']}, loại {rc['typ']}/{rc['n']}, giá {rc['price']}/{rc['n']}, đúng cả bốn {rc['all']}/{rc['n']}"
                L.append(f"- **Kiểm tra theo luật:** {rule}")
                if uid.split('#')[0] in manual:
                    m = manual[uid.split('#')[0]]
                    L.append(f"- **Đọc tay:** {'ĐÚNG' if m['ok'] else 'SAI'} — {m['note']}")
                rows = sorted(by.get(("orig", uid), []), key=lambda r: r["run"])
                if rows:
                    parts = []
                    for c in CRITERIA + ["overall"]:
                        vals = [r[c] for r in rows]
                        parts.append(f"{c} {vn(float(np.mean(vals)))} ({'/'.join(str(v) for v in vals)})")
                    hall = "/".join("bịa" if r["hallucination"] else "không" for r in rows)
                    L.append(f"- **Điểm LLM:** " + "; ".join(parts) + f"; cờ thông tin bịa: {hall}")
                    L.append(f"- **Nhận xét của LLM (lần 1):** {rows[0].get('analysis', '')}")
                L.append("")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("ok", a.out, len(L), "dòng")


if __name__ == "__main__":
    main()
