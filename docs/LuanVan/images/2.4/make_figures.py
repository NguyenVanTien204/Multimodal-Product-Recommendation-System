"""Vẽ các hình EDA của mục 2.4 (luận văn). Chạy: python make_figures.py   (chỉ cần matplotlib)

Đọc eda_stats.json do eda_stats.py tạo (cần polars); mọi số đều tính từ tập hm_v1.
"""
import json
from datetime import date
from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STATS = json.loads((HERE / "eda_stats.json").read_text(encoding="utf8"))

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3e0"
BLUE, ORANGE = "#2a78d6", "#eb6834"

# Tỉ lệ lượt mua của cửa sổ kiểm thử có sản phẩm đã có giao dịch trong N ngày trước mốc dự đoán (%)
SOLD_BEFORE = STATS["sold_before_test"]


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cfcecb")
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def title(ax, text):
    ax.set_title(text, fontsize=9.5, fontweight="bold", color=INK, loc="left", pad=8)


def thousands(v, _):
    return f"{v:,.0f}".replace(",", ".")


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig_2_2():
    """(a) số sản phẩm có giao dịch mỗi tuần; (b) mức "tươi" của sản phẩm trong lượt mua tuần kiểm thử."""
    fig = plt.figure(figsize=(7.2, 3.6), dpi=220)
    a = fig.add_axes([0.085, 0.14, 0.40, 0.64])
    weeks = [date.fromisoformat(w) for w, _ in STATS["weekly"]]
    active = [n for _, n in STATS["weekly"]]
    a.plot(weeks, active, color=BLUE, lw=1.8)
    mean = STATS["weekly_mean"]
    a.axhline(mean, color=MUTED, ls="--", lw=1)
    a.text(weeks[len(weeks) // 2], max(active) * 1.2,
           f"Trung bình ≈ {mean / 1000:.1f} nghìn sản phẩm/tuần ({100 * mean / STATS['catalog']:.0f}% danh mục)".replace(".", ","),
           fontsize=8.5, color=INK, ha="center", va="center")
    a.set_ylim(0, max(active) * 1.3)
    a.yaxis.set_major_formatter(thousands)
    style(a)
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%y"))
    a.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=6))
    title(a, "(a) Số sản phẩm có ít nhất\n1 giao dịch mỗi tuần")

    b = fig.add_axes([0.60, 0.14, 0.38, 0.64])
    xs = range(len(SOLD_BEFORE["days"]))
    b.bar(list(xs), SOLD_BEFORE["pct"], 0.55, color=BLUE)
    for x, v in zip(xs, SOLD_BEFORE["pct"]):
        b.text(x, v + 1.5, f"{v:.1f}%".replace(".", ","), ha="center", fontsize=8.5, color=INK)
    b.set_xticks(list(xs))
    b.set_xticklabels([f"{d} ngày" for d in SOLD_BEFORE["days"]])
    b.set_ylim(0, 100)
    b.set_yticks([0, 20, 40, 60, 80, 100])
    style(b)
    title(b, "(b) % lượt mua tuần kiểm thử có sản phẩm\nđã có giao dịch trong N ngày trước đó")
    save(fig, "hinh_2_2_san_pham_dang_ban.png")


def fig_2_3():
    """(a) doanh số tích lũy theo xếp hạng phổ biến; (b) phân bố sản phẩm theo tổng số lần bán."""
    fig = plt.figure(figsize=(7.2, 3.3), dpi=220)
    a = fig.add_axes([0.085, 0.15, 0.40, 0.68])
    xs = [100 * p[0] for p in STATS["lorenz"]]
    ys = [100 * (1 - p[1]) for p in STATS["lorenz"]]        # đường Lorenz tăng dần -> phần doanh số của nhóm bán nhiều nhất
    top = sorted((100 - x, y) for x, y in zip(xs, ys))      # x' = % sản phẩm bán nhiều nhất
    a.plot([t[0] for t in top], [t[1] for t in top], color=BLUE, lw=2)
    a.plot([0, 100], [0, 100], color=MUTED, ls="--", lw=1)
    for p in (1, 10, 20):
        a.plot([p], [100 * STATS["gini_top_share"][str(p)]], "o", color=ORANGE, ms=5)
    notes = "\n".join(f"top {p}% sản phẩm → {100 * STATS['gini_top_share'][str(p)]:.0f}% doanh số" for p in (1, 10, 20))
    a.text(34, 8, notes, fontsize=8, color=INK, va="bottom", ha="left", linespacing=1.5)
    a.set_xlim(0, 100)
    a.set_ylim(0, 102)
    style(a, grid="both")
    a.set_xlabel("% sản phẩm, xếp từ bán nhiều nhất", fontsize=8.5, color=MUTED)
    a.set_ylabel("% doanh số tích lũy", fontsize=8.5, color=MUTED)
    title(a, "(a) Doanh số tập trung vào số ít sản phẩm")

    b = fig.add_axes([0.60, 0.15, 0.38, 0.68])
    labels = list(STATS["sales_bins"])
    vals = [100 * STATS["sales_bins"][k] for k in labels]
    b.bar(range(len(vals)), vals, 0.6, color=BLUE)
    for i, v in enumerate(vals):
        b.text(i, v + 1, f"{v:.1f}%".replace(".", ","), ha="center", fontsize=8.5, color=INK)
    b.set_xticks(range(len(vals)))
    b.set_xticklabels(labels, fontsize=8.5)
    b.set_ylim(0, 52)
    b.set_ylabel("% danh mục", fontsize=8.5, color=MUTED)
    style(b)
    title(b, "(b) Tổng số lần mỗi sản phẩm được mua")
    save(fig, "hinh_2_3_duoi_dai.png")


def fig_2_4():
    """Doanh số tích lũy theo số ngày kể từ lần mua đầu tiên của sản phẩm trong hm_v1."""
    fig = plt.figure(figsize=(7.2, 3.1), dpi=220)
    a = fig.add_axes([0.085, 0.17, 0.89, 0.66])
    ages = [p[0] for p in STATS["age_curve"]]
    cdf = [p[1] for p in STATS["age_curve"]]
    a.plot(ages, cdf, color=BLUE, lw=2)
    for d in (28, 90, 180):
        v = STATS["age_marks"][str(d)]
        a.plot([d], [v], "o", color=ORANGE, ms=5)
        a.text(d + 6, v - 9, f"{d} ngày đầu: {v:.0f}% doanh số", fontsize=8.5, color=INK, va="center")
    a.set_xlim(0, 365)
    a.set_ylim(0, 100)
    style(a, grid="both")
    a.set_xlabel("Số ngày kể từ lần bán đầu tiên", fontsize=8.5, color=MUTED)
    a.set_ylabel("% doanh số tích lũy", fontsize=8.5, color=MUTED)
    title(a, "Doanh số của một sản phẩm dồn vào những tháng đầu kể từ lần mua đầu tiên")
    save(fig, "hinh_2_4_vong_doi.png")


if __name__ == "__main__":
    fig_2_2()
    fig_2_3()
    fig_2_4()
