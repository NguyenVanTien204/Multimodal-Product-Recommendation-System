"""Vẽ hình của chương 3 (luận văn). Chạy: python make_figures.py   (chỉ cần matplotlib)

Số liệu nhập tay từ hm/docs/03_experiments_and_results.md (mục E8, E17) và hm/docs/results/*.json;
mỗi hình ghi nguồn ngay trong hàm vẽ. Cùng bảng màu với images/2.4/make_figures.py.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3e0"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a9a8a4"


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


def fmt(v, nd=3):
    return f"{v:.{nd}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("saved", name)


def grouped_bars(ax, names, a_vals, b_vals, lim, a_label, b_label, show_names=True, nd=3):
    """Hai thanh cho mỗi dòng: a (xanh) và b (cam)."""
    ys = list(range(len(names)))[::-1]
    h = 0.34
    for y, va, vb in zip(ys, a_vals, b_vals):
        ax.barh(y + h / 2, va, h, color=BLUE, label=a_label)
        ax.barh(y - h / 2, vb, h, color=ORANGE, label=b_label)
        ax.text(va + lim * 0.012, y + h / 2, fmt(va, nd), va="center", fontsize=7.5, color=INK)
        ax.text(vb + lim * 0.012, y - h / 2, fmt(vb, nd), va="center", fontsize=7.5, color=INK)
    ax.set_xlim(0, lim)
    ax.set_yticks(ys)
    ax.set_yticklabels(names if show_names else [], fontsize=8.5, color=INK)
    style(ax, grid="x")


def legend_once(fig, ax):
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK)


def fig_3_1():
    """HR@10 của các mô hình, mọi sản phẩm. Nguồn: hm/docs/results/lab/study_sampled_table_a.json (8.715 cặp, hai mức dễ / khó)."""
    names = ["Chọn bừa", "Phổ biến toàn thời gian", "Bán chạy 7 ngày trước", "User Tower thuần", "LightGBM", "DCN-v2", "Set-Transformer", "MLP"]
    easy = [0.100, 0.354, 0.882, 0.606, 0.909, 0.878, 0.903, 0.913]
    hard = [0.094, 0.084, 0.573, 0.329, 0.661, 0.666, 0.629, 0.634]
    fig = plt.figure(figsize=(6.4, 4.0), dpi=220)
    a = fig.add_axes([0.32, 0.15, 0.64, 0.78])
    grouped_bars(a, names, easy, hard, 1.08, "Mức dễ", "Mức khó")
    title(a, "HR@10 theo giao thức 1 + 99")
    legend_once(fig, a)
    save(fig, "hinh_3_1_ket_qua_chinh.png")


if __name__ == "__main__":
    fig_3_1()
