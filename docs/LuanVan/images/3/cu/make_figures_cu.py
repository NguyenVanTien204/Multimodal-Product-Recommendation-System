"""Vẽ các hình của chương 3 (luận văn). Chạy: python make_figures.py   (chỉ cần matplotlib)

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


def fig_3_1():
    """Đường cong huấn luyện của tower trên cửa sổ chọn mô hình. Nguồn: E8 (hm/docs/results/retrieval_history.json)."""
    epochs = list(range(1, 9))
    loss = [4.679, 4.278, 4.218, 4.165, 4.112, 4.062, 4.009, 3.956]
    rec = [0.0494, 0.0569, 0.0584, 0.0609, 0.0613, 0.0602, 0.0680, 0.0625]
    fig = plt.figure(figsize=(7.2, 3.0), dpi=220)
    a = fig.add_axes([0.09, 0.17, 0.38, 0.66])
    a.plot(epochs, loss, color=BLUE, lw=2, marker="o", ms=4)
    a.set_xticks(epochs)
    style(a, grid="y")
    a.set_xlabel("Epoch", fontsize=8.5, color=MUTED)
    title(a, "(a) Hàm mất mát huấn luyện")
    b = fig.add_axes([0.60, 0.17, 0.38, 0.66])
    b.plot(epochs, rec, color=BLUE, lw=2, marker="o", ms=4)
    b.plot([7], [0.0680], "o", color=ORANGE, ms=8)
    b.text(6.7, 0.0680 + 0.0016, "epoch 7 (được chọn)", fontsize=8, color=INK, ha="right")
    b.set_xticks(epochs)
    b.set_ylim(0.045, 0.076)
    style(b, grid="y")
    b.set_xlabel("Epoch", fontsize=8.5, color=MUTED)
    title(b, "(b) Recall@100 trên cửa sổ chọn mô hình")
    save(fig, "hinh_3_1_duong_cong_huan_luyen.png")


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


def fig_3_2():
    """HR@10 của các mô hình. Nguồn: E17, bảng A (8.715 cặp, hai cách lấy mẫu; cột phải: cặp có sản phẩm chưa từng bán)."""
    names = ["Chọn bừa", "Phổ biến toàn thời gian", "Bán chạy 7 ngày trước", "User Tower thuần", "LightGBM", "DCN-v2", "Set-Transformer", "MLP"]
    all_u = [0.100, 0.354, 0.882, 0.606, 0.909, 0.878, 0.903, 0.913]
    all_p = [0.094, 0.084, 0.573, 0.329, 0.661, 0.666, 0.629, 0.634]
    cold_u = [0.090, 0.000, 0.426, 0.054, 0.622, 0.638, 0.625, 0.755]
    cold_p = [0.113, 0.000, 0.062, 0.029, 0.196, 0.311, 0.174, 0.254]
    fig = plt.figure(figsize=(7.2, 4.1), dpi=220)
    a = fig.add_axes([0.27, 0.16, 0.34, 0.74])
    grouped_bars(a, names, all_u, all_p, 1.08, "Mẫu đều", "Mẫu theo độ phổ biến")
    title(a, "(a) Mọi sản phẩm")
    b = fig.add_axes([0.68, 0.16, 0.30, 0.74])
    grouped_bars(b, names, cold_u, cold_p, 0.95, "Mẫu đều", "Mẫu theo độ phổ biến", show_names=False)
    title(b, "(b) Sản phẩm chưa từng bán")
    legend_once(fig, a)
    save(fig, "hinh_3_2_ket_qua_chinh.png")


def fig_3_3():
    """HR@10 của LightGBM khi bỏ từng nhóm đặc trưng. Nguồn: E17, bảng B (huấn luyện lại trên 50% dữ liệu, một hạt giống)."""
    names = ["Đủ 17 đặc trưng", "Bỏ điểm của tower", "Bỏ phổ biến / thời gian bán", "Bỏ độ giống nội dung", "Bỏ gu / giá", "Bỏ mua lại / chưa có lượt mua"]
    u = [0.889, 0.883, 0.668, 0.894, 0.893, 0.892]
    p = [0.671, 0.651, 0.490, 0.661, 0.666, 0.668]
    fig = plt.figure(figsize=(7.2, 3.4), dpi=220)
    ax = fig.add_axes([0.30, 0.17, 0.66, 0.72])
    grouped_bars(ax, names, u, p, 1.06, "Mẫu đều", "Mẫu theo độ phổ biến")
    title(ax, "HR@10 khi bỏ từng nhóm đặc trưng")
    legend_once(fig, ax)
    save(fig, "hinh_3_3_bo_dac_trung.png")


def fig_3_4():
    """Tắt từng nguồn của tower. Nguồn: E17, bảng C (tower thuần, 1.399 khách kiểm thử)."""
    names = ["Đủ ID + văn bản + ảnh", "Bỏ ID", "Bỏ văn bản", "Bỏ ảnh", "Chỉ ID", "Chỉ văn bản", "Chỉ ảnh", "ID chỉ cho sản phẩm đã bán"]
    u = [0.603, 0.563, 0.498, 0.421, 0.295, 0.338, 0.420, 0.590]
    p = [0.330, 0.385, 0.317, 0.206, 0.173, 0.246, 0.342, 0.365]
    cu = [0.044, 0.405, 0.062, 0.025, 0.046, 0.306, 0.336, 0.530]
    cp = [0.028, 0.273, 0.016, 0.016, 0.044, 0.225, 0.271, 0.345]
    fig = plt.figure(figsize=(7.2, 4.1), dpi=220)
    a = fig.add_axes([0.29, 0.16, 0.33, 0.74])
    grouped_bars(a, names, u, p, 0.76, "Mẫu đều", "Mẫu theo độ phổ biến")
    title(a, "(a) Mọi sản phẩm")
    b = fig.add_axes([0.69, 0.16, 0.29, 0.74])
    grouped_bars(b, names, cu, cp, 0.66, "Mẫu đều", "Mẫu theo độ phổ biến", show_names=False)
    title(b, "(b) Sản phẩm chưa từng bán")
    legend_once(fig, a)
    save(fig, "hinh_3_4_tat_tung_nguon.png")


if __name__ == "__main__":
    fig_3_1()
    fig_3_2()
    fig_3_3()
    fig_3_4()
