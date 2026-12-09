"""Vẽ các hình của mục 2.5 (luận văn). Chạy: python make_figures.py

Chỉ cần matplotlib. Hình mức quan trọng đặc trưng đọc trực tiếp tệp văn bản của mô hình LightGBM
(hm/checkpoints/reranker_lgbm.txt), không cần cài lightgbm.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[3] / "hm" / "checkpoints" / "reranker_lgbm.txt"

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8985"
BLUE, ORANGE = "#2a78d6", "#eb6834"
TINT = {"blue": "#e3eefb", "aqua": "#dcf3ea", "orange": "#fde8df", "gray": "#f1f0ee", "white": "#ffffff"}

# Thứ tự cột = FEATURES_V2 trong 03_hm_reranking_evaluation.ipynb (ô mã số 10)
FEATURES = ["tower_z", "tower_logrank", "log_pop_all", "log_pop_recent", "recent_share", "content_anchor", "content_mean",
            "from_tower", "from_recent", "from_repeat", "from_new", "from_content", "from_popular",
            "is_cold", "repeat_count", "age_days", "seen_before", "type_aff", "dept_aff", "colour_aff", "same_type_last",
            "log_price_ratio", "from_cold", "launch_prior"]


def canvas(width, height):
    fig = plt.figure(figsize=(width, height), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill="white", edge=LINE, size=9, bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=TINT.get(fill, fill), ec=edge,
                                lw=1.1, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def band(ax, x, y, w, h, title, fill):
    """Khung màu nhạt; tiêu đề nằm ở đáy khung để mũi tên đi vào từ phía trên không cắt qua chữ."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=TINT[fill], ec="none"))
    ax.text(x + 0.12, y + 0.1, title, ha="left", va="bottom", fontsize=9.5, color=INK, fontweight="bold")


def arrow(ax, p, q, style="-|>", dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, lw=1.2, color=MUTED,
                                 ls="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig_2_2():
    """Ba bước của mô hình gợi ý."""
    W, H = 7.2, 10.0
    fig, ax = canvas(W, H)

    box(ax, 0.15, 8.9, 2.15, 0.9, "Lịch sử mua của khách\n(tối đa 30 sản phẩm gần nhất)", "gray")
    box(ax, 2.5, 8.9, 2.2, 0.9, "Văn bản và ảnh sản phẩm\n(Jina CLIP v2, 512 chiều)", "gray")
    box(ax, 4.9, 8.9, 2.15, 0.9, "Thống kê bán hàng theo ngày\n(chỉ tính trước mốc dự đoán)", "gray")

    band(ax, 0.1, 6.6, 7.0, 1.95, "Bước 1. User Tower", "blue")
    box(ax, 0.35, 7.15, 3.0, 1.0, "User Tower đa phương thức\n(ID + văn bản + ảnh)", "white", bold=True)
    box(ax, 3.65, 7.15, 3.2, 1.0, "Luật phục vụ theo thời gian\n(cộng điểm sản phẩm đang bán chạy,\nsản phẩm chưa có lượt mua)", "white", size=8.5)
    arrow(ax, (3.35, 7.65), (3.65, 7.65))

    band(ax, 0.1, 3.65, 7.0, 2.55, "Bước 2. Sinh ứng viên và xếp hạng lại", "aqua")
    box(ax, 0.35, 5.3, 6.5, 0.75, "7 nguồn ứng viên, gộp lại còn ≈ 1.000 sản phẩm mỗi khách", "white", bold=True)
    box(ax, 0.35, 4.2, 3.0, 0.75, "24 đặc trưng cho mỗi cặp\n(khách, sản phẩm)", "white")
    box(ax, 3.65, 4.2, 3.2, 0.75, "LightGBM LambdaRank\n(xếp hạng lại)", "white", bold=True)

    band(ax, 0.1, 0.3, 7.0, 2.9, "Bước 3. Dành vị trí cho sản phẩm chưa từng bán", "orange")
    box(ax, 0.35, 1.95, 6.5, 0.75, "Cứ N vị trí chèn 1 sản phẩm chưa từng bán (kênh cold)", "white")
    box(ax, 2.4, 0.75, 2.4, 0.75, "Danh sách gợi ý cuối cùng", "white", bold=True)

    arrow(ax, (1.2, 8.9), (1.2, 8.15))
    arrow(ax, (3.0, 8.9), (3.0, 8.15))
    arrow(ax, (6.0, 8.9), (6.0, 8.15))
    arrow(ax, (5.25, 7.15), (5.25, 6.05))
    ax.text(5.35, 6.6, "top 500 theo điểm đã điều chỉnh", fontsize=7.5, color=MUTED, ha="left", va="center")
    arrow(ax, (1.85, 5.3), (1.85, 4.95))
    arrow(ax, (3.35, 4.575), (3.65, 4.575))
    # kênh cold đi dọc mép phải, tránh cắt qua mũi tên 24 đặc trưng -> LightGBM
    ax.plot([6.85, 6.98, 6.98], [5.67, 5.67, 2.33], color=MUTED, lw=1.2, ls="--")
    arrow(ax, (6.98, 2.33), (6.85, 2.33), dashed=True)
    ax.text(6.9, 3.42, "100 sản phẩm của kênh cold", fontsize=7.5, color=MUTED, ha="right", va="center")
    arrow(ax, (5.25, 4.2), (5.25, 2.7))
    arrow(ax, (3.6, 1.95), (3.6, 1.5))
    save(fig, "hinh_2_5_ba_buoc.png")


def fig_2_3():
    """Cấu trúc User Tower: biểu diễn sản phẩm (trên) và khách (dưới)."""
    W, H = 7.2, 7.0
    fig, ax = canvas(W, H)
    ax.text(0.1, 6.85, "(a) Vector sản phẩm", fontsize=10, fontweight="bold", color=INK, va="top")
    ys = [5.55, 4.6, 3.65]
    box(ax, 0.1, ys[0], 1.75, 0.7, "Mã sản phẩm\n(vector ID, được học)", "gray", size=8.5)
    box(ax, 0.1, ys[1], 1.75, 0.7, "Văn bản, 512 chiều\n(CLIP, cố định)", "gray", size=8.5)
    box(ax, 0.1, ys[2], 1.75, 0.7, "Ảnh, 512 chiều\n(CLIP, cố định)", "gray", size=8.5)
    box(ax, 2.15, ys[0], 1.7, 0.7, "Nhân cổng ID\n(+ ID-dropout 30%)", "blue", size=8.5)
    box(ax, 2.15, ys[1], 1.7, 0.7, "Phép chiếu W_t\n512 → 128", "blue", size=8.5)
    box(ax, 2.15, ys[2], 1.7, 0.7, "Phép chiếu W_m\n512 → 128, nhân cổng ảnh", "blue", size=8)
    for y in ys:
        arrow(ax, (1.85, y + 0.35), (2.15, y + 0.35))
        arrow(ax, (3.85, y + 0.35), (4.25, 4.95), style="-")
    ax.add_patch(Circle((4.45, 4.95), 0.2, fc="white", ec=LINE, lw=1.1))
    ax.text(4.45, 4.95, "+", ha="center", va="center", fontsize=13, color=INK)
    box(ax, 4.85, 4.6, 1.05, 0.7, "Chuẩn hóa\nđộ dài", "white", size=8.5)
    box(ax, 6.2, 4.6, 0.9, 0.7, "Vector v\n128 chiều", "aqua", size=8.5, bold=True)
    arrow(ax, (4.65, 4.95), (4.85, 4.95))
    arrow(ax, (5.9, 4.95), (6.2, 4.95))

    ax.text(0.1, 3.0, "(b) Vector khách và điểm gợi ý", fontsize=10, fontweight="bold", color=INK, va="top")
    box(ax, 0.1, 1.85, 1.3, 0.8, "Lịch sử\n≤ 30 sản phẩm", "gray", size=8.5)
    box(ax, 1.65, 1.85, 1.4, 0.8, "Tra vector v của\ntừng sản phẩm", "blue", size=8.5)
    box(ax, 3.3, 1.85, 1.7, 0.8, "Trung bình có trọng số\n(mua gần: trọng số lớn)", "blue", size=8)
    box(ax, 5.25, 1.85, 1.3, 0.8, "Vector khách q\n128 chiều", "aqua", size=8.5, bold=True)
    for a, b in [(1.4, 1.65), (3.05, 3.3), (5.0, 5.25)]:
        arrow(ax, (a, 2.25), (b, 2.25))
    box(ax, 4.4, 0.4, 2.7, 0.8, "Điểm = q · v\n(càng cao càng hợp)", "orange", size=9, bold=True)
    arrow(ax, (5.55, 1.85), (5.55, 1.2))
    arrow(ax, (6.75, 4.6), (6.75, 1.2), dashed=True)
    ax.text(6.65, 3.3, "v của sản phẩm\nđang xét", fontsize=7.5, color=MUTED, ha="right", va="center")
    ax.text(0.1, 0.25, "Bảng vector v của toàn bộ 105.542 sản phẩm được dùng chung cho cả hai phần.",
            fontsize=8, color=MUTED, ha="left", va="center")
    save(fig, "hinh_2_6_user_tower.png")


def fig_2_4():
    """Hạn mức của bảy nguồn ứng viên."""
    sources = [("Tower (sở thích của khách)", 500), ("Bán chạy 7 ngày gần nhất", 200), ("Nội dung tương tự", 200),
               ("Mua lại", 100), ("Hàng mới về (28 ngày)", 100), ("Phổ biến toàn thời gian", 100),
               ("Kênh cold (chưa từng bán)", 100)]
    fig = plt.figure(figsize=(7.2, 3.6), dpi=220)
    ax = fig.add_axes([0.33, 0.14, 0.40, 0.78])
    ypos = list(range(len(sources)))[::-1]
    ax.barh(ypos, [k for _, k in sources], height=0.55, color=BLUE)
    for y, (_, k) in zip(ypos, sources):
        ax.text(k + 10, y, str(k), va="center", fontsize=9, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels([n for n, _ in sources], fontsize=9, color=INK)
    ax.set_xlim(0, 600)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#e4e3e0", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cfcecb")
    ax.set_xlabel("Số ứng viên lấy từ mỗi nguồn", fontsize=9, color=MUTED)
    fig.text(0.33, 0.95, "Bảy nguồn ứng viên cho mỗi khách", fontsize=10, fontweight="bold", color=INK, ha="left")
    ax2 = fig.add_axes([0.72, 0, 0.28, 1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.add_patch(FancyBboxPatch((0.24, 0.27), 0.70, 0.46, boxstyle="round,pad=0,rounding_size=0.04", fc=TINT["aqua"], ec=LINE, lw=1.1))
    ax2.text(0.59, 0.5, "Gộp và bỏ trùng\n\n≈ 1.000\nứng viên/khách\n(997–1.001)", ha="center", va="center", fontsize=9, color=INK, linespacing=1.3)
    ax2.add_patch(FancyArrowPatch((0.04, 0.5), (0.24, 0.5), arrowstyle="-|>", mutation_scale=11, lw=1.2, color=MUTED))
    save(fig, "hinh_2_7_nguon_ung_vien.png")


def fig_2_5():
    """Minh họa chèn vị trí cho sản phẩm chưa từng bán (20 vị trí đầu)."""
    fig, ax = canvas(7.2, 2.9)
    rows = [("N = 0 (tắt)", 0), ("N = 10", 10), ("N = 5", 5)]
    cell, gap, x0 = 0.27, 0.025, 1.15
    for r, (label, n) in enumerate(rows):
        y = 1.85 - r * 0.62
        ax.text(0.1, y + cell / 2, label, fontsize=9, color=INK, va="center")
        for i in range(1, 21):
            cold = n and i % n == 0
            ax.add_patch(Rectangle((x0 + (i - 1) * (cell + gap), y), cell, cell, fc=ORANGE if cold else BLUE, ec="none"))
            if cold:
                ax.text(x0 + (i - 1) * (cell + gap) + cell / 2, y + cell / 2, "C", fontsize=7.5, color="white", ha="center", va="center", fontweight="bold")
    for i in (1, 5, 10, 15, 20):
        ax.text(x0 + (i - 1) * (cell + gap) + cell / 2, 2.33, str(i), fontsize=7.5, color=MUTED, ha="center")
    ax.text(0.1, 2.33, "Vị trí", fontsize=8, color=MUTED)
    ax.add_patch(Rectangle((1.15, 0.3), 0.2, 0.2, fc=BLUE, ec="none"))
    ax.text(1.42, 0.4, "Sản phẩm do bộ xếp hạng lại LightGBM chọn", fontsize=8.5, color=INK, va="center")
    ax.add_patch(Rectangle((4.45, 0.3), 0.2, 0.2, fc=ORANGE, ec="none"))
    ax.text(4.72, 0.4, "C: sản phẩm chưa từng bán (kênh cold)", fontsize=8.5, color=INK, va="center")
    save(fig, "hinh_2_8_chen_vi_tri_cold.png")


def gain_by_feature():
    """Tổng độ giảm mất mát (gain) và số lần tách của từng đặc trưng, đọc từ tệp văn bản của LightGBM."""
    gain = [0.0] * len(FEATURES)
    splits = [0] * len(FEATURES)
    trees = 0
    for line in MODEL.read_text(encoding="utf8").splitlines():
        if line.startswith("Tree="):
            trees += 1
        elif line.startswith("split_feature="):
            feats = [int(v) for v in line.split("=", 1)[1].split()]
        elif line.startswith("split_gain="):
            for f, g in zip(feats, (float(v) for v in line.split("=", 1)[1].split())):
                gain[f] += g
                splits[f] += 1
    total = sum(gain)
    return trees, [(name, g / total * 100, s) for name, g, s in zip(FEATURES, gain, splits)]


def fig_2_6():
    trees, rows = gain_by_feature()
    rows.sort(key=lambda r: r[1])
    fig = plt.figure(figsize=(7.2, 6.4), dpi=220)
    ax = fig.add_axes([0.24, 0.09, 0.70, 0.84])
    ypos = range(len(rows))
    ax.barh(list(ypos), [r[1] for r in rows], height=0.6, color=BLUE)
    top = sorted(rows, key=lambda r: -r[1])[:6]
    for y, r in zip(ypos, rows):
        if r in top:
            ax.text(r[1] + 0.4, y, f"{r[1]:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#e4e3e0", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cfcecb")
    ax.set_xlabel("Tỉ lệ đóng góp vào tổng độ giảm mất mát (gain), %", fontsize=9, color=MUTED)
    fig.text(0.24, 0.96, f"Mức đóng góp của 24 đặc trưng (bộ xếp hạng dùng cho kiểm thử, {trees} cây)", fontsize=10, fontweight="bold", color=INK, ha="left")
    save(fig, "hinh_2_9_muc_quan_trong_dac_trung.png")
    print("\n".join(f"{n:16s} gain {g:5.1f}%  splits {s}" for n, g, s in sorted(rows, key=lambda r: -r[1])))


if __name__ == "__main__":
    fig_2_2()
    fig_2_3()
    fig_2_4()
    fig_2_5()
    fig_2_6()
