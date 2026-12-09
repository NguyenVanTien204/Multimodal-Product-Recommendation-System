"""Vẽ các hình của mục 2.6 (luận văn). Chạy: python make_figures.py

Chỉ cần matplotlib. Số liệu trên hình lấy từ mã nguồn và tài liệu của dự án:
  hm/src/datn/indexing/hm_indexer.py, retrieval/search.py, agent/actions/search.py, agent/react/loop.py,
  hm/docs/06_web_migration.md (số sản phẩm, số đánh giá minh họa).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8985"
TINT = {"blue": "#e3eefb", "aqua": "#dcf3ea", "orange": "#fde8df", "gray": "#f1f0ee", "white": "#ffffff"}


def canvas(width, height):
    fig = plt.figure(figsize=(width, height), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill="white", edge=LINE, size=8.5, bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=TINT.get(fill, fill), ec=edge,
                                lw=1.1, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.28)


def band(ax, x, y, w, h, title, fill, dx=0.12):
    """Khung màu nhạt; tiêu đề nằm ở đáy khung để mũi tên đi vào từ phía trên không cắt qua chữ."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=TINT[fill], ec="none"))
    ax.text(x + dx, y + 0.1, title, ha="left", va="bottom", fontsize=9.5, color=INK, fontweight="bold")


def arrow(ax, p, q, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=MUTED,
                                 ls="--" if dashed else "-", shrinkA=0, shrinkB=0))


def line(ax, xs, ys, dashed=False):
    ax.plot(xs, ys, color=MUTED, lw=1.2, ls="--" if dashed else "-", solid_capstyle="butt")


def label(ax, x, y, text, ha="left", size=7.5):
    ax.text(x, y, text, fontsize=size, color=MUTED, ha=ha, va="center", linespacing=1.25)


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig_kho_tri_thuc():
    """Hình 2.13. Kho tri thức (làm sẵn, ngoại tuyến) và đường đi của một truy vấn (lúc chạy)."""
    W, H = 7.2, 9.0
    fig, ax = canvas(W, H)

    # --- nguồn dữ liệu
    box(ax, 0.1, 7.95, 2.2, 0.95, "Danh mục cửa hàng\n(PostgreSQL)\n72.811 sản phẩm có ảnh", "gray")
    box(ax, 2.5, 7.95, 2.2, 0.95, "Vector Jina CLIP v2\n512 chiều, văn bản và ảnh\n(đã tạo ở mục 2.4.4)", "gray")
    box(ax, 4.9, 7.95, 2.2, 0.95, "Đánh giá minh họa\n91.256 đánh giá cho\n32.813 sản phẩm", "gray")

    # --- kho tri thức trong Qdrant
    band(ax, 0.1, 5.15, 7.0, 2.45, "Kho tri thức trong Qdrant (lập chỉ mục một lần, ngoại tuyến)", "blue", dx=0.4)
    box(ax, 0.3, 5.65, 3.6, 1.65, "Collection hm_products (72.811 điểm)\n\nHai vector có tên: text, image\n(512 chiều, độ đo cosine, lượng tử hóa INT8)\nThông tin lọc: giá, nhóm khách, màu, loại, danh mục,\nsố lượng bán 28 ngày; tên có chỉ mục toàn văn", "white", size=8)
    box(ax, 4.15, 5.65, 2.75, 1.65, "Collection hm_reviews (91.256 điểm)\n\nVector văn bản của đánh giá\nThông tin: mã sản phẩm, số sao,\nlượt hữu ích, cờ \"minh họa\"", "white", size=8)
    arrow(ax, (1.2, 7.95), (1.2, 7.3))
    arrow(ax, (3.6, 7.95), (2.9, 7.3))
    arrow(ax, (6.0, 7.95), (5.5, 7.3))

    # --- lúc truy vấn
    band(ax, 0.1, 0.25, 7.0, 4.6, "Lúc khách hỏi (mỗi lượt hội thoại)", "aqua", dx=0.4)
    box(ax, 0.3, 3.75, 2.9, 0.75, "Câu hỏi bằng chữ và/hoặc\nảnh khách gửi", "white")
    box(ax, 3.9, 3.75, 3.0, 0.75, "Mã hóa truy vấn bằng Jina CLIP v2\n(cùng không gian với sản phẩm)", "white")
    arrow(ax, (3.2, 4.125), (3.9, 4.125))

    box(ax, 0.3, 2.55, 3.6, 0.8, "Tìm theo nghĩa trên hai vector (text, image),\nlọc theo giá, màu, nhóm khách ngay trong Qdrant", "white", bold=True, size=8)
    box(ax, 4.15, 2.55, 2.75, 0.8, "Hợp nhất thứ hạng\n(RRF) → nhóm ứng viên", "white", bold=True, size=8)
    arrow(ax, (5.4, 3.75), (3.0, 3.35))
    arrow(ax, (3.9, 2.95), (4.15, 2.95))

    box(ax, 4.15, 1.25, 2.75, 0.8, "Lấy đánh giá của đúng các sản\nphẩm sẽ hiển thị, xếp theo độ liên quan", "white", size=7.8)
    box(ax, 0.3, 1.25, 3.6, 0.8, "Ngữ cảnh có mã trích dẫn [P1], [R1.1], ...\nđưa cho mô hình ngôn ngữ", "white", bold=True, size=8)
    arrow(ax, (5.5, 2.55), (5.5, 2.05))
    arrow(ax, (4.15, 1.65), (3.9, 1.65))

    # kết nối kho -> truy vấn (mép trái: sản phẩm; mép phải: đánh giá)
    line(ax, [0.2, 0.2], [5.65, 2.95], dashed=True)
    arrow(ax, (0.2, 2.95), (0.3, 2.95), dashed=True)
    line(ax, [7.0, 7.0], [5.65, 1.65], dashed=True)
    arrow(ax, (7.0, 1.65), (6.9, 1.65), dashed=True)
    label(ax, 3.6, 0.6, "Nét đứt: dữ liệu đọc từ kho tri thức; không có bước huấn luyện lại", ha="center")
    save(fig, "hinh_2_13_kho_tri_thuc.png")


def fig_tim_kiem():
    """Hình 2.15. Các bước của công cụ tìm kiếm có cá nhân hóa."""
    W, H = 7.2, 9.4
    fig, ax = canvas(W, H)

    box(ax, 0.6, 8.45, 6.0, 0.8, "Truy vấn (chữ và/hoặc ảnh) + bộ lọc của phiên (giá, màu, nhóm khách)\n+ sản phẩm khách đã loại", "gray", size=8.5)

    band(ax, 0.1, 5.9, 7.0, 2.2, "1. Ứng viên theo nghĩa", "blue")
    box(ax, 0.35, 6.45, 3.0, 1.0, "Tìm trên vector văn bản\ntrọng số 1,0\n(tối đa 100 sản phẩm)", "white", size=8.5)
    box(ax, 3.85, 6.45, 3.0, 1.0, "Tìm trên vector ảnh\ntrọng số 0,8\n(tối đa 100 sản phẩm)", "white", size=8.5)
    arrow(ax, (2.2, 8.45), (1.85, 7.45))
    arrow(ax, (5.0, 8.45), (5.35, 7.45))

    box(ax, 0.6, 4.75, 3.9, 0.85, "Hợp nhất RRF: điểm = Σ  trọng số / (60 + hạng)\n→ giữ nhóm 60 ứng viên đầu", "white", bold=True, size=8.2)
    box(ax, 4.7, 4.75, 2.4, 0.85, "Chỉ ở đường luật (dự phòng):\ntinh chỉnh dùng lại nhóm 60\nnày nếu bộ lọc chỉ chặt hơn", "gray", size=7.3, dashed=True)
    arrow(ax, (1.85, 6.45), (1.9, 5.6))
    arrow(ax, (5.35, 6.45), (3.6, 5.6))

    band(ax, 0.1, 1.3, 7.0, 3.0, "2. Điều chỉnh theo từng khách", "aqua")
    box(ax, 0.35, 2.85, 6.5, 0.8, "Cộng điểm cá nhân hóa (nếu có lịch sử hoặc món đã thích):\n+ 0,6 / (60 + hạng của mô hình gợi ý User Tower + xếp hạng lại)", "white", size=8.2)
    box(ax, 0.35, 1.7, 6.5, 0.8, "Hạ điểm các sản phẩm gần với món khách không thích\n(món bị loại hẳn đã bị chặn từ bộ lọc ở bước 1)", "white", size=8.2)
    arrow(ax, (2.55, 4.75), (2.55, 3.65))
    arrow(ax, (3.6, 2.85), (3.6, 2.5))

    box(ax, 0.6, 0.3, 6.0, 0.7, "Top-k hiển thị cho khách + đánh giá của đúng các sản phẩm đó", "white", bold=True, size=8.5)
    arrow(ax, (3.6, 1.3), (3.6, 1.0))
    save(fig, "hinh_2_15_tim_kiem_ca_nhan_hoa.png")


def fig_react():
    """Hình 2.16. Vòng ReAct và lớp kiểm chứng câu trả lời."""
    W, H = 7.2, 9.6
    fig, ax = canvas(W, H)

    box(ax, 0.1, 8.45, 4.6, 1.0, "Ngữ cảnh của lượt này: ghi chú sở thích, món đã thích/loại,\nlịch sử mua, bộ lọc hiện tại, danh sách đang hiển thị,\n16 tin nhắn gần nhất + câu khách vừa gửi", "gray", size=8)
    box(ax, 4.95, 8.45, 2.15, 1.0, "Tối đa 5 lần gọi\nmô hình ngôn ngữ\nmỗi lượt", "gray", size=8)

    band(ax, 0.1, 4.55, 4.6, 3.45, "Vòng ReAct", "blue")
    box(ax, 0.3, 6.65, 4.2, 0.95, "Mô hình ngôn ngữ: Thought\nTự quyết định cần gì, gọi công cụ nào\n(tối đa 3 công cụ mỗi bước)", "white", size=8.3)
    box(ax, 0.3, 5.15, 4.2, 0.95, "Công cụ chạy trên hệ thống thật\n(tìm kiếm, gợi ý, so sánh, ghi nhớ...)\n→ kết quả trả về là OBSERVATION", "white", size=8.3)
    arrow(ax, (2.4, 6.65), (2.4, 6.1))
    line(ax, [4.5, 4.62, 4.62], [5.62, 5.62, 7.12])
    arrow(ax, (4.62, 7.12), (4.5, 7.12))
    label(ax, 4.55, 6.38, "OBSERVATION\nquay lại\nmô hình", ha="right", size=6.8)
    arrow(ax, (2.4, 8.45), (2.4, 7.6))

    # danh sách công cụ
    box(ax, 4.95, 4.55, 2.15, 3.45, "Công cụ\n\nsearch_products\nrecommend_for_me\nfind_similar\nget_product_info\ncompare_products\nsave_feedback\nremember\nforget_note", "orange", size=8)
    line(ax, [4.5, 4.95], [5.62, 5.62], dashed=True)

    # kiểm chứng
    band(ax, 0.1, 1.15, 7.0, 3.0, "Kiểm chứng câu trả lời cuối (bằng mã, không dùng mô hình)", "aqua")
    box(ax, 0.3, 1.85, 3.2, 1.6, "Mã trích dẫn [P#], [R#.#] có tồn tại,\nkhớp tên sản phẩm trong câu\nSố tiền khớp giá trong dữ liệu\nKhông có đường dẫn lạ", "white", size=7.8)
    box(ax, 3.75, 2.55, 3.15, 0.9, "Đạt → gửi cho khách\nkèm danh sách sản phẩm", "white", bold=True, size=8.2)
    box(ax, 3.75, 1.5, 3.15, 0.8, "Không đạt → mô hình viết lại\n(tối đa 2 lần)", "white", size=8.2)
    arrow(ax, (3.5, 2.95), (3.75, 2.95))
    arrow(ax, (3.5, 2.2), (3.75, 1.9))
    arrow(ax, (2.4, 5.15), (2.4, 3.45))
    label(ax, 2.5, 4.35, "câu trả lời cuối (final)", size=7.2)

    box(ax, 0.1, 0.2, 4.6, 0.75, "Câu trả lời mẫu: vẫn sai sau 2 lần → dựng thẳng\ntừ dữ liệu của danh sách đang hiển thị", "white", size=8)
    box(ax, 4.95, 0.1, 2.15, 0.95, "Mô hình lỗi, không có,\nhoặc khách bấm nút nhanh:\nbộ định tuyến theo luật", "gray", size=7.3, dashed=True)
    arrow(ax, (5.3, 1.5), (3.2, 0.95))
    label(ax, 4.9, 1.2, "vẫn sai", ha="right", size=7.2)
    save(fig, "hinh_2_16_vong_react.png")


def fig_rag_vs_agentic():
    """Hình 2.10. RAG tuyến tính (một lượt) so với Agentic RAG (vòng lặp do mô hình điều khiển)."""
    W, H = 7.2, 6.9
    fig, ax = canvas(W, H)

    # --- cột trái: RAG tuyến tính
    ax.text(1.75, 6.65, "(a) RAG tuyến tính", fontsize=10, fontweight="bold", color=INK, ha="center", va="top")
    box(ax, 0.45, 5.45, 2.6, 0.65, "Câu hỏi của khách", "gray")
    box(ax, 0.45, 4.35, 2.6, 0.65, "Truy xuất (luôn đúng một lần)", "white")
    box(ax, 0.45, 3.25, 2.6, 0.65, "Ghép kết quả vào lời nhắc", "white")
    box(ax, 0.45, 2.15, 2.6, 0.65, "Mô hình ngôn ngữ sinh câu trả lời", "white")
    box(ax, 0.45, 1.05, 2.6, 0.65, "Câu trả lời", "gray")
    for y in (5.45, 4.35, 3.25, 2.15):
        arrow(ax, (1.75, y), (1.75, y - 0.45))
    ax.text(1.75, 0.55, "Mã quyết định: truy xuất gì, mấy lần,\nvới công cụ nào. Mô hình chỉ viết.", fontsize=7.8, color=MUTED, ha="center", va="center", linespacing=1.3)

    # --- đường kẻ giữa
    line(ax, [3.6, 3.6], [0.3, 6.6], dashed=True)

    # --- cột phải: Agentic RAG
    ax.text(5.4, 6.65, "(b) Agentic RAG (đồ án)", fontsize=10, fontweight="bold", color=INK, ha="center", va="top")
    box(ax, 4.1, 5.45, 2.6, 0.65, "Câu hỏi + trạng thái hội thoại", "gray")
    band(ax, 3.9, 1.55, 3.2, 3.55, "vòng lặp, tối đa 5 bước", "blue")
    box(ax, 4.1, 3.95, 2.8, 0.7, "Mô hình ngôn ngữ suy nghĩ\nvà chọn hành động", "white", bold=True, size=8.2)
    box(ax, 4.1, 2.7, 2.8, 0.7, "Công cụ: tìm, gợi ý, so sánh,\nghi nhớ phản hồi...", "white", size=8.2)
    arrow(ax, (5.4, 5.45), (5.4, 4.65))
    arrow(ax, (5.0, 3.95), (5.0, 3.4))
    arrow(ax, (5.8, 3.4), (5.8, 3.95))
    label(ax, 5.95, 3.68, "kết quả", size=7)
    box(ax, 4.1, 0.75, 2.8, 0.5, "Câu trả lời cuối, đã kiểm chứng", "gray", size=8)
    arrow(ax, (6.5, 1.55), (6.5, 1.25))
    ax.text(5.4, 0.35, "Mô hình quyết định, mã bảo đảm\n(công cụ, số bước, kiểm chứng).", fontsize=7.8, color=MUTED, ha="center", va="center", linespacing=1.3)
    save(fig, "hinh_2_10_rag_va_agentic_rag.png")


def fig_harness():
    """Hình 2.11. Mô hình ngôn ngữ ở giữa; phần mã bao quanh (harness) quyết định nó làm được và không làm được gì."""
    W, H = 7.2, 7.6
    fig, ax = canvas(W, H)

    band(ax, 0.1, 1.55, 7.0, 5.95, "Harness: toàn bộ phần mã bao quanh mô hình ngôn ngữ", "blue", dx=0.2)
    box(ax, 2.35, 3.85, 2.5, 1.3, "Mô hình ngôn ngữ\n(suy luận, chọn hành động,\nviết câu trả lời)", "white", bold=True, size=8.6)

    top = [("Lời nhắc hệ thống\nvà giao thức JSON", 0.3), ("Bộ công cụ\n(8 công cụ)", 2.55), ("Bộ nhớ và ngữ cảnh\n(phiên, ghi chú, sở thích)", 4.8)]
    for text, x in top:
        box(ax, x, 6.0, 2.0, 0.95, text, "white", size=8)
        arrow(ax, (x + 1.0, 6.0), (3.6 if x == 2.55 else (3.0 if x < 2 else 4.2), 5.15))
    bottom = [("Vòng lặp agentic\n(≤ 5 bước, ≤ 3 công cụ)", 0.3), ("Kiểm chứng câu trả lời\n(trích dẫn, giá, đường dẫn)", 2.55), ("Đường dự phòng\n(bộ luật, câu mẫu)", 4.8)]
    for text, x in bottom:
        box(ax, x, 2.15, 2.0, 0.95, text, "white", size=8)
        arrow(ax, (x + 1.0, 3.1), (3.6 if x == 2.55 else (3.0 if x < 2 else 4.2), 3.85))

    box(ax, 0.1, 0.2, 7.0, 0.95, "Hệ thống thật bên dưới: Qdrant (sản phẩm, đánh giá) · mô hình gợi ý (User Tower + bộ xếp hạng lại)\nPostgreSQL (hồ sơ sở thích, giỏ hàng, đơn) · dịch vụ mô hình ngôn ngữ", "gray", size=8)
    arrow(ax, (3.6, 1.55), (3.6, 1.15), dashed=True)
    save(fig, "hinh_2_11_harness.png")


if __name__ == "__main__":
    fig_rag_vs_agentic()
    fig_harness()
    fig_kho_tri_thuc()
    fig_tim_kiem()
    fig_react()
