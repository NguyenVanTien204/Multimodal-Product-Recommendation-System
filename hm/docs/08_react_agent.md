# Trợ lý ReAct: LLM tự quyết định từng bước (15/10/2026)

Trước đây mỗi tin nhắn đi qua bộ định tuyến luật (regex tiếng Việt/Anh) rồi gọi đúng một hành động; mỗi lượt gần như độc lập.
Từ nay, khi có LLM (`RAG_LLM_*`), **LLM điều khiển cả hội thoại** theo vòng ReAct: *Thought → Action → Observation → … → Final*.
Bộ định tuyến luật chỉ còn là đường lui (không có LLM, LLM lỗi, hoặc nút bấm trên giao diện).

## Một lượt chat
1. `build_messages` ghép: system prompt (vai trò, giao thức JSON, danh mục công cụ, quy tắc) + **ngữ cảnh phiên** + **toàn bộ hội thoại trước đó**
   (mỗi câu trả lời của trợ lý kèm danh sách sản phẩm đã hiển thị) + tin nhắn mới.
   Ngữ cảnh phiên gồm: ghi chú sở thích đã nhớ, món đã thích/đã loại, lịch sử mua, truy vấn + bộ lọc hiện tại, và danh sách đang hiển thị có đánh số (`#1 [id=…]`).
2. LLM xuất đúng một JSON: `{"thought", "actions":[{"tool","args"}]}` hoặc `{"thought","final":{"reply","suggestions"}}` (tối đa 3 công cụ mỗi bước, 5 bước mỗi lượt).
3. Mỗi công cụ chạy trên pipeline thật rồi trả về OBSERVATION; LLM đọc và quyết định bước tiếp theo.
4. `final.reply` bị kiểm tra bằng code trước khi gửi: trích dẫn tồn tại, giá có trong dữ liệu, không có đường dẫn lạ, và **mã `[P#]` khớp tên sản phẩm trong câu**.
   Sai thì LLM được yêu cầu viết lại (tối đa 2 lần); vẫn sai thì dùng câu mẫu dựng thẳng từ dữ liệu.

## Công cụ (`hm/src/datn/agent/react/tools.py`)
| Công cụ | Việc làm | Bao bọc |
|---|---|---|
| `search_products` | tìm theo văn bản/ảnh + lọc giá/màu/đối tượng, xếp hạng lại theo gu cá nhân | `actions.search` |
| `recommend_for_me` | gợi ý cá nhân hóa bằng User Tower + Reranker | `actions.recommend` |
| `find_similar` | món giống món đang hiển thị | `actions.similar` |
| `get_product_info` | chi tiết + nhận xét người mua + lý do xếp hạng | `actions.explain` |
| `compare_products` | so sánh 2–4 món | `actions.compare` |
| `save_feedback` | ghi nhận thích/không thích | `Session.record` |
| `remember` / `forget_note` | thêm/xóa ghi chú sở thích (văn bản tự do) | `notes.py` |

Các hành động cũ được tái dùng nguyên: `ChatAgent.generate` có chế độ "im lặng" (`silent.py`) trả về bằng chứng thay vì gọi LLM viết câu trả lời,
nên công cụ trả về đúng dữ liệu mà câu trả lời cuối được phép dựa vào.

## Bộ nhớ sở thích
- **Sự kiện** (thích/không thích/xem/mua) về *sản phẩm*: như trước (`preferences.py`), ảnh hưởng xếp hạng.
- **Ghi chú** về *con người* (`notes.py`): "Thích phong cách tối giản, màu be/trắng", "Ngân sách quanh 300k"… do LLM tự rút ra bằng `remember`.
  Mỗi lượt LLM đọc lại toàn bộ ghi chú. Tối đa 20 ghi chú × 160 ký tự; không lưu thông tin nhạy cảm/định danh (quy định trong prompt).
- Người dùng đăng nhập: backend lưu ghi chú ở bảng `taste_notes` (tạo tự động khi khởi động), gửi lại cho rag ở mỗi lượt (`notes`),
  và thay toàn bộ khi rag báo `notes_changed`. Người dùng xem/xóa từng ghi chú trong bảng "Bộ nhớ" của khung chat
  (`GET /me/preferences` trả `notes`, `DELETE /me/preferences/notes/{id}`); "Đặt lại sở thích" xóa cả ghi chú.
  Khách chưa đăng nhập: ghi chú chỉ sống trong phiên chat (RAM, TTL 1 giờ).

## Cấu hình và đường lui
- `RAG_AGENT_MODE=react` (mặc định) | `rules` (chỉ bộ định tuyến luật, không gọi LLM để điều phối).
- LLM hỏng/hết quota hoặc không tuân thủ giao thức JSON → lượt đó chạy bằng luật (`meta.agent = "rules_fallback"`, lý do ở `meta.agent_error`).
- Nút bấm trên giao diện (giải thích, so sánh, thích/ẩn, quên) vẫn đi thẳng vào hành động, không qua LLM.
- `meta.agent`, `meta.steps` (thought + công cụ từng bước), `meta.tools` có trong phản hồi; giao diện chat hiển thị "Xem cách trợ lý suy luận".

## Đánh đổi (trung thực)
- **Độ trễ** (đo trên VM Azure, Gemini 3.5 Flash-Lite, lượt đã nóng máy): thường 2 lần gọi LLM mỗi lượt (một để quyết định/gọi công cụ, một để trả lời), tổng 3,7–4,2 giây cho lượt tìm/so sánh; lượt xã giao 1,8 giây. Mã hóa + truy vấn chỉ chiếm < 0,5 giây. Mỗi lần gọi LLM khoảng 1,5 giây nên so với pipeline cũ (một lần gọi LLM để viết câu trả lời) chậm hơn chừng 1–1,5 giây. Lượt đầu sau khi khởi động lại container rất chậm (~20 giây). Trường hợp xấu (công cụ lỗi, phải viết lại) có thể lên 4–5 lần gọi.
- **Hạn mức Gemini**: gấp 2–4 lần số request so với trước.
- **Không còn đảm bảo xác định**: cùng một câu có thể được xử lý hơi khác nhau giữa các lần; phần chống bịa (kiểm tra trích dẫn/giá/tên) là rào chắn bằng code, còn chất lượng phán đoán phụ thuộc mô hình.
- Kiểm tra khớp mã–tên là heuristic bảo thủ (chỉ xét câu có nêu tên sản phẩm).

Kiểm thử: `hm/tests/test_react_agent.py` (LLM kịch bản: ngữ cảnh hội thoại, công cụ, ghi chú, grounding, đường lui), `hm/tests/test_chat_gateway.py` (ghi chú ở backend).

## Lỗi đã gặp khi chạy thật
- Mô hình đôi khi viết công cụ ở dạng phẳng `{"tool": "search_products", "query": ...}` thay vì `{"tool", "args": {...}}`; tham số bị mất nên `save_feedback`/`search_products` nhận tham số rỗng. Bộ đọc giờ chấp nhận cả hai dạng (và `arguments`/`parameters`/`params`/`input`), thông báo lỗi nêu rõ tham số nhận được, và tìm kiếm không tham số không còn lặp lại truy vấn cũ. `meta.steps[].calls` lưu tham số và kết quả từng công cụ để dễ chẩn đoán.
- Phiên chat nằm trong RAM của rag: khởi động lại container thì mất danh sách đang hiển thị trong phiên, dù giao diện vẫn còn hiện danh sách cũ.
