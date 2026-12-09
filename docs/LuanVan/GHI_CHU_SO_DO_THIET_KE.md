# Ghi chú sơ đồ cho mục 2.3 "Thiết kế hệ thống" (22/10/2026)

> Mục đích: ghi lại sơ đồ nào đã có, sơ đồ nào đã cũ so với hệ thống hiện tại (bộ xếp hạng MLP, tác tử ReAct, bộ nhớ gu dùng chung cho trang chủ), và sơ đồ nào còn thiếu, để bổ sung dần. Chưa sửa mục 2.3 hay vẽ lại sơ đồ nào; file này chỉ là ghi chú.
> Đối chiếu với mã ngày 22/10/2026 (`hm/src/datn/`, `hm/apps/`, `docker-compose.yml`, `hm/deploy/azure/`).

## 0. Cập nhật sau khi vẽ lại (22/10/2026)

Các sơ đồ ở mục 2 và 3 bên dưới **đã được vẽ lại** thành một trang artifact mới: [Sơ đồ thiết kế ShopSense](https://claude.ai/artifact/FoEwH4aH6auo1QTZ2E9EhH). Ảnh PNG (mật độ gấp 3, nền trắng, không kèm tiêu đề) nằm trong [`images/2.3/moi/`](images/2.3/moi/); mã nguồn trang và script xuất ảnh ở [`images/2.3/sodo_thiet_ke/`](images/2.3/sodo_thiet_ke/) (sửa `so_do_thiet_ke.html` rồi chạy `export.js` bằng Node và `puppeteer-core` để xuất lại). Mục 2.3 đã dùng các ảnh mới (Hình 2.3.2 đến 2.3.19).

| Ảnh mới (`images/2.3/moi/`) | Thay cho | Dùng ở |
|---|---|---|
| `01_kien_truc_dich_vu` | `kien_truc_service.png`, `4_2` (cũ) | Hình 2.3.2 |
| `02_thanh_phan_backend` | mới (trước chưa có) | Hình 2.3.3 |
| `03_pipeline_he_goi_y` | `kien_truc_goi_y.png`, `4_4` (cũ) | Hình 2.3.4 |
| `04_cac_lop_cua_rag` | `4_3` (cũ) | Hình 2.3.7 |
| `07_chon_duong_xu_ly` | `6_6` (cũ) | Hình 2.3.8 |
| `09_bo_nho_gu` | mới | Hình 2.3.9 |
| `10_phoi_hop_chatbot_goi_y` | mới (mục 3.2 của ghi chú này) | Hình 2.3.10 |
| `08_kiem_chung_cau_tra_loi` | `6_4` (cũ) | Hình 2.3.12 |
| `05_so_do_lop_chatbot` | `chatbot_layer.png`, `5_6` (cũ) | Hình 2.3.13 |
| `12_erd_postgres` | `ERD_db.png` (thêm `taste_notes`) | Hình 2.3.14 |
| `13_chuoi_dung_du_lieu` | `5_5` (cũ, sửa MLP) | Hình 2.3.15 |
| `06_tuan_tu_mot_luot_chat` | `hanh_vi_chat.png`, `6_1` (cũ) | Hình 2.3.16 |
| `11_tuan_tu_danh_cho_ban` | `hanh_vi_goi_y.png`, `6_3` (cũ) | Hình 2.3.17 |
| `14_so_do_trien_khai` | `7_0` (cũ, thêm Caddy) | Hình 2.3.18 |
| `15_tuan_tu_xac_thuc` | mới (mục 3.6) | Hình 2.3.19 |

**Còn lại, chưa đưa vào 2.3** (ảnh cũ trong `images/2.3/artifact/` vẫn đúng với hệ thống, chỉ cần cắt phần tiêu đề và chú thích): `4_1` bối cảnh hệ thống, `6_2` Lưu/Ẩn/Hoàn tác, `6_5` đặt hàng trong một giao dịch, `6_8` trạng thái phiên chat, `6_9` trạng thái một sản phẩm trong gu, `6_10` trạng thái đơn hàng. **Chưa vẽ:** sơ đồ thành phần phía giao diện (Next.js), ảnh chụp màn hình giao diện (mục 3.8), và đặc tả UC01, UC02, UC10–UC14 (phần chữ).

**Hai điều cần nhớ khi dùng ảnh mới.** (1) Ảnh ghi bộ xếp hạng là **MLP** (khớp báo cáo), trong khi hệ thống đang chạy trên máy ảo vẫn là LightGBM 24 đặc trưng cho đến khi chuyển mã phục vụ. (2) Cơ chế "dùng lại nhóm 60 ứng viên khi tinh chỉnh" chỉ có ở đường luật; ảnh `03` và `07` đã ghi đúng điều này, nhưng dòng UC04 trong `use_case.png` cũ vẫn viết chung chung.

## 1. Nguồn sơ đồ và ảnh đã kéo về

| Nguồn | Ngày | Có gì | Ảnh đã lưu ở |
|---|---|---|---|
| Artifact "Hồ sơ thiết kế ShopSense" (https://claude.ai/artifact/SXCuAePETBmsrezWDce4Qg) | 15/10 | 19 sơ đồ theo 8 pha thiết kế (use case, kiến trúc, dữ liệu, hành vi, triển khai) + các bảng yêu cầu, API, ma trận suy giảm, quyết định thiết kế | [`images/2.3/artifact/`](images/2.3/artifact/) (19 ảnh PNG, tên dạng `<số mục artifact>_<tên>.png`) |
| Artifact "Kiến trúc hệ gợi ý và RAG" (https://claude.ai/artifact/XXNwmUA1nd1YWeZAREiJ1b) | 08/10 | 1 sơ đồ lớn (RAG 5 bước, recommender 6 bước) + biểu đồ kết quả | Không xuất: artifact 15/10 đã thay thế, và sơ đồ cũ hơn nên lệch nhiều hơn |
| `hm/docs/images/` | 22/10 | 10 ảnh (đã có trong thư mục dự án): use case, ERD, kiến trúc dịch vụ, sơ đồ lớp, hai sơ đồ tuần tự, bảng yêu cầu và đặc tả | 6 ảnh đã sao chép vào [`images/2.3/`](images/2.3/) và đang dùng trong bản 2.3 |

Cách xuất: mở trang HTML của artifact bằng Chrome không giao diện, chụp từng khối `figure`, độ phân giải gấp đôi. Mỗi ảnh **có kèm tiêu đề và chú thích** của artifact (cần cắt hoặc vẽ lại khi đưa vào Word). Ở ảnh mermaid (6.x) một vài nhãn bị cắt chữ cuối ("parse_intent theo luậ"); đây là lỗi hiển thị của nhãn trong mermaid, không phải lỗi dữ liệu. Có thể xuất lại bất cứ lúc nào.

Các ảnh `hm/docs/images/` thực chất là bản xuất của các sơ đồ trong artifact 15/10 (cùng nội dung, nên cũng lỗi thời giống nhau). Bảng 2 đã gộp.

## 2. Đối chiếu từng sơ đồ với hệ thống hiện tại

Trạng thái: **Dùng được** (đúng, đưa vào được), **Sửa nhỏ** (đúng gần hết, đổi vài chữ hoặc ô), **Vẽ lại** (mô tả hệ thống trước khi đổi).

| Ảnh (trong `images/2.3/artifact/`) | Nội dung | Hợp với mục | Trạng thái | Cần sửa gì |
|---|---|---|---|---|
| `3_0_use_case.png` (= `use_case.png`) | 14 use case, 4 tác nhân | 2.3.1, đang dùng | **Dùng được** | Chú thích UC08: từ 22/10 trang chủ đã dùng bộ nhớ gu (artifact nói chưa). Dòng UC04 ("lọc lại 60 ứng viên") chỉ đúng ở đường luật |
| `4_1_boi_canh_he_thong.png` | Bối cảnh (C4 mức 1): khách, quản trị viên, LLM, Hugging Face, Kaggle | 2.3.3 | **Dùng được**, chưa đưa vào | Thêm điểm vào HTTPS (Caddy) nếu muốn khớp bản triển khai công khai |
| `4_2_cac_container_va_duong_goi_giua_chung.png` (= bản cũ của `kien_truc_service.png`) | Các container và đường gọi | 2.3.3 | **Sửa nhỏ**: dùng `kien_truc_service.png` (22/10) | "User Tower + 7 nguồn + LightGBM" → MLP; thêm Caddy và cổng 80/443; mũi tên backend → recommender nay còn gửi cả `events` |
| `4_3_ben_trong_chatbot_rag_cac_lop_va_module.png` | 5 lớp của chatbot: HTTP, điều phối, hành động, helper, dịch vụ | 2.3.5 | **Vẽ lại** | Mô tả bộ định tuyến theo luật. Thiếu gói `agent/react/` (`loop.py`, `tools.py`, `prompts.py`) nằm giữa lớp điều phối và lớp hành động; `intent/` thành đường dự phòng; "LLM phân loại" thành "LLM điều khiển". Lớp 2 phải vẽ hai đường: ReAct và luật |
| `4_4_ben_trong_he_goi_y_tu_lich_su_den_top_k.png` (= `kien_truc_goi_y.png`) | 7 nguồn ứng viên, hợp nhất, đặc trưng, LightGBM, sắp và lọc | 2.3.4 (và 2.5) | **Vẽ lại** | 24 đặc trưng → 17 (bỏ 7 cờ nguồn); LightGBM → MLP listwise; "tối đa 1.300 món" là tổng ngân sách trước khi bỏ trùng, còn báo cáo ghi ≈ 1.000 sau khi bỏ trùng, nên ghi cả hai. Sơ đồ này cũng trùng ý với Hình 2.5 trong 2.5, nên chọn một |
| `5_1_mo_hinh_quan_he_trong_postgres.png` (= `ERD_db.png`) | ERD 8 bảng | 2.3.6, đang dùng | **Sửa nhỏ** | Thiếu bảng `taste_notes` (id, user_id, note_id, text, kind, ts) |
| `5_5_du_lieu_di_vao_he_thong_chuoi_dung_offli.png` | Chuỗi notebook Kaggle → gói phục vụ → 4 lệnh dựng cửa hàng | 2.3.6 hoặc 2.7.4 | **Sửa nhỏ** | Ô notebook 03 ghi "LightGBM, 24 đặc trưng"; gói phục vụ ghi `reranker_lgbm.txt`; chưa có các notebook phân tích (E14–E17) và trọng số MLP |
| `5_6_cac_lop_chinh_cua_chatbot.png` (= `chatbot_layer.png`) | Sơ đồ lớp | 2.3.5, đang dùng | **Vẽ lại** | Thiếu `Tool`, `ToolCtx`, hàm `run_react`, `TasteNote`, `LLM` client, `ChatRequest`. Giữ `Session`, `PreferenceProfile`, `HybridSearcher` |
| `6_1_mot_luot_chat_tim_san_pham_cua_khach_da_.png` (= `hanh_vi_chat.png`) | Sequence một lượt chat | 2.3.8, đang dùng | **Vẽ lại** | Bước 5 "hiểu ý định" thực chất là lần gọi LLM chọn công cụ; thiếu vòng Thought → Action → Observation với ≥ 2 lần gọi LLM và bước kiểm chứng viết lại. Đây là sơ đồ quan trọng nhất cần thay (xem 3.1) |
| `6_2_luu_an_va_hoan_tac.png` | Lưu / Ẩn / Hoàn tác | 2.3.8 | **Dùng được**, chưa đưa vào | Thêm: cùng sự kiện này nay nuôi cả "Dành cho bạn" |
| `6_3_trang_chu_danh_cho_ban.png` (= `hanh_vi_goi_y.png`) | Sequence trang chủ | 2.3.8, đang dùng | **Vẽ lại** | Đã đổi 22/10: backend gửi cả `events` sang recommender; thích tính như đã vào giỏ, không thích bị loại (`/recommend` nhận `events`, `exclude_item_ids`). Artifact còn ghi "đường này chưa đọc bộ nhớ gu" |
| `6_4_kiem_tra_cau_tra_loi_cua_llm.png` | Kiểm tra grounding, thử lại một lần | 2.3.5 | **Vẽ lại** | Đường luật (`AnswerGenerator`) đúng, thử lại một lần. Đường ReAct: tối đa 2 lần viết lại, thêm `alignment_issues` (mã khớp tên) và điều kiện bắt buộc có trích dẫn. Nên vẽ cả hai hoặc ghi rõ đây là đường luật |
| `6_5_dat_hang_trong_mot_giao_dich.png` | Checkout có khóa hàng | 2.3.8 | **Dùng được**, chưa đưa vào | Khớp `orders/router.py` |
| `6_6_chatbot_re_nhanh_the_nao.png` | Flowchart định tuyến intent (luật → LLM phân loại → 8 hành động) | 2.3.5 | **Vẽ lại** | Là cây rẽ nhánh của đường luật. Cây mới: có LLM và là tin nhắn/ảnh (không phải nút bấm) → ReAct; ngược lại → luật; ReAct lỗi → luật (`rules_fallback`) |
| `6_7_chuoi_du_phong_khi_tim_kiem.png` | Chuỗi dự phòng: pool → vector → từ khóa → bán chạy → cộng điểm model | 2.3.5 | **Sửa nhỏ** | Nhánh "Refine và pool cũ còn dùng được" chỉ có ở đường luật; ở ReAct mỗi lần gọi `search_products` là tìm mới |
| `6_8_phien_chat_trong_ram.png` | Trạng thái phiên chat | 2.3.5 hoặc 2.3.8 | **Dùng được**, chưa đưa vào | Khớp (TTL 1 giờ, tối đa 2.000 phiên) |
| `6_9_mot_san_pham_trong_gu_cua_khach.png` | Trạng thái một sản phẩm trong gu | 2.3.5 hoặc 2.3.8 | **Dùng được**, chưa đưa vào | Khớp `agent/preferences.py` (trọng số, nửa đời 30 ngày, ngưỡng ±0,25) |
| `6_10_trang_thai_don_hang.png` | Trạng thái đơn hàng | 2.3.6 | **Dùng được**, chưa đưa vào | Là luồng dự kiến; API chưa chặn chuyển ngược và hủy đơn chưa trả tồn (ghi trong phần hạn chế) |
| `7_0_so_do_trien_khai.png` | Sơ đồ triển khai: máy phát triển, Kaggle, VM, 6 container, 3 volume | 2.3 (mục triển khai) | **Sửa nhỏ** | Thiếu container Caddy (điểm vào HTTPS, cổng 80/443) và tên miền công khai; câu "chỉ cổng SSH mở ra Internet" không còn đúng; các giới hạn bộ nhớ khớp `docker-compose.yml` |

## 3. Sơ đồ còn thiếu (cần vẽ mới)

Thứ tự ưu tiên cho việc viết mục 2.3.

### 3.1. Sequence "một lượt chat theo vòng lặp agentic" (ưu tiên 1, thay `hanh_vi_chat.png`)

Lý do: nó là sơ đồ trung tâm của phần chatbot và hiện không có sơ đồ nào đúng. Gợi ý nội dung (đối chiếu `agent/react/loop.py`, `agent/orchestrator.py`):
- Người tham gia: Khách, Web, Backend, Postgres, RAG (harness), LLM, Công cụ (search/recommend/...), Qdrant, Recommender.
- Chuỗi: Backend gom ngữ cảnh khách → RAG dựng ngữ cảnh → vòng lặp: LLM (Thought + Action) → công cụ → Qdrant và Recommender → OBSERVATION → LLM … → `final` → kiểm chứng (`check_grounding`, `alignment_issues`) → [viết lại ≤ 2 lần | câu mẫu] → Backend (lưu sự kiện và ghi chú, gắn giá và tồn kho) → Web.
- Khung `loop` (≤ 5 lần gọi LLM) và `alt` (kiểm chứng đạt / không đạt / LLM lỗi → bộ luật).

### 3.2. Sơ đồ "phối hợp giữa chatbot và hệ gợi ý" (ưu tiên 1, đúng chỗ bạn nói đã cải tiến)

Hiện có **hai đường** dùng bộ nhớ gu để gọi cùng một dịch vụ gợi ý, và chưa có sơ đồ nào vẽ chúng cạnh nhau:

| | Đường chat (dịch vụ RAG gọi) | Đường "Dành cho bạn" (backend gọi) |
|---|---|---|
| Ai dựng hồ sơ gu | Dịch vụ RAG (`personalization.py`, `PreferenceProfile`) | Dịch vụ gợi ý (`apps/recommender/app/main.py`, cùng lớp `PreferenceProfile`) |
| Gửi sang `/recommend` | `history` đã trộn (giỏ/đơn + món đã thích) | `history` (giỏ/đơn) + `events` thô |
| Món không thích | RAG tự loại khỏi kết quả và hạ điểm láng giềng | Dịch vụ gợi ý loại thẳng (`exclude_item_ids`) |
| Dùng điểm của mô hình | Cộng 0,6/(60 + hạng) vào điểm tìm kiếm | Làm thứ tự chính |
| Khi lỗi | Bỏ phần cộng điểm | Mỗi danh mục một sản phẩm |

Gợi ý hình: một sơ đồ hai làn (swimlane) với nguồn chung là bảng `preference_events` / `taste_notes` ở Postgres, hai làn song song và phần mã dùng chung `PreferenceProfile`. Điểm cần nói rõ: cùng một phép toán gu (trọng số, nửa đời 30 ngày, ngưỡng ±0,25) chạy ở hai nơi.

### 3.3. Sơ đồ luồng dữ liệu bộ nhớ gu (hai tầng) (ưu tiên 2)

Nguồn sự kiện (nút Lưu/Ẩn trên web, lời nói trong chat, xem chi tiết) → Postgres (`preference_events`, `taste_notes`) → nạp 90 ngày, tối đa 300 + 100 sự kiện → RAG (profile, ghi chú vào ngữ cảnh) → quyết định (vào lịch sử Tower, loại, hạ điểm) → ghi ngược (sự kiện/ghi chú mới) về backend. Kèm tầng ngắn hạn: phiên RAM (TTL 1 giờ). `6_9` (trạng thái một sản phẩm) là phần chi tiết, nhưng chưa có hình tổng quan.

### 3.4. Sơ đồ chọn đường xử lý của chatbot (ưu tiên 2, thay `6_6`)

Flowchart: tin nhắn/ảnh/nút → có LLM và `RAG_AGENT_MODE=react`? → ReAct (thành công) | lỗi → `rules_fallback` | nút bấm → thẳng vào hành động | luật. Gắn nhãn `meta.agent` (`react`, `rules`, `rules_fallback`) ở từng nhánh.

### 3.5. Sơ đồ triển khai có điểm vào HTTPS (ưu tiên 2, thay `7_0`)

Vẽ lại `7_0` với Caddy (80/443, Let's Encrypt) → web → route `/api/*` → backend; ghi cổng nào mở ra Internet; giữ phần máy phát triển và Kaggle.

### 3.6. Sơ đồ tuần tự xác thực và phân quyền (ưu tiên 3)

Đăng ký/đăng nhập → bcrypt → JWT HS256 60 phút → `Authorization: Bearer` → ba phụ thuộc (`current_user`, `admin_user`, `optional_user`) → 401/403. Chưa có sơ đồ nào về bảo mật, trong khi mục 2.3 đã hứa phần thiết kế bảo mật.

### 3.7. Sơ đồ thành phần của backend (ưu tiên 3)

Các gói `auth`, `catalog`, `cart`, `orders`, `preferences`, `recommendations`, `chat`, `core`; mũi tên phụ thuộc giữa chúng và tới Postgres, Qdrant, dịch vụ RAG, dịch vụ gợi ý. Giúp phần 2.7.1 viết ngắn hơn.

### 3.7b. Pipeline hai giai đoạn của mô hình gợi ý (cập nhật, ưu tiên 3)

`hinh_2_5_ba_buoc.png` (2.5) còn ghi "24 đặc trưng, LightGBM LambdaRank"; `hinh_2_9_muc_quan_trong_dac_trung.png` là gain của LightGBM, phải thay bằng permutation importance của MLP khi có số đo.

### 3.8. Ảnh chụp màn hình giao diện (ưu tiên 3)

Chưa có ảnh nào. Cần: trang chủ (có "Dành cho bạn"), khung chat với thẻ sản phẩm và "xem cách trợ lý suy luận", bảng bộ nhớ gu, giỏ hàng/đặt hàng, trang quản trị. Dùng cho 2.3.9 và 2.7.2.

## 4. Phần chữ còn thiếu ở 2.3 (không phải sơ đồ)

- Đặc tả use case UC01, UC02, UC10–UC14 (bảng 2.3.1 mới có UC03–UC09).
- Thiết kế xử lý lỗi và mã lỗi chung (400/401/403/404/409/422/502/503 và ý nghĩa), ma trận suy giảm của backend khi **Postgres hoặc Qdrant (backend)** hỏng (hiện "chưa có đường lùi").
- Thiết kế giám sát và ghi log: `request_id`, `meta.timings_ms`, `meta.agent`, `meta.steps`.
- Ma trận truy vết yêu cầu → use case → mã → kiểm thử (artifact có bản nháp ở pha 2, cần cập nhật; WFR-13 đến 17 **chưa có test**).
- Bảng "các quyết định thiết kế" (phương án khác, lý do, cái giá): artifact có 9 dòng, nên đưa vào và cập nhật (dòng "Hiểu câu bằng luật, LLM chỉ cho ca unknown" đã ngược với hệ thống hiện tại; dòng "Model đóng băng" vẫn đúng).
- Tài liệu API hoàn chỉnh theo OpenAPI (tham số, mã lỗi); bản 2.3.7 mới là danh sách điểm cuối.

## 5. Những chỗ trong artifact 15/10 đã lỗi thời (ngoài sơ đồ)

Nếu lấy chữ từ artifact để viết tiếp, đổi các mục sau:

| Artifact ghi | Hiện tại |
|---|---|
| "8 hành động chat (tìm, gợi ý, ...)"; "Hiểu câu bằng luật, LLM chỉ cho ca unknown" | Tác tử ReAct điều khiển (từ 15/10); luật chỉ là dự phòng; 8 công cụ |
| "7 + 24 nguồn ứng viên và đặc trưng", LightGBM | 7 nguồn, 17 đặc trưng, MLP listwise là bộ xếp hạng chính (chưa triển khai lên hệ thống chạy) |
| "Trang chủ chưa đọc bộ nhớ gu" (việc còn hở số 1) | Đã sửa 22/10 |
| "Image Docker chưa build lại sau dọn dẹp 15/10" | Đã build và triển khai sau đó (cần kiểm lại trạng thái hiện tại trước khi ghi) |
| "Chỉ SSH mở ra Internet"; chưa có Caddy | Có Caddy, HTTPS công khai (cổng 80/443) |
| "218 test" | Số này đo ngày 15/10, từ đó đã thêm test (ví dụ `test_for_you_taste_memory.py`); chạy lại `pytest hm/tests` trước khi ghi |
| "HitRate@12 = 0,1275" (LightGBM 24) | Bộ số MLP: 14,45% (3 hạt giống) |
| Hai collection "tương tự" (việc còn hở) | Vẫn đúng: `hm_product_embeddings` (backend) và `hm_products` (RAG) |
| Chưa có migration; `catalog import-hm` chạy `TRUNCATE ... CASCADE` | Vẫn đúng, nên ghi ở phần hạn chế |

## 6. Gợi ý thứ tự làm tiếp

1. 3.1 và 3.2 (hai sơ đồ đúng chỗ đã thay đổi nhiều nhất; nên làm cùng lúc).
2. Sửa nhỏ: ERD (thêm `taste_notes`), triển khai (Caddy), `kien_truc_service` (MLP), use case (UC08).
3. 3.3 và 3.4; thêm `6_2`, `6_5`, `6_8`, `6_9`, `6_10` vào 2.3.8 vì đã đúng và chỉ cần cắt phần chú thích.
4. 3.5 đến 3.8 và phần chữ ở mục 4.
