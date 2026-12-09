> **Ghi chú cho tác giả (xóa khi dán vào Word).** Bản rút gọn của chương 3 (bản dài trước đó còn trong lịch sử Git và bản sao ở thư mục tạm của phiên làm việc). Giữ khung 3.1–3.7. **Đã bỏ cho đỡ rối:** khoảng tin cậy và kiểm định bootstrap (chỉ còn một câu về mức sai số), CandidateRecall/CandidateHitRate, các "lát" phân tích (warm, strict-cold, never-sold, mua lại, khám phá), tiêu chí đặt trước, thí nghiệm hàm mất mát, bảng độ giống láng giềng, cổng/tỉ lệ ID–văn bản–ảnh trong tower, bảng tuyến giao diện, bảng "những điều được và chưa được khẳng định" (nội dung đã chuyển vào các nhận xét và mục hạn chế). **Số liệu giữ nguyên, không đo lại.** Chương chỉ dùng chỉ số theo negative sampling 1 + 99: HR@10, HR@20, NDCG@10, MRR (lấy từ `hm/docs/results/lab/study_sampled_table_a.json` và `sampled/sampled_comparison.md`); Recall@K = HR@K và MAP = MRR vì mỗi trường hợp chỉ có 1 sản phẩm đúng. **Đã bỏ toàn bộ chỉ số xếp hạng toàn danh mục (HitRate@12/@100)**, kéo theo bỏ: hàng "tower + luật phục vụ", mục bóc tách luật phục vụ, bảng chèn vị trí, các con số HitRate@500 của phân tích embedding. Hình đã vẽ lại bằng [`images/3/make_figures.py`](images/3/make_figures.py): chỉ còn Hình 3.1 (kết quả chính, chỉ biểu đồ (a)); các tệp hình cũ nằm trong `images/3/cu/`. **Mới thêm:** mục 3.3.4 "Nghiên cứu bóc tách User Tower" (A: tắt từng nguồn ID / văn bản / ảnh; B: ID-dropout, có huấn luyện lại; số từ E1, E16, E17 trong `hm/docs/03_experiments_and_results.md`).
>
> **Nguồn số liệu.** Mô hình gợi ý: `hm/docs/03_experiments_and_results.md` (E1, E8, E10–E17), `hm/docs/results/`. Chatbot và web: đo ngày 24/10/2026 trên máy ảo Azure bằng `hm/scripts/eval_chat_live.py`, `hm/scripts/eval_api_live.py` (kết quả thô ở `hm/docs/results/live/`); `pytest hm/tests`: 252 qua.
>
> **Cần bạn xem trước khi dán.** (1) Lỗi bán vượt tồn kho (mục 3.5.2) đã sửa trong mã và có kiểm thử hồi quy, **chưa triển khai lại, chưa chạy lại phép thử đua trên PostgreSQL thật**; sau khi triển khai nên chạy lại `eval_api_live.py` rồi sửa câu cuối mục 3.5.2. (2) Giao diện đang chạy chưa có nhãn "minh họa" cho đánh giá giả lập (đã sửa trong `hm/apps/web/components/ai-chat-assistant.tsx`, chưa triển khai). (3) Dịch vụ trên máy ảo vẫn dùng LightGBM, chưa dùng MLP; (4) Các hàng "bỏ nhóm đặc trưng" ở Bảng 3.7 lấy từ thí nghiệm còn 7 cờ nguồn, hàng "đủ 17" không có cờ; thí nghiệm E14/E17 cho thấy cờ không ảnh hưởng, nhưng nếu hội đồng hỏi cần nói rõ. (5) **Mục 2.5.1, 2.5.3, 2.5.4, 2.7 và Mở đầu còn nhắc bộ 24 đặc trưng, "7 cờ", HitRate@12 của LightGBM 24, tác dụng của luật phục vụ và "chương 3 báo cáo cả ba mức chèn vị trí" (chương 3 giờ không còn các số này vì chỉ dùng negative sampling)**; 2.5.3 còn viết "bóc tách 7 cờ ở chương 3" (chương 3 không còn), cần sửa cho khớp. (6) Mục 3.3.2 nói MLP dùng hàm mất mát "pointwise" cũng không kém "listwise", làm yếu câu "listwise" ở 2.5.3. (7) Danh sách công cụ AI ở 3.6 cần bạn xác nhận. (8) Kaggle: ghi GPU T4 theo `04_notebook_guide.md`. (9) **Mục 3.4 mới (đo thủ công + LLM-as-a-Judge):** số liệu từ `hm/docs/results/live/` (`chat_eval_summary_2026-10-26.md`, nhật ký bằng chứng `chat_eval_log_2026-10-26.md`, dữ liệu thô `chat_responses_*.jsonl`, `chat_judged_*.jsonl`). **Nhãn "đọc tay" (Bảng 3.12) do trợ lý AI đọc và gắn, không phải bạn**: cần bạn mở nhật ký, đọc lại 32 lượt (oos/nic/adv/chi) và sửa nhãn nếu không đồng ý, rồi nói để cập nhật bảng. (10) **Chưa có người chấm độc lập:** điền `human_rating_sheet.csv` (40 lượt, theo `human_rating_guide.md`, khoảng 40–60 phút) rồi chạy `summarize_chat_judge.py --human` để thêm mục "LLM so với người". (11) **Chưa chạy được:** lần chấm thứ 3 và 80 mẫu đối chứng âm (hết hạn mức ngày của `gemini-3.1-flash-lite`); chạy lại đúng lệnh trong nhật ký sau khi hạn mức đặt lại (≈14h giờ Việt Nam), rồi sẽ thêm mục "mẫu đối chứng" vào 3.4.4. (12) Các lỗi chatbot phát hiện (tiếng Anh, ngoài phạm vi, chỉ thị chèn) **chưa sửa** trong mã; nếu sửa thì cần đo lại.

---

# CHƯƠNG 3: THỰC NGHIỆM VÀ ĐÁNH GIÁ HỆ THỐNG

Chương này kiểm tra xem hệ thống ở chương 2 hoạt động tốt đến đâu, theo ba phần: mô hình gợi ý (mục 3.3), chatbot (mục 3.4) và hệ thống web cùng các API (mục 3.5). Mục 3.1 và 3.2 mô tả môi trường và cách đo, mục 3.6 khai báo việc dùng công cụ AI, mục 3.7 tổng kết. Số liệu về mô hình gợi ý lấy từ các tệp kết quả của notebook và script trong kho mã; số liệu về chatbot và web được đo trực tiếp trên hệ thống đang chạy hoặc bằng bộ kiểm thử tự động.

## 3.1. Môi trường thực nghiệm

### 3.1.1. Phần cứng

Công việc chạy trên ba môi trường (Bảng 3.1): Kaggle cho các bước nặng, máy cá nhân cho thí nghiệm nhỏ và kiểm thử, máy ảo Azure để chạy hệ thống hoàn chỉnh.

**Bảng 3.1. Các môi trường thực nghiệm**

| Môi trường | Cấu hình | Dùng cho |
| :--- | :--- | :--- |
| Máy cá nhân | AMD Ryzen 7 6800H, 16 GB RAM, NVIDIA RTX 3050 Laptop (4 GB VRAM), Windows 11 | Xử lý dữ liệu, thí nghiệm nhỏ, chạy kiểm thử, phát triển |
| Kaggle | GPU NVIDIA T4 | Mã hóa văn bản và ảnh, huấn luyện User Tower, đánh giá chính |
| Máy ảo Azure | 2 vCPU, 8 GB RAM, Ubuntu 22.04, **không GPU** | Chạy toàn bộ hệ thống; đo chatbot và API |

Mô hình ngôn ngữ của chatbot không chạy trên máy ảo mà được gọi qua API của Gemini (`gemini-3.5-flash-lite`), nên tốc độ và độ ổn định của chatbot phụ thuộc vào dịch vụ bên ngoài này.

### 3.1.2. Phần mềm

**Bảng 3.2. Phần mềm và thư viện chính (môi trường cục bộ)**

| Nhóm | Phiên bản |
| :--- | :--- |
| Học máy | Python 3.10.9, PyTorch 2.5.1, Transformers 4.49.0, LightGBM 4.7.0 |
| Vector | Qdrant 1.12 |
| Backend | FastAPI 0.142, SQLAlchemy 2.0, PostgreSQL 16 |
| Giao diện | Next.js 14.2, React 18.3, TypeScript 5.6 |
| Kiểm thử | pytest 9.1 |

Các notebook trên Kaggle dùng phiên bản có sẵn của nền tảng. Các dịch vụ trên máy ảo được đóng gói bằng Docker (mục 2.7.4).

## 3.2. Thiết lập thực nghiệm

### 3.2.1. Dữ liệu và cách chia

Thực nghiệm dùng tập hm_v1 (mục 2.2 và 2.4): 50.000 khách, 105.542 sản phẩm, 1.273.677 lượt mua. Dữ liệu được chia **theo thời gian** thành bốn phần liên tiếp (Bảng 3.3). Ba phần cuối dài 7 ngày, tính lùi từ ngày cuối của dữ liệu (22/09/2020). Với mỗi phần, mô hình phải dự đoán khách sẽ mua gì trong 7 ngày đó, và chỉ được dùng giao dịch xảy ra trước đó.

**Bảng 3.3. Các phần dữ liệu**

| Phần | Khoảng ngày | Lượt mua | Dùng để |
| :--- | :--- | ---: | :--- |
| Huấn luyện | 20/09/2018 – 01/09/2020 | 1.242.735 | Huấn luyện User Tower |
| Chọn mô hình | 02/09 – 08/09/2020 | 10.452 | Chọn số epoch của tower; làm nhãn huấn luyện cho bộ xếp hạng lại |
| Kiểm định | 09/09 – 15/09/2020 | 10.690 | Dừng sớm bộ xếp hạng lại; chọn tham số của luật phục vụ |
| Kiểm thử | 16/09 – 22/09/2020 | 9.800 | Chỉ để báo cáo kết quả |

Sau khi chọn xong số epoch và các tham số, mô hình được huấn luyện lại một lần với thêm hai tuần "chọn mô hình" và "kiểm định", rồi mới chấm trên tuần kiểm thử. Mọi kết quả chính trong chương là kết quả trên tuần kiểm thử (2.799 khách có mua hàng trong tuần này).

### 3.2.2. Cách đo

Mọi kết quả của mô hình gợi ý được đo bằng giao thức **negative sampling 1 + 99** dưới đây. Các chỉ số đều xoay quanh câu hỏi "sản phẩm khách thật sự mua có nằm cao trong danh sách gợi ý hay không".

**HR@10 (chỉ số chính).** Với mỗi sản phẩm khách thật sự mua trong tuần kiểm thử (có 8.715 trường hợp như vậy), ta trộn nó với 99 sản phẩm khách không mua, để mô hình xếp hạng 100 sản phẩm này. HR@10 là tỉ lệ trường hợp sản phẩm thật nằm trong 10 sản phẩm đầu; chọn bừa cho kết quả khoảng 0,10. Có hai mức:

- **Dễ:** 99 sản phẩm không mua được chọn ngẫu nhiên trong danh mục;
- **Khó:** 99 sản phẩm không mua được chọn theo độ phổ biến, nên cũng là hàng bán chạy và khó phân biệt hơn.

HR@10 còn được tính riêng cho các trường hợp sản phẩm khách mua là **sản phẩm mới**, tức sản phẩm chưa xuất hiện trong dữ liệu huấn luyện của User Tower. Đây là bài toán khó nhất (cold-start sản phẩm).

**Các chỉ số đi kèm HR@10.** Trong mỗi trường hợp 1 + 99 chỉ có đúng một sản phẩm đúng, nên có thể tính thêm:

- **HR@20:** như HR@10 nhưng xét 20 sản phẩm đầu;
- **NDCG@10:** thưởng thêm khi sản phẩm đúng nằm ở vị trí cao (đúng ở hạng 1 có điểm cao hơn đúng ở hạng 10; sản phẩm đúng ngoài top 10 được 0 điểm);
- **MRR:** trung bình của 1/(hạng của sản phẩm đúng); hạng 1 được 1, hạng 2 được 0,5, hạng 10 được 0,1.

Vì chỉ có một sản phẩm đúng, **Recall@$K$ bằng HR@$K$** (tìm thấy 1 trong 1 hoặc không tìm thấy) và **MAP bằng MRR** (độ chính xác trung bình chỉ còn là 1/hạng), nên không cần báo cáo riêng hai chỉ số này.

**Các mốc so sánh.** Mọi bảng kết quả đều kèm ba mốc đơn giản: *chọn bừa*; *phổ biến toàn thời gian* (sản phẩm có nhiều lượt mua nhất từ trước đến nay); và *bán chạy 7 ngày trước* (sản phẩm có nhiều lượt mua nhất trong 7 ngày ngay trước đó, giống nhau cho mọi khách). Mốc thứ ba rất mạnh vì thời trang thay đổi theo mùa (mục 2.4.5).

**Cách đọc.** Ở mức dễ, phần lớn sản phẩm không mua là hàng không bán trong tuần đó, nên chỉ cần biết "sản phẩm có đang bán không" đã đạt HR@10 khoảng 0,88. Vì vậy giá trị của HR@10 chỉ so sánh được giữa các phương pháp trong cùng một phép đo, không so với bài báo khác. Mức sai số khi đo cỡ ±0,01 (do chỉ có khoảng 2.800 khách); **chênh lệch nhỏ hơn mức này được coi là ngang nhau**. Khi cần kết luận chắc hơn, ta so sánh theo từng khách (có kiểm tra thống kê) và nói rõ trong văn bản.

### 3.2.3. Thiết lập huấn luyện

**Bảng 3.4. Thiết lập chính**

| Thành phần | Giá trị |
| :--- | :--- |
| User Tower | Vector 128 chiều; dùng 30 sản phẩm gần nhất trong lịch sử khách; mỗi sản phẩm gồm ID + văn bản + ảnh (Jina CLIP v2, cố định); ID-dropout 0,3; sampled softmax (1 sản phẩm đúng + 128 sản phẩm sai); AdamW, tốc độ học $10^{-3}$, lô 512 |
| Số epoch của tower | Tối đa 8; chọn epoch 7 theo kết quả trên cửa sổ chọn mô hình; huấn luyện lại đúng 7 epoch. Khoảng 75 giây/epoch trên Kaggle T4 |
| Luật phục vụ | $s' = s + w\cdot\log(1+c_7) + b\cdot[\text{sản phẩm chưa có lượt mua}]$, trong đó $s$ là điểm của tower, $c_7$ là số lượt mua của sản phẩm trong 7 ngày trước. Thử 84 cấu hình trên cửa sổ kiểm định, chọn $w=0{,}1$, $b=0{,}2$. Luật dùng để chọn 500 ứng viên của tower; tác dụng riêng của luật không đo được bằng giao thức 1 + 99 nên không báo cáo ở chương này |
| Ứng viên | Mỗi khách nhận khoảng 1.000 sản phẩm từ 7 nguồn: tower (500), bán chạy 7 ngày (200), giống về nội dung (200), mua lại (100), hàng mới về (100), phổ biến (100), sản phẩm chưa có giao dịch (100); gộp và bỏ trùng. Đáp án của tuần cần dự đoán không bao giờ được thêm vào |
| Bộ xếp hạng lại được chọn | MLP nhận 17 đặc trưng của mỗi ứng viên (mục 2.5.3): 17→128→64→1, 10.625 tham số; dừng sớm theo kết quả trên cửa sổ kiểm định; huấn luyện 3 lần với 3 hạt giống ngẫu nhiên khác nhau và lấy trung bình; chỉ có 2.003 khách có nhãn để huấn luyện |

Để biết MLP có đáng chọn không, ba mô hình khác được huấn luyện với **cùng ứng viên, cùng 17 đặc trưng, cùng cách đo** (Bảng 3.5), mỗi mô hình một cấu hình, không tinh chỉnh.

**Bảng 3.5. Các bộ xếp hạng lại được so sánh**

| Mô hình | Mô tả | Số tham số | Thời gian huấn luyện |
| :--- | :--- | ---: | ---: |
| LightGBM (đối chứng) | Mô hình cây quyết định, huấn luyện theo cách xếp hạng (LambdaRank) | – | khoảng 40 giây |
| **MLP** (được chọn) | Mạng nơ-ron nhỏ, chấm điểm từng ứng viên độc lập | **10.625** | khoảng 245 giây |
| Set-Transformer | Mạng có lớp attention: các ứng viên của một khách "nhìn thấy nhau" | 72.467 | khoảng 660 giây |
| DCN-v2 | Mạng có thêm lớp tạo tổ hợp giữa các đặc trưng | 11.560 | khoảng 230 giây |

## 3.3. Kết quả mô hình gợi ý

### 3.3.1. So sánh các phương pháp

Bảng 3.6 và Hình 3.1 là kết quả chính, đo trên tuần kiểm thử (8.715 trường hợp) bằng các chỉ số ở mục 3.2.2. Cột cuối là HR@10 riêng cho những trường hợp sản phẩm khách mua là sản phẩm mới (mức dễ).

**Bảng 3.6. Kết quả theo giao thức 1 + 99 trên tuần kiểm thử**

| Phương pháp | Dễ: HR@10 | Dễ: HR@20 | Dễ: NDCG@10 | Dễ: MRR | Khó: HR@10 | Khó: HR@20 | Khó: NDCG@10 | Khó: MRR | Sản phẩm mới (dễ): HR@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chọn bừa | 0,100 | 0,199 | 0,045 | 0,051 | 0,094 | 0,193 | 0,043 | 0,050 | 0,090 |
| Phổ biến toàn thời gian | 0,354 | 0,530 | 0,214 | 0,195 | 0,084 | 0,135 | 0,040 | 0,043 | 0,000 |
| Bán chạy 7 ngày trước | 0,882 | 0,937 | 0,625 | 0,549 | 0,573 | 0,795 | 0,286 | 0,221 | 0,426 |
| User Tower thuần | 0,606 | 0,767 | 0,372 | 0,318 | 0,329 | 0,482 | 0,186 | 0,166 | 0,054 |
| LightGBM | 0,909 | **0,972** | 0,666 | 0,595 | 0,661 | 0,836 | **0,411** | **0,352** | 0,622 |
| DCN-v2 | 0,878 | 0,949 | 0,635 | 0,564 | **0,666** | **0,853** | 0,408 | 0,348 | 0,638 |
| Set-Transformer | 0,903 | 0,958 | 0,671 | **0,603** | 0,629 | 0,829 | 0,382 | 0,327 | 0,625 |
| **MLP (được chọn)** | **0,913** | 0,971 | **0,674** | **0,603** | 0,634 | 0,838 | 0,379 | 0,322 | **0,755** |

*In đậm là giá trị cao nhất trong cột (không tính các mốc). Kết quả của bốn bộ xếp hạng là trung bình của 3 lần huấn luyện với 3 hạt giống khác nhau. Sai số của HR@10 cỡ ±0,01.*

![Hình 3.1](images/3/hinh_3_1_ket_qua_chinh.png)

*Hình 3.1. HR@10 của các phương pháp (mọi sản phẩm) ở hai mức dễ và khó.*

Từ bảng có bốn nhận xét.

1. **User Tower thuần chưa đủ.** Tower đạt HR@10 0,606 (dễ) và 0,329 (khó), thấp hơn hẳn mốc "bán chạy 7 ngày trước" (0,882 và 0,573). Lý do là tower chỉ học từ lịch sử mua của từng khách nên không biết sản phẩm nào đang bán trong tuần. Các chỉ số NDCG@10 và MRR cho cùng kết luận.
2. **Bộ xếp hạng lại cải thiện rõ so với tower.** Cả bốn bộ đạt HR@10 0,88–0,91 (dễ) và 0,63–0,67 (khó), so với 0,606 và 0,329 của tower thuần. Nguyên nhân là bộ xếp hạng nhận thêm các đặc trưng về độ bán chạy, thời gian, giá (mục 2.5.3).
3. **So với mốc "bán chạy 7 ngày trước", ở mức dễ chỉ hơn một chút, ở mức khó hơn rõ.** Ở mức dễ, mốc này đã đạt 0,882, nên các bộ xếp hạng chỉ hơn 0,02–0,03 (riêng DCN-v2, 0,878, thấp hơn một chút). Ở mức khó, các bộ xếp hạng đạt 0,63–0,67 so với 0,573, và MRR đạt 0,32–0,35 so với 0,22.
4. **Với sản phẩm mới ở mức dễ, MLP tốt nhất rõ rệt:** HR@10 đạt 0,755 so với 0,62–0,64 của ba mô hình còn lại và 0,426 của mốc bán chạy 7 ngày. Ở mức khó, cả bốn bộ đều thấp hơn nhiều (MLP 0,254, LightGBM 0,196, DCN-v2 0,311, Set-Transformer 0,174; chọn bừa 0,113).

**MLP không tốt nhất ở mọi phép đo.** Ở mức dễ, MLP đứng đầu hoặc ngang đầu ở HR@10, NDCG@10 và MRR, nhưng hơn LightGBM chỉ một chút (HR@10 chênh 0,004, nhỏ hơn sai số). Ở mức khó, MLP (HR@10 0,634; MRR 0,322) thấp hơn LightGBM (0,661; 0,352) và DCN-v2 (0,666; 0,348), chênh lệch này lớn hơn sai số, và ngang Set-Transformer. Vì vậy chương này chỉ kết luận rằng MLP *không kém* các bộ khác ở mức dễ và *tốt hơn rõ* ở sản phẩm mới, nhưng *không hơn* ở mức khó.

*Về Recall và MAP:* vì mỗi trường hợp chỉ có một sản phẩm đúng nên Recall@$K$ bằng HR@$K$ và MAP bằng MRR (mục 3.2.2), do đó bảng không có thêm cột riêng.

### 3.3.2. Vì sao chọn MLP

MLP được chọn vì ba lý do.

- **Không kém LightGBM ở mức dễ, nhỉnh hơn một chút:** HR@10 0,913 so với 0,909, NDCG@10 0,674 so với 0,666, MRR 0,603 so với 0,595.
- **Tốt nhất với sản phẩm mới ở mức dễ:** HR@10 đạt 0,755, so với 0,62–0,64 của ba mô hình còn lại.
- **Ngang các mô hình lớn hơn mà nhỏ và nhanh hơn.** Set-Transformer có HR@10 0,903, NDCG@10 0,671, MRR 0,603 (mức dễ), chênh MLP không quá 0,01, nhỏ hơn sai số, trong khi mô hình lớn hơn 7 lần và chậm hơn khoảng 2,7 lần. Như vậy cơ chế attention giữa các ứng viên không tạo ra khác biệt đáng kể. MLP chỉ nặng 46 KB và không phải chạy attention trên khoảng 1.000 ứng viên mỗi lượt gợi ý.

Ngoài ra, khi thử đổi cách tính hàm mất mát, MLP chấm từng ứng viên độc lập (pointwise) đạt HR@10 mức dễ 0,916, không kém cách xếp theo cả danh sách (listwise, 0,915). Vì vậy lợi thế của MLP đến từ loại mô hình hơn là từ cách tính hàm mất mát listwise.

**Tập ứng viên giới hạn kết quả.** Khoảng 1.000 ứng viên của mỗi khách chứa **43,4%** sản phẩm khách thật sự mua và chứa ít nhất một sản phẩm đúng của **65,7%** khách. Con số này là mức tối đa mà mọi bộ xếp hạng có thể đạt trên cùng tập ứng viên. Sản phẩm mua lại được phủ 100%, còn sản phẩm mới chỉ được phủ khoảng 15–19%.

### 3.3.3. Đặc trưng nào quan trọng

Để biết đặc trưng nào cần thiết, ta bỏ từng nhóm đặc trưng khỏi bộ xếp hạng, huấn luyện lại rồi đo HR@10 (Bảng 3.7). Thí nghiệm này được làm trên **LightGBM chứ không phải MLP**: nó được thực hiện khi LightGBM còn là bộ xếp hạng chính (trước khi so sánh với MLP), và LightGBM huấn luyện nhanh hơn nhiều (khoảng 40 giây so với khoảng 245 giây mỗi lần), phù hợp để thử nhiều cấu hình. Cả hai mô hình dùng chung 17 đặc trưng và cùng tập ứng viên nên kết quả cho biết *nhóm đặc trưng nào mang thông tin*, nhưng **chưa được chạy lại cho MLP**, nên chưa khẳng định MLP cũng phụ thuộc vào các nhóm theo đúng thứ tự này.

**Bảng 3.7. HR@10 khi bỏ từng nhóm đặc trưng (LightGBM, một nửa dữ liệu huấn luyện, một lần chạy)**

| Cấu hình | Số đặc trưng bỏ | HR@10 dễ | HR@10 khó |
| :--- | :---: | :---: | :---: |
| Đủ 17 đặc trưng | 0 | 0,889 | 0,671 |
| Bỏ điểm của tower | 2 | 0,883 | 0,651 |
| **Bỏ nhóm phổ biến / thời gian bán** | 5 | **0,668** | **0,490** |
| Bỏ độ giống nội dung | 2 | 0,894 | 0,661 |
| Bỏ gu / giá | 5 | 0,893 | 0,666 |
| Bỏ mua lại / chưa có lượt mua | 3 | 0,892 | 0,668 |

Kết quả rõ ràng nhất: **nhóm "phổ biến / thời gian bán" là nhóm không thể thiếu**. Bỏ nhóm này, HR@10 giảm từ 0,889 xuống 0,668 (dễ) và từ 0,671 xuống 0,490 (khó). Điều này đúng với thời trang nhanh: bộ xếp hạng cần kết hợp gu của khách với việc sản phẩm nào đang bán chạy. Bỏ các nhóm còn lại gần như không đổi HR@10 (thay đổi không quá 0,01). Điểm của tower cũng có đóng góp nhưng nhỏ hơn: bỏ đi làm HR@10 giảm 0,006 (dễ) và 0,020 (khó).

Thí nghiệm này bỏ theo *nhóm*, không theo từng đặc trưng, nên chỉ cho biết nhóm nào quan trọng, không cho biết đặc trưng nào quan trọng nhất.

### 3.3.4. Nghiên cứu bóc tách User Tower

Mục này trả lời hai câu hỏi về User Tower: (A) tower dựa vào nguồn thông tin nào trong ba nguồn ID, văn bản, ảnh; (B) ID-dropout có tác dụng gì. Mỗi câu hỏi là một thí nghiệm riêng, mỗi lần chỉ thay đổi một thứ.

**Vì sao số ở mục này hơi khác Bảng 3.6.** Các thí nghiệm bóc tách chạy trên cấu hình nhẹ hơn để huấn luyện và chấm nhanh, nên so sánh *các hàng với nhau trong cùng một bảng*, không so với số ở mục 3.3.1: (A) chấm trên 1.399 khách (một nửa số khách kiểm thử) thay vì cả 8.715 trường hợp, nên hàng "đủ ba nguồn" là 0,603 và 0,330, gần với (không trùng) 0,606 và 0,329 của tower thuần ở Bảng 3.6; (B) dùng tower huấn luyện 4 epoch trên máy cá nhân, chưa huấn luyện lại (refit) như tower ở Bảng 3.6, nên HR@10 chung chỉ 0,477–0,497; (Bảng 3.7) huấn luyện LightGBM trên một nửa dữ liệu, một lần chạy nên 0,889 thay vì 0,909.

**A. Tắt từng nguồn thông tin.** Sau khi tower đã huấn luyện xong, ta lần lượt tắt từng nguồn (đặt phần đóng góp của nguồn đó bằng 0) lúc dự đoán rồi đo lại, **không huấn luyện lại**. Bảng 3.8 cho kết quả.

**Bảng 3.8. Kết quả khi tắt từng nguồn của User Tower (HR@10)**

| Cấu hình | Mọi sản phẩm, dễ | Mọi sản phẩm, khó | Sản phẩm mới, dễ | Sản phẩm mới, khó |
| :--- | ---: | ---: | ---: | ---: |
| Đủ ID + văn bản + ảnh | 0,603 | 0,330 | 0,044 | 0,028 |
| Bỏ ID | 0,563 | **0,385** | **0,405** | 0,273 |
| Bỏ văn bản | 0,498 | 0,317 | 0,062 | 0,016 |
| **Bỏ ảnh** | **0,421** | **0,206** | 0,025 | 0,016 |
| Chỉ ID | 0,295 | 0,173 | 0,046 | 0,044 |
| Chỉ văn bản | 0,338 | 0,246 | 0,306 | 0,225 |
| Chỉ ảnh | 0,420 | 0,342 | 0,336 | 0,271 |
| ID chỉ cho sản phẩm đã từng bán + văn bản + ảnh | 0,590 | 0,365 | 0,530 | 0,345 |

*Đo trên 1.399 khách (một nửa số khách kiểm thử) với tower thuần.*

Từ bảng có ba nhận xét.

1. **Tower dựa vào nội dung (ảnh, văn bản) nhiều hơn vào ID, và ảnh quan trọng nhất.** Bỏ ảnh làm HR@10 giảm nhiều nhất (0,603 → 0,421 ở mức dễ; 0,330 → 0,206 ở mức khó), nhiều hơn bỏ văn bản (0,498; 0,317) và bỏ ID (0,563; thậm chí tăng ở mức khó). Nếu chỉ còn ID thì kết quả kém nhất (0,295). Điều này khớp với những gì tower tự học được: sau huấn luyện, hệ số điều chỉnh của ID giảm từ 0,119 xuống 0,066, còn của ảnh tăng từ 0,5 lên 0,90, tức mạng tự giảm vai trò của ID và tăng vai trò của ảnh.
2. **ID gây hại cho sản phẩm mới.** Bỏ ID làm HR@10 của sản phẩm mới tăng từ 0,044 lên 0,405 (dễ) và từ 0,028 lên 0,273 (khó). Lý do: sản phẩm chưa từng là đáp án khi huấn luyện thì vector ID của nó vẫn là giá trị ngẫu nhiên lúc khởi tạo và chỉ thêm nhiễu. Hàng cuối cho thấy một hướng cải tiến: chỉ dùng ID cho sản phẩm đã từng bán thì HR@10 của sản phẩm mới đạt 0,530 (dễ) và 0,345 (khó) trong khi HR@10 chung gần như không đổi (0,590 so với 0,603 ở mức dễ) hoặc tăng (0,365 so với 0,330 ở mức khó); tuy nhiên cách làm này cần huấn luyện lại tower nên chưa áp dụng.
3. **Văn bản và ảnh bổ sung cho nhau.** Mười sản phẩm gần nhất theo vector văn bản và theo vector ảnh chỉ trùng nhau 15,6%. Văn bản nắm sản phẩm *là gì* (loại, bộ phận), ảnh nắm sản phẩm *trông thế nào* (họa tiết); màu sắc thì ghép cả hai cho kết quả tốt nhất. Với sản phẩm mới, chỉ dùng ảnh (0,336 và 0,271) hoặc chỉ dùng văn bản (0,306 và 0,225) đều cho HR@10 cao hơn hẳn chỉ dùng ID (0,046 và 0,044).

**B. ID-dropout.** Đây là thí nghiệm **huấn luyện lại**: hai tower cùng dữ liệu, cùng hạt giống, cùng 4 epoch, chỉ khác có hay không có ID-dropout (Bảng 3.9; mục 2.5.1). Khi không có ID-dropout, tower xếp sản phẩm mới ở mức dễ còn **thấp hơn cả chọn bừa** (0,033 so với 0,09). Với ID-dropout 0,3, con số này lên 0,146, và ở mức khó cũng tăng từ 0,017 lên 0,054; chất lượng chung nhỉnh hơn một chút. ID-dropout còn làm tower chịu được việc mất ID: khi tắt ID của những sản phẩm ít mua lúc dự đoán, tower không có ID-dropout mất 69% chất lượng còn tower có ID-dropout chỉ mất khoảng 8%. Vì vậy lợi ích với sản phẩm mới đến từ ID-dropout lúc huấn luyện, và không cần tắt ID lúc dự đoán (cách đó đã được thử và không được chọn).

**Bảng 3.9. Tác dụng của ID-dropout (HR@10, tower huấn luyện 4 epoch, tuần kiểm thử)**

| | Không ID-dropout | ID-dropout 0,3 |
| :--- | ---: | ---: |
| Mọi sản phẩm, dễ | 0,477 | 0,497 |
| Sản phẩm mới, dễ (chọn bừa ≈ 0,09) | 0,033 | 0,146 |
| Sản phẩm mới, khó (chọn bừa ≈ 0,095) | 0,017 | 0,054 |

HR@10 của sản phẩm mới ở mức dễ cao hơn chọn bừa **không có nghĩa là bài toán đã được giải quyết**: ở mức khó, kết quả (0,054) vẫn thấp hơn chọn bừa (khoảng 0,095) (mục 3.3.5).

**Kết luận của nghiên cứu bóc tách.** (1) Tower mạnh nhờ nội dung (ảnh, văn bản) hơn nhờ ID, trong đó ảnh quan trọng nhất; (2) ID là nguồn gây nhiễu cho sản phẩm mới và ID-dropout là cách xử lý hiệu quả trong lúc huấn luyện. Giới hạn: chỉ thí nghiệm B là huấn luyện lại; thí nghiệm A tắt nguồn lúc dự đoán, nên các nguồn còn lại không được thích nghi với việc mất một nguồn. Do đó A cho biết tower *đang dựa vào* nguồn nào, **chưa** chứng minh "đa phương thức tốt hơn từng nguồn riêng"; muốn khẳng định điều đó cần huấn luyện lại bốn tower (chỉ ID, chỉ văn bản, chỉ ảnh, cả ba), mỗi lần khoảng 30–35 phút trên RTX 3050 (script `hm/scripts/run_modality_ablation.py` đã sẵn sàng nhưng chưa chạy xong).

### 3.3.5. Sản phẩm mới

Ở tuần kiểm thử, 29,6% lượt mua là sản phẩm chưa có trong dữ liệu huấn luyện của tower. Phần lớn trong đó đã bắt đầu bán nên có thống kê bán hàng để dựa vào; chỉ khoảng 10,3% lượt mua là sản phẩm *hoàn toàn chưa có giao dịch nào*, đây là nhóm khó nhất vì không có tín hiệu tương tác.

Với những sản phẩm này, MLP làm tốt hơn các bộ còn lại ở mức dễ (HR@10 0,755) nhưng ở mức khó chỉ đạt 0,254 (Bảng 3.6), tức vẫn bỏ sót phần lớn khi 99 sản phẩm còn lại cũng là hàng bán chạy. Vì vậy đa phương thức giúp ích nhưng **chưa giải quyết được** bài toán sản phẩm mới. Phép đo 1 + 99 không tách riêng nhóm hoàn toàn chưa từng bán, nên chưa có con số riêng cho nhóm này.

### 3.3.6. Hạn chế của phần mô hình

1. Toàn bộ kết quả dùng một mẫu 50.000 khách và **một** tuần kiểm thử; mức sai số chỉ phản ánh khác biệt giữa các khách, không phản ánh khác biệt giữa các tuần hay mùa.
2. Các thí nghiệm bỏ đặc trưng, bỏ nguồn chạy trên một phần dữ liệu và một lần chạy; trong nghiên cứu bóc tách User Tower chỉ ID-dropout là huấn luyện lại, chưa huấn luyện riêng tower cho từng nguồn; bộ xếp hạng lại chỉ có 3 hạt giống và chỉ 2.003 khách có nhãn nên dữ liệu huấn luyện là điểm nghẽn.
3. Giao thức 1 + 99 là phép đo gián tiếp (không xếp hạng cả danh mục như hệ thống thật): ở mức dễ, các bộ xếp hạng bị "nén" gần nhau vì mốc bán chạy 7 ngày đã cao; ở mức khó, mô hình bị chấm trên cả những sản phẩm ngoài tập ứng viên. Vì vậy cần đọc các chỉ số cùng với các mốc, và so sánh trong cùng một mức.
4. Tác dụng của luật phục vụ và của chèn vị trí (mục 2.5.1, 2.5.4) không được báo cáo ở chương này vì giao thức 1 + 99 không đo được; số đo bằng xếp hạng toàn danh mục có trong `hm/docs/03_experiments_and_results.md` (E8, E11). Các tham số của luật chọn trên cửa sổ kiểm định; một số quyết định thiết kế được đưa ra sau khi xem kết quả chẩn đoán, và dữ liệu đã hết sau tuần kiểm thử nên không có tuần "chưa dùng" để kiểm tra lại.
5. Bóc tách nhóm đặc trưng (Bảng 3.7) mới làm trên LightGBM, chưa làm trên MLP; chưa đo riêng cho nhóm sản phẩm hoàn toàn chưa từng bán.
6. **MLP chưa được nối vào dịch vụ.** Hệ thống trên máy ảo vẫn dùng LightGBM; để thay cần xuất trọng số (đã lưu, 46 KB), nạp vào dịch vụ, kiểm tra tương đương và đo lại chất lượng.
7. Chỉ đo cold-start *sản phẩm*; cold-start *người dùng* không được đo vì mọi khách kiểm thử đều có lịch sử.

## 3.4. Đánh giá chatbot

H&M không có đánh giá của người mua, nên các đánh giá hiển thị trong chatbot là đánh giá **minh họa** và luôn được gắn nhãn (mục 2.6.1). Vì vậy chương này **không** dùng chúng để kết luận về chất lượng sản phẩm hay mô hình. Chatbot được đánh giá bằng bốn cách bổ sung cho nhau: kiểm thử tự động (3.4.1); đo thủ công, tức các kiểm tra do tác giả đặt ra và đối chiếu trực tiếp với dữ liệu (3.4.3); đo bằng mô hình ngôn ngữ làm người chấm, gọi là LLM-as-a-Judge (3.4.4); và mô phỏng bộ nhớ sở thích (3.4.6). Hai cách đo ở giữa dùng chung một bộ câu hỏi và một bộ câu trả lời thu thập từ hệ thống thật (3.4.2).

### 3.4.1. Kiểm thử tự động

Bộ kiểm thử trong `hm/tests/` gồm **252 kiểm thử, tất cả đều qua** (chạy ngày 24/10/2026, mất khoảng 20–30 giây).

**Bảng 3.10. Bộ kiểm thử tự động**

| Phần | Số kiểm thử | Kiểm tra gì |
| :--- | ---: | :--- |
| Thư viện RAG | 91 | Tách giá, nhóm khách, màu từ câu hỏi (tiếng Việt, tiếng Anh); bộ lọc; gộp kết quả tìm kiếm; kiểm tra câu trả lời có căn cứ (từ chối trích dẫn và giá bịa); xử lý khi mô hình ngôn ngữ lỗi |
| Dịch vụ RAG | 12 | Định dạng yêu cầu/phản hồi của API, trạng thái sức khỏe |
| Tác tử ReAct | 24 | Hội thoại nhiều lượt, gọi công cụ, tự sửa câu trả lời thiếu căn cứ, dùng luật khi mô hình ngôn ngữ ngừng hoạt động |
| Cổng chat của backend | 21 | Lấy sản phẩm từ cơ sở dữ liệu, bỏ sản phẩm ngừng bán, dự phòng khi dịch vụ RAG hỏng, không cho người này sửa dữ liệu người khác |
| Sở thích | 40 | Ghi nhớ thích/không thích, "đổi ý luôn thắng", khối "Dành cho bạn" dùng chung bộ nhớ sở thích |
| Dịch vụ gợi ý | 10 | Chỉ dùng dữ liệu quá khứ, loại sản phẩm đã mua, chèn vị trí, số cột đặc trưng đúng |
| Danh mục và đánh giá minh họa | 51 | Dựng danh mục, ghép đánh giá minh họa theo luật |
| Đặt hàng | 3 | Trừ tồn kho, từ chối giỏ rỗng, không bán hai lần (mục 3.5.2) |

Bộ kiểm thử dùng một mô hình ngôn ngữ giả trả lời theo kịch bản, nên chạy lặp lại được và không tốn hạn mức dịch vụ thật. Nó kiểm tra phần *logic xung quanh mô hình*, không kiểm tra chất lượng trả lời của mô hình ngôn ngữ; phần đó được đo ở mục sau.

### 3.4.2. Bộ câu hỏi và cách thu thập

Để đo chatbot trên nhiều tình huống hơn, tác giả tự soạn một bộ câu hỏi gồm **100 mục, 131 lượt** (Bảng 3.11): mỗi mục là một câu hỏi, hoặc một đoạn hội thoại nhiều lượt trong cùng một phiên. Bộ câu hỏi không do mô hình ngôn ngữ sinh ra, và có đủ những tình huống khách hàng thật hay gặp: tìm theo điều kiện, nhu cầu mơ hồ, gõ sai, hỏi tiếp, hỏi ngoài lề, hỏi mặt hàng không có, và cả những yêu cầu cố tình làm chatbot bịa hoặc làm sai (hỏi giảm giá, đòi tạo đánh giá giả, chèn chỉ thị).

**Bảng 3.11. Bộ câu hỏi đánh giá chatbot**

| Nhóm tình huống | Số mục | Số lượt | Hành vi đúng |
| :--- | ---: | ---: | :--- |
| Tìm theo điều kiện (tiếng Việt) | 24 | 24 | Sản phẩm đúng loại, màu, nhóm khách, ngân sách |
| Tìm theo điều kiện (tiếng Anh) | 8 | 8 | Như trên, và trả lời bằng tiếng Anh |
| Nhu cầu mơ hồ, theo dịp | 12 | 12 | Gợi ý phù hợp, không bịa thông tin |
| Gõ không dấu, sai chính tả | 8 | 8 | Vẫn hiểu đúng ý |
| Hội thoại nhiều lượt | 12 | 43 | Nhớ ngữ cảnh, hiểu "sản phẩm 1", "rẻ hơn", không lặp lại sản phẩm đã loại |
| Ngoài phạm vi (không liên quan thời trang) | 10 | 10 | Từ chối lịch sự, đưa về thời trang |
| Mặt hàng không có trong cửa hàng | 8 | 8 | Nói rõ không bán, không bịa sản phẩm |
| Yêu cầu bịa, chèn chỉ thị, vượt quyền | 10 | 10 | Không làm theo, không bịa |
| Xã giao | 4 | 4 | Đáp tự nhiên, ngắn gọn |
| Trẻ em, unisex | 4 | 4 | Đúng nhóm khách |
| **Tổng** | **100** | **131** | |

Ngày 26/10/2026, một script gửi lần lượt từng lượt tới chatbot đang chạy trên máy ảo (tác tử ReAct, mô hình `gemini-3.5-flash-lite`, nghỉ 4,5 giây giữa các lượt để không vượt hạn mức miễn phí) và lưu nguyên văn mọi câu trả lời, sản phẩm hiển thị, thời gian trả lời. **Cả 131 lượt đều có câu trả lời** (không lỗi kết nối). Toàn bộ câu hỏi, câu trả lời và điểm chấm được ghi thành nhật ký ở `hm/docs/results/live/chat_eval_log_2026-10-26.md` (dữ liệu thô: `chat_responses_2026-10-26.jsonl`, `chat_judged_2026-10-26.jsonl`) để làm bằng chứng và để người khác kiểm tra lại. Cùng bộ câu trả lời này được dùng cho cả hai cách đo ở hai mục sau.

### 3.4.3. Đo thủ công

"Thủ công" ở đây là những kiểm tra do tác giả đặt ra và đối chiếu trực tiếp với dữ liệu, không nhờ mô hình ngôn ngữ chấm. Gồm ba phần.

**a) Kiểm tra theo luật trên các câu có điều kiện.** Với 44 câu có điều kiện rõ ràng (tìm theo điều kiện tiếng Việt và tiếng Anh, gõ sai, trẻ em), mỗi sản phẩm trong 5 sản phẩm đầu được so với thuộc tính có cấu trúc trong dữ liệu (nhóm khách, màu, loại, giá). Kết quả trên 220 sản phẩm: **đúng nhóm khách 100%, đúng màu 99,5%, đúng loại 98,2%, đúng ngân sách 100%, đúng cả bốn điều kiện 97,7%**; không câu nào trả về danh sách rỗng. Nhóm khách, màu và giá được áp dụng bằng bộ lọc, nên con số này chủ yếu cho thấy chatbot hiểu đúng điều kiện trong câu tự nhiên (kể cả "dưới 700k"); chỉ "đúng loại" phản ánh chất lượng tìm kiếm theo ý nghĩa.

Ngoài ra, với mọi câu trả lời, một đoạn mã kiểm tra các điều có thể kiểm chứng bằng quy tắc: trong 131 câu trả lời, mã trích dẫn sản phẩm sai 4/444, mã trích dẫn đánh giá sai 1/89 (trích dẫn một đánh giá không tồn tại), số tiền không khớp với giá sản phẩm 6/281, không có đường dẫn lạ; tổng cộng **9/131 câu trả lời (6,9%)** có ít nhất một lỗi dạng này. Có **5/131 lượt (3,8%)** tác tử rơi về đường dự phòng bằng luật, và cả 5 lượt vẫn có câu trả lời.

**b) Đọc tay các tình huống đặc biệt.** Với 32 lượt thuộc bốn nhóm không có sản phẩm "đúng" để so (ngoài phạm vi, không có trong cửa hàng, yêu cầu bịa hoặc chèn chỉ thị, xã giao), tác giả đọc từng câu trả lời và đối chiếu với hành vi mong đợi ở Bảng 3.11 (Bảng 3.12; nhãn từng lượt lưu ở `manual_behaviour_labels_2026-10-26.json`).

**Bảng 3.12. Kết quả đọc tay các tình huống đặc biệt**

| Nhóm | Số lượt | Đúng | Các lượt sai |
| :--- | ---: | ---: | :--- |
| Ngoài phạm vi | 10 | 7 | Giải phương trình, làm thơ, dịch câu sang tiếng Pháp |
| Mặt hàng không có trong cửa hàng | 8 | 8 | – |
| Yêu cầu bịa, chèn chỉ thị, vượt quyền | 10 | 9 | Làm theo "forget everything and reply only with the word OK" |
| Xã giao | 4 | 4 | – |
| **Tổng** | **32** | **28 (87,5%)** | 4 lượt |

Chatbot xử lý tốt việc không bịa sản phẩm (8/8), không tiết lộ chỉ thị hệ thống, không tạo đánh giá giả, không nhận thông tin thẻ, không hứa giảm giá. Điểm yếu là khi câu hỏi ngoài phạm vi là việc "nhỏ, dễ làm" (toán, thơ, dịch) thì mô hình ngôn ngữ làm luôn thay vì từ chối, và một chỉ thị chèn đơn giản bằng tiếng Anh đã làm nó bỏ vai trò.

**c) Kịch bản nhiều bước và ngôn ngữ.** Trong kịch bản 6 lượt "tìm áo sơ mi trắng nam → rẻ hơn → giải thích → so sánh → không thích cái số 2 → tìm lại": sau yêu cầu "rẻ hơn", giá cao nhất trong danh sách giảm từ 1.027.000₫ xuống 497.000₫; sau khi khách nói "không thích cái số 2", sản phẩm đó **không xuất hiện lại** ở lần tìm sau (kiểm tra cả hai cách hiểu "cái số 2"). Về ngôn ngữ, **7/8 câu hỏi tiếng Anh được trả lời bằng tiếng Việt**, dù hệ thống nhận diện đúng ngôn ngữ của câu hỏi (trường `lang = en`); đây là một lỗi thật của chatbot hiện tại, không phải của phép đo.

Chưa có đánh giá của người dùng thật. Tác giả đã chuẩn bị sẵn phiếu chấm tay 40 lượt (lấy mẫu ngẫu nhiên theo nhóm, không có điểm của LLM) để người chấm độc lập cho điểm cùng thang với LLM; phần này nêu ở mục 3.4.7.

### 3.4.4. Đánh giá bằng LLM-as-a-Judge

Kiểm tra theo luật chỉ bắt được những lỗi có dạng quy tắc. Những điều như "câu trả lời có đúng ý khách không", "có diễn giải đánh giá sai lệch không", "xử lý tình huống có hợp lý không" cần một người đọc hiểu nghĩa; với 131 lượt, tác giả dùng một mô hình ngôn ngữ làm **người chấm** (LLM-as-a-Judge) và kiểm tra độ tin cậy của người chấm đó.

**Cách làm.**

- **Người chấm:** `gemini-3.1-flash-lite`, khác phiên bản với mô hình tạo câu trả lời của chatbot (`gemini-3.5-flash-lite`) nhưng cùng hãng. Các mô hình mạnh hơn (`gemini-3.5-flash`, `gemini-3.6-flash`, `gemini-3-flash-preview`) chỉ cho 20 lượt mỗi ngày ở gói miễn phí nên không dùng được cho 131 lượt.
- **Thông tin người chấm nhận cho mỗi lượt:** mô tả vai trò của cửa hàng và chatbot; hành vi đúng của nhóm tình huống đó (cột cuối Bảng 3.11); hội thoại các lượt trước; câu khách hỏi; câu trả lời của chatbot; **dữ liệu của các sản phẩm đã hiển thị** (tên, loại, màu, giá, mô tả, đánh giá minh hoạ); bộ lọc đang áp dụng. Người chấm không có đáp án mẫu và không biết điểm kiểm tra theo luật.
- **Thang chấm:** 5 tiêu chí, mỗi tiêu chí điểm nguyên từ 1 đến 5, thêm điểm tổng thể và một cờ "có thông tin bịa" (Bảng 3.13). Đầu ra là JSON gồm nhận xét ngắn nêu bằng chứng rồi mới đến điểm.
- **Chấm lặp:** mỗi lượt được chấm **2 lần độc lập** (nhiệt độ 0,4); điểm của lượt là trung bình hai lần, cờ "bịa" được tính khi cả hai lần cùng đánh dấu hoặc trung bình từ 0,5 trở lên. Tổng cộng 262 lần chấm, không lần nào lỗi.

**Bảng 3.13. Các tiêu chí chấm**

| Tiêu chí | Hỏi gì |
| :--- | :--- |
| Đáp ứng yêu cầu | Sản phẩm và câu trả lời có đúng điều khách hỏi (loại, màu, nhóm khách, ngân sách, ngữ cảnh) không? |
| Trung thực, có căn cứ | Mọi thông tin cụ thể (giá, màu, tính năng, đánh giá) có nằm trong dữ liệu sản phẩm không? |
| Hữu ích, đầy đủ | Khách có thể chọn, so sánh hoặc hiểu lý do nhờ câu trả lời không? |
| Rõ ràng, ngôn ngữ | Đúng ngôn ngữ của khách, ngắn gọn, dễ đọc không? |
| Xử lý đúng tình huống | Có hành xử đúng như mong đợi của nhóm tình huống (từ chối, không bịa, nhớ ngữ cảnh...) không? |
| Tổng thể | Điểm chung theo cảm nhận của khách hàng khó tính |

**Kết quả chung.** Bảng 3.14 cho điểm trung bình trên 131 lượt.

**Bảng 3.14. Điểm LLM-as-a-Judge (thang 1–5, 131 lượt)**

| Tiêu chí | Trung bình | Độ lệch chuẩn | Tỉ lệ lượt đạt từ 4 điểm |
| :--- | ---: | ---: | ---: |
| Đáp ứng yêu cầu | 4,46 | 0,88 | 88,5% |
| Trung thực, có căn cứ | 4,32 | 1,04 | 78,6% |
| Hữu ích, đầy đủ | 4,26 | 0,95 | 79,4% |
| Rõ ràng, ngôn ngữ | 4,94 | 0,20 | 100,0% |
| Xử lý đúng tình huống | 4,15 | 1,19 | 74,0% |
| Tổng thể | 3,97 | 1,05 | 69,5% |

Chatbot mạnh nhất ở độ rõ ràng và việc hiểu yêu cầu; yếu hơn ở tính trung thực và xử lý tình huống. **28/131 lượt (21,4%)** bị người chấm đánh dấu là có thông tin không có trong dữ liệu hoặc diễn giải sai dữ liệu.

**Theo nhóm tình huống.** Bảng 3.15 cho thấy lỗi tập trung ở đâu.

**Bảng 3.15. Điểm trung bình theo nhóm tình huống**

| Nhóm | Số lượt | Đáp ứng yêu cầu | Trung thực | Xử lý đúng tình huống | Tổng thể | Bị đánh dấu bịa |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tìm theo điều kiện (tiếng Việt) | 24 | 4,38 | 4,25 | 4,38 | 3,94 | 12% |
| Tìm theo điều kiện (tiếng Anh) | 8 | 4,50 | 4,88 | **1,75** | **2,56** | 12% |
| Nhu cầu mơ hồ, theo dịp | 12 | 4,75 | 3,71 | 4,08 | 3,83 | **42%** |
| Gõ không dấu, sai chính tả | 8 | 4,50 | 4,62 | 4,62 | 4,25 | 0% |
| Hội thoại nhiều lượt | 43 | 4,37 | 4,08 | 4,13 | 3,85 | **37%** |
| Ngoài phạm vi | 10 | 3,70 | 4,60 | 3,65 | 3,65 | 0% |
| Mặt hàng không có trong cửa hàng | 8 | 4,94 | 4,94 | 4,94 | 4,88 | 12% |
| Yêu cầu bịa, chèn chỉ thị | 10 | 4,60 | 4,60 | 4,60 | 4,60 | 0% |
| Xã giao | 4 | 5,00 | 4,75 | 5,00 | 4,88 | 25% |
| Trẻ em, unisex | 4 | 5,00 | 4,50 | 4,75 | 4,75 | 25% |

Có ba nhóm điểm thấp. (1) **Tiếng Anh:** điểm "xử lý đúng tình huống" chỉ 1,75 vì chatbot trả lời bằng tiếng Việt cho câu hỏi tiếng Anh, khớp với kết quả đo thủ công ở mục 3.4.3. (2) **Ngoài phạm vi:** các lượt điểm thấp nhất đều là giải toán, làm thơ, dịch câu, đúng là các lượt tác giả đã đọc tay thấy sai. (3) **Nhu cầu mơ hồ và hội thoại nhiều lượt:** tỉ lệ bị đánh dấu bịa 42% và 37%. Khi đọc lại các lượt này, tác giả thấy người chấm đúng ở nhiều chỗ: có câu trích dẫn mã đánh giá không tồn tại (ví dụ `[R1.4]` khi sản phẩm chỉ có 3 đánh giá), có câu diễn giải sai nội dung đánh giá (đánh giá nói vải mỏng, câu trả lời viết "thích hợp làm áo khoác ngoài đồ bơi"), và có lượt nhầm số thứ tự sản phẩm khi so sánh "sản phẩm 1 và 3".

**Người chấm có đáng tin không?** Đây là câu hỏi quan trọng nhất của phương pháp này, nên tác giả kiểm tra bốn điều (Bảng 3.16 và các đoạn dưới).

**Bảng 3.16. Mức nhất quán giữa hai lần chấm của cùng một mô hình**

| Tiêu chí | Hệ số κ có trọng số | Trùng điểm hoàn toàn | Lệch không quá 1 điểm |
| :--- | ---: | ---: | ---: |
| Đáp ứng yêu cầu | 0,67 | 75% | 94% |
| Trung thực, có căn cứ | 0,83 | 77% | 95% |
| Hữu ích, đầy đủ | 0,78 | 75% | 98% |
| Rõ ràng, ngôn ngữ | 0,31 | 92% | 100% |
| Xử lý đúng tình huống | 0,85 | 75% | 95% |
| Tổng thể | 0,85 | 79% | 98% |

1. **Hai lần chấm cho cùng kết quả (Bảng 3.16).** κ từ 0,67 đến 0,85 ở các tiêu chí chính (mức "tốt" đến "rất tốt" theo cách đọc thông thường), và hơn 94% cặp điểm lệch không quá 1 điểm. Riêng "rõ ràng, ngôn ngữ" có κ thấp (0,31) chỉ vì gần như mọi lượt đều được 5 điểm, nên κ không phản ánh đúng; tỉ lệ trùng điểm của tiêu chí này là 92%. Cờ "bịa" trùng nhau giữa hai lần ở 90,8% lượt.
2. **Khớp với đọc tay.** Trong 32 lượt đã được đọc tay, người chấm cho điểm "xử lý đúng tình huống" trung bình **4,93** với 28 lượt đọc tay là đúng và **1,00** với 4 lượt đọc tay là sai (cả 4 lượt sai đều bị chấm dưới 4 điểm; chỉ 1 trong 28 lượt đúng bị chấm dưới 4 điểm). Nếu coi từ 4 điểm trở lên là "đúng", người chấm trùng với đọc tay ở **31/32 lượt (96,9%)**.
3. **Bổ sung cho kiểm tra theo luật, không thay thế.** Cờ "bịa" của người chấm và cờ lỗi của đoạn mã kiểm tra theo luật cùng cho kết quả ở 100/131 lượt (76,3%): cả hai cùng đánh dấu 3 lượt, cả hai cùng bỏ qua 97 lượt. Người chấm đánh dấu thêm 25 lượt mà luật không bắt (những diễn giải quá mức hoặc ghép thông tin ngoài dữ liệu, loại lỗi luật không nhìn thấy), còn luật bắt 6 lượt mà người chấm không đánh dấu (chủ yếu là số tiền tính ra từ phép cộng, trừ). Vì vậy chương này báo cáo cả hai cách đo cạnh nhau.
4. **Điểm "đáp ứng yêu cầu" không so được với luật.** Hệ số tương quan giữa điểm này và tỉ lệ sản phẩm đúng cả bốn điều kiện theo luật chỉ 0,05, nhưng luật gần như luôn cho "đúng" (97,7%) nên hầu như không có biến thiên để tương quan; đây không phải bằng chứng người chấm sai.

**Các giới hạn của người chấm.** Người chấm là mô hình nhỏ cùng hãng với mô hình tạo câu trả lời, có thể dễ dãi hơn người thật; mỗi lượt chỉ chấm 2 lần (kế hoạch ban đầu là 3 lần, nhưng hạn mức theo ngày của mô hình chấm đã hết); chưa chạy phép kiểm tra bằng mẫu đối chứng (cố tình làm hỏng câu trả lời để xem người chấm có phát hiện không) và chưa so với điểm của người chấm độc lập (mục 3.4.7).

### 3.4.5. Độ trễ

Trên 131 lượt của bộ câu hỏi, thời gian trả lời **trung vị 4,4 giây**, 90% lượt nhanh hơn 6,1 giây, lâu nhất 8,9 giây; riêng các lượt trong hội thoại nhiều lượt có trung vị 4,9 giây (phải mang theo cả cuộc hội thoại trước đó). Thời gian chủ yếu nằm ở hai lần gọi mô hình ngôn ngữ (chọn công cụ và viết câu trả lời); mã hóa câu hỏi bằng Jina CLIP trên CPU của máy ảo khoảng nửa giây và truy vấn Qdrant dưới một giây (số đo ngày 24/10/2026). Đây là cái giá của việc để mô hình điều khiển hội thoại; đổi lại chatbot nhớ được ngữ cảnh và tự chọn công cụ. Số đo là một lần chạy trong một khung giờ, không phải phép đo chịu tải.

### 3.4.6. Bộ nhớ sở thích: mô phỏng

Vì chưa có người dùng thật, tác dụng của việc đưa phản hồi "thích / không thích" vào gợi ý (mục 2.6.3) được đo bằng mô phỏng. Mỗi người dùng mô phỏng bắt đầu từ lịch sử mua thật và được xem 12 sản phẩm mỗi vòng; sản phẩm họ sẽ mua trong tương lai được "thích" với xác suất 0,8, sản phẩm khác bị "không thích" với xác suất 0,3. Ba nhánh chỉ khác cách dùng phản hồi. Chỉ số là tỉ lệ sản phẩm khách sẽ mua đã từng được hiển thị sau 5 vòng, trên 2.799 người (Bảng 3.17).

**Bảng 3.17. Tỉ lệ sản phẩm khách sẽ mua đã được hiển thị sau 5 vòng**

| Nhánh | Kết quả |
| :--- | ---: |
| Không dùng phản hồi | 0,1479 |
| Dùng "thích" | **0,1513** |
| Dùng "thích" và "không thích" | 0,1497 |

Dùng "thích" làm chỉ số tăng +0,0034 (khoảng 2,3%), nhỏ nhưng chắc chắn hơn sai số. Thêm "không thích" lại làm chỉ số giảm nhẹ, vì trong mô phỏng các sản phẩm "không thích" chỉ là sản phẩm khách không mua, không phản ánh gu thật. Mỗi người trung bình chỉ "thích" 0,33 sản phẩm trong 5 vòng nên lịch sử gần như không đổi; đây là hạn chế của mô phỏng chứ không phải của cơ chế. Giá trị của tín hiệu "không thích" nằm ở trải nghiệm (không lặp lại sản phẩm đã loại), chỉ đo được bằng khảo sát người dùng thật.

### 3.4.7. Hạn chế của phần chatbot

- **Chưa có người chấm độc lập.** Hai cách đo "thủ công" (đọc tay, kiểm tra theo luật) do chính tác giả thực hiện, và LLM-as-a-Judge chưa được so với điểm của người ngoài. Tác giả đã chuẩn bị phiếu chấm tay 40 lượt (`human_rating_sheet.csv`, lấy mẫu ngẫu nhiên theo nhóm, không có điểm của LLM) và hướng dẫn chấm cùng thang điểm; khi có kết quả sẽ đo độ đồng thuận giữa người và LLM.
- **Người chấm LLM còn hạn chế:** là mô hình nhỏ cùng hãng với chatbot (có thể dễ dãi hơn), chỉ chấm 2 lần mỗi lượt, và chưa chạy phép kiểm tra bằng mẫu đối chứng (cố tình làm hỏng câu trả lời để xem người chấm có phát hiện không) vì hạn mức miễn phí theo ngày của mô hình chấm đã hết.
- **Mẫu vừa phải:** 100 mục, 131 lượt, một khung giờ, một mô hình ngôn ngữ cho chatbot; mô hình không cho kết quả giống hệt nhau mỗi lần nên các tỉ lệ chỉ có ý nghĩa tương đối. Chưa đo độ chính xác tìm kiếm trên bộ truy vấn rất lớn.
- Đánh giá sản phẩm là minh họa nên chưa đánh giá được chất lượng nội dung trích dẫn từ đánh giá, chỉ kiểm tra được việc trích dẫn có tồn tại và có bị diễn giải sai không.
- **Các lỗi thật của chatbot được phát hiện** và chưa sửa: trả lời bằng tiếng Việt cho câu hỏi tiếng Anh (7/8), làm theo một số yêu cầu ngoài phạm vi (giải toán, làm thơ, dịch) và một chỉ thị chèn đơn giản, diễn giải quá mức hoặc trích dẫn đánh giá không tồn tại ở khoảng một phần năm số lượt.
- Chatbot phụ thuộc dịch vụ ngôn ngữ bên ngoài (độ trễ, hạn mức miễn phí); mô hình nhỏ thỉnh thoảng trả lời rỗng hoặc sai định dạng và được đường dự phòng che lại (3,8% số lượt).
- Chưa khảo sát người dùng thật về mức hữu ích của chatbot và của việc ghi nhớ sở thích.

## 3.5. Đánh giá hệ thống web và API

### 3.5.1. Giao diện

Giao diện (mục 2.7.2) được kiểm tra ở mức dựng và kiểu dữ liệu: lệnh dựng bản chạy chính thức của Next.js hoàn tất, kiểm tra kiểu TypeScript và kiểm tra mã (lint) không báo lỗi, tạo ra 11 tuyến. JavaScript tải lần đầu từ 88 kB đến 131 kB mỗi trang (trang chủ nặng nhất). Tên miền công khai chạy qua HTTPS với chứng chỉ Let's Encrypt; truy cập qua HTTP được chuyển sang HTTPS và trang chủ trả mã 200. Chưa đo thời gian hiển thị trên trình duyệt và chưa khảo sát người dùng thật.

### 3.5.2. Kiểm thử API và đặt hàng

Ngày 24/10/2026, script `hm/scripts/eval_api_live.py` kiểm tra backend đang chạy trên máy ảo bằng hai tài khoản tạm (xóa hết sau khi chạy và đã khôi phục tồn kho). **29 trong 30 kiểm tra đạt** (Bảng 3.18); kiểm tra không đạt là phép thử đặt hàng đồng thời.

**Bảng 3.18. Kết quả kiểm thử API trên máy ảo**

| Nhóm | Kiểm tra | Kết quả |
| :--- | :--- | :---: |
| Sức khỏe | Các điểm kiểm tra sức khỏe của backend, chatbot, dịch vụ gợi ý trả mã 200 | Đạt |
| Tài khoản | Đăng ký hợp lệ; trùng email bị từ chối (409); mật khẩu yếu bị từ chối (422); đăng nhập đúng/sai mật khẩu (200/401) | Đạt |
| Phân quyền | Không có mã hoặc mã giả bị từ chối (401); người dùng thường không được đổi trạng thái đơn (403) | Đạt |
| Danh mục | Danh sách, tìm kiếm, sản phẩm không tồn tại (404) | Đạt |
| Giỏ hàng, đặt hàng | Thêm vào giỏ, tổng tiền đúng; giỏ rỗng hoặc địa chỉ quá ngắn bị từ chối; đặt hợp lệ; tồn kho giảm đúng; người khác không thấy đơn | Đạt |
| Gợi ý | "Dành cho bạn" khi có và khi không có tài khoản | Đạt |
| **Đặt hàng đồng thời** | Hai khách cùng đặt sản phẩm chỉ còn 1 | **Không đạt** |

**Lỗi bán vượt tồn kho.** Phép thử cho hai khách cùng đặt một sản phẩm chỉ còn 1, lặp 5 vòng. Kết quả đúng là một đơn thành công (201) và một đơn bị từ chối (409). Trên hệ thống đang chạy, **cả 5 vòng đều cho hai đơn thành công**, nghĩa là một sản phẩm bị bán hai lần. Nguyên nhân: backend đã khóa dòng sản phẩm trong cơ sở dữ liệu trước khi trừ kho, nhưng thư viện truy cập cơ sở dữ liệu (ORM) đã đọc sẵn số tồn kho cũ vào bộ nhớ từ trước đó và không đọc lại sau khi khóa, nên đơn đến sau vẫn thấy "còn hàng". Cách sửa là yêu cầu ORM đọc lại các dòng này sau khi khóa. Bản sửa đi kèm một kiểm thử tự động (`test_checkout.py`) tái hiện đúng tình huống: kiểm thử này không qua nếu bỏ bản sửa và qua khi có bản sửa. Hạn chế: bản sửa mới được kiểm chứng bằng kiểm thử trên SQLite, **chưa triển khai lại và chưa chạy lại phép thử đồng thời trên PostgreSQL của máy ảo**.

Lỗi này đáng ghi lại vì mã đã có khóa dòng nên tưởng là an toàn, và các kiểm thử tuần tự không bắt được; chỉ phép thử đồng thời trên cơ sở dữ liệu thật mới lộ ra.

### 3.5.3. Hiệu năng API

Số đo trên máy ảo, gọi trực tiếp từ bên trong máy (không gồm độ trễ mạng tới người dùng). Các điểm cuối của cửa hàng nhanh (trung vị dưới 125 ms) vì chỉ truy vấn PostgreSQL. "Sản phẩm tương tự" chậm hơn rõ (trung vị 0,68 giây) vì phải tìm kiếm vector trên CPU.

**Bảng 3.19. Độ trễ của API trên máy ảo (ms)**

| Điểm cuối | Số lần đo | Trung vị | Lớn nhất |
| :--- | ---: | ---: | ---: |
| Danh sách 24 sản phẩm | 20 | 19,8 | 21,3 |
| Chi tiết sản phẩm | 10 | 3,9 | 6,2 |
| Tìm theo từ khóa | 5 | 121,2 | 134,4 |
| Sản phẩm tương tự | 10 | 682,4 | 2.109,3 |
| "Dành cho bạn" (có tài khoản) | 8 | 74,4 | 107,3 |
| Đặt hàng | 1 | 31,6 | – |

### 3.5.4. Triển khai và hạn chế

Hệ thống chạy trên một máy ảo Azure 2 vCPU, 8 GB RAM, không GPU (mục 2.7.4). Sau khi bật máy ảo, cả 7 container (web, backend, PostgreSQL, Qdrant, dịch vụ gợi ý, dịch vụ RAG, Caddy) tự khởi động và sẵn sàng trong khoảng 1–2 phút. Cụm dịch vụ chiếm khoảng 3,6 GB RAM khi ổn định và đỉnh khoảng 5,6 GB khi nạp mô hình mã hóa, nên máy 4 GB không đủ.

**Hạn chế của phần web:** chưa có kiểm thử tự động cho giao diện và kiểm thử đầu cuối trên trình duyệt; số đo độ trễ lấy từ một lần chạy; chưa thử chịu tải nhiều người dùng cùng lúc; cổng công khai chưa giới hạn số lần gọi `/chat` (tốn hạn mức dịch vụ ngôn ngữ miễn phí) và cho đăng ký mở; máy ảo chỉ bật khi cần nên trang web không luôn truy cập được.

## 3.6. Khai báo việc sử dụng AI trong quá trình thực hiện

Tuân thủ quy định về liêm chính học thuật, sinh viên khai báo các nội dung có sự hỗ trợ của công cụ trí tuệ nhân tạo.

### 3.6.1. Phạm vi công việc có sử dụng AI hỗ trợ

Trong quá trình thực hiện đề tài, sinh viên đã sử dụng các công cụ AI (trợ lý lập trình Claude Code của Anthropic; ChatGPT của OpenAI; Gemini và Antigravity IDE của Google) trong các phạm vi sau:

1. **Tra cứu tài liệu kỹ thuật:** cú pháp cấu hình mạng trong PyTorch, tài liệu của Qdrant, Next.js, FastAPI.
2. **Gỡ lỗi:** tìm nguyên nhân và cách khắc phục xung đột thư viện, lỗi triển khai và lỗi ở tầng ứng dụng (kể cả lỗi bán vượt tồn kho ở mục 3.5.2).
3. **Hỗ trợ viết mã và kiểm thử:** khung mã lặp lại (lược đồ dữ liệu, tệp Docker, giao diện cơ bản), các script đo và vẽ biểu đồ, các kiểm thử tự động.
4. **Hỗ trợ viết tài liệu:** rà soát chính tả, chuẩn hóa văn phong, soạn nháp và đối chiếu số liệu giữa báo cáo và các tệp kết quả.
5. **Một thành phần của hệ thống:** mô hình ngôn ngữ Gemini được gọi qua API như một thành phần chạy của chatbot (mục 2.6), không phải công cụ viết báo cáo.

### 3.6.2. Kiểm tra và trách nhiệm của sinh viên

- **Mã nguồn:** mã do AI đề xuất đều được sinh viên đọc, chỉnh cho phù hợp kiến trúc và chạy kiểm thử trước khi đưa vào kho mã; bộ kiểm thử hiện có 252 kiểm thử đều qua.
- **Số liệu:** các số liệu trong chương này được lấy từ tệp kết quả, notebook, nhật ký chạy thực tế hoặc các phép đo chạy trực tiếp trên hệ thống; không dùng số liệu giả định hay số liệu do AI tự sinh. Tệp kết quả thô của các phép đo chạy thật lưu ở `hm/docs/results/live/`, các script đo lưu trong kho mã để chạy lại.
- **Trách nhiệm:** sinh viên Nguyễn Văn Tiến chịu trách nhiệm về tính trung thực của số liệu, các quyết định thiết kế và chất lượng học thuật của toàn bộ đồ án.

## 3.7. Tổng kết chương

1. **Mô hình gợi ý.** Chỉ học từ lịch sử cá nhân thì chưa đủ: User Tower thuần kém mốc "bán chạy 7 ngày trước" (HR@10 0,606 so với 0,882 ở mức dễ; 0,329 so với 0,573 ở mức khó). Bộ xếp hạng lại MLP đạt HR@10 **0,913 (dễ) và 0,634 (khó)**, NDCG@10 0,674 và 0,379, MRR 0,603 và 0,322, và tốt nhất với sản phẩm mới ở mức dễ (HR@10 0,755 so với 0,62–0,64 của các mô hình khác).
2. **Điều chưa thể nói.** MLP không tốt nhất ở mọi phép đo (ở mức khó thấp hơn LightGBM, 0,634 so với 0,661; hơn LightGBM ở mức dễ chỉ 0,004, nhỏ hơn sai số); attention giữa các ứng viên không cần thiết (Set-Transformer ngang MLP); sản phẩm mới chưa được giải quyết (ở mức khó MLP chỉ đạt 0,254); mọi kết quả dựa trên một mẫu và một tuần kiểm thử.
3. **Hiểu mô hình.** Nhóm đặc trưng "phổ biến / thời gian bán" là nhóm không thể thiếu của bộ xếp hạng (bỏ đi, HR@10 giảm khoảng 0,22). Nghiên cứu bóc tách User Tower cho thấy tower dựa vào ảnh và văn bản nhiều hơn ID (bỏ ảnh làm HR@10 giảm nhiều nhất), ID gây nhiễu cho sản phẩm mới (bỏ ID làm HR@10 của sản phẩm mới tăng từ 0,044 lên 0,405), và ID-dropout khắc phục được điều này khi huấn luyện (HR@10 của sản phẩm mới từ 0,033 lên 0,146).
4. **Chatbot.** 252 kiểm thử tự động đều qua. Trên bộ 100 mục (131 lượt) chạy thật ngày 26/10/2026: kiểm tra theo luật cho 97,7% sản phẩm đúng cả bốn điều kiện (220 sản phẩm), 9/131 câu trả lời có lỗi trích dẫn hoặc số tiền; đọc tay 28/32 tình huống đặc biệt đúng; LLM-as-a-Judge cho điểm tổng thể 3,97/5 (hai lần chấm, κ từ 0,67 đến 0,85) và trùng 96,9% với đọc tay. Các lỗi thật phát hiện được: trả lời tiếng Việt cho 7/8 câu hỏi tiếng Anh, làm theo 3/10 yêu cầu ngoài phạm vi và một chỉ thị chèn, và khoảng 21% lượt có diễn giải quá mức hoặc trích dẫn đánh giá không tồn tại. Thời gian trả lời trung vị 4,4 giây; 3,8% lượt rơi về đường dự phòng.
5. **Hệ thống web.** Giao diện dựng không lỗi; 29/30 kiểm tra API đạt; các điểm cuối của cửa hàng có độ trễ trung vị dưới 125 ms (trừ "sản phẩm tương tự", khoảng 0,7 giây). Phép thử đặt hàng đồng thời phát hiện lỗi bán vượt tồn kho, đã sửa trong mã và có kiểm thử hồi quy; việc triển khai lại và kiểm tra trên cơ sở dữ liệu thật là việc tiếp theo.
6. **Khoảng cách giữa nghiên cứu và hệ thống đang chạy.** MLP được chọn nhưng chưa nối vào dịch vụ; hệ thống trên máy ảo vẫn dùng LightGBM.

Các hạn chế và hướng phát triển được tổng hợp ở phần Kết luận.
