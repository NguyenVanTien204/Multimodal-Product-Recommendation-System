# Tổng hợp kết quả để viết báo cáo (22/10/2026)

> Tài liệu làm việc cho người viết báo cáo: mỗi mục có (1) **số liệu dùng được** kèm nguồn, (2) **câu có thể viết** (đúng với số liệu), (3) **câu nên tránh** (số liệu không ủng hộ), (4) **hạn chế nên nêu**. Bảng đầy đủ nằm ở `03_experiments_and_results.md` (E12, E14–E17); đây là bản rút gọn theo mạch báo cáo. Mọi con số đã đối chiếu với file kết quả trong `results/`.

## 0. Bức tranh một đoạn
Trên H&M (mẫu 50.000 khách, 105.542 sản phẩm, dự đoán giỏ hàng 7 ngày kế tiếp) hệ thống gợi ý gồm tower đa phương thức (ID + text + ảnh) → luật phục vụ → tập ~1.000 ứng viên từ 7 kênh → bộ xếp hạng lại. Bộ xếp hạng lại hiện tại là LightGBM 24 đặc trưng. Nghiên cứu bổ sung (E14–E17) cho thấy: (a) 7 trong 24 đặc trưng là thừa; (b) mạng nơ-ron nhỏ (MLP) xếp hạng tốt hơn LightGBM ở top-12 và ở sản phẩm cold; (c) text và ảnh bổ sung cho nhau, tower dựa vào nội dung hơn ID; (d) ID là nhiễu với sản phẩm chưa từng bán.

---

## 1. Kết quả chính theo full-ranking (cách đo chuẩn)
**Phương pháp**: với mỗi khách, xếp hạng toàn bộ 105.542 sản phẩm, đo HitRate@K, Recall@K, NDCG@K, MAP@K trên 2.799 khách test (tuần 7 ngày cuối). Chênh lệch giữa hai mô hình dùng bootstrap ghép cặp theo khách (2.000 lần, CI95).

| Phương pháp | HitRate@12 | HitRate@100 | NDCG@12 | Nguồn |
|---|--:|--:|--:|---|
| Popularity toàn thời gian | 0,0186 | 0,1165 | 0,0046 | E12 |
| Bán chạy 7 ngày trước | 0,0757 | 0,2529 | 0,0186 | E12 |
| Tower thuần | 0,0564 | 0,1383 | 0,0175 | E12 |
| Tower + luật phục vụ | 0,1208 | 0,3455 | 0,0351 | E12 |
| + LightGBM 24 đặc trưng (đang phục vụ) | 0,1275 | 0,3651 | 0,0456 | E12 |
| LightGBM 17 đặc trưng (3 seed) | 0,1335 | 0,3652 | 0,0485 | E15 |
| **+ MLP listwise 17 đặc trưng (3 seed)** | **0,1445** | **0,3768** | **0,0521** | E15 |
| + Set-Transformer 17 đặc trưng (3 seed) | 0,1473 | 0,3720 | 0,0526 | E15 |
| + DCN-v2 17 đặc trưng (3 seed) | 0,1421 | 0,3738 | 0,0503 | E15 |

(Hai hàng LightGBM 24 từ hai lần chạy khác nhau: 0,1275 là lần chạy Kaggle ở E12; 0,1318 là trung bình 3 seed khi chạy lại cục bộ ở E15. Khi so với MLP, dùng cùng giao thức E15.)

**Câu có thể viết**
* "Bộ xếp hạng nơ-ron (MLP, loss listwise) nâng HitRate@12 từ 0,1335 lên 0,1445 (+0,011; CI95 [+0,004; +0,018]) và NDCG@12 từ 0,0485 lên 0,0521 (+0,0036; CI95 [+0,001; +0,006]) so với LightGBM cùng 17 đặc trưng, đồng thời tăng HitRate@100 từ 0,3652 lên 0,3768 (+0,012; CI95 [+0,004; +0,020])."
* "Cả ba kiến trúc nơ-ron (MLP, Set-Transformer, DCN-v2) đều vượt LightGBM ở HitRate@12; MLP đạt kết quả tương đương Set-Transformer (chênh +0,003, CI95 [−0,002; +0,008]) với số tham số nhỏ hơn 7 lần (10,6 nghìn so với 72,5 nghìn), nên chọn MLP."
* "Mọi cải tiến đều đo trên cùng nhóm ứng viên, cùng đặc trưng và cùng giao thức với bộ xếp hạng cơ sở."

**Câu nên tránh**: "MLP vượt trội ở mọi phép đo" (xem mục 2); "attention giúp xếp hạng" (MLP không có attention mà ngang Set-Transformer); "cải thiện X% so với hệ thống ban đầu" nếu không nêu rõ mốc so sánh (LightGBM 24 đặc trưng lần chạy nào).
**Hạn chế nên nêu**: một mẫu 50.000 khách và một cửa sổ test; khoảng tin cậy chỉ phản ánh nhiễu theo khách, không phản ánh nhiễu theo tuần; model nơ-ron chưa được đưa vào hệ thống phục vụ.

---

## 2. Kết quả theo negative sampling (1 positive + 99 negative)
**Phương pháp**: với mỗi cặp (khách, sản phẩm khách thật sự mua ở tuần test) lấy thêm 99 sản phẩm ngẫu nhiên khách chưa từng mua, để mô hình xếp hạng 100 sản phẩm; HR@10 = tỉ lệ cặp có sản phẩm thật nằm trong top 10 (chọn bừa = 0,10). 8.715 cặp. Hai cách rút negative: **đều** (uniform) và **theo độ phổ biến** (popularity, khó hơn). Cùng quy trình với phần Amazon của dự án.

| Mô hình | HR@10 negative đều | HR@10 negative phổ biến | HR@10 sản phẩm cold (đều) |
|---|--:|--:|--:|
| Chọn bừa | 0,100 | 0,094 | 0,090 |
| Bán chạy 7 ngày trước | 0,882 | 0,573 | 0,426 |
| Tower thuần | 0,606 | 0,329 | 0,054 |
| LightGBM 24 đặc trưng (đang phục vụ) | 0,906 | 0,653 | 0,615 |
| LightGBM 17 đặc trưng | 0,909 | **0,661** | 0,622 |
| DCN-v2 | 0,878 | **0,666** | 0,638 |
| Set-Transformer | 0,903 | 0,629 | 0,625 |
| **MLP listwise (được chọn)** | **0,913** | 0,634 | **0,755** |

**Câu có thể viết**
* "Với negative rút đều, MLP đạt HR@10 = 0,913 (CI95 ±0,007), cao nhất trong các mô hình xếp hạng lại và cao hơn mô hình đang phục vụ (0,906)."
* "Điểm khác biệt lớn nhất của MLP nằm ở sản phẩm cold (chưa từng xuất hiện trong dữ liệu huấn luyện): HR@10 = 0,755 so với 0,615–0,638 của các mô hình khác khi negative rút đều, và 0,254 so với 0,17–0,20 của LightGBM khi negative rút theo độ phổ biến (DCN-v2 0,311)."
* "Mọi mô hình xếp hạng lại đều vượt xa tower thuần và baseline phổ biến toàn thời gian. So với baseline mạnh nhất (bán chạy 7 ngày trước), LightGBM và MLP hơn 0,02–0,03 với negative đều và 0,06–0,09 với negative theo độ phổ biến (riêng DCN-v2 ở negative đều, 0,878, thấp hơn baseline này một chút, 0,882)."
* Cách trình bày kết quả bất lợi, đúng với dữ liệu: "Với negative rút theo độ phổ biến, LightGBM 17 đặc trưng (0,661) và DCN-v2 (0,666) cao hơn MLP (0,634). Phép đo này chấm các sản phẩm nằm ngoài tập ứng viên lúc huấn luyện, nên phản ánh khả năng ngoại suy hơn là chất lượng trong hệ thống thật; trong cấu hình phục vụ thật (chỉ gợi ý sản phẩm thuộc tập ứng viên) MLP và LightGBM cho cùng HR@10 = 0,419 vì giới hạn là độ phủ của tập ứng viên."

**Câu nên tránh**: "MLP tốt nhất theo negative sampling" (đúng với negative đều, sai với negative phổ biến); lấy riêng một cột để kết luận chung.
**Hạn chế nên nêu**: số đo sampled không so được với full-ranking; luôn kèm baseline; với negative theo phổ biến, nhiễu một seed của MLP cỡ ±0,03.

---

## 3. Bóc tách đặc trưng của bộ xếp hạng lại
**Phương pháp**: bỏ lần lượt từng nhóm đặc trưng (điểm tower; phổ biến/thời gian; nội dung CLIP; gu/giá; mua lại/cold; 7 cờ nguồn ứng viên), huấn luyện lại, đo trên cùng test; so ghép cặp theo khách với mô hình 24 đặc trưng. Hai bản: full-ranking 3 seed (E14) và negative sampling trên 50% dữ liệu (E17 bảng B).

| Bỏ nhóm | Δ HitRate@12 full-ranking (CI95) | Δ HR@10 negative đều (50% dữ liệu) |
|---|---|--:|
| Điểm tower (2 đặc trưng) | −0,015 [−0,021; −0,008] | −0,005 |
| **Phổ biến/thời gian (5)** | **−0,012 [−0,020; −0,005]** | **−0,220** |
| Nội dung CLIP (2) | −0,001 [−0,007; +0,004] | +0,006 |
| Gu/giá (5) | −0,005 [−0,010; +0,002] | +0,005 |
| Mua lại/cold (3) | −0,003 [−0,008; +0,002] | +0,005 |
| **7 cờ nguồn ứng viên** | **+0,003 [−0,002; +0,008]** | **+0,001** |
| Rút gọn còn 15 đặc trưng | −0,0001 [−0,005; +0,005] | −0,013 |

**Câu có thể viết**
* "Trong 24 đặc trưng, 7 cờ cho biết sản phẩm do kênh ứng viên nào chọn không đóng góp: bỏ đi không làm thay đổi HitRate@12, NDCG@12, HitRate@100 (Δ trong ±0,003, CI95 chứa 0) ở cả hai phép đo. Bộ 17 đặc trưng còn lại đều có ý nghĩa diễn giải được."
* "Hai nhóm đặc trưng không thể thiếu là điểm của mô hình đề xuất cá nhân hoá (tower) và độ phổ biến/thời gian bán của sản phẩm; riêng nhóm thứ hai chiếm khoảng 37% độ quan trọng (gain) của mô hình phục vụ và bỏ đi làm giảm HR@10 tới 0,22 (negative sampling)."
* "Bộ xếp hạng học được cách kết hợp tín hiệu cá nhân hoá với tín hiệu bán chạy theo thời gian, đúng với đặc thù thời trang nhanh (vòng đời sản phẩm ngắn)."

**Câu nên tránh**: "đặc trưng nội dung/gu/giá vô dụng" (ở top-12 đổi không đáng kể nhưng ở NDCG@12 / HitRate@100 mỗi nhóm đều đóng góp nhỏ có ý nghĩa thống kê, E14); "bộ 15 đặc trưng ngang bộ 24" (HitRate@100 thấp hơn 0,007).

---

## 4. Bóc tách các nguồn thông tin: ID, text, ảnh
**Phương pháp** (4 phép đo, chi tiết ở E16–E17):
* **M1 – embedding mã hóa gì**: 10.000 sản phẩm ngẫu nhiên, 10 láng giềng gần nhất theo embedding, đo % cùng loại / bộ phận / màu / họa tiết.
* **M2 – mạng đã học gì**: đọc trọng số cổng ID/ảnh và độ lớn từng thành phần trong vector sản phẩm.
* **M3 – tắt từng nguồn lúc suy luận**: không huấn luyện lại, đo lại full-ranking và negative sampling.
* **M5 – cold-start thuần embedding**: trong 33.013 sản phẩm chưa từng bán, xếp hạng theo độ giống với lịch sử khách.

| Phát hiện | Số liệu | Nguồn |
|---|---|---|
| Text nắm loại/bộ phận, ảnh nắm họa tiết, màu cả hai | Cùng loại: text 87%, ảnh 74%; cùng bộ phận: text 68%, ảnh 40%; cùng họa tiết: ảnh 68%, text 55%; cùng màu: 53% / 53% / ghép 64% | M1 |
| Hai nguồn bổ sung nhau | 10 láng giềng theo text và theo ảnh chỉ trùng 15,6% | M1 |
| Mạng nén ID, khuếch đại ảnh | Cổng ID 0,119 → 0,066; cổng ảnh 0,5 → 0,90; bình phương độ lớn ID : text : ảnh = 20% : 45% : 36% | M2 |
| Tower dựa vào nội dung hơn ID (full-ranking) | HitRate@12: bỏ text −15%, bỏ ảnh −11%, bỏ ID −4%; chỉ ID −40% | M3 |
| Ảnh là nguồn quan trọng nhất (negative sampling) | HR@10 negative đều: đủ 0,603; bỏ ảnh 0,421; bỏ text 0,498; bỏ ID 0,563 | E17 bảng C |
| ID gây nhiễu cho sản phẩm chưa từng bán | Bỏ ID: Hit@100 sản phẩm cold 0,020 → 0,10; HR@10 cold (negative phổ biến) 0,028 → 0,273 | M3, E17 |
| Với hàng mới, ảnh là tín hiệu nội dung mạnh nhất | Hit@500 trong nhóm cold: ảnh 0,147; text+ảnh 0,118; text 0,095 (ảnh − text +0,052, CI95 [+0,026; +0,079]) | M5 |

**Câu có thể viết**
* "Text và ảnh mã hóa hai loại thông tin khác nhau: text xác định sản phẩm là gì (loại, bộ phận), ảnh xác định sản phẩm trông thế nào (họa tiết, màu); hai nguồn gần như trực giao trong không gian đặc trưng của tower nên bổ sung nhau."
* "Mạng tự học tăng trọng số ảnh và nén trọng số ID; khi tắt từng nguồn, chất lượng giảm nhiều nhất khi bỏ ảnh hoặc text, ít nhất khi bỏ ID. Nội dung đa phương thức là nguồn thông tin chủ đạo của tower."
* "Với sản phẩm chưa từng được bán, embedding ID không mang thông tin (chỉ là giá trị khởi tạo ngẫu nhiên) và làm nhiễu vector; bỏ ID làm HR@10 của nhóm này tăng gấp nhiều lần. Tín hiệu hình ảnh là tín hiệu mạnh nhất để dự đoán sản phẩm mới ra sẽ được mua."
* "Hướng cải tiến: chỉ dùng ID cho sản phẩm đã có lịch sử bán (đã đo ở mức suy luận: cold HR@10 0,345–0,530 trong khi chất lượng tổng gần như không đổi)."

**Câu nên tránh**: "text/ảnh quan trọng hơn khi huấn luyện chỉ với một nguồn" (chưa huấn luyện lại tower riêng từng nguồn); xếp hạng cố định text > ảnh hoặc ngược lại (phụ thuộc phép đo: full-ranking bỏ text nhỉnh hơn, negative sampling bỏ ảnh nhiều hơn); "ID vô dụng" (chỉ ID vẫn đạt −40% so với đủ và ID giúp sản phẩm đã bán).
**Hạn chế nên nêu**: M3 là can thiệp lúc suy luận trên một tower đã học ba nguồn cùng lúc (chỉ đo mức phụ thuộc, không phải chất lượng nếu huấn luyện riêng); một tower, một seed; bảng C chỉ dùng một nửa số khách test.

---

## 5. Bóc tách kiến trúc và hàm mất mát
**Phương pháp**: cùng 17 đặc trưng, cùng nhóm ứng viên và giao thức; so LightGBM với ba kiến trúc nơ-ron (E15), và (E17 bảng B, 50% dữ liệu) so các hàm mất mát: LambdaRank / softmax / nhị phân cho cây, listwise / pointwise cho MLP.

**Điều rút ra được**
* "Công lao thuộc về lớp mô hình nơ-ron chứ không phải attention": MLP không có attention ngang Set-Transformer (Δ HitRate@12 +0,003, NDCG@12 +0,0006, đều không có ý nghĩa).
* "Cây quyết định nhạy với việc đổi hàm mất mát và bộ đặc trưng khi chấm ngoài phân phối huấn luyện (bộ 7 đặc trưng cũ còn HR@10 = 0,38; loss softmax của LightGBM còn 0,48), còn MLP ổn định trên mọi bộ đặc trưng (0,908–0,916) và cả hai loss." (E17 bảng B, 50% dữ liệu, 1 seed)
* "MLP với loss pointwise không kém listwise (0,916 so với 0,915), nên lợi thế của MLP không đến từ loss xếp hạng mà từ họ mô hình." (cùng bảng B)

**Câu nên tránh**: khẳng định chắc cơ chế cuối cùng (chưa chạy lặp nhiều seed trên dữ liệu đầy đủ cho phần loss); "listwise là nguyên nhân" (ngược với bảng B).

---

## 6. Hạn chế chung (một đoạn, nên giữ)
Mọi thực nghiệm dùng một mẫu 50.000 khách của H&M và một cửa sổ test 7 ngày; khoảng tin cậy phản ánh nhiễu theo khách chứ không theo thời gian. Các phần bóc tách (đặc trưng theo negative sampling, modality) chạy trên một phần dữ liệu và một seed. Chưa huấn luyện lại tower riêng cho từng nguồn thông tin. Bộ xếp hạng nơ-ron chưa được tích hợp vào hệ thống phục vụ; thay thế cần xuất model, nối vào pipeline và chạy lại kiểm tra tương đương (`parity_check`).

## 7. Việc nên làm trước khi nộp (ước tính)
1. Chọn dứt khoát một trong hai cách trình bày kết luận về bộ xếp hạng: *(a)* "MLP cải thiện top-12 và sản phẩm cold" (đúng hoàn toàn với dữ liệu), hoặc *(b)* giữ LightGBM làm mô hình chính và trình bày MLP như hướng cải tiến. Phương án (a) có thể viết ngay từ mục 1–2.
2. Nếu muốn khẳng định mạnh hơn: chạy 8 seed và các lát trong `notebooks/10_hm_mlp_study.ipynb` (≈ 1–1,5 giờ GPU, nên chạy khi máy mát).
3. Nếu hội đồng hỏi nguyên nhân của hiện tượng ID gây nhiễu: huấn luyện lại tower với `HM_MODALITY` khác nhau (`scripts/run_modality_ablation.py`, ≈ 35 phút mỗi lượt).

## 8. Bản đồ file
| Cần | File |
|---|---|
| Bảng negative sampling đầy đủ (A, B, C) | `results/sampled/sampled_comparison.md`; notebook `12_hm_sampled_comparison.ipynb` |
| Phân tích modality | `results/modality/analysis_m*.json`; notebook `11_hm_modality_analysis.ipynb` |
| So sánh kiến trúc nơ-ron | `results/lab/*.json`; notebooks `05`–`09` |
| Ablation đặc trưng (full-ranking) | `results/reranker_ablation.json` |
| Model đã lưu | `results/lab/*.pt`, `results/lab/reranker_lgbm_*.txt` |
| Giải thích phương pháp từng thực nghiệm | `03_experiments_and_results.md` mục E14–E17 |
