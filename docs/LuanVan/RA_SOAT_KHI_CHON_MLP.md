# Rà soát khi chốt MLP làm bộ xếp hạng lại (22/10/2026)

> Dùng cho: người viết báo cáo sửa các chỗ đã viết và viết mục 2.5.3 trở đi. Nguồn: bản Word `Báo cáo DATN.docx` đọc lại sau lần sửa mới nhất. Chỉ tính **đoạn văn đã viết**; các gạch đầu dòng dàn ý ở Chương 3, Kết luận, 2.5.3 và 2.6–2.8 chỉ liệt kê ở mục 3 để biết cần viết lại, không tính là lỗi. Vị trí ghi theo tiêu đề mục và những chữ đầu của đoạn.
> Quyết định đã chốt: bộ xếp hạng lại = **MLP, loss listwise, 17 đặc trưng**. LightGBM chuyển thành mô hình đối chứng.

## 0. Phần không phải sửa
User Tower, luật phục vụ theo thời gian, bảy nguồn ứng viên (≈ 1.000), kênh cold, dữ liệu và giao thức, Candidate Recall 43,4% **giữ nguyên**: tập ứng viên không phụ thuộc bộ xếp hạng. Chỉ phần nói về **bộ xếp hạng lại** (loại mô hình, số đặc trưng, kết quả) thay đổi. Lưu ý: "mạng reranker" ở Mở đầu (đoạn "Hiện thực hóa định hướng…") giờ **đúng** vì MLP là mạng nơ-ron, không cần sửa.

## 1. Vị trí đã viết cần sửa

### 1.1. Nhắc tới LightGBM / mô hình cây
| # | Vị trí | Chữ hiện tại | Sửa thành |
|---|---|---|---|
| 1 | Thông tin đồ án, mục 3 "Phát triển mô hình gợi ý" | "…xếp hạng lại bằng **LightGBM LambdaRank**." | "…xếp hạng lại bằng mạng nơ-ron nhiều lớp (MLP) huấn luyện theo hàm mất mát listwise." |
| 2 | 1.6 Công nghệ và công cụ | "Jina CLIP tạo đặc trưng…; **LightGBM phục vụ học xếp hạng lại**." | "PyTorch huấn luyện cả User Tower và bộ xếp hạng lại; LightGBM được dùng làm mô hình đối chứng." |
| 3 | 2.1 Bài toán gợi ý đa phương thức, "Giai đoạn tái xếp hạng (Re-ranking)" | "Mô hình học máy xếp hạng (**LightGBM LambdaRank**) sử dụng tập đặc trưng phong phú, bao gồm điểm số tương đồng ngữ nghĩa, đặc trưng thời gian, tín hiệu hành vi và thuộc tính chi tiết…" | "Mạng MLP chấm điểm từng ứng viên dựa trên 17 đặc trưng (điểm của tower, độ phổ biến và thời gian bán, độ giống nội dung, quan hệ khách–sản phẩm, giá) và được huấn luyện để sản phẩm khách thật sự mua nằm trên các ứng viên còn lại của cùng khách." |
| 4 | 2.3 Pipeline, Bước 3 "Xếp hạng lại (Reranking)" | "…(sử dụng **Residual Listwise Reranker / LightGBM LambdaRank**)…" | Chỉ nêu MLP listwise. |
| 5 | 2.5, đoạn mở đầu, gạch số 2 | "Sinh ứng viên và xếp hạng lại **bằng LightGBM**: trong những sản phẩm có thể được mua tuần tới, cái nào nên đứng trên?" | Thay "LightGBM" bằng "mạng MLP". |
| 6 | 2.5.3, tiêu đề và câu đầu | Tiêu đề "Xây dựng bộ xếp hạng lại **LightGBM**"; "…hệ thống tính **24 đặc trưng**… Bảng 2.6 nhóm các đặc trưng…" | Đổi tiêu đề thành "Xây dựng bộ xếp hạng lại MLP"; **17 đặc trưng**. Bảng đặc trưng bỏ nhóm "Nguồn ứng viên (7)". Phần còn lại của 2.5.3 viết mới (mục 2). |

### 1.2. Nhắc tới "Residual Listwise Reranker" (mô hình của bộ Amazon)
| # | Vị trí | Chữ hiện tại | Sửa thành |
|---|---|---|---|
| 7 | 1.3.3 Kiến trúc hai giai đoạn, đoạn "Tại tầng xếp hạng thứ hai…" | "…thông qua kiến trúc **residual listwise reranker**… Cơ chế **residual connection** cho phép mô hình tận dụng điểm số truy hồi ban đầu làm tín hiệu cơ sở… học thêm phần chênh lệch (**residual score**)…" | Bỏ "residual". Ý còn dùng được: xếp hạng theo danh sách (listwise) thay vì chấm độc lập theo từng cặp. Điểm của tower **là một đặc trưng đầu vào** (`tower_z`, `tower_logrank`), không phải điểm cơ sở cộng phần dư. |
| 8 | 2.3 Bước 3, "Hợp nhất và trích xuất đặc trưng" | "…(khoảng **2.000** ứng viên. Tiếp đó, hệ thống trích xuất **24** đặc trưng toàn diện bao gồm: …mức giá và **cờ nhận diện nguồn ứng viên**." (thiếu dấu đóng ngoặc) | "khoảng **1.000** ứng viên)"; "**17** đặc trưng"; bỏ "cờ nhận diện nguồn ứng viên" (7 cờ này đã bị loại, E14). |

### 1.3. Con số tính theo LightGBM
| # | Vị trí | Chữ hiện tại | Sửa thành |
|---|---|---|---|
| 9 | Thông tin đồ án, mục 4 "Kết quả chính đạt được" | "…Mô hình xếp hạng lại đạt HitRate@12 = **12,75%** và HitRate@100 = **36,51%**. …bán chạy trong bảy ngày trước đạt HitRate@12 = 7,57%. Chênh lệch… là **5,18** điểm phần trăm, với khoảng tin cậy 95% từ **3,68** đến **6,61**." | Xem mục 4 (bộ số MLP). Candidate Recall 43,4% và baseline 7,57% giữ nguyên. |
| 10 | Thông tin đồ án, mục 3 "Đánh giá định lượng hệ thống gợi ý" | "…tại các ngưỡng **Top-10**, Top-50 và Top-100." | "Top-12, Top-50 và Top-100" (H&M đo ở @12; 2.1 đã viết đúng). |

### 1.4. Bộ Amazon trong phần đã viết
Gần như không có lỗi: hai chỗ còn lại **cố ý và đúng**, nên giữ.
* 1.1.1: trích dẫn hệ gợi ý của Amazon (Linden và cộng sự, 2003): là tài liệu tham khảo, giữ.
* 1.5 Đánh giá chatbot: "Đánh giá minh họa ghép từ Amazon không được dùng làm đáp án chuẩn…": đúng với cách hệ thống gắn nhãn đánh giá minh họa, giữ.
Mọi chỗ nhắc Amazon khác (`Amazon Reviews 2023`, `balanced_u5_i2_v1`, "bộ dữ liệu Amazon có khả năng tái lập", "Bộ Amazon có train, validation, test…", "Dữ liệu Amazon Reviews phản ánh…") nằm trong dàn ý Chương 3 và Kết luận (mục 3).

### 1.5. Dễ gây hiểu nhầm khi MLP vào báo cáo
* 1.3.1 User Tower có câu "…trước khi đi qua các lớp biến đổi phi tuyến tính (**MLP**) để tinh chỉnh không gian biểu diễn". Tower của đề tài **không** có MLP (vector khách = trung bình có trọng số rồi chuẩn hóa, 2.5.1). Khi báo cáo đã có "bộ xếp hạng MLP", câu này dễ làm người đọc nghĩ tower cũng có MLP. Sửa hoặc thêm câu nối: tower đề tài dùng bộ tổng hợp đơn giản, MLP chỉ xuất hiện ở bộ xếp hạng lại.

## 2. Thông tin để viết 2.5.3 (bộ xếp hạng lại MLP)

**Vị trí trong pipeline.** Nhận khoảng 1.000 ứng viên của mỗi khách (7 nguồn), tính 17 đặc trưng cho từng cặp (khách, ứng viên), chấm một điểm, sắp xếp. Sau đó là bước chèn vị trí cho sản phẩm chưa từng bán (2.5.4).

**17 đặc trưng** (24 đặc trưng ban đầu, bỏ 7 cờ cho biết "sản phẩm do nguồn nào chọn"; bỏ đi không đổi HitRate@12, NDCG@12, HitRate@100 ở cả hai cách đo, E14/E17):
| Nhóm | Số | Đặc trưng | Ý nghĩa |
|---|--:|---|---|
| Điểm của tower | 2 | `tower_z`, `tower_logrank` | Tower chấm sản phẩm cao đến đâu so với các sản phẩm khác của khách |
| Độ phổ biến và thời gian | 5 | `log_pop_all`, `log_pop_recent`, `recent_share`, `age_days`, `seen_before` | Bán nhiều không, 7 ngày gần đây có bán không, ra mắt bao lâu |
| Độ giống nội dung | 3 | `content_anchor`, `content_mean`, `launch_prior` | Giống sản phẩm khách mua gần đây; giống hàng mới ra |
| Quan hệ khách–sản phẩm | 5 | `repeat_count`, `type_aff`, `dept_aff`, `colour_aff`, `same_type_last` | Khách đã mua chưa; cùng loại/bộ phận/màu với thứ khách hay mua |
| Giá | 1 | `log_price_ratio` | Giá so với mức giá khách thường mua |
| Chưa có lượt mua | 1 | `is_cold` | Sản phẩm có thuộc nhóm chưa từng được mua |

**Kiến trúc.** Mỗi ứng viên chấm **độc lập**: vector 17 đặc trưng (đã chuẩn hóa z-score theo thống kê của dữ liệu huấn luyện) → Linear 17→128 → GELU → Dropout 0,1 → Linear 128→64 → GELU → Dropout 0,1 → Linear 64→1. **10.625 tham số** (so với 72 nghìn của Set-Transformer và hàng chục nghìn ô cây của LightGBM). Không có attention, không có phần dư.

**Hàm mất mát listwise.** Với mỗi khách, điểm của cả ≈ 1.000 ứng viên đi qua softmax; mất mát là `−(1/|P|)·Σ_{p∈P} log softmax(s)_p`, với P là các sản phẩm khách thật sự mua trong tuần đích nằm trong danh sách ứng viên. Chỉ huấn luyện trên khách có ít nhất một sản phẩm đích nằm trong tập ứng viên (2.003/3.063 khách ở cửa sổ chọn mô hình). Ý nghĩa: sản phẩm khách mua phải có điểm cao hơn **các ứng viên còn lại của cùng khách**, đúng việc bộ xếp hạng cần làm.

**Huấn luyện.** AdamW (lr 1e-3, weight decay 1e-2); mỗi bước 8 khách (≈ 8.000 ứng viên); cắt gradient 1,0; tối đa 60 epoch, dừng sớm theo NDCG@12 trên cửa sổ kiểm định (kiên nhẫn 10); epoch tốt nhất của 3 seed: 12, 18, 26. Để chấm kiểm thử: huấn luyện lại trên cửa sổ chọn mô hình + kiểm định với 1,1× số epoch tốt nhất (cùng quy ước với tower). Kết quả báo cáo là **trung bình 3 seed**. Thời gian khoảng 4 phút mỗi seed trên RTX 3050. Suy luận: khoảng 1 ms mỗi khách (≈ 1.000 ứng viên) trên 1 luồng CPU (đo sơ bộ ở chế độ thử, cùng kiến trúc; nên đo lại với model cuối trước khi ghi vào báo cáo).

**Lý do chọn MLP, dùng được trong báo cáo** (đúng với số liệu):
1. Hơn LightGBM cùng 17 đặc trưng ở top-12: HitRate@12 0,1445 so với 0,1335 (+0,011; CI95 [+0,004; +0,018]); NDCG@12 +0,004; HitRate@100 +0,012 (E15).
2. Mạnh hơn rõ với **sản phẩm chưa từng bán** khi đo theo negative sampling: HR@10 0,755 so với 0,62 (E17).
3. **Đơn giản và nhẹ**: ngang Set-Transformer (Set-Transformer − MLP: HitRate@12 +0,003, CI95 [−0,002; +0,008], tức không khác biệt có ý nghĩa) với số tham số nhỏ hơn 7 lần; kết luận "không cần attention giữa các ứng viên".
4. **Ổn định** khi đổi bộ đặc trưng hoặc hàm mất mát (HR@10 negative đều 0,908–0,916 trên 24, 17, 15 đặc trưng, listwise hay pointwise; trong khi LightGBM sụp khi đổi loss hoặc đặc trưng, E17 bảng B).

**Điều phải nêu để không bị hỏi vặn:** (a) ở negative sampling **theo độ phổ biến**, MLP thấp hơn LightGBM 17 đặc trưng (0,634 so với 0,661; hiệu −0,027, có ý nghĩa), đã giải thích là phép đo chấm các sản phẩm ngoài tập ứng viên lúc huấn luyện; trong cấu hình phục vụ thật (chỉ gợi ý sản phẩm thuộc tập ứng viên), MLP và LightGBM cho **cùng** HR@10 = 0,419; (b) kết quả dựa trên một mẫu 50.000 khách, một cửa sổ test, 3 seed; (c) việc chọn MLP dựa trên tiêu chí đặt trước (notebook 07/06), các tiêu chí còn lại của notebook 10 (8 seed, siêu tham số, các lát) chưa chạy.

**Bằng chứng cho mục "tại sao không dùng attention/Transformer":** Set-Transformer 72.467 tham số, mất ≈ 11 phút/seed, không hơn MLP có ý nghĩa; DCN-v2 11.560 tham số, không đạt tiêu chí đặt trước ở NDCG@12 (E15).

**Kết quả cho Chương 3, tất cả trong `hm/docs/09_tong_hop_de_viet_bao_cao.md`:** bảng full-ranking (mục 1), negative sampling (mục 2), bóc tách đặc trưng (mục 3), bóc tách ID/text/ảnh (mục 4), kiến trúc và loss (mục 5).

## 3. Chỗ còn là dàn ý (cần viết lại, không tính là lỗi)
Cũng đều nhắc LightGBM/residual/Amazon nên nhớ đổi khi viết: 2.5.3 gạch đầu dòng "Cách xây dựng negative sample, bao gồm hard negative" và "…điểm residual học được" (xóa); 2.7 sơ đồ kiến trúc (ô "Reranker"); Chương 3: 3.2 (tham số User Tower của Amazon, "Reranker sử dụng residual listwise sampled softmax", "Tỷ lệ hard negative 75%", "Hệ số kết hợp 0,75", ngân sách ứng viên 2.000), 3.3 ("Kết quả của residual listwise reranker", các bảng 27,321% / 34,444% / 3,518%…), Kết luận ("Candidate retrieval nhiều nguồn và residual reranker", "bộ dữ liệu Amazon", "Dữ liệu Amazon Reviews phản ánh…").

## 4. Bộ số thay cho Mở đầu (mục "Kết quả chính đạt được")
Trên 2.799 khách kiểm thử (16–22/09/2020), 3 seed, cùng tập ứng viên:
* Candidate Recall (≈ 1.000 ứng viên): **43,4%** (giữ nguyên).
* Mô hình xếp hạng lại MLP: **HitRate@12 = 14,45%**, **HitRate@100 = 37,68%**, NDCG@12 = 5,21%.
* Baseline bán chạy 7 ngày trước: HitRate@12 = **7,57%** (giữ nguyên; tôi đã tính lại, khớp).
* Chênh lệch HitRate@12 giữa MLP và baseline: **+6,87 điểm phần trăm**, CI95 **[5,47; 8,25]** (ghép cặp theo khách, 2.000 lần lấy mẫu lại).
* Đối chiếu nội bộ: LightGBM cùng 17 đặc trưng, cùng cách chạy 3 seed: HitRate@12 13,35%, HitRate@100 36,52%; MLP hơn +1,10 điểm (CI95 [+0,43; +1,81]) ở HitRate@12.

**Lưu ý nhất quán:** 12,75% / 36,51% của bản cũ là một lần chạy LightGBM 24 đặc trưng trên Kaggle (E12); các số MLP và LightGBM ở trên cùng chạy cục bộ 3 seed (E15). **Không trộn hai nguồn trong cùng một bảng so sánh**; nếu muốn giữ hàng "LightGBM 24 đặc trưng (hệ thống trước đây)" thì ghi rõ nguồn và dùng số 3 seed (HitRate@12 13,18%).

## 5. Việc kỹ thuật và số liệu còn thiếu để báo cáo khớp với hệ thống
1. **Hệ thống đang phục vụ vẫn dùng LightGBM 24 đặc trưng.** Báo cáo nói MLP thì mã phục vụ (`hm/src/datn/recommenders/hm/pipeline.py`), file model và dịch vụ trên máy ảo cần chuyển sang MLP (model đã lưu: `hm/docs/results/lab/mlp_listwise_pruned17.pt`), chạy lại kiểm tra tương đương (`parity_check`) và triển khai lại. Nếu chưa làm, báo cáo phải nói rõ "bộ xếp hạng trong demo là LightGBM".
2. **Số liệu theo lát (warm/cold/never-sold/mua lại/khám phá), chèn vị trí cold (E11) và độ quan trọng đặc trưng** hiện chỉ có cho LightGBM. Với MLP cần đo lại (phần S5–S7 của notebook 10, chỉ suy luận, vài phút nhưng phải chạy cùng model cuối). Hình 2.9 (gain của LightGBM) phải thay bằng permutation importance của MLP.
3. Độ trễ suy luận của MLP cần đo lại bằng model cuối (số ≈ 1 ms ở trên là sơ bộ).
4. Các thực nghiệm bóc tách và so sánh kiến trúc **không cần làm lại**, đã có số cho MLP (E14–E17).

## 6. Kiểm tra nhanh sau khi sửa
Tìm trong Word các từ: `LightGBM`, `LambdaRank`, `residual`, `hard negative`, `24 đặc trưng`, `2.000`, `Top-10` (chỉ giữ ở chỗ nói về Amazon hoặc đối chứng), `Amazon`, `balanced_u5`, `12,75`, `36,51`, `5,18`. Ba chữ cuối nếu còn sót thì số trong Mở đầu chưa được thay.
