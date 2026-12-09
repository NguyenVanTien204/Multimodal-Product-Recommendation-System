# Bảng đối chiếu yêu cầu với cẩm nang

**Bảng x. Đối chiếu yêu cầu với cẩm nang**

| STT | Cẩm nang | Đã làm | Đánh giá |
| :-: | :--- | :--- | :-: |
| 1 | Mô tả rõ bối cảnh thực tế, xác định đầu vào/đầu ra của hệ thống | Bối cảnh gợi ý sản phẩm thời trang trong danh mục 105.542 sản phẩm; nêu rõ đầu vào (lịch sử mua, văn bản, ảnh, thống kê bán hàng) và đầu ra (danh sách top-K) ở Mở đầu và mục 2.1 | Đạt |
| 2 | Nêu rõ loại bài toán RS; mục tiêu cụ thể, đo lường được, gắn với metric | Bài toán xếp hạng và gợi ý Top-N; mục tiêu vượt baseline mạnh nhất theo HitRate@12 với khoảng tin cậy 95% | Đạt |
| 3 | Trình bày nguồn dữ liệu hợp lệ; mô tả quy mô dữ liệu | Dữ liệu công khai Kaggle H&M: 31,8 triệu giao dịch, mẫu 50.000 khách, 105.542 sản phẩm, 09/2018–09/2020 (mục 2.2) | Đạt |
| 4 | Mô tả ý nghĩa thuộc tính, có bảng mô tả dữ liệu; mô tả người dùng và đối tượng | Có bảng mô tả thuộc tính giao dịch và sản phẩm (mục 2.2.3). Người dùng chỉ mô tả qua hành vi mua, chưa dùng tuổi, hạng thành viên | Chưa đạt |
| 5 | Thống kê mô tả các biến chính | Thống kê phân bố doanh số, số sản phẩm bán theo tuần, vòng đời sản phẩm, số lượt mua mỗi khách (mục 2.4.5); chưa có bảng mean/std/min/max riêng | Tương đương |
| 6 | Xử lý giá trị thiếu, ngoại lai, dữ liệu nhiễu, có giải thích | Xử lý 416 mô tả thiếu, 442 sản phẩm thiếu ảnh, đo và xử lý dòng trùng (mục 2.4.1). Không có bước ngoại lai riêng vì giá đã chuẩn hóa sẵn | Tương đương |
| 7 | Có hình trực quan kèm diễn giải; so sánh dữ liệu trước và sau làm sạch | Có Hình 2.2–2.4 kèm diễn giải và quyết định thiết kế rút ra. Chưa có bảng hoặc hình đối chiếu trước/sau làm sạch | Chưa đạt |
| 8 | Xây dựng ít nhất 2 mô hình | User Tower, LightGBM, MLP, Set-Transformer, DCN-v2 và 3 baseline | Vượt trội |
| 9 | Mô tả pipeline huấn luyện (chia tập, chuẩn hóa/mã hóa); có bảng mô hình và cấu hình | Chia train/chọn mô hình/kiểm định/kiểm thử theo thời gian, không rò rỉ nhãn; mã hóa chỉ số, chuẩn hóa embedding; có Bảng 2.4–2.8 về cấu hình | Đạt |
| 10 | Chọn metric phù hợp; bảng so sánh kết quả giữa các mô hình, thống nhất metric | HitRate, Recall, NDCG, MAP @K theo full-ranking; bảng so sánh các phương pháp trên cùng tập test, có kiểm định bootstrap ghép cặp (Chương 3) | Đạt |
| 11 | Diễn giải ý nghĩa kết quả gợi ý | Diễn giải kết quả kèm số liệu, nêu cả kết quả bất lợi và hạn chế (Chương 3) | Đạt |
| 12 | | Phân tích bóc tách đặc trưng, nguồn thông tin ID/text/ảnh, kiến trúc xếp hạng | Vượt trội |
| 13 | | Xây dựng web, API và chatbot RAG tích hợp hệ thống gợi ý | Vượt trội |
