# Bản sửa luận văn: chữ cũ → chữ mới, bộ xếp hạng chính = MLP (22/10/2026)

> Dán vào `Báo cáo DATN.docx` (đối chiếu bản lưu 19:57 ngày 22/10). Bản md `2.5_…` đã được sửa trực tiếp ở mục 2.5, 2.5.1, 2.5.3, 2.5.4, 2.5.5; bản md `2.4_…` đã đúng sẵn.
> Quyết định D đã chốt: **bộ xếp hạng lại = MLP, hàm mất mát listwise, 17 đặc trưng**; LightGBM chỉ còn là mô hình đối chứng. Số liệu lấy từ `hm/docs/03_experiments_and_results.md` (E15, E17) và `RA_SOAT_KHI_CHON_MLP.md`.
> "Hiện trạng" = tình trạng trong bản Word 19:57: nhiều chỗ bạn đã sửa trước.

## 1. Cần sửa

**#1 — 2.3, Bước 3, "Hợp nhất và trích xuất đặc trưng".** Hiện trạng: con số 2.000 đã bị bỏ, nhưng chưa nêu số ứng viên và còn "24 đặc trưng… cờ nhận diện nguồn ứng viên" (7 cờ này đã bị loại).
> **Sửa thành:** Hợp nhất và trích xuất đặc trưng: Ứng viên từ bảy nguồn được gộp và bỏ trùng, còn khoảng 1.000 sản phẩm cho mỗi khách (thực tế 997–1.001). Tiếp đó, với mỗi cặp (khách, ứng viên), hệ thống tính 17 đặc trưng, đều chỉ dùng dữ liệu có từ trước mốc dự đoán, gồm: điểm số từ User Tower, độ phổ biến và thời gian bán, độ giống về nội dung, quan hệ giữa khách và sản phẩm (đã mua chưa; cùng loại, bộ phận, màu với sản phẩm khách hay mua) và mức giá.

**#2 — 2.3, Bước 3, "Xếp hạng lại (Reranking)".** Hiện trạng: tên "Residual Listwise Reranker" đã bỏ, còn dấu "(" không đóng.
> **Chữ cũ:** Xếp hạng lại (Reranking): Bộ xếp hạng tối ưu (chấm điểm và tái sắp xếp danh sách để xuất ra Top-K sản phẩm cá nhân hóa tối ưu nhất.
> **Sửa thành:** Xếp hạng lại (Reranking): Mạng nơ-ron nhiều lớp (MLP) chấm điểm từng ứng viên theo 17 đặc trưng trên và được huấn luyện theo hàm mất mát listwise, trong đó sản phẩm khách thật sự mua phải có điểm cao hơn các ứng viên còn lại của cùng khách; danh sách được sắp xếp theo điểm này để xuất ra Top-K sản phẩm cá nhân hóa.

**#3 — 1.3.3 "Kiến trúc gợi ý hai giai đoạn", đoạn "Tại tầng xếp hạng thứ hai…" (thay cả đoạn).** Bỏ residual listwise reranker, residual connection, residual score, cờ nguồn truy hồi.
> **Sửa thành:** Tại tầng xếp hạng thứ hai, toàn bộ tập ứng viên của mỗi người dùng được chấm điểm lại bằng một bộ xếp hạng học từ dữ liệu. Thay vì chỉ dự đoán độc lập xem từng cặp (khách, sản phẩm) có được mua hay không (pointwise), bộ xếp hạng được huấn luyện theo mục tiêu xếp hạng theo danh sách (listwise): điểm của toàn bộ ứng viên của một khách được so sánh với nhau qua hàm softmax, và mất mát buộc các sản phẩm khách thật sự mua phải có điểm cao hơn các ứng viên còn lại, nhờ đó mục tiêu huấn luyện gần với các chỉ số xếp hạng như HitRate và NDCG. Đầu vào của bộ xếp hạng là các đặc trưng tính cho từng cặp (khách, ứng viên), gồm điểm của tầng truy hồi, động lực bán hàng theo thời gian (độ phổ biến, mức bán gần đây, số ngày kể từ khi ra mắt), độ giống về nội dung, quan hệ giữa khách với loại, màu, bộ phận của sản phẩm và mức giá. Đồ án dùng một mạng nơ-ron nhiều lớp (MLP) nhỏ để chấm điểm từng ứng viên từ vector đặc trưng; mạng không cần cơ chế attention giữa các ứng viên (mục 2.5.3). Vì điểm của User Tower là một đặc trưng đầu vào, thông tin về sở thích dài hạn học ở tầng đầu vẫn được giữ lại khi tinh chỉnh thứ tự ở tầng sau.

**#4 — 2.5, đoạn mở đầu.** Hiện trạng: còn sai.
> **Chữ cũ:** …mỗi tuần chỉ khoảng 4 đến 5 nghìn trong số hơn 105 nghìn sản phẩm thực sự được bán, vì thời trang…
> **Sửa thành:** …mỗi tuần chỉ khoảng một phần năm danh mục (khoảng 21 nghìn trong hơn 105 nghìn sản phẩm) thực sự được bán, vì thời trang…
> (Bản md 2.5 đã có đúng câu này.)

**#5 — 2.4.2, gạch thứ hai.** Hiện trạng: còn sai.
> **Chữ cũ:** Đối với khách hàng chỉ có 1 ngày mua nhưng mua nhiều sản phẩm: Sản phẩm đầu tiên làm đích, còn các sản phẩm khác trong cùng ngày được dùng làm ngữ cảnh tham khảo (cho biết khách hay mua kèm sản phẩm nào).
> **Sửa thành:** Đối với khách hàng chỉ có 1 ngày mua nhưng mua nhiều sản phẩm: mỗi sản phẩm lần lượt làm sản phẩm đích, còn các sản phẩm còn lại trong cùng ngày được dùng làm ngữ cảnh đồng mua (cho biết khách hay mua kèm sản phẩm nào).

**#6 — 2.2 (dữ liệu ảnh) và 2.4.4.** Hiện trạng: 72.811 và 105.100 đứng riêng, đọc như mâu thuẫn.
> **2.2, chữ cũ:** Gói ảnh đang sử dụng chứa 72.811 ảnh cho các sản phẩm có hoạt động; ảnh không bao phủ toàn bộ 105.542 dòng danh mục.
> **Sửa thành:** Gói ảnh dùng cho cửa hàng web chứa 72.811 ảnh (bản rút gọn, cho các sản phẩm có hoạt động); ảnh dùng để tạo vector đặc trưng bao phủ nhiều sản phẩm hơn (105.100/105.542, xem mục 2.4.4).
> **2.4.4, thêm vào cuối đoạn "…Cụ thể, có 105.100 sản phẩm có ảnh và 442 sản phẩm thiếu ảnh.":** Gói 72.811 ảnh nêu ở mục 2.2 là gói sản phẩm có ảnh được xuất để phục vụ cửa hàng web; nó không phải toàn bộ ảnh đã dùng khi tạo đặc trưng cho danh mục thực nghiệm.

**#7 — 2.3, Bước 4.** Hiện trạng: còn "giữ kín hoàn toàn". (Ở 2.5.1 bản Word, câu "không dùng để chọn gì" đã không còn; bản md 2.5 đã sửa.)
> **Chữ cũ:** Dữ liệu của tuần này được giữ kín hoàn toàn, không tham gia vào bất kỳ khâu tinh chỉnh siêu tham số nào.
> **Sửa thành:** Dữ liệu của tuần này không được dùng để chọn bất kỳ tham số nào: các tham số (như tham số của luật phục vụ và số epoch) đều được chọn trên cửa sổ chọn mô hình và cửa sổ kiểm định. Cần nói thêm rằng một số quyết định thiết kế (cách trộn độ bán chạy, kênh cold, chèn vị trí cho sản phẩm chưa bán) được đưa ra sau khi xem chẩn đoán trên cả cửa sổ kiểm định và kiểm thử; điều này được nêu ở phần hạn chế.
> Nhớ giữ đúng ý này ở phần Hạn chế của Kết luận (khi viết).

**#8 — 1.3.1, cuối mục (sau đoạn "Điểm mạnh của thiết kế này…ANN Search…").** Thêm một câu, không sửa câu "(MLP)" ở User Tower.
> **Thêm:** Đồ án dùng bộ tổng hợp đơn giản hơn mô tả trên: vector khách là trung bình có trọng số theo độ mới của các sản phẩm đã mua, rồi chuẩn hóa, không có nhúng vị trí và không có lớp MLP; lý do nêu ở mục 2.5.1.

## 2. Nên cập nhật

**#9 — 2.3 "Pipeline hoạt động của chatbot RAG", gạch "Hiểu yêu cầu" (thay cả gạch).**
> **Sửa thành:** Hiểu yêu cầu và chọn công cụ. Khi có mô hình ngôn ngữ, hội thoại được điều khiển theo vòng tác tử ReAct (suy nghĩ, hành động, quan sát): mô hình tự chọn công cụ phù hợp với từng lượt (tìm kiếm, gợi ý cá nhân hóa, tìm sản phẩm tương tự, so sánh, giải thích, ghi nhận phản hồi), đọc kết quả của công cụ rồi quyết định bước tiếp theo hoặc trả lời. Các điều kiện như loại hàng, màu, nhóm khách và khoảng giá vẫn được lưu trong phiên; khi người dùng thay đổi điều kiện, hệ thống cập nhật trạng thái phiên và truy xuất hoặc lọc lại danh sách ứng viên. Bộ định tuyến theo luật chỉ còn là phương án dự phòng khi không có mô hình ngôn ngữ, khi mô hình lỗi, hoặc khi người dùng bấm nút nhanh trên giao diện.

**#10 — 2.3, gạch "Ghi nhớ phản hồi và dựng hồ sơ sở thích".** Thêm vào cuối gạch (sau câu "…không huấn luyện lại mô hình."):
> **Thêm:** Ngoài các sự kiện thích hoặc không thích, tác tử còn tự lưu một số ghi chú văn bản ngắn về sở thích của người dùng (ví dụ phong cách, tông màu, ngân sách; có giới hạn số lượng và không lưu thông tin nhạy cảm); người dùng đăng nhập có thể xem và xóa từng ghi chú. Cùng bộ nhớ sở thích này nay còn được dùng cho khối "Dành cho bạn" ở trang chủ: sản phẩm đã thích được coi như đã vào giỏ hàng, sản phẩm không thích bị loại khỏi danh sách. (Các ghi chú văn bản chỉ dùng trong hội thoại, không đi vào khối này.)

**#11 — 2.5.1, câu về bốn chế độ.** Hiện trạng: bản Word đã bỏ câu; bản md 2.5 đã sửa. Nếu muốn giữ câu trong Word:
> **Sửa thành:** Mã nguồn có thể chạy ở bốn chế độ (chỉ ID, chỉ văn bản, chỉ ảnh, đa phương thức); chế độ dùng trong toàn mục này là đa phương thức. Đóng góp của từng nguồn (ID, văn bản, ảnh) được đo ở chương 3 bằng ba phép đo không huấn luyện lại tower (tắt từng nguồn lúc suy luận, xem tower đã học mã hóa gì, và cold-start bằng embedding); đồ án chưa huấn luyện lại tower riêng cho từng nguồn.

**#12 — 2.5.1, cuối đoạn "Vector ID của một sản phẩm chưa bao giờ là đáp án đúng…".** Thêm (số liệu E16, đã đối chiếu `hm/docs/03_experiments_and_results.md` M2, M3):
> **Thêm:** Một số kết quả đo sau huấn luyện củng cố lựa chọn này: cổng ID giảm từ 0,119 (lúc khởi tạo) xuống 0,066, còn cổng ảnh tăng từ 0,5 lên 0,90, tức mô hình tự nén phần ID và dựa nhiều hơn vào nội dung. Khi bỏ thành phần ID lúc suy luận, HitRate@100 của nhóm sản phẩm chưa từng bán tăng từ 0,02 lên khoảng 0,10–0,12, cho thấy ID của các sản phẩm này đúng là một nguồn nhiễu.
> (Đã thêm vào bản md 2.5.)

**#13 — Mở đầu, "3. Nội dung chính", gạch "Đánh giá định lượng hệ thống gợi ý".**
> **Sửa thành:** …tại các ngưỡng Top-12, Top-50 và Top-100.

**#14 — Mở đầu, "1. Lý do chọn đề tài", đoạn "Hiện thực hóa định hướng đó…".** Không cần sửa: "mạng reranker" nay đúng vì MLP là mạng nơ-ron.


## 3. Các chỗ sửa theo MLP (từ RA_SOAT_KHI_CHON_MLP.md, đã viết sẵn chữ mới)

**#15 — Thông tin đồ án, mục 3, gạch "Phát triển mô hình gợi ý".**
> **Chữ cũ:** …tạo ứng viên từ bảy nguồn và xếp hạng lại bằng LightGBM LambdaRank. Một kênh riêng…
> **Sửa thành:** …tạo ứng viên từ bảy nguồn và xếp hạng lại bằng mạng nơ-ron nhiều lớp (MLP) huấn luyện theo hàm mất mát listwise. Một kênh riêng…

**#16 — Thông tin đồ án, mục 4 "Kết quả chính đạt được" (thay cả đoạn đầu).** Candidate Recall 43,4% và baseline 7,57% giữ nguyên.
> **Sửa thành:** Trên tập kiểm thử gồm 2.799 khách hàng có giao dịch trong tuần 16/09–22/09/2020, tập ứng viên khoảng 1.000 sản phẩm cho mỗi khách đạt Candidate Recall 43,4%. Bộ xếp hạng lại MLP đạt HitRate@12 = 14,45% và HitRate@100 = 37,68% (trung bình 3 hạt giống). Để đối chiếu, phương pháp gợi ý theo sản phẩm bán chạy trong bảy ngày trước đạt HitRate@12 = 7,57%. Chênh lệch HitRate@12 giữa bộ xếp hạng lại và phương pháp cơ sở này là 6,87 điểm phần trăm, với khoảng tin cậy 95% từ 5,47 đến 8,25 điểm phần trăm. Trên cùng 17 đặc trưng và cùng cách chạy 3 hạt giống, MLP cao hơn LightGBM 1,10 điểm phần trăm ở HitRate@12 (khoảng tin cậy 95% từ 0,43 đến 1,81).
> Lưu ý: 12,75% / 36,51% của bản cũ là một lần chạy LightGBM 24 đặc trưng (E12), không cùng nguồn với số MLP. Không trộn hai nguồn trong cùng một bảng; nếu giữ hàng "LightGBM 24 đặc trưng (hệ thống trước đây)" thì dùng số 3 hạt giống (HitRate@12 13,18%).

**#17 — Mục 1.6 "Công nghệ và công cụ".**
> **Chữ cũ:** Python và PyTorch được sử dụng cho xử lý dữ liệu và huấn luyện mô hình biểu diễn. … Jina CLIP tạo đặc trưng ảnh và văn bản; LightGBM phục vụ học xếp hạng lại.
> **Sửa thành:** Python và PyTorch được sử dụng cho xử lý dữ liệu và huấn luyện cả User Tower lẫn bộ xếp hạng lại. … Jina CLIP tạo đặc trưng ảnh và văn bản; LightGBM được dùng làm mô hình đối chứng cho bộ xếp hạng lại.

**#18 — Mục 2.1, gạch "Giai đoạn tái xếp hạng (Re-ranking)" (thay cả gạch).**
> **Sửa thành:** Giai đoạn tái xếp hạng (Re-ranking): Mạng nơ-ron nhiều lớp (MLP) chấm điểm từng ứng viên dựa trên 17 đặc trưng (điểm của User Tower, độ phổ biến và thời gian bán, độ giống nội dung, quan hệ giữa khách và sản phẩm, giá) và được huấn luyện để sản phẩm khách thật sự mua nằm trên các ứng viên còn lại của cùng khách, từ đó sắp xếp tập ứng viên thành danh sách Top-K cuối cùng.

**#19 — Mục 2.5, đoạn mở đầu, gạch số 2.**
> **Chữ cũ:** Sinh ứng viên và xếp hạng lại bằng LightGBM: trong những sản phẩm có thể được mua tuần tới, cái nào nên đứng trên?
> **Sửa thành:** Sinh ứng viên và xếp hạng lại bằng mạng MLP: trong những sản phẩm có thể được mua tuần tới, cái nào nên đứng trên?

**#20 — Mục 2.5.3 (thay cả tiêu đề, câu đầu và các gạch dàn ý). Toàn văn nằm trong `2.5_…md`, mục 2.5.3.** Điểm chính:
- Tiêu đề: "Xây dựng bộ xếp hạng lại MLP"; **17 đặc trưng**; Bảng 2.7 bỏ nhóm "Nguồn ứng viên (7)".
- Kiến trúc: Linear 17→128, GELU, Dropout 0,1, Linear 128→64, GELU, Dropout 0,1, Linear 64→1; 10.625 tham số; mỗi ứng viên chấm độc lập, không attention, không phần dư.
- Hàm mất mát: softmax listwise trên cả ~1.000 ứng viên của một khách; chỉ huấn luyện trên khách có ít nhất một sản phẩm đích nằm trong tập ứng viên (2.003/3.063 khách).
- Huấn luyện: AdamW (1e-3, weight decay 1e-2), 8 khách/bước, cắt gradient 1,0, tối đa 60 epoch, dừng sớm theo NDCG@12 (kiên nhẫn 10); epoch tốt nhất của 3 hạt giống: 12, 18, 26; huấn luyện lại cho kiểm thử với 1,1 lần epoch tốt nhất; kết quả là trung bình 3 hạt giống; khoảng 4 phút mỗi hạt giống trên RTX 3050.
- Bốn lý do chọn MLP và hai điểm cần nêu thẳng (negative sampling theo độ phổ biến MLP thấp hơn LightGBM; một mẫu 50.000 khách, một cửa sổ kiểm thử, 3 hạt giống).
- Gạch dàn ý "hard negative" và "điểm residual học được" bị xóa: mô hình không dùng hard negative và không có phần dư.

**#21 — Sơ đồ kiến trúc (2.7) và Chương 3, Kết luận.** Đây là dàn ý chưa viết, cần nhớ đổi khi viết: ô "Reranker" thành "MLP listwise"; Chương 3 bỏ "residual listwise sampled softmax", "hard negative 75%", "hệ số kết hợp 0,75", ngân sách 2.000, các bảng 27,321% / 34,444% / 3,518%; Kết luận bỏ "residual reranker" và mọi số Amazon. Nguồn số liệu thay thế: `hm/docs/09_tong_hop_de_viet_bao_cao.md`.

## 4. Việc kỹ thuật còn thiếu để báo cáo khớp hệ thống (không phải việc sửa chữ)
1. **Hệ thống đang chạy vẫn là LightGBM 24 đặc trưng.** Nếu chưa chuyển sang MLP (`hm/docs/results/lab/mlp_listwise_pruned17.pt`, `pipeline.py`, parity_check, triển khai lại), báo cáo phải ghi rõ "bộ xếp hạng trong bản demo là LightGBM".
2. Số theo lát (warm/cold/never-sold/mua lại/khám phá), chèn vị trí cold (E11) và độ quan trọng đặc trưng mới chỉ có cho LightGBM; cần đo lại cho MLP (phần S5–S7 notebook 10). **Hình 2.9** phải thay bằng permutation importance của MLP; hiện trong bản md đang có ghi chú chờ số đo.
3. Độ trễ suy luận của MLP (≈ 1 ms mỗi khách là số sơ bộ) cần đo lại bằng model cuối trước khi ghi vào báo cáo.
