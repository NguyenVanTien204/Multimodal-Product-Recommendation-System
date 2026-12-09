# H&M — Thực nghiệm và kết quả

> Cập nhật 05/10/2026. Đây là bản ghi **đầy đủ và có thứ tự** các thực nghiệm trong phiên làm việc 05/10/2026 trên bộ `hm_v1` (mẫu 50.000 khách, xem `01_dataset_and_protocol.md`; phương pháp ở `02_methods.md`). Mỗi mục ghi rõ: môi trường chạy, cấu hình, kết quả, nguồn số liệu và cách đọc. Số liệu "Kaggle" lấy từ JSON do notebook sinh ra (lưu ở [`results/`](results/)); số liệu "cục bộ" từ các lần chạy trên RTX 3050 4GB bằng `scripts/` (lệnh tái lập kèm theo).

## 0. Tóm tắt kết quả

**Kết quả chính (test, full-ranking trên 105.542 item, 2.799 khách, tower + reranker refit, thống kê item toàn cục):**

| Phương pháp | HitRate@12 | HitRate@50 | HitRate@100 | Recall@100 | NDCG@12 | MAP@12 |
|---|---:|---:|---:|---:|---:|---:|
| Popularity toàn thời gian | 0,0186 | 0,0715 | 0,1165 | 0,0479 | 0,0046 | 0,0025 |
| Bán chạy 7 ngày trước (`recent_popularity`) | 0,0757 | 0,1708 | 0,2529 | 0,1180 | 0,0186 | 0,0107 |
| User Tower thuần (không luật phục vụ) | 0,0564 | 0,1061 | 0,1383 | 0,0683 | 0,0175 | 0,0112 |
| User Tower + luật phục vụ | 0,1208 | 0,2451 | 0,3455 | 0,1711 | 0,0351 | 0,0217 |
| Tower + reranker, 7 đặc trưng kiểu v1 | 0,0961 | 0,1836 | 0,2687 | 0,1311 | 0,0360 | 0,0252 |
| **Tower + reranker, 24 đặc trưng** | **0,1275** | **0,2701** | **0,3651** | **0,1923** | **0,0456** | **0,0310** |
| + chèn 1 item cold mỗi 10 vị trí | 0,1229 | 0,2558 | 0,3508 | 0,1823 | 0,0447 | 0,0307 |
| + chèn 1 item cold mỗi 5 vị trí | 0,1186 | 0,2437 | 0,3358 | 0,1738 | 0,0435 | 0,0301 |

Nguồn: [`results/retrieval_metrics.json`](results/retrieval_metrics.json) (`test`) và [`results/reranker_metrics.json`](results/reranker_metrics.json) (`test`).

**Các kết luận được hỗ trợ bằng số liệu:**
1. Trong thời trang, **tính thời vụ chi phối**: baseline "bán chạy 7 ngày trước" (Hit@12 0,076) vượt User Tower thuần (0,056) và gấp ~4 lần popularity toàn thời gian (0,019). Thêm tín hiệu "đang bán" vào tower tăng Hit@12 từ 0,056 lên 0,121 và Hit@100 từ 0,138 lên 0,346 (gấp 2,5 lần) mà không train lại.
2. Reranker 24 đặc trưng vượt baseline `recent_popularity` +0,052 HitRate@12 (CI 95% [+0,037, +0,066]) và vượt reranker 7 đặc trưng +0,031 [+0,020, +0,042].
3. **ID-dropout** đưa xếp hạng item cold từ *thấp hơn random* lên *cao hơn random* (mục E1), nhưng cold *thật sự* (item chưa từng bán) vẫn gần như không giải được bằng tương tác (mục E9–E11).
4. Cold thật sự có tín hiệu nội dung từ CLIP ≈ 5–21 lần random (trong pool, tuỳ K và tổ hợp tín hiệu), khai thác bằng kênh cold + chèn vị trí; đánh đổi định lượng được (mục E11).

**Các điều chưa được chứng minh** (phải nói trong luận văn): phần đóng góp *tăng thêm* của reranker so với tower + luật phục vụ ở Hit@12 (+0,0067, nhỏ hơn một sai số chuẩn ≈ 0,006; chưa có CI ghép cặp); đóng góp riêng của từng modality (id/text/image) trên H&M (chưa chạy ablation); độ ổn định theo seed (một seed); cold-start người dùng. Chi tiết ở mục 13.

---

## E0. Chẩn đoán dữ liệu và notebook gốc (v1)
* **Tái lập**: `python scripts/dataset_stats.py` → [`results/dataset_stats.json`](results/dataset_stats.json).
* Kết quả: 29,6% sự kiện test là item chưa có trong train; chỉ ~4,5 nghìn / 105 nghìn item bán mỗi tuần; 68,9% đích test đã bán trong 7 ngày trước (mẫu); top-12 popularity trúng 0,72% sự kiện test (`01`, mục 4).
* Các khiếm khuyết của notebook 02/03 v1 đã xác định: (i) hàng ID của item cold giữ giá trị khởi tạo ngẫu nhiên (mục 2.4 của `02`); (ii) không có thông tin thời gian trong reranker (chỉ popularity toàn thời gian); (iii) không có sampled 1+99; (iv) không có baseline "bán chạy tuần trước"; (v) chọn checkpoint bằng cửa sổ không phản ánh tỉ lệ cold của test (11,6% so với 29,6%); (vi) tower không thấy 2 tuần cuối khi chấm test. Tài liệu chẩn đoán cũ (`hm_retrieval_diagnosis_and_business_metrics.md`) mô tả một phiên bản notebook trước đó và đã được thay thế (xem mục 14, bài học cuối).

## E1. Tower v1 so với v2 (cục bộ, 4 epoch, không refit)
Cùng dữ liệu/seed/4 epoch, chỉ khác: v1 = `ID_DROPOUT=0, COLD_FIX=0`; v2 = `ID_DROPOUT=0,3`. Test, context = train + selection + valid, tower base.

| | v1 | v2 |
|---|---:|---:|
| HitRate@100 toàn bộ | 0,1008 | 0,1140 |
| HitRate@100 item warm | 0,1168 | 0,1318 |
| HitRate@100 item cold | 0,0007 | 0,0037 |
| 1+99 uniform, tower, toàn bộ HR@10 | 0,4766 | 0,4970 |
| 1+99 uniform, **đích cold**, HR@10 (random ≈ 0,090) | **0,0326** | **0,1458** |
| 1+99 popularity-neg, đích cold, HR@10 (random ≈ 0,095) | 0,0173 | 0,0542 |

Quét cold-fix trên cửa sổ selection (Recall@100; `T` = ngưỡng degree để tắt ID):

| `T` | 0 (tắt) | 1 | 2 | 3 | 5 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| v1 (không ID-dropout) | 0,0601 | **0,0188** | 0,0204 | 0,0224 | 0,0260 | 0,0293 |
| v2 (ID-dropout 0,3) | 0,0655 | 0,0601 | 0,0576 | 0,0587 | 0,0594 | 0,0595 |

Cách đọc: tắt ID trên mô hình *không* được train với ID-dropout làm sụp đổ chất lượng (−69%); ID-dropout làm mô hình chịu được việc bỏ ID (−8%). Cả hai trường hợp `T = 0` có Recall@100 cao nhất trên cửa sổ selection ⇒ cold-fix lúc suy luận **không** được chọn; lợi ích cold đến từ ID-dropout. (Lưu ý: cold HR@10 của v2 cao hơn random trong giao thức uniform không có nghĩa là cold được giải quyết; ở popularity-neg và full-ranking cold vẫn thấp.)

## E2. Kiểm tra giao thức 1+99
Mỗi lần chạy notebook 02 in: oracle HitRate@10 = 1,000; random 0,101 (kỳ vọng 0,100) trên 200 khách valid. Số cặp: valid 9.532, test 8.715.

## E3. Reranker v2 so với v1 (cục bộ, tower 4 epoch của E1, không refit, thống kê item từ mẫu 50k, 22 đặc trưng, chưa có kênh cold)
Test, full-ranking:

| | HitRate@12 | HitRate@50 | HitRate@100 | Recall@100 | NDCG@12 |
|---|---:|---:|---:|---:|---:|
| Reranker 22 đặc trưng | 0,1229 | 0,2354 | 0,3308 | 0,1676 | 0,0439 |
| Reranker 7 đặc trưng | 0,0832 | 0,1643 | 0,2540 | 0,1191 | 0,0297 |
| `recent_popularity` | 0,0597 | 0,1583 | 0,2333 | 0,1021 | 0,0147 |
| `popularity` | 0,0207 | 0,0682 | 0,1197 | 0,0494 | 0,0049 |

Bootstrap ghép cặp (HitRate@12): reranker − recent_popularity = **+0,0632 [+0,0493, +0,0768]**; 7 đặc trưng − recent_popularity = +0,0236 [+0,0104, +0,0361]; 22 − 7 đặc trưng = **+0,0397 [+0,0282, +0,0504]**. Union ứng viên: recall 0,321, hit 0,547 (cold: 0,263 / 0,362). Valid: 0,1294 / 0,2452 / 0,3231 (reranker), 0,0875 / 0,1845 / 0,2601 (7 đặc trưng), CI vs recent_popularity +0,0792 [+0,0663, +0,0927].
Cách đọc: đặc trưng thời gian, tuổi item, affinity và giá là phần tạo ra phần lớn khác biệt so với bộ 7 đặc trưng kiểu v1.

## E4. Lần chạy Kaggle thứ nhất (8 epoch + refit; chưa có luật phục vụ; thống kê mẫu 50k)
Tower, full-ranking:

| | Hit@12 | Hit@50 | Hit@100 | Recall@100 | cold Hit@100 |
|---|---:|---:|---:|---:|---:|
| Valid (base) | 0,0459 | 0,0977 | 0,1356 | 0,0656 | 0,0008 |
| Test base | 0,0497 | 0,0904 | 0,1236 | 0,0589 | 0,0015 |
| Test refit | 0,0564 | 0,1061 | 0,1383 | 0,0683 | 0,0000 (611 khách) |

Refit giảm tỉ lệ đích cold của test từ 29,2% xuống 10,2% và nâng Hit@12 từ 0,0497 lên 0,0564; nhưng chính nhóm cold còn lại (611 khách) có Hit@100 = 0. 1+99 uniform, đích cold, test refit: HR@10 = 0,0517 (random 0,0966) — thấp hơn random.
Đối chiếu: `recent_popularity` (mẫu 50k) 0,0757 Hit@12 / 0,2529 Hit@100 > tower thuần ở mọi K.

## E5. Thăm dò bộ lọc "item đang bán" (cục bộ, chỉ suy luận)
* **Tái lập**: `python scripts/probe_serving_rule.py --ckpt <best_retrieval.pt>` (thống kê mẫu 50k, tower 4 epoch cục bộ).
* Chỉ xếp hạng trong pool item có giao dịch trong `D` ngày trước cutoff (test, Hit@12 / Hit@100 / cold Hit@100):

| `D` | pool | Hit@12 | Hit@100 | cold Hit@100 |
|---|---:|---:|---:|---:|
| không lọc | 105.542 | 0,0443 | 0,1140 | 0,0037 |
| 56 | 16.473 | 0,0475 | 0,1300 | 0,0066 |
| 28 | 10.702 | 0,0518 | 0,1490 | 0,0073 |
| 14 | 6.898 | 0,0604 | 0,1708 | 0,0147 |
| 7 | 4.505 | 0,0657 | 0,1819 | 0,0162 |

Cách đọc: tower lãng phí phần lớn năng lực xếp hạng item không hoạt động; lọc theo "đang bán" tăng Hit@12 +48% (pool 7 ngày).

## E6. Lần chạy Kaggle thứ hai (luật phục vụ v1, chọn tham số trên cửa sổ selection; thống kê toàn cục)
Luật chọn `b = 0` (cold_bonus), tức không có cộng điểm cold; (xem lý do ở `02`, mục 2.5). Test refit: Hit@12 0,0618, Hit@100 0,1576, cold Hit@100 0,0229; không luật 0,0564 / 0,1383 / 0. Thống kê toàn cục làm `recent_popularity` mạnh hơn hẳn: 1+99 uniform HR@10 = **0,885** (mẫu 50k: 0,68), Hit@100 0,2529; tower thuần vẫn thua nó.

## E7. Thăm dò trộn điểm tower với độ bán chạy và cộng điểm cold (cục bộ, chỉ suy luận)
Cùng lệnh E5 (bảng đầy đủ do script in). Test (thống kê mẫu 50k, tower 4 epoch):

| `D / b / w` | Hit@12 | Hit@50 | Hit@100 | cold Hit@100 |
|---|---:|---:|---:|---:|
| 14 / 0 / 0 | 0,0604 | 0,1218 | 0,1708 | 0,0147 |
| 14 / 0 / 0,05 | 0,0932 | 0,1936 | 0,2705 | 0,0411 |
| 14 / 0 / 0,1 | 0,0961 | 0,2133 | 0,2940 | 0,0668 |
| 14 / 0,1 / 0,05 | 0,1090 | 0,2126 | 0,2944 | 0,1564 |
| 14 / 0,1 / 0,1 | 0,1036 | 0,2308 | 0,3169 | 0,1865 |
| 0 / 0,2 / 0,1 | 0,0982 | 0,2047 | 0,2933 | 0,3142 |

Cách đọc: thêm `w·log(1 + c7)` là bước nhảy lớn nhất (Hit@12 0,060 → 0,096); thêm `b` tăng hit cold rất mạnh (cold Hit@100 0,067 → 0,187) mà không làm giảm Hit@100 tổng. Khi `w > 0`, bộ lọc `D` gần như không còn tác dụng (so `0 / 0,1 / 0,1` với `14 / 0,1 / 0,1`). Đây là cơ sở để chuyển việc quét tham số sang cửa sổ valid (selection không thấy item cold đang bán).

## E8. Lần chạy Kaggle thứ ba (luật phục vụ v2, quét trên valid; thống kê toàn cục) — kết quả tower cuối cùng
Cấu hình: `ID_DROPOUT 0,3`, `best_epoch 7`, `cold_min_degree 0`, luật phục vụ **`D = 0, b = 0,2, w = 0,1`**, thống kê toàn cục (31.788.324 giao dịch). Quét trên valid (Recall@100): không luật 0,0650; tốt nhất 0,1550 (`0d/b0,2/w0,1`, cũng `14d` và `28d` giống hệt); các lựa chọn kế tiếp `b0,2/w0,05` 0,1544, `b0,1/w0,05` 0,1503.

| | Hit@12 | Hit@50 | Hit@100 | Recall@100 | cold Hit@100 | (số khách cold) |
|---|---:|---:|---:|---:|---:|---:|
| Valid, có luật | 0,0960 | 0,2234 | 0,3109 | 0,1550 | 0,0587 | 1.209 |
| Valid, không luật | 0,0455 | 0,0983 | 0,1343 | 0,0650 | – | – |
| Test base, có luật | 0,1115 | 0,2422 | 0,3312 | 0,1638 | 0,1615 | 1.362 |
| Test base, không luật | 0,0497 | 0,0915 | 0,1222 | 0,0581 | – | – |
| **Test refit, có luật** | **0,1208** | **0,2451** | **0,3455** | **0,1711** | 0,0196 | 611 |
| Test refit, không luật | 0,0564 | 0,1061 | 0,1383 | 0,0683 | – | – |
| `recent_popularity` (test) | 0,0757 | 0,1708 | 0,2529 | 0,1180 | 0 | – |

Lưu ý quan trọng khi đọc: cold Hit@100 của "test base" (0,1615, tỉ lệ cold 29,2%) cao vì nhóm cold chủ yếu là item *mới-bán-gần-đây* (có thống kê bán toàn cục, `b` cộng điểm giúp chúng lên top); sau refit, các item này đã warm, và nhóm cold còn lại (611 khách, 10,2%) là item hầu như chưa bán ⇒ Hit@100 chỉ 0,0196. Hai con số mô tả hai hiện tượng cold khác nhau.

Đường cong huấn luyện (cửa sổ selection, `retrieval_history.json`; Recall@100 / HitRate@100, áp `min_degree = 1`):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | **7** | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| loss | 4,679 | 4,278 | 4,218 | 4,165 | 4,112 | 4,062 | 4,009 | 3,956 |
| Recall@100 | 0,0494 | 0,0569 | 0,0584 | 0,0609 | 0,0613 | 0,0602 | **0,0680** | 0,0625 |
| HitRate@100 | 0,1002 | 0,1133 | 0,1159 | 0,1237 | 0,1254 | 0,1244 | 0,1312 | 0,1247 |

Epoch 7 là một đỉnh đột ngột (+0,0078 so với epoch 6, −0,0055 ở epoch 8) — gợi ý nhiễu chọn epoch cỡ ±0,003 Recall@100; hiệu ứng lên kết quả cuối được hạn chế vì refit dùng 7 epoch cố định.

## E9. Thăm dò cold thật sự bằng CLIP (cục bộ, chỉ numpy)
* **Tái lập**: `python scripts/probe_cold_clip.py`.
* Pool = 33.013 item chưa bán trước cutoff test (mẫu); 611 khách có đích trong pool (890 sự kiện, 512 item khác nhau). Hit@K *trong pool*:

| Cách xếp hạng trong pool | Hit@100 | Hit@500 |
|---|---:|---:|
| Random (kỳ vọng) | ≈ 0,005 | ≈ 0,025 |
| Chỉ độ giống CLIP với hồ sơ khách | 0,0376 | 0,1195 |
| Chỉ prior "giống hàng mới ra 56 ngày" | 0,0376 | 0,1538 |
| `z(khách) + z(prior)` (56 ngày) | 0,0867 | 0,1866 |
| `0,5·z(khách) + z(prior)` (56 ngày) | **0,0917** | **0,2095** |

Cách đọc: thông tin cold có thật nhưng thưa — thứ duy nhất dự báo item chưa bán sắp được mua là *nó giống hàng mới ra gần đây* (prior) kết hợp sở thích khách. Đây là cơ sở của kênh cold (`02`, mục 5). Chú ý: không so trực tiếp 0,092 (xếp hạng riêng trong pool 33 nghìn) với Hit@100 toàn catalog.

## E10. Kênh cold trong pipeline: tập ứng viên tăng nhưng ranker không đẩy lên (cục bộ, tower 4 epoch)
So sánh `HM_COLD_K=0` và `100` (test, cùng ranker, thống kê mẫu):

| | Union recall tổng | Union recall nhóm never-sold | Reranker Hit@12 | Hit@100 | Hit@100 nhóm never-sold (611 khách) |
|---|---:|---:|---:|---:|---:|
| Không kênh cold | 0,321 | 0,030 | 0,1279 | 0,3380 | 0,0033 |
| Có kênh cold (K = 100) | 0,327 | **0,098** | 0,1136 | 0,3390 | 0,0000 |

Kênh cold nhân ba recall ứng viên của nhóm never-sold nhưng LightGBM vẫn xếp chúng cuối vì nhãn cold hiếm trong dữ liệu train của ranker và mọi đặc trưng tương tác của chúng bằng 0. Hit@12 lệch −0,014 giữa hai lần chạy (một seed; trong khoảng nhiễu của lần huấn luyện lại).

## E11. Chèn vị trí cold (cục bộ rồi Kaggle)
**Cục bộ** (E10, `HM_COLD_EVERY`): nhóm never-sold Hit@100 0 → **0,0213** (mỗi 10) → **0,0344** (mỗi 5); Hit@100 tổng 0,339 → 0,328 → 0,316.
**Kaggle (kết quả cuối, test, 236 khách never-sold theo thống kê toàn cục; union recall của nhóm này 0,189):**

| | Hit@12 | Hit@100 tổng | Hit@50 never-sold | Hit@100 never-sold | Recall@100 never-sold |
|---|---:|---:|---:|---:|---:|
| Reranker | 0,1275 | 0,3651 | 0,0000 | 0,0000 | 0,0000 |
| + mỗi 10 vị trí | 0,1229 | 0,3508 | 0,0085 | **0,0212** | 0,0191 |
| + mỗi 5 vị trí | 0,1186 | 0,3358 | 0,0212 | **0,0508** | 0,0466 |

Chi phí độ chính xác tổng: Hit@100 −0,0143 (mỗi 10), −0,0293 (mỗi 5); Hit@12 −0,0046 / −0,0089. Lợi ích: nhóm never-sold từ 0 lên 2,1% / 5,1% Hit@100. Hit@100 tổng giảm khi chèn, nghĩa là mỗi vị trí dành cho item cold mang lại ít hit hơn vị trí warm mà nó thay thế; chèn cold vì vậy **không** tăng chỉ số tổng — đây là lựa chọn sản phẩm (tăng độ phủ/tiếp xúc item mới), không phải tối ưu độ chính xác.

## E12. Kết quả cuối cùng của pipeline (Kaggle, test)
**(a) Phân tích theo lát** (HitRate@12 / HitRate@100; số khách trong ngoặc):

| Lát | Reranker 24 đặc trưng | Reranker 7 đặc trưng | `recent_popularity` | Tower + luật |
|---|---:|---:|---:|---:|
| Toàn bộ (2.799) | 0,1275 / 0,3651 | 0,0961 / 0,2687 | 0,0757 / 0,2529 | 0,1208 / 0,3455 |
| Warm (2.669) | 0,1315 / 0,3792 | 0,1000 / 0,2776 | 0,0794 / 0,2653 | 0,1263 / 0,3608 |
| Strict-cold theo tower (611) | 0,0131 / 0,0442 | 0,0033 / 0,0278 | 0 / 0 | 0,0016 / 0,0196 |
| Never-sold (236) | 0 / 0 | 0 / 0,0085 | 0 / 0 | – |
| Mua lại (287) | 0,6516 / 0,8885 | – | – | 0,2578 / 0,5122 |
| Khám phá (2.709) | 0,0716 / 0,3119 | – | – | 0,1000 / 0,3219 |

**(b) Tập ứng viên** (union ≈ 997 item): recall 0,434, hit 0,657 (warm 0,464 / 0,676; strict-cold 0,153 / 0,178; never-sold 0,189 / 0,208; repeat 1,000; explore 0,404 / 0,628).

**(c) Bootstrap ghép cặp (test, 2.799 khách, 2.000 lần lấy mẫu lại):**

| So sánh | HitRate@12 | NDCG@12 |
|---|---|---|
| Reranker − `recent_popularity` | **+0,0518 [+0,0368, +0,0661]** | +0,0269 [+0,0206, +0,0330] |
| Reranker 7 đặc trưng − `recent_popularity` | +0,0204 [+0,0064, +0,0347] | +0,0173 [+0,0110, +0,0235] |
| Reranker 24 − Reranker 7 đặc trưng | **+0,0314 [+0,0204, +0,0418]** | +0,0096 [+0,0060, +0,0132] |

(Valid: reranker − recent_popularity +0,0789 [+0,0657, +0,0924]; 24 − 7 đặc trưng +0,0383 [+0,0281, +0,0492].)

**(d) Chú ý đọc đúng**: Reranker − (Tower + luật phục vụ) = +0,0067 Hit@12, +0,0196 Hit@100, +0,0105 NDCG@12, +0,0093 MAP@12. Chưa có bootstrap ghép cặp cho so sánh này (JSON lưu số trung bình, không lưu theo khách). Với sai số chuẩn Hit@12 ≈ 0,006, chênh lệch +0,0067 **chưa chứng minh được** reranker cải thiện Hit@12 so với tower + luật phục vụ; ở K = 50/100 và NDCG/MAP chênh lệch lớn hơn nhưng vẫn cần CI.

**(e) Đối chiếu độ khó**: MAP@12 test = 0,0310 (reranker). Không so trực tiếp với bảng xếp hạng cuộc thi Kaggle (mẫu 50k khách, chỉ tính khách có mua trong tuần, thống kê toàn cục dùng theo cách khác, không tái hiện submission).

## E13. Sampled 1 + 99 (kết quả cuối, test, 8.715 cặp; HR@10 ± CI95)

| Bộ chấm | negative `uniform` | negative `popularity` |
|---|---:|---:|
| random | 0,100 ± 0,006 | 0,094 ± 0,006 |
| popularity | 0,354 ± 0,012 | 0,084 ± 0,006 |
| tower thuần (điểm thô, không áp luật phục vụ) | 0,606 ± 0,013 | 0,329 ± 0,013 |
| `recent_popularity` | 0,882 ± 0,009 | 0,574 ± 0,014 |
| **Reranker 24 đặc trưng** | **0,906 ± 0,008** | **0,653 ± 0,013** |
| Reranker 7 đặc trưng | 0,378 ± 0,012 | 0,236 ± 0,010 |
| Reranker, item ngoài union xếp cuối ("union-gated") | 0,419 ± 0,013 | 0,417 ± 0,013 |

Theo lát (uniform, reranker / tower thuần / random): warm 0,939 / 0,669 / 0,096; **cold theo tower 0,615 / 0,054 / 0,085** (890 cặp). Bảng này chỉ để đối chiếu giao thức với Amazon (Amazon, 1+99 uniform: pipeline 46,4%, popularity 34,8%, random 10,2%) — hai bộ dữ liệu không so sánh được với nhau.
Cách đọc: (1) `recent_popularity` đạt 0,88 chỉ vì phần lớn negative uniform là hàng không hoạt động; (2) reranker 7 đặc trưng thấp (0,378) trong khi vượt `recent_popularity` ở full-ranking — vì khi chấm negative ngẫu nhiên ngoài tập ứng viên, mô hình thiếu đặc trưng thời gian chấm sai (ngoài phân phối); (3) bản union-gated chỉ phản ánh recall của union.

## E14. Ablation đặc trưng của reranker (cục bộ, 22/10/2026)
**Câu hỏi**: trong 24 đặc trưng (mục 6 của `02_methods.md`), đặc trưng nào thật sự cần? Hội đồng có thể hỏi "giải thích được không" và E3/E12 chỉ so 24 với bộ 7 đặc trưng cũ — bộ 7 thiếu toàn bộ đặc trưng thời gian/giá nên phép so sánh đó không cho biết đặc trưng nào thừa.

**Giao thức**: đúng pipeline notebook 03 (cùng ứng viên, cùng tower base/refit, cùng thống kê item toàn cục; tái hiện: `full_24` test Hit@12 = 0,1309 so với 0,1275 ở E12, `v1_like_7` = 0,0956 so với 0,0961). Mỗi biến thể: fit trên `selection` + dừng sớm theo `valid` → số `valid`; refit `selection+valid` với 1,1× số vòng tốt nhất → số `test`. **3 seed LightGBM**, số báo cáo là trung bình. Chênh lệch so với `full_24` là bootstrap ghép cặp theo khách (2.000 lần, 2.799 khách test), trung bình theo seed trước khi bootstrap. Nhóm đặc trưng và định nghĩa bộ rút gọn ở cell `# ablation-cell` của notebook 03; chạy lại: `HM_ABLATION=1` trong notebook hoặc `scripts/ablate_reranker_features.py`; kết quả thô: [`results/reranker_ablation.json`](results/reranker_ablation.json).

| Biến thể | # | Hit@12 valid | Hit@12 test | Δ Hit@12 test [CI95] | NDCG@12 test | Δ NDCG@12 test [CI95] | Hit@100 test | Δ Hit@100 test [CI95] | std seed |
|---|--:|--:|--:|---|--:|---|--:|---|--:|
| Đủ 24 (`full_24`) | 24 | 0,1299 | 0,1309 | – | 0,0483 | – | 0,3642 | – | 0,0006 |
| 7 đặc trưng cũ (`v1_like_7`) | 7 | 0,0953 | 0,0956 | -0,0353 [-0,0436; -0,0269] | 0,0360 | -0,0123 [-0,0155; -0,0092] | 0,2626 | -0,1016 [-0,1149; -0,0887] | 0,0043 |
| Bỏ điểm tower (`drop_tower`) | 22 | 0,1216 | 0,1161 | -0,0148 [-0,0213; -0,0079] | 0,0429 | -0,0053 [-0,0074; -0,0032] | 0,3373 | -0,0269 [-0,0362; -0,0181] | 0,0025 |
| Bỏ phổ biến/thời gian (`drop_popularity_time`) | 19 | 0,1080 | 0,1185 | -0,0124 [-0,0195; -0,0051] | 0,0425 | -0,0057 [-0,0085; -0,0033] | 0,3251 | -0,0391 [-0,0489; -0,0289] | 0,0011 |
| Bỏ nội dung CLIP (`drop_content`) | 22 | 0,1331 | 0,1297 | -0,0012 [-0,0065; +0,0044] | 0,0455 | -0,0027 [-0,0044; -0,0011] | 0,3550 | -0,0092 [-0,0160; -0,0026] | 0,0032 |
| Bỏ 7 cờ nguồn (`drop_source_flags`) | 17 | 0,1334 | 0,1336 | +0,0027 [-0,0021; +0,0077] | 0,0485 | +0,0002 [-0,0014; +0,0018] | 0,3647 | +0,0005 [-0,0057; +0,0068] | 0,0038 |
| Bỏ gu/giá (`drop_taste_price`) | 19 | 0,1314 | 0,1264 | -0,0045 [-0,0104; +0,0015] | 0,0462 | -0,0021 [-0,0039; -0,0003] | 0,3492 | -0,0150 [-0,0232; -0,0067] | 0,0024 |
| Bỏ mua lại/cold (`drop_repeat_cold`) | 21 | 0,1309 | 0,1278 | -0,0031 [-0,0079; +0,0020] | 0,0469 | -0,0014 [-0,0031; +0,0003] | 0,3567 | -0,0075 [-0,0142; -0,0012] | 0,0014 |
| Rút gọn 15 (`compact_15`) | 15 | 0,1337 | 0,1308 | -0,0001 [-0,0052; +0,0050] | 0,0473 | -0,0009 [-0,0025; +0,0005] | 0,3575 | -0,0067 [-0,0132; -0,0002] | 0,0031 |
| Rút gọn 9 (`minimal_9`) | 9 | 0,1331 | 0,1312 | +0,0004 [-0,0054; +0,0062] | 0,0469 | -0,0014 [-0,0032; +0,0003] | 0,3523 | -0,0119 [-0,0196; -0,0045] | 0,0023 |

Nhóm: *tower* = `tower_z, tower_logrank`; *phổ biến/thời gian* = `log_pop_all, log_pop_recent, recent_share, age_days, seen_before`; *nội dung* = `content_anchor, content_mean`; *cờ nguồn* = 7 cờ `from_*`; *gu/giá* = `type_aff, dept_aff, colour_aff, same_type_last, log_price_ratio`; *mua lại/cold* = `repeat_count, is_cold, launch_prior`. `compact_15` bỏ cờ nguồn (trừ `from_repeat`), `seen_before`, `same_type_last`, `is_cold`; `minimal_9` = `tower_z, log_pop_recent, recent_share, content_anchor, from_repeat, repeat_count, dept_aff, log_price_ratio, age_days`.

**Cách đọc**:
1. **Hai nhóm cần thiết**: điểm tower và phổ biến/thời gian — bỏ nhóm nào cũng mất rõ rệt ở mọi chỉ số (CI không chứa 0).
2. **7 cờ nguồn ứng viên là thừa**: bỏ đi, ba chỉ số đều không đổi (Δ trong ±0,003, CI chứa 0, cả valid lẫn test). Đây cũng là nhóm khó giải thích nhất. Importance gain của chúng cũng ≈ 0 (`from_popular`, `from_cold` không được cây nào dùng).
3. **Nhóm nội dung, gu/giá, mua lại/cold**: ở Hit@12 bỏ riêng từng nhóm chưa thấy khác biệt (CI chứa 0) nhưng ở NDCG@12 / Hit@100 đều có mất mát nhỏ có ý nghĩa thống kê (Hit@100 −0,008 đến −0,015). Chúng giúp phần xếp hạng sâu, không giúp top-12.
4. **Bộ rút gọn**: `compact_15` và `minimal_9` ngang `full_24` ở Hit@12 (Δ ≈ 0, CI hẹp ±0,005) nhưng kém ở Hit@100 (−0,007 / −0,012, có ý nghĩa). Rút gọn xuống 15 hay 9 là đánh đổi độ sâu của danh sách lấy khả năng giải thích, không miễn phí. Lựa chọn không mất gì: **bỏ 7 cờ nguồn, giữ 17 đặc trưng**.
5. Bộ 7 đặc trưng cũ kém hẳn (−0,035 Hit@12): lập luận "đặc trưng thời gian/giá có ích" của E12 vẫn đúng, nhưng không suy ra được cần đủ 24.

**Hạn chế / việc để bổ sung**:
* Mỗi biến thể 3 seed trên một mẫu 50.000 khách; chênh lệch dưới ≈ 0,005 Hit@12 là nhiễu (std giữa seed 0,001–0,004). Chưa chạy profile `full`.
* Ablation theo **nhóm**, chưa theo từng đặc trưng; các đặc trưng tương quan (ví dụ `log_pop_recent`, `recent_share`, `log_pop_all`) có thể thay nhau, nên importance (gain) chỉ là bằng chứng gián tiếp.
* Bản 17 đặc trưng kiểm tra lại độc lập và xuất model ở `notebooks/05_hm_reranker_lightgbm_pruned.ipynb` (xem `04_notebook_guide.md` mục 1b).
* Model đang phục vụ (`reranker_lgbm.txt`, 24 đặc trưng) **chưa đổi**. Nếu rút xuống 17 phải huấn luyện lại, xuất lại bundle và sửa `FEATURES_V2` trong `pipeline.py` / `parity_check.py`, sau đó đo lại E11 (chèn cold) và E13.
* Chưa đo ảnh hưởng của việc bỏ đặc trưng lên nhóm cold/never-sold (cờ `from_cold`, `is_cold`, `launch_prior`).
* Importance (gain) của model phục vụ, nhóm theo chức năng: phổ biến/thời gian ≈ 37%, tower 17%, mua lại 10%, nội dung 11%, gu/giá 18%, `launch_prior` 5%, các cờ còn lại và `is_cold` ≈ 1,5%.

## E15. Thử một kiến trúc reranker khác: Set-Transformer (cục bộ, GPU, 22/10/2026)
**Câu hỏi**: LightGBM LambdaRank chấm từng ứng viên riêng lẻ. Một mô hình để các ứng viên của cùng khách "nhìn thấy nhau" (self-attention) có xếp tốt hơn không? **Chỉ thử một cấu hình, không chỉnh siêu tham số**; nếu thắng rõ mới bóc tách (xem cuối mục).

**Mô hình** (`notebooks/07_hm_reranker_set_transformer.ipynb`, 72.467 tham số): mỗi ứng viên là một token (17 đặc trưng → MLP → d = 64); 2 lớp Transformer encoder pre-norm, 4 đầu, FF 128, dropout 0,1, không mã hoá vị trí (danh sách là một tập), tối đa ≈ 1.000 token/khách; điểm = đầu tuyến tính trên token + nhánh "wide" tuyến tính từ đặc trưng thô. Loss listwise: `−Σ_pos log softmax(s)[pos] / n_pos` trên các khách có ≥ 1 dương trong union (đúng tập LightGBM được train). AdamW lr 1e-3, weight decay 1e-2, 8 khách/bước, dừng sớm theo NDCG@12 valid (kiên nhẫn 10, tối đa 60 epoch).

**Giao thức**: y hệt E14/E12 — cùng nhóm ứng viên, cùng đặc trưng (17, đã bỏ 7 cờ nguồn theo E14), fit `selection` + dừng sớm `valid` → số valid; refit `selection+valid` 1,1× epoch tốt nhất → số test (tower refit); 3 seed; LightGBM được chạy lại cùng seed trên đúng các nhóm đó nên so ghép cặp theo khách (2.000 lần bootstrap, 2.799 khách test).

**Tiêu chí "cải thiện đáng kể" đặt trước khi chạy** (test): cận dưới CI95 của ΔNDCG@12 > 0 **và** ΔHit@12 ≥ +0,005 **và** ΔHit@12 > 0 trên valid.

| Mô hình | # | Hit@12 valid | Hit@12 test | NDCG@12 test | Hit@100 test | std seed (Hit@12 test) |
|---|--:|--:|--:|--:|--:|--:|
| LightGBM 24 đặc trưng (`lightgbm_full24`) | 24 | 0,1299 | 0,1318 | 0,0485 | 0,3650 | 0,0015 |
| LightGBM 17 đặc trưng (`lightgbm_pruned17`) | 17 | 0,1334 | 0,1335 | 0,0485 | 0,3652 | 0,0032 |
| **Set-Transformer 17 đặc trưng** (`set_transformer_pruned17`) | 17 | **0,1474** | **0,1473** | **0,0526** | **0,3720** | 0,0016 |

Chênh lệch Set-Transformer − LightGBM (bootstrap ghép cặp, CI95):

| So với | Hit@12 valid | NDCG@12 valid | Hit@12 test | NDCG@12 test | Hit@100 test |
|---|---|---|---|---|---|
| LightGBM 17 | +0,0140 [+0,0073; +0,0212] | +0,0058 [+0,0035; +0,0083] | **+0,0138 [+0,0068; +0,0210]** | **+0,0041 [+0,0019; +0,0063]** | +0,0068 [−0,0010; +0,0149] |
| LightGBM 24 (đang phục vụ) | +0,0175 [+0,0108; +0,0246] | +0,0062 [+0,0037; +0,0086] | +0,0155 [+0,0083; +0,0229] | +0,0041 [+0,0019; +0,0064] | +0,0070 [−0,0011; +0,0161] |

**Kết luận theo tiêu chí đặt trước: đạt** (cận dưới ΔNDCG@12 = +0,0019 > 0; ΔHit@12 = +0,0138 ≥ 0,005; cùng chiều dương trên valid). Hit@12 tăng ≈ 10% tương đối; đáng chú ý là mức tăng này lớn gấp đôi toàn bộ phần reranker LightGBM hơn "tower + luật phục vụ" (+0,0067, E12d).

### Hai kiến trúc còn lại và so sánh giữa các mô hình nơ-ron (cùng giao thức, 3 seed, test)
`notebooks/06` = **MLP listwise** (3 lớp, 10.625 tham số, chấm từng ứng viên độc lập, cùng loss softmax listwise); `notebooks/08` = **DCN-v2** (3 lớp cross + MLP song song, 11.560 tham số, loss listwise). Mỗi kiến trúc một cấu hình duy nhất, không tinh chỉnh.

| Mô hình | Tham số | Hit@12 test | NDCG@12 test | Hit@100 test | Δ Hit@12 vs LightGBM 17 [CI95] | Δ NDCG@12 vs LightGBM 17 [CI95] | Δ Hit@100 vs LightGBM 17 [CI95] | Tiêu chí đặt trước | s/seed |
|---|--:|--:|--:|--:|---|---|---|---|--:|
| LightGBM 17 | – | 0,1335 | 0,0485 | 0,3652 | – | – | – | – | ≈ 40 |
| **MLP listwise** | 10.625 | 0,1445 | 0,0521 | **0,3768** | +0,0110 [+0,0043; +0,0181] | +0,0036 [+0,0012; +0,0058] | +0,0116 [+0,0039; +0,0197] | **đạt** | ≈ 245 |
| **Set-Transformer** | 72.467 | **0,1473** | **0,0526** | 0,3720 | +0,0138 [+0,0068; +0,0210] | +0,0041 [+0,0019; +0,0063] | +0,0068 [−0,0010; +0,0149] | **đạt** | ≈ 660 |
| DCN-v2 | 11.560 | 0,1421 | 0,0503 | 0,3738 | +0,0086 [+0,0018; +0,0158] | +0,0018 [−0,0005; +0,0041] | +0,0086 [+0,0013; +0,0166] | không đạt (NDCG@12 CI chứa 0) | ≈ 230 |

Giữa các mô hình nơ-ron (test, ghép cặp): Set-Transformer − MLP = Hit@12 **+0,0029 [−0,0017; +0,0075]**, NDCG@12 **+0,0006 [−0,0008; +0,0020]**, Hit@100 −0,0048 [−0,0107; +0,0017] — **không khác biệt có ý nghĩa**. Set-Transformer − DCN-v2 = Hit@12 +0,0052 [+0,0010; +0,0096], NDCG@12 +0,0023 [+0,0007; +0,0040]; MLP − DCN-v2: NDCG@12 +0,0017 [+0,0004; +0,0033] (valid cùng chiều).

**Kết luận cơ chế (cập nhật)**: attention giữa các ứng viên **không phải** lý do chính. MLP độc lập từng ứng viên (nhỏ hơn 7 lần, nhanh hơn ≈ 2,7 lần) ngang Set-Transformer ở mọi chỉ số, và cũng hơn LightGBM ở cả Hit@100. Phần lớn lợi ích đến từ *mạng nơ-ron + loss listwise softmax* trên cùng 17 đặc trưng. Chưa tách được "nơ-ron" khỏi "loss listwise" vì chưa có LightGBM dùng loss softmax hay MLP dùng loss pointwise — đó là thí nghiệm kế tiếp nếu cần khẳng định cơ chế (MLP pointwise đã có sẵn trong `MLPRanker` của notebook 03, kết quả cũ không dùng).

**Model đã lưu** (trọng số + cột đặc trưng + chuẩn hoá, nạp lại cho đúng điểm số, đã kiểm chứng): `results/lab/{mlp_listwise,set_transformer,dcn_v2}_pruned17.pt` (46 / 304 / 52 KB; mỗi file là model cuối 1 seed huấn luyện trên selection+valid, nên số test của riêng file lệch nhẹ khỏi trung bình 3 seed, ví dụ Set-Transformer 0,1483/0,0530/0,3662) và `results/lab/reranker_lgbm_{full24,pruned17,compact15}.txt` + `model_meta_*.json`. Chưa nối vào phục vụ.

**Đọc đúng, và những điều chưa biết**:
1. Set-Transformer thắng nhưng **không cần** attention để thắng (đoạn trên). Cơ chế còn lại (nơ-ron hay loss) chưa tách.
2. **Lợi ích nằm ở đầu danh sách** với Set-Transformer (Hit@100 +0,007, CI chứa 0), còn MLP/DCN cũng tăng Hit@100 có ý nghĩa; thứ tự giữa ba mô hình nơ-ron ở Hit@100 trong khoảng nhiễu.
3. Mô hình học rất nhanh rồi quá khớp: epoch tốt nhất chỉ 7–9 (dừng ở 17–19) trên 2.003 khách có nhãn; dữ liệu train của ranker là nút thắt (hạn chế 7 của mục 13). Chưa tinh chỉnh nên vẫn còn dư địa, nhưng cũng chưa biết kết quả có bền khi đổi mẫu khách/cửa sổ.
4. Một mẫu 50.000 khách, một cửa sổ test, 3 seed (std seed ≤ 0,0016): CI bootstrap phản ánh nhiễu theo khách, **không** phản ánh nhiễu theo cửa sổ thời gian.
5. **Chi phí**: ≈ 10–12 phút/seed (huấn luyện hai lần, đánh giá valid mỗi epoch) trên RTX 3050 4 GB, so với ≈ 0,5–0,8 phút/seed của LightGBM. Phục vụ: mỗi lượt gợi ý phải chạy attention trên ≈ 1.000 ứng viên (torch đã có trong image recommender; chưa đo độ trễ trên VM 2 vCPU).
6. **Chưa tích hợp phục vụ**: model đang chạy vẫn là LightGBM 24 đặc trưng. Tích hợp cần xuất trọng số, nạp trong `HMRecommender`, giữ nguyên chèn cold và parity check; đo lại E11/E13 (đặc biệt nhóm cold, vì Set-Transformer có thể xếp khác với `from_cold`/`launch_prior` đã bỏ ở bản 17).
7. Lần chạy đầu bằng script rời (24 đặc trưng) bị dừng giữa chừng do tranh chấp tài nguyên và đã bị thay bằng notebook 07 (cùng cấu hình); không có số nào từ lần đó được dùng. Kết quả thô: `results/lab/*.json`.

**Bước tiếp theo đề xuất (chỉ khi muốn bóc tách)**: (1) MLP pointwise (BCE) và LightGBM với loss softmax để tách "nơ-ron" khỏi "loss listwise"; (2) nếu định đưa vào phục vụ thì **MLP listwise là ứng viên hợp lý hơn Set-Transformer** (ngang chất lượng, 46 KB, không cần attention trên ≈ 1.000 token); (3) lặp lại trên cửa sổ test khác (lùi cutoff 1 tuần cần tower mới) và xem nhóm cold/never-sold trước khi viết vào luận văn như một kết luận.

## E16. Đóng góp của ID, text và ảnh (22/10/2026)
**Câu hỏi** (câu hỏi nghiên cứu về đa phương thức): mỗi nguồn trong ID / text (Jina CLIP v2) / ảnh (Jina CLIP v2) đóng góp bao nhiêu cho gợi ý? Phân tích ở `notebooks/11_hm_modality_analysis.ipynb`; kết quả thô ở `results/modality/analysis_m*.json`. Tower dùng để phân tích: `best_retrieval_refit.pt` (multimodal, E8); mọi số "đủ ID + text + ảnh" khớp đúng E8 (Hit@12 0,1208 / Recall@100 0,1711 / NDCG@12 0,0351), nên phép đo trên cùng quy trình.

**M1 — Embedding text và ảnh mã hóa điều gì** (10.000 sản phẩm ngẫu nhiên; tỉ lệ trong 10 láng giềng gần nhất theo cosine có cùng thuộc tính; "ngẫu nhiên" = hai sản phẩm bất kỳ cùng giá trị):

| Thuộc tính | Ngẫu nhiên | Text | Ảnh | Text + ảnh |
|---|--:|--:|--:|--:|
| Cùng loại sản phẩm (131) | 4,7% | **87,4%** | 74,2% | 85,5% |
| Cùng nhóm lớn (19) | 23,3% | **97,8%** | 91,4% | 97,2% |
| Cùng bộ phận (250) | 1,1% | **68,1%** | 39,7% | 58,6% |
| Cùng màu (50) | 8,2% | 53,0% | 52,6% | **64,1%** |
| Cùng hoạ tiết (30) | 26,0% | 54,8% | **68,1%** | 63,2% |

Text nắm *sản phẩm là gì* (loại, bộ phận); ảnh nắm *trông thế nào* (hoạ tiết; màu ngang text); ghép hai nguồn tốt nhất cho màu. 10 láng giềng theo text và theo ảnh chỉ trùng **15,6%** nên hai nguồn bổ sung nhau, không thay nhau.

**M2 — Giải phẫu tower đã huấn luyện** (vector sản phẩm = `σ(id_gate)·ID + text_proj(text) + σ(image_gate)·image_proj(ảnh)` trước khi chuẩn hoá): cổng ID giảm từ 0,119 (khởi tạo) xuống **0,066**; cổng ảnh tăng từ 0,5 lên **0,902** — mô hình tự học nén ID và khuếch đại ảnh. Độ lớn trung bình ‖ID‖ / ‖text‖ / ‖ảnh‖ = 0,77 / 1,17 / 1,05 (sản phẩm đã bán, 72.529) và 0,93 / 1,22 / 1,08 (sản phẩm chưa bán trong tập huấn luyện, 33.013). Tỉ lệ bình phương độ lớn ID : text : ảnh = **20% : 45% : 36%** (đã bán), 25% : 42% : 33% (chưa bán). Cosine trung bình giữa các thành phần xấp xỉ 0 (text–ảnh −0,09, text–ID −0,01, ảnh–ID +0,02): ba nguồn mang thông tin gần như trực giao trong không gian tower.

**M3 — Tắt từng nguồn lúc suy luận** (không huấn luyện lại; test, tower refit + luật phục vụ như E8, 2.799 khách; chỉ đo *mức phụ thuộc*, vì tower đã học ba nguồn cùng lúc):

| Biến thể | Hit@12 | Recall@100 | NDCG@12 | Hit@12 sản phẩm warm | Hit@100 sản phẩm cold | Hit@12 so với đủ |
|---|--:|--:|--:|--:|--:|--:|
| Đủ ID + text + ảnh | 0,1208 | 0,1711 | 0,0351 | 0,1263 | 0,0196 | – |
| Bỏ ID | 0,1158 | 0,1645 | 0,0348 | 0,1143 | 0,1015 | −4% |
| Bỏ text | 0,1025 | 0,1575 | 0,0301 | 0,1068 | 0,0115 | −15% |
| Bỏ ảnh | 0,1072 | 0,1459 | 0,0308 | 0,1124 | 0,0115 | −11% |
| Chỉ ID | 0,0729 | 0,1142 | 0,0238 | 0,0764 | 0,0065 | −40% |
| Chỉ text | 0,0990 | 0,1468 | 0,0294 | 0,0967 | 0,0982 | −18% |
| Chỉ ảnh | 0,0915 | 0,1376 | 0,0262 | 0,0895 | 0,0982 | −24% |
| ID chỉ cho sản phẩm đã bán + text + ảnh | 0,1140 | 0,1544 | 0,0340 | 0,1117 | 0,1195 | −6% |

Đọc: (i) tower dựa vào text và ảnh nhiều hơn ID (bỏ text −15%, bỏ ảnh −11%, bỏ ID −4%); ID đơn lẻ yếu nhất (−40%). (ii) **Bỏ ID làm Hit@100 của sản phẩm cold tăng từ 0,020 lên 0,10–0,12**, dù Hit@12 của sản phẩm warm giảm. Giả thuyết (chưa kiểm chứng riêng): sản phẩm chưa từng xuất hiện trong tập huấn luyện không nhận gradient dương nên ID của chúng vẫn là giá trị khởi tạo ngẫu nhiên, cộng nhiễu vào vector (đúng vấn đề mà "cold-fix" của notebook 02 nhắm tới; ngưỡng được chọn trên cửa sổ selection là 0 vì ở đó sản phẩm cold hiếm). Biến thể "ID chỉ cho sản phẩm đã bán" cho thấy đánh đổi: cold Hit@100 0,120 nhưng Hit@12 chung giảm 6%. Cần cẩn trọng: đây là can thiệp lúc suy luận, không phải huấn luyện lại.

**M5 — Cold-start thật sự bằng embedding** (33.013 sản phẩm chưa có giao dịch trước tuần test; 611 khách mua ít nhất một sản phẩm trong nhóm này; hồ sơ khách = trung bình embedding 10 sản phẩm gần nhất; Hit@K *trong nhóm cold*; ngẫu nhiên Hit@100 ≈ 0,004):

| Embedding | Hit@100 | Hit@500 |
|---|--:|--:|
| Text | 0,043 | 0,095 |
| **Ảnh** | **0,056** | **0,147** |
| Text + ảnh (cách notebook 03 dựng vector nội dung) | 0,041 | 0,118 |

Ghép cặp theo khách (CI95): ảnh − text = Hit@100 +0,013 [−0,007; +0,033] (không phân biệt được), **Hit@500 +0,052 [+0,026; +0,079]**; ảnh − (text+ảnh) = Hit@100 +0,015 [0,000; +0,028], **Hit@500 +0,029 [+0,010; +0,049]**. Với sản phẩm chưa từng bán, **ảnh là tín hiệu tốt nhất**, và việc cộng text vào làm *giảm* so với ảnh đơn lẻ trong phép đo này (cần lưu ý: phép đo này chỉ dùng độ giống cosine, không phải toàn bộ pipeline). Đây là phát hiện mới so với E9 (khi đó chỉ đo vector ghép).

**Kết luận của E16** (đọc cùng nhau; phương pháp và cách đọc từng phép đo ở trên):
1. **Text và ảnh là hai nguồn bổ sung, không thay thế được nhau.** Chúng mã hóa thông tin khác nhau (text: loại/bộ phận; ảnh: họa tiết/màu — M1), gần như trực giao trong không gian tower (M2) và gần như không trùng láng giềng (15,6%).
2. **Tower dựa vào nội dung (text + ảnh) nhiều hơn vào ID** (M2: ID chỉ chiếm 20% bình phương độ lớn và cổng ID bị nén; M3: bỏ text −15%, bỏ ảnh −11%, bỏ ID −4% Hit@12). Mạng tự học tăng trọng số của ảnh (cổng 0,5 → 0,90).
3. **ID hữu ích cho sản phẩm đã có lịch sử mua, nhưng là nhiễu với sản phẩm chưa từng xuất hiện trong tập huấn luyện** (M3: bỏ ID làm Hit@100 sản phẩm cold tăng 0,02 → 0,10–0,12 nhưng Hit@12 sản phẩm warm giảm 0,126 → 0,114). Đây là giả thuyết nhất quán với thiết kế "ID-dropout + cold-fix" của tower, chưa được kiểm chứng bằng huấn luyện lại.
4. **Với sản phẩm chưa từng bán, ảnh là tín hiệu nội dung mạnh nhất** (M5: Hit@500 trong nhóm cold 0,147 so với 0,095 của text, chênh có ý nghĩa; cộng text vào ảnh làm giảm trong phép đo cosine thuần). Điều này gợi ý kênh cold (CLIP) nên ưu tiên ảnh — chưa được đưa vào pipeline.

**Chưa làm và cách nêu trong luận văn**: không huấn luyện lại tower riêng cho từng nguồn (`HM_MODALITY = id | text | image`). Do đó các kết luận ở trên là *mức phụ thuộc của một tower đã huấn luyện đa phương thức* (M3), *thông tin có sẵn trong embedding* (M1) và *tín hiệu cold-start thuần embedding* (M5), **không phải** "chất lượng đạt được nếu chỉ huấn luyện với một nguồn". Script `scripts/run_modality_ablation.py` đã sẵn sàng (notebook 02 không sửa; ≈ 30–35 phút mỗi lượt trên RTX 3050) nếu cần bằng chứng nhân quả. Dấu hiệu duy nhất có sẵn từ một lượt chạy bị dừng giữa chừng (`results/modality/text/partial_run_INTERRUPTED.log`): text đơn lẻ có Recall@100 trên cửa sổ selection 0,0579 so với 0,0625–0,0680 của đa phương thức ở E8 — **không dùng làm kết quả**, chỉ để biết hướng.

**Hạn chế**: một tower, một seed; M3 là can thiệp lúc suy luận nên các nguồn còn lại không được thích nghi lại; chênh lệch dưới ≈ 0,003 Recall@100 không kết luận được (E8); M5 chỉ đo độ giống embedding, không gồm tower và luật phục vụ; M1 dùng nhãn thuộc tính của H&M làm "chân lý" nên chỉ đo được những gì nhãn mô tả.

## E17. So sánh đầy đủ theo negative sampling 1 + 99 và bóc tách trên một phần dữ liệu (22/10/2026)
**Phương pháp** (`notebooks/12_hm_sampled_comparison.ipynb`; bảng markdown đầy đủ: `results/sampled/sampled_comparison.md`): với mỗi cặp *(khách, sản phẩm khách thật sự mua ở tuần test)* lấy thêm 99 sản phẩm ngẫu nhiên khách không mua, trộn thành 100 và để mô hình chấm; **HR@10** = tỉ lệ cặp mà sản phẩm thật nằm trong top 10 (chọn bừa 0,100). 8.715 cặp, hai kiểu negative: `uniform` (đều trong catalog) và `popularity` (theo độ phổ biến, khó hơn). Dùng đúng hàm dựng nhóm và seed của notebook 03 nên **mô hình đang phục vụ ra đúng 0,906 / 0,653 như E13** (kiểm tra tái hiện đạt). Cách đọc đúng ở E13: không so với số full-ranking; luôn đọc cạnh baseline; với negative `uniform`, `recent_popularity` đã đạt 0,882 vì phần lớn negative là hàng ngừng bán.

**Bảng A — model được chọn (MLP listwise, 17 đặc trưng) và các model khác, huấn luyện trên toàn bộ dữ liệu** (chỉ suy luận bằng model đã lưu; HR@10 ± CI95 theo khách; hai cột cuối: HR@10 riêng cho cặp mà sản phẩm thật thuộc nhóm cold):

| Mô hình | HR@10 uniform | HR@10 popularity | cold (uniform) | cold (popularity) |
|---|--:|--:|--:|--:|
| random | 0,100 ± 0,006 | 0,094 ± 0,006 | 0,090 | 0,113 |
| popularity (bán nhiều toàn thời gian) | 0,354 ± 0,012 | 0,084 ± 0,006 | 0,000 | 0,000 |
| recent_popularity (bán chạy 7 ngày trước) | 0,882 ± 0,009 | 0,573 ± 0,014 | 0,426 | 0,062 |
| tower thuần (chưa có reranker) | 0,606 ± 0,013 | 0,329 ± 0,013 | 0,054 | 0,029 |
| LightGBM 24 đặc trưng (đang phục vụ) | 0,906 ± 0,008 | 0,653 ± 0,013 | 0,615 | 0,176 |
| LightGBM 17 đặc trưng | 0,909 ± 0,008 | **0,661 ± 0,013** | 0,622 | 0,196 |
| LightGBM 15 đặc trưng | 0,905 ± 0,008 | 0,655 ± 0,013 | 0,579 | 0,170 |
| DCN-v2 (17) | 0,878 ± 0,009 | **0,666 ± 0,013** | 0,638 | 0,311 |
| Set-Transformer (17) | 0,903 ± 0,008 | 0,629 ± 0,013 | 0,625 | 0,174 |
| **MLP listwise (17) — được chọn** | **0,913 ± 0,007** | 0,634 ± 0,013 | **0,755** | 0,254 |

Chênh lệch ghép cặp của model chọn so với model khác (HR@10, uniform | popularity; ± nửa độ rộng CI95): so với LightGBM 24 đang phục vụ **+0,007 ± 0,005** | **−0,019 ± 0,007**; so với LightGBM 17 +0,004 ± 0,005 | **−0,027 ± 0,007**; so với Set-Transformer +0,010 ± 0,005 | +0,005 ± 0,006; so với DCN-v2 +0,034 ± 0,005 | −0,032 ± 0,005. Hai hàng "hệ thống thật" (sản phẩm ngoài tập ứng viên không bao giờ được gợi ý) của LightGBM 24 và MLP **giống hệt nhau** (0,419 | 0,417 và 0,419 | 0,416): trong hệ thống thật, mức HR@10 bị chặn bởi độ phủ của tập ứng viên, không phải bởi bộ xếp hạng.

**Cách đọc bảng A, không tô đẹp**:
1. Với negative `uniform`, mọi reranker đều ở 0,90–0,91 (DCN-v2 thấp hơn, 0,878), chỉ hơn `recent_popularity` 0,02–0,03; MLP cao nhất nhưng hơn LightGBM chỉ +0,004…+0,007 (CI95 chứa 0 hoặc sát 0).
2. Với negative `popularity` (khó hơn), **MLP thua LightGBM 17 đặc trưng 0,027 (có ý nghĩa)** và thua DCN-v2; kết quả "MLP vượt LightGBM" ở full-ranking (E15) **không lặp lại** ở phép đo này. Giải thích có thể (chưa kiểm chứng riêng): negative rút theo độ phổ biến phần lớn nằm ngoài tập ứng viên lúc huấn luyện nên reranker bị chấm ngoài phân phối train (E13), và các mô hình khác nhau xử lý vùng ngoài phân phối khác nhau.
3. **Điểm mạnh ổn định của MLP là nhóm sản phẩm cold**: HR@10 khi sản phẩm thật là cold 0,755 so với 0,62 của LightGBM (uniform), 0,254 so với 0,196 (popularity). Nhất quán với E15 (MLP hơn LightGBM ở NDCG@12/Hit@12 full-ranking) và E16 (ID là nhiễu với sản phẩm chưa từng xuất hiện).
4. Kết luận an toàn: *MLP không kém LightGBM ở cách đo dễ, tốt hơn ở full-ranking top-12 và ở sản phẩm cold, nhưng không tốt hơn ở negative theo độ phổ biến.* Không có cách đo nào cho phép nói "MLP vượt trội mọi mặt".

**Bảng B — bóc tách trên 50% dữ liệu** (huấn luyện lại trên 50% khách ở cửa sổ selection và valid, 1 seed; chấm trên toàn bộ 8.715 cặp test; tham chiếu = LightGBM đủ 24 đặc trưng *cùng phần dữ liệu*; HR@10 uniform | popularity; Δ so với tham chiếu):

| Cấu hình | HR@10 uniform | HR@10 popularity | Δ uniform | Δ popularity |
|---|--:|--:|--:|--:|
| LightGBM · đủ 24 đặc trưng (tham chiếu) | 0,888 | 0,663 | – | – |
| LightGBM · bỏ 7 cờ nguồn (= 17) | 0,889 | 0,671 | +0,001 ± 0,004 | +0,009 ± 0,005 |
| LightGBM · bỏ điểm tower | 0,883 | 0,651 | −0,005 ± 0,004 | −0,012 ± 0,007 |
| LightGBM · **bỏ phổ biến/thời gian** | **0,668** | **0,490** | **−0,220 ± 0,011** | **−0,172 ± 0,011** |
| LightGBM · bỏ nội dung CLIP | 0,894 | 0,661 | +0,006 ± 0,004 | −0,002 ± 0,005 |
| LightGBM · bỏ gu/giá | 0,893 | 0,666 | +0,005 ± 0,004 | +0,003 ± 0,006 |
| LightGBM · bỏ mua lại/cold | 0,892 | 0,668 | +0,005 ± 0,004 | +0,005 ± 0,006 |
| LightGBM · 15 đặc trưng rút gọn | 0,875 | 0,672 | −0,013 ± 0,004 | +0,009 ± 0,006 |
| LightGBM · chỉ 7 đặc trưng kiểu v1 | 0,376 | 0,238 | −0,512 ± 0,012 | −0,425 ± 0,012 |
| LightGBM · loss softmax XE-NDCG | 0,483 | 0,425 | −0,405 ± 0,012 | −0,238 ± 0,012 |
| LightGBM · loss nhị phân (pointwise) | 0,850 | 0,604 | −0,038 ± 0,006 | −0,059 ± 0,009 |
| MLP · loss pointwise BCE | 0,916 | 0,689 | +0,028 ± 0,006 | +0,026 ± 0,007 |
| MLP listwise · 24 đặc trưng | 0,914 | 0,657 | +0,026 ± 0,006 | −0,005 ± 0,007 |
| MLP listwise · 17 đặc trưng | 0,915 | 0,660 | +0,027 ± 0,006 | −0,002 ± 0,007 |
| MLP listwise · 15 đặc trưng | 0,908 | 0,690 | +0,020 ± 0,006 | +0,027 ± 0,007 |

Đọc: (i) **nhóm đặc trưng phổ biến/thời gian là không thể thiếu** (mất 0,17–0,22), nhất quán với E14; bỏ cờ nguồn, nội dung, gu/giá, mua lại/cold chỉ đổi ≤ 0,013 nên các đặc trưng phụ không ảnh hưởng đáng kể ở phép đo này; (ii) **cây nhạy với đặc trưng/loss khi chấm ngoài phân phối**: bộ 7 đặc trưng cũ và loss softmax XE-NDCG sụp (0,38–0,48 uniform), loss nhị phân giảm 0,04–0,06, còn **MLP ổn định trên mọi bộ đặc trưng và cả hai loss** (0,908–0,916 uniform); (iii) với MLP, **loss pointwise không kém listwise** (0,916 so với 0,915 uniform; 0,689 so với 0,660 popularity), nên *ở phép đo này* loss listwise không phải nguyên nhân MLP tốt (khác với giả thuyết nêu ở E15, vốn chưa tách được); (iv) **MLP ở negative `popularity` dao động 0,657–0,690 giữa các cấu hình gần như tương đương** (24, 17, 15 đặc trưng), cho thấy nhiễu của một seed cỡ ±0,03, nên không diễn giải chênh lệch nhỏ hơn mức đó ở cột popularity. Bảng này chỉ dùng 50% dữ liệu và 1 seed (xem hạn chế); số tuyệt đối không so với bảng A.

**Bảng C — bóc tách ID / text / ảnh ở mức tower, chấm bằng negative sampling** (tower thuần không luật phục vụ, **một nửa số khách test**, 1.399 khách; HR@10, kèm cột sản phẩm cold):

| Tower với các nguồn | uniform | uniform, cold | popularity | popularity, cold |
|---|--:|--:|--:|--:|
| đủ ID + text + ảnh | 0,603 | 0,044 | 0,330 | 0,028 |
| bỏ ID | 0,563 | 0,405 | **0,385** | 0,273 |
| bỏ text | 0,498 | 0,062 | 0,317 | 0,016 |
| **bỏ ảnh** | **0,421** | 0,025 | **0,206** | 0,016 |
| chỉ ID | 0,295 | 0,046 | 0,173 | 0,044 |
| chỉ text | 0,338 | 0,306 | 0,246 | 0,225 |
| chỉ ảnh | 0,420 | 0,336 | 0,342 | 0,271 |
| ID chỉ cho sản phẩm đã bán + text + ảnh | 0,590 | 0,530 | 0,365 | 0,345 |

Đọc (so với M3 ở E16 chấm bằng full-ranking): (i) **ảnh là nguồn mà tower phụ thuộc nhiều nhất** khi chấm theo negative sampling (bỏ ảnh −30% uniform, −38% popularity; bỏ text −17% và −4%), trong khi ở full-ranking bỏ text (−15%) nhỉnh hơn bỏ ảnh (−11%): *thứ tự quan trọng giữa text và ảnh phụ thuộc phép đo*, cả hai đều quan trọng; (ii) **ID gây hại cho sản phẩm chưa từng bán, rõ nhất ở negative popularity**: bỏ ID tăng HR@10 từ 0,330 lên 0,385 và cold từ 0,028 lên 0,273; "chỉ ảnh" (0,342) thậm chí ≥ mô hình đủ (0,330) ở cột popularity; (iii) **giữ ID chỉ cho sản phẩm đã bán** cho cold 0,345–0,530 mà tổng chỉ giảm 0,013 (uniform) và tăng 0,035 (popularity): hướng sửa tower đáng thử (huấn luyện lại, chưa làm); (iv) chỉ ID luôn thấp nhất (0,295 | 0,173).

**Hạn chế**: bảng B và C chạy trên một phần dữ liệu (B: 50% nhóm huấn luyện; C: 50% khách test), một seed; nhiễu một seed của MLP ở negative popularity cỡ ±0,03; các model Set-Transformer/MLP/DCN-v2 là model cuối một seed của E15; Set-Transformer được chấm trên danh sách 100 sản phẩm thay vì ≈ 1.000 ứng viên lúc huấn luyện (ngữ cảnh attention khác); sampled 1+99 vẫn chấm reranker ngoài phân phối train nên không thay thế full-ranking (E12/E15); chưa huấn luyện lại tower riêng từng modality.

## 12. Thời gian và tài nguyên
* Tower: ≈ 75 giây/epoch (Kaggle), ≈ 99 giây/epoch (RTX 3050 4GB, 985.376 cặp, batch 512, ≈ 59 ms/bước); 8 epoch + refit 7 epoch ≈ 20 phút Kaggle (chưa tính đánh giá).
* Notebook 03 (dựng 3 cửa sổ ứng viên + 24 đặc trưng + LightGBM + đánh giá): ≈ 3 phút cục bộ ở kích thước đầy đủ.
* Quét 3 tham số luật phục vụ (84 cấu hình trên valid): vài phút.

## 13. Các hạn chế và việc chưa làm (phải nêu rõ trong luận văn)
1. **Ablation modality bằng huấn luyện lại chưa chạy** (`HM_MODALITY = id | text | image`): đóng góp của text/ảnh/ID đã được đo bằng phân tích không huấn luyện lại (E16: tắt nguồn lúc suy luận, embedding mã hóa gì, cold-start) nhưng chưa có bằng chứng nhân quả từ tower huấn luyện riêng từng nguồn.
2. **Một seed**; chưa có độ lệch giữa các lần chạy. Nhiễu chọn epoch cỡ ±0,003 Recall@100.
3. **Không có CI ghép cặp** cho Reranker − (Tower + luật phục vụ) (E12d).
4. **Cold người dùng không được đo** (mẫu chỉ có khách có lịch sử).
5. **Thống kê item toàn cục** là giả định hệ thống; số liệu trên mẫu 50k khách cho kết quả khác (E3 so với E8).
6. **Tham số luật phục vụ chọn trên valid** (số valid của tower không sạch); một số quyết định thiết kế (trộn độ bán chạy, kênh cold, chèn vị trí) được đưa ra sau khi xem chẩn đoán trên cả valid và test; dữ liệu đã hết sau tuần test nên không có cửa sổ chưa dùng để kiểm tra lại.
7. Reranker train trên ~1,7–2,0 nghìn nhóm (một cửa sổ 7 ngày) và dừng sớm ở 84 vòng: dữ liệu train của ranker là nút thắt tiềm năng; thêm cửa sổ cần thêm tower theo mốc thời gian để tránh rò rỉ.
8. Profile `full` (300.000 khách) chưa chạy.
9. Chưa thử kiến trúc user encoder khác (Transformer/attention), chưa có đặc trưng khách (tuổi, hạng thành viên) vì `customers.csv` không được xuất trong `hm_v1`.

## 14. Bài học kỹ thuật
* **Cold có hai loại.** "Mới-bán-gần-đây" giải được bằng thống kê bán hàng (đếm 7 ngày + cộng điểm cold + refit); "chưa-từng-bán" chỉ còn tín hiệu nội dung ⇒ là giới hạn thông tin.
* **Cửa sổ chọn tham số phải chứa hiện tượng cần chọn**: selection không có item cold đang bán nên không thể quét `cold_bonus`; chọn ở đó luôn cho 0 (E6).
* **Metric sampled phải đọc cạnh baseline**: với negative uniform trong catalog 105 nghìn item, "item có đang bán không" quyết định gần hết kết quả (E13).
* **Chấm điểm ngoài phân phối train**: chỉ chấm negative ngẫu nhiên bằng reranker huấn luyện trên tập ứng viên cho kết quả sai; bản gated chỉ phản ánh recall của union.
* **Chi phí chạy**: tính AP O(K²) của bản v1 làm đánh giá chậm nhiều lần; v2 vectorize bằng cộng dồn.
* **Thay thế tài liệu cũ**: `hm_retrieval_diagnosis_and_business_metrics.md` chứa khoảng giá trị kỳ vọng (ví dụ cold HitRate 8–15%, lift 150–250×) chưa từng được đo và đã bị số liệu mới bác bỏ (cold Hit@100 sau refit = 2,0% cho tower và 4,4% cho reranker); đã gỡ khỏi repo (còn trong lịch sử git; xem `README.md` của thư mục này, mục "Tài liệu đã gỡ").

