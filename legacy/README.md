# `legacy/` — Bộ Amazon Reviews 2023 và Coveo (đối chứng)

> Code của các bộ dữ liệu **không còn là bộ chính**. Được giữ nguyên để tái lập kết quả cũ và làm đối chứng cho H&M; không xoá. Bộ chính hiện tại: [`../hm/`](../hm/README.md). Cập nhật 06/10/2026 khi tách thư mục.

| Thư mục | Nội dung |
|---|---|
| [`src/datn_legacy/`](src/datn_legacy/) | Package Python **`datn_legacy`** (tách từ `datn`): `data/` (pipeline Amazon, `balanced`, Coveo) · `features/` · `experiments/` (checkpoint bất biến) · `recommenders/{user_tower,reranker,coveo}/` |
| [`notebooks/`](notebooks/) | Notebook Amazon (EDA, embedding, User Tower, reranker) và `coveo/` (00–04) |
| [`scripts/`](scripts/) | `eval_*` (baseline, cold-start, sampled, chẩn đoán…), `build_coveo_notebooks.py` |
| [`configs/`](configs/) | `phase1`, `balanced_dataset`, `user_tower*.yaml`, `coveo*.yaml` |
| [`tests/`](tests/) | `test_phase1`, `test_balanced_dataset`, `test_user_tower`, `test_coveo_pipeline`, `test_experiment_checkpoint` |
| [`docs/`](docs/) | Báo cáo Amazon/Coveo: thiết kế User Tower, embedding, phân tích dữ liệu, `logs/2026-09-*` |
| [`checkpoints/`](checkpoints/) | Snapshot checkpoint Amazon cũ |

## Điều cần biết

- `hm/` không import `datn_legacy` (từ 15/10/2026 service recommender chỉ còn engine H&M). Mã Amazon cũ đã gỡ khỏi `hm/` (indexer 152k, `vectordb`, script import backend) nằm trong `legacy/scripts/backend_import/` hoặc lịch sử git.
- Lệnh CLI cũ vẫn dùng được sau khi cài `pip install -e "./legacy[dev]"` (từ gốc repo; `legacy/pyproject.toml` là cấu hình riêng của nhánh này): `datn-data`, `datn-balanced-data`, `datn-user-tower`, `datn-checkpoint` (trỏ tới `datn_legacy.*`).
- Script `legacy/scripts/eval_*.py` chạy từ gốc repo: `PYTHONPATH=legacy/src:legacy/scripts python legacy/scripts/eval_sampled.py`.
- Test nhánh này: `cd legacy && python -m pytest`. Có 1 test lỗi sẵn từ trước khi tách thư mục: `test_coveo_pipeline.py::test_dense_temporal_slice_keeps_coherent_active_catalog` (DuckDB không cho tham số có chuẩn bị ở câu lệnh không phải câu cuối trong `coveo_dense.py`).
- Dữ liệu Amazon vẫn ở `data/` (gốc repo `DATN/`), không chuyển vào đây. Mọi lệnh bên dưới chạy từ gốc repo `DATN/`.

## Pipeline Amazon (chạy từ gốc repo `DATN/`)

Giai đoạn 1 xây nền tảng dữ liệu cho Amazon Reviews 2023
`Clothing_Shoes_and_Jewelry`. Pipeline đọc JSONL/JSONL.GZ theo lô, ghi các part
Parquet rồi hợp nhất bằng Polars streaming; thống kê và kiểm tra liên kết được chạy
out-of-core bằng DuckDB.

## Chạy

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e "./legacy[dev]"
# Đặt hai file nguồn vào data/raw theo legacy/configs/phase1.yaml
.venv\Scripts\datn-data --config legacy/configs/phase1.yaml
```

Nguồn chính thức (các file rất lớn, không được pipeline tự tải ngầm):

- Reviews: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Clothing_Shoes_and_Jewelry.jsonl.gz`
- Metadata: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Clothing_Shoes_and_Jewelry.jsonl.gz`

Hãy kiểm tra dung lượng đĩa trước khi tải. Category này có khoảng 66 triệu review;
việc không tự tải là chủ ý để một lệnh ETL không bất ngờ chiếm hết ổ đĩa/băng thông.

Kết quả:

- `data/interim/interactions_raw.parquet`
- `data/interim/items_raw.parquet`
- `data_report.md`

Pipeline đo RAM khả dụng ngay lúc bắt đầu, giữ phần dự phòng cho hệ điều hành,
chọn ngân sách nhỏ nhất trong các giới hạn cấu hình, và giảm batch khi có áp lực
bộ nhớ. `max_memory_gb` là trần tùy chọn, không phải lượng RAM được giả định là có.
Nếu RAM khả dụng không đủ cho cả `reserve_gb` và `min_budget_mb`, pipeline dừng
trước khi đọc dữ liệu thay vì đánh đổi sự ổn định của toàn máy.
Chạy lại với `--overwrite` nếu chủ ý thay thế artifact hiện có.

## Balanced recommendation benchmark

Dataset chính cho recommender được tạo thành một version mới, không ghi đè các
Parquet nguồn. Pipeline chạy positive iterative k-core (`user >= 5`, `item >= 2`),
chọn hai positive event cuối làm validation/test và giữ rating `<= 2` thành strong
negative riêng:

```powershell
.venv\Scripts\datn-balanced-data --config legacy/configs/balanced_dataset.yaml
```

Output mặc định là `data/processed/balanced_u5_i2_v1/`, kèm
`dataset_manifest.json` chứa tham số, checksum và các kiểm tra leakage. Thư mục
version đã tồn tại sẽ không bị ghi đè; hãy đổi `paths.output_dir` khi tạo bản mới.

Huấn luyện User Tower bằng sampled-softmax mixed negatives có log-Q correction:

```powershell
.venv\Scripts\datn-user-tower --config legacy/configs/user_tower.balanced.yaml train
```

Notebook cũng tự nhận dataset local mới. Trên Kaggle có thể chỉ định các mount bằng
hai biến môi trường `DATN_DATA_DIR` và `DATN_EMB_DIR`.

Đánh giá và lưu full-ranking test metrics, sau đó chạy residual listwise reranker:

```powershell
.venv\Scripts\datn-user-tower --config legacy/configs/user_tower.balanced.yaml evaluate `
  --split test --mode full `
  --output data/artifacts/user_tower_balanced_v1/test_metrics.json
# Chạy legacy/notebooks/reranker_training.ipynb
```

Đóng gói model, scaler, configs, notebook snapshots, source snapshot, metrics,
training history, môi trường và SHA256 thành checkpoint bất biến:

```powershell
.venv\Scripts\datn-checkpoint --destination data/checkpoints/balanced_two_stage_v2
```
