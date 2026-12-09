# `hm/` — Hệ thống dùng bộ dữ liệu H&M

> Thư mục tổng cho **toàn bộ code của hệ thống chạy trên bộ H&M Personalized Fashion Recommendations** (bộ dữ liệu chính của đề tài, `hm_v1`): thực nghiệm, dịch vụ, web, test, tài liệu, triển khai. Cấu trúc mô phỏng một repo nhỏ: mỗi thư mục con làm đúng một việc.
> Bộ Amazon/Coveo (đối chứng) nằm ở [`../legacy/`](../legacy/README.md). Từ 17/11/2026 `hm/` tự chứa cả cấu hình Docker/Python và dữ liệu.

## Bản đồ

| Thư mục | Vai trò | Nội dung chính |
|---|---|---|
| [`apps/`](apps/) | **Dịch vụ chạy được** (4 container) | `backend/` marketplace FastAPI (auth, catalog, giỏ, đơn, preferences, cổng `/chat`) · `recommender/` dịch vụ gợi ý `:8100` · `rag/` chatbot RAG `:8200` · `web/` Next.js · cùng hai package không phải service: `shared/` (dùng chung) và `jobs/` (chạy offline) |
| [`notebooks/`](notebooks/) | **Nghiên cứu** — pipeline huấn luyện/đánh giá trên Kaggle | `00` chuẩn bị dữ liệu → `01` embedding Jina → `02` retrieval (User Tower) → `03` reranking + đánh giá → `04` serving assets; `export_hm_images_zip`; **`hm_eda`** (EDA cho luận văn, xem `docs/04_notebook_guide.md` §11) |
| [`scripts/`](scripts/) | **Công cụ dòng lệnh** | thăm dò / thống kê (`dataset_stats`, `probe_*`), kiểm chứng cổng (`parity_check`, `eval_port`, `verify_serving_assets`), `export_serving_bundle`, `sim_preference_feedback`; công cụ RAG (`check_llm`, `benchmark_rag`) |
| [`configs/`](configs/) | Tham số | `hm.yaml` (tham chiếu; notebook đọc biến môi trường `HM_*`), `qdrant.yaml` |
| [`tests/`](tests/) | Test (pytest) | `test_hm_*`, `test_preferences`, `test_mock_reviews`, `test_rag_*`, `test_chat_gateway`, `test_compact_weights` |
| [`docs/`](docs/README.md) | Tài liệu H&M | `01`–`07` (dữ liệu, phương pháp, thực nghiệm, notebook, kế hoạch luận văn, chuyển web, bộ nhớ sở thích) · `web/` (thiết kế web) · `rag_chatbot_design.md` · `qdrant_vector_db_design.md` · `results/` · `logs/` |
| [`reports/`](reports/) | Kết quả chạy script (JSON/log) | `feedback_sim_*.json` |
| [`checkpoints/`](checkpoints/) | Checkpoint (`*.pt`/`*.zip` ngoài git) và số liệu nhỏ | tower, LightGBM, `*_metrics.json` |
| [`deploy/azure/`](deploy/azure/README.md) | Triển khai VM Azure | script `vm.sh`, `01-setup.sh`, overlay compose, `Dockerfile.tools` |

## Nằm ngoài `hm/` (có chủ ý)

`hm/` là gốc của dự án H&M: cấu hình Docker/Python (`docker-compose.yml`, `.env`, `.env.example`, `.dockerignore`, `pyproject.toml`) và dữ liệu chạy (`data/`, ngoài git) nằm ngay trong thư mục này. Những gì còn ở gốc repo `DATN/` không phải code của hệ H&M:

| Ở gốc repo | Là gì |
|---|---|
| [`../legacy/`](../legacy/README.md) | Code Amazon + Coveo (đối chứng), package `datn_legacy` có `pyproject.toml` riêng |
| `../data/` | Dữ liệu Amazon (embedding, artifacts, checkpoint, parquet) dùng cho `legacy/` và để dựng review minh hoạ (`--amazon-dir ../data/embedding`) |
| `../docs/` | Tài liệu cấp dự án: tầm nhìn, yêu cầu, `LuanVan/` (luận văn), mục lục nhật ký |
| `../engineering_logs/`, `../engineering_artifacts/`, `../.agents/`, `../AGENT.md`, `../ROADMAP.md` | Quy trình và nhật ký kỹ thuật |
| `../yt/` | Công cụ phụ đề/lồng tiếng YouTube, không liên quan hệ thống |

`hm/data/` (ngoài git): `data/hm/` dữ liệu + embedding + `serving/` + `Image/`, `data/artifacts/{hm,rag_eval}/`, `data/rag/`, `data/logs/` (log chạy dịch vụ), `data/hf_cache/` (cache Jina CLIP khi chạy compose).

## Chạy

**Mọi lệnh chạy từ thư mục `hm/`** (đường dẫn trong script, compose và test đều tính từ đây).

```powershell
cd hm

# cài đặt (các package shared, jobs, chatbot, recsys trong apps/)
..\.venv\Scripts\python -m pip install -e ".[dev]"      # thêm ,rag hoặc ,hm khi cần torch/qdrant

# test
..\.venv\Scripts\python -m pytest

# script
..\.venv\Scripts\python scripts/parity_check.py --users 40
..\.venv\Scripts\python scripts/sim_preference_feedback.py --users 300

# stack dịch vụ (copy .env.example thành .env trước)
docker compose --profile ai up -d --build

# VM Azure
deploy/azure/vm.sh start | stop | tunnel
```

## Kiến trúc mã nguồn

```
apps/                      4 service chạy được (nói chuyện qua HTTP) + code dùng chung và job offline
  backend/                 shop (auth, giỏ, đơn, preferences) + cổng /chat; KHÔNG import code AI
  web/                     Next.js
  rag/
    app/                   HTTP: /chat -> ChatAgent (main.py nối dây, images.py, mapping.py)
    chatbot/               package `chatbot`
      agent/               một lượt chat = hiểu câu -> một hành động -> câu trả lời
        orchestrator.py    ChatAgent: giữ các service, định tuyến intent tới hành động
        actions/           search · recommend · similar · explain/compare · feedback/forget
        react/             vòng ReAct: LLM tự chọn công cụ
        answering.py       lý do, bằng chứng, câu trả lời; filters.py · targets.py · types.py
      intent/              hiểu câu tiếng Việt/Anh theo luật (giá, màu, đối tượng, thứ tự, hành động)
      memory/              session.py · notes.py · personalization.py (gu -> lịch sử, loại/hạ điểm món bị chê)
      retrieval/           encoder Jina CLIP, tìm kiếm lai trên Qdrant, bộ lọc
      generation/          câu trả lời có căn cứ: context.py, evidence.py, answer.py, llm.py
  recommender/
    app/                   HTTP: /recommend -> HMRecommender
    recsys/                package `recsys`: User Tower + luật phục vụ + LightGBM (xem recommender/README.md)
  shared/                  package `shared`: preferences.py (toán hồ sơ gu), schema.py (tên collection/field Qdrant)
  jobs/                    package `jobs`, OFFLINE
    catalog/               dựng catalog shop từ dữ liệu H&M, review minh hoạ
    indexing/              dựng collection Qdrant (python -m jobs.indexing.cli)
```

Phụ thuộc đi một chiều: `chatbot` và `recsys` dùng `shared`, không dùng nhau; `jobs` dùng `shared` và `chatbot.intent`. Image `rag` chỉ chứa `shared` + `chatbot` + `app`; image `recommender` chỉ chứa `shared` + `recsys` + `app`.
Dữ liệu và mã Amazon/Coveo (đối chứng của luận văn) nằm ở [`../legacy/`](../legacy/README.md); `hm/` không còn phụ thuộc `datn_legacy`. Review minh hoạ của H&M được mượn từ review Amazon (`apps/jobs/catalog/mock_reviews*.py`, đọc collection `reviews` đã dựng sẵn).

## Chatbot RAG: khởi động nhanh (chạy từ `hm/`)

Kiến trúc, quyết định thiết kế, số liệu đo và giới hạn: [docs/rag_chatbot_design.md](docs/rag_chatbot_design.md).

```powershell
docker compose up -d postgres qdrant
pip install -e ".[rag,dev]"
datn-index index-products                # collection `hm_products` (Postgres + embedding trong data/hm/serving)
datn-index index-reviews                 # collection `hm_reviews` (review minh hoạ, hm_reviews_meta.parquet)

copy .env.example .env                   # điền RAG_LLM_API_KEY (Gemini); để trống = chạy không LLM
python scripts/check_llm.py              # tự kiểm LLM: kết nối, câu trả lời có căn cứ, chống prompt-injection
docker compose --profile ai up -d --build  # Bỏ comment DATN_RECOMMENDER_URL và DATN_RAG_URL trong .env trước khi chạy
python scripts/benchmark_rag.py --label gpu --reps 10   # đo độ trễ dịch vụ đang chạy
pytest                                   # không cần GPU, Qdrant hay LLM
```

### Tiết kiệm RAM khi chạy đủ stack

Qdrant dùng vector INT8, payload on-disk và graph HNSW nhỏ hơn để giảm RAM khi cùng chạy Jina CLIP. Cấu hình này chỉ có hiệu lực khi tạo collection mới, vì vậy sau khi cập nhật mã cần tái tạo index một lần (lệnh này xóa hai collection Qdrant cũ rồi nạp lại từ các file local):

```powershell
datn-index index-products --recreate
datn-index index-reviews
```

Đổi lại, truy vấn vector có thể tăng nhẹ độ trễ và recall xấp xỉ của HNSW thấp hơn cấu hình `m=32`; RRF và reranker vẫn xử lý lại tập ứng viên trước khi trả kết quả.

LLM dùng Gemini qua endpoint tương thích OpenAI (`https://generativelanguage.googleapis.com/v1beta/openai`, model `gemini-3.5-flash-lite` hoặc `gemini-3.5-flash`). Khoá API chỉ đặt trong `.env` (đã nằm trong `.gitignore`), không bao giờ commit.

## Bảng đổi đường dẫn (09/12/2026: bỏ `src/datn/`)

| Trước (`hm/src/datn/…`, import `datn.…`) | Sau (`hm/apps/…`) | Import |
|---|---|---|
| `agent/` (trừ các dòng dưới) | `rag/chatbot/agent/` | `chatbot.agent` |
| `agent/intent/` | `rag/chatbot/intent/` | `chatbot.intent` |
| `agent/{session,notes,personalization}.py` | `rag/chatbot/memory/` | `chatbot.memory` |
| `agent/preferences.py` | `shared/preferences.py` | `shared.preferences` |
| `retrieval/` (trừ `schema.py`) | `rag/chatbot/retrieval/` | `chatbot.retrieval` |
| `retrieval/schema.py` | `shared/schema.py` | `shared.schema` |
| `rag/` | `rag/chatbot/generation/` | `chatbot.generation` |
| `recommenders/hm/pipeline.py` | `recommender/recsys/` (tách 6 file) | `recsys` |
| `recommenders/hm/feedback_sim.py` | `recommender/recsys/feedback_sim.py` | `recsys.feedback_sim` |
| `catalog/`, `indexing/` | `jobs/catalog/`, `jobs/indexing/` | `jobs.catalog`, `jobs.indexing` |

## Bảng đổi đường dẫn (trước → sau 06/10/2026)

Các tài liệu hiện hành đã được cập nhật theo bảng này. **Nhật ký theo ngày** (`engineering_logs/`, `docs/logs/20*`, `hm/docs/logs/20*`, `legacy/docs/logs/20*`) giữ nguyên văn bản gốc nên còn đường dẫn cũ; đối chiếu bằng bảng.

| Trước | Sau |
|---|---|
| `apps/…` | `hm/apps/…` |
| `src/datn/{agent,rag,retrieval,vectordb,catalog,evaluation,recommenders/hm}` | `hm/src/datn/…` |
| `src/datn/{data,features,experiments,recommenders/{user_tower,reranker,coveo}}` | `legacy/src/datn_legacy/…` (import: `datn_legacy.…`) |
| `notebooks/hm/…` | `hm/notebooks/…` |
| `scripts/hm/…`, `scripts/{build_hm_*,benchmark_rag,check_llm,pack_kaggle_rag_inputs,build_rag_notebooks}.py` | `hm/scripts/…` |
| `configs/{hm,qdrant}.yaml` | `hm/configs/…` |
| `checkpoints/hm/…`, `reports/hm/…` | `hm/checkpoints/…`, `hm/reports/…` |
| `docs/hm/…`, `docs/web/…`, `docs/{rag_chatbot_design,qdrant_vector_db_design}.md`, `docs/logs/2026-10-05_hm_*` | `hm/docs/…`, `hm/docs/web/…`, `hm/docs/…`, `hm/docs/logs/…` |
| `tests/test_{hm_*,mock_reviews,preferences,chat_gateway,rag_*,compact_weights}.py` | `hm/tests/…` |
| `deploy/azure/…` | `hm/deploy/azure/…` |
| `notebooks/*`, `scripts/*` (còn lại), `configs/*` (còn lại), `tests/*` (còn lại), `checkpoints/*` (còn lại), `docs/{COVEO…,dataset_analysis,evaluate,multimodal…,user_tower_*}`, `docs/logs/2026-09-*` | `legacy/…` |
