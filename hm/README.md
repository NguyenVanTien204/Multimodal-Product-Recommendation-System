# `hm/` — Hệ thống dùng bộ dữ liệu H&M

> Thư mục tổng cho **toàn bộ code của hệ thống chạy trên bộ H&M Personalized Fashion Recommendations** (bộ dữ liệu chính của đề tài, `hm_v1`): thực nghiệm, thư viện, dịch vụ, web, test, tài liệu, triển khai. Cấu trúc mô phỏng một repo nhỏ: mỗi thư mục con làm đúng một việc.
> Bộ Amazon/Coveo (đối chứng) nằm ở [`../legacy/`](../legacy/README.md). Cập nhật 06/10/2026 khi tách thư mục.

## Bản đồ

| Thư mục | Vai trò | Nội dung chính |
|---|---|---|
| [`apps/`](apps/) | **Dịch vụ chạy được** (4 container) | `backend/` marketplace FastAPI (auth, catalog, giỏ, đơn, preferences, cổng `/chat`) · `recommender/` dịch vụ gợi ý `:8100` · `rag/` chatbot RAG `:8200` · `web/` Next.js |
| [`src/datn/`](src/datn/) | **Thư viện Python dùng chung** (package `datn`) | `recommenders/hm/` (User Tower + luật phục vụ + LightGBM, port từ notebook) · `catalog/` (dựng catalog cửa hàng, review minh hoạ) · `retrieval/` (Jina CLIP, Qdrant, tìm kiếm lai) · `rag/` (câu trả lời có căn cứ, LLM) · `agent/` (chat: ý định, các hành động, bộ nhớ sở thích) · `indexing/` (dựng collection Qdrant, chạy offline) |
| [`notebooks/`](notebooks/) | **Nghiên cứu** — pipeline huấn luyện/đánh giá trên Kaggle | `00` chuẩn bị dữ liệu → `01` embedding Jina → `02` retrieval (User Tower) → `03` reranking + đánh giá → `04` serving assets; `export_hm_images_zip`; **`hm_eda`** (EDA cho luận văn, xem `docs/04_notebook_guide.md` §11) |
| [`scripts/`](scripts/) | **Công cụ dòng lệnh** | thăm dò / thống kê (`dataset_stats`, `probe_*`), kiểm chứng cổng (`parity_check`, `eval_port`, `verify_serving_assets`), `export_serving_bundle`, `sim_preference_feedback`; công cụ RAG (`check_llm`, `benchmark_rag`) |
| [`configs/`](configs/) | Tham số | `hm.yaml` (tham chiếu; notebook đọc biến môi trường `HM_*`), `qdrant.yaml` |
| [`tests/`](tests/) | Test (pytest) | `test_hm_*`, `test_preferences`, `test_mock_reviews`, `test_rag_*`, `test_chat_gateway`, `test_compact_weights` |
| [`docs/`](docs/README.md) | Tài liệu H&M | `01`–`07` (dữ liệu, phương pháp, thực nghiệm, notebook, kế hoạch luận văn, chuyển web, bộ nhớ sở thích) · `web/` (thiết kế web) · `rag_chatbot_design.md` · `qdrant_vector_db_design.md` · `results/` · `logs/` |
| [`reports/`](reports/) | Kết quả chạy script (JSON/log) | `feedback_sim_*.json` |
| [`checkpoints/`](checkpoints/) | Checkpoint (`*.pt`/`*.zip` ngoài git) và số liệu nhỏ | tower, LightGBM, `*_metrics.json` |
| [`deploy/azure/`](deploy/azure/README.md) | Triển khai VM Azure | script `vm.sh`, `01-setup.sh`, overlay compose, `Dockerfile.tools` |

## Nằm ngoài `hm/` (có chủ ý)

| Ở gốc repo | Lý do |
|---|---|
| `docker-compose.yml`, `.env`, `.env.example`, `.dockerignore` | Một stack duy nhất; VM Azure chạy `docker compose` từ gốc repo |
| `pyproject.toml` | Cài **cả hai** package: `datn` (từ `hm/src`) và `datn_legacy` (từ `legacy/src`); cấu hình pytest cho cả hai nhánh |
| `data/` | Dữ liệu chạy (ngoài git, được compose mount): `data/hm/` (H&M), phần còn lại là Amazon |
| `docs/` | Tài liệu cấp dự án: tầm nhìn, tổng quan, `LuanVan/` (luận văn), `logs/README.md` (mục lục nhật ký) |
| `engineering_logs/`, `engineering_artifacts/`, `.agents/`, `AGENT.md`, `ROADMAP.md` | Quy trình và nhật ký kỹ thuật |
| [`../legacy/`](../legacy/README.md) | Code Amazon + Coveo (đối chứng) |

## Chạy

```powershell
# test toàn bộ (hm + legacy), chạy từ gốc repo
.venv\Scripts\python -m pytest
.venv\Scripts\python -m pytest hm/tests          # chỉ nhánh H&M

# script (chạy từ gốc repo)
.venv\Scripts\python hm/scripts/parity_check.py --users 40
.venv\Scripts\python hm/scripts/sim_preference_feedback.py --users 300

# stack dịch vụ (từ gốc repo)
docker compose --profile ai up -d --build

# VM Azure
hm/deploy/azure/vm.sh start | stop | tunnel
```

## Kiến trúc mã nguồn

```
apps/                      4 service chạy được, nói chuyện với nhau qua HTTP
  backend/                 shop (auth, giỏ, đơn, preferences) + cổng /chat; KHÔNG import datn
  rag/                     /chat -> datn.agent.ChatAgent (main.py nối dây, images.py, mapping.py)
  recommender/             /recommend -> datn.recommenders.hm.HMRecommender
  web/                     Next.js
src/datn/                  thư viện dùng chung (rag + recommender import)
  agent/                   chatbot: một lượt chat = hiểu câu (intent/) -> một hành động (actions/) -> câu trả lời
    orchestrator.py        ChatAgent: giữ các service, định tuyến intent tới hành động
    intent/                hiểu câu tiếng Việt/Anh theo luật (giá, màu, đối tượng, thứ tự, hành động)
    actions/               search · recommend · similar · explain/compare · feedback/forget
    personalization.py     cầu nối bộ nhớ gu -> lịch sử cho User Tower, loại và hạ điểm sản phẩm bị chê
    preferences.py         toán của hồ sơ gu (trọng số sự kiện, suy giảm theo thời gian)
    answering.py           lý do, bằng chứng, câu trả lời có căn cứ; filters.py · targets.py · session.py · types.py
  rag/                     câu trả lời có căn cứ: context.py, evidence.py, answer.py, llm.py
  retrieval/               encoder Jina CLIP, tìm kiếm lai trên Qdrant, bộ lọc, tên field (schema.py)
  recommenders/hm/         User Tower + luật phục vụ + LightGBM; feedback_sim.py mô phỏng bộ nhớ gu
  catalog/                 OFFLINE: dựng catalog shop từ dữ liệu H&M, review minh hoạ
  indexing/                OFFLINE: dựng collection Qdrant (python -m datn.indexing.cli)
```

Phần **online** (service import khi chạy) là `agent`, `rag`, `retrieval`, `recommenders/hm`; phần **offline** (chạy một lần để dựng dữ liệu) là `catalog`, `indexing`.
Dữ liệu và mã Amazon/Coveo (đối chứng của luận văn) nằm ở [`../legacy/`](../legacy/README.md); `hm/` không còn phụ thuộc `datn_legacy`. Review minh hoạ của H&M được mượn từ review Amazon (`catalog/mock_reviews*.py`, đọc collection `reviews` đã dựng sẵn).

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
