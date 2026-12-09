# DATN — Hệ thống gợi ý và trợ lý mua sắm đa phương thức

Luận văn tốt nghiệp: hệ gợi ý sản phẩm (User Tower + LightGBM + kênh cold CLIP) và chatbot RAG/ReAct cho cửa hàng thời trang, dựng trên bộ **H&M Personalized Fashion Recommendations**.

| Thư mục | Nội dung |
|---|---|
| [`hm/`](hm/README.md) | **Toàn bộ hệ thống H&M**: dịch vụ (`apps/`: backend, recommender, rag, web), thư viện `src/datn`, notebook, script, test, tài liệu, triển khai Azure, `docker-compose.yml`, `.env`, `pyproject.toml`, `data/`. Mọi lệnh chạy từ trong `hm/` |
| [`legacy/`](legacy/README.md) | Bộ Amazon Reviews 2023 + Coveo (đối chứng, không còn là bộ chính); package `datn_legacy` |
| [`docs/`](docs/README.md) | Tài liệu cấp dự án: tầm nhìn, yêu cầu, luận văn (`LuanVan/`) |
| `data/` | Dữ liệu Amazon (ngoài git) cho `legacy/`; dữ liệu H&M nằm ở `hm/data/` |
| `engineering_logs/`, `engineering_artifacts/`, `.agents/`, `AGENT.md`, `ROADMAP.md` | Quy trình làm việc và nhật ký kỹ thuật |
| `yt/` | Công cụ phụ đề/lồng tiếng YouTube, không thuộc hệ thống |

Bắt đầu: [`hm/README.md`](hm/README.md) (bản đồ mã nguồn, cách chạy test/dịch vụ) và [`hm/docs/README.md`](hm/docs/README.md) (dữ liệu, phương pháp, kết quả thực nghiệm).
