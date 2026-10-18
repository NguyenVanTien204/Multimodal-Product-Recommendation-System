# Hợp đồng Phát triển Hệ thống (AGENT.md)

Tài liệu này đóng vai trò là **Hợp đồng Thiết kế (Design Contract) và Ràng buộc Phát triển (Development Constraints)** cho dự án **"Xây dựng hệ thống gợi ý sản phẩm đa phương thức ứng dụng RAG"**. Mọi Agent AI (bao gồm Antigravity) và lập trình viên tham gia phát triển dự án này bắt buộc phải tuân thủ nghiêm ngặt các điều khoản dưới đây để đảm bảo sản phẩm cuối cùng là một **HỆ THỐNG** hoàn chỉnh, tối ưu và đáng tin cậy, không chỉ là các mô hình đơn lẻ.

---

## 1. Tầm nhìn Kiến trúc Hệ thống (System Architecture Vision)

Hệ thống được thiết kế theo mô hình phân lớp rõ ràng, đảm bảo tính mô-đun hóa, khả năng thay thế linh hoạt (plug-and-play) và khả năng mở rộng. 

```mermaid
graph TD
    %% Client Layer
    subgraph Client ["Lớp Giao diện (Client Layer)"]
        UI["Next.js + Tailwind CSS Frontend (Giao diện Hội thoại & Tìm kiếm Đa phương thức)"]
    end

    %% API Layer
    subgraph API ["Lớp Dịch vụ (API Layer - FastAPI)"]
        EndRecommend["POST /recommend"]
        EndSearch["POST /search"]
        EndRefine["POST /refine"]
        EndChat["POST /chat"]
    end

    %% Orchestrator Agent
    subgraph AgentSpace ["Lớp Điều phối (Agent Layer)"]
        Agent["Lightweight Recommendation Agent"]
        SessionMgr["Session & Preference State Manager"]
    end

    %% Core Recommend Engine
    subgraph RecEngine ["Lớp Gợi ý & Tìm kiếm (Retrieval & Ranking Layer)"]
        Fusion["Action-aware Multimodal Two-Tower + Source Union"]
        FaissItem["Qdrant collection products (vector ảnh + text)"]
        Reranker["Residual Listwise Reranker + Business Filters"]
    end

    %% RAG Engine
    subgraph RAGEngine ["Lớp RAG (RAG Layer)"]
        FaissReview["Qdrant collection reviews"]
        ContextBuilder["Context Builder (Metadata + Reviews)"]
        LLM["Large Language Model (Explain / Compare)"]
    end

    %% ETL & Storage
    subgraph Storage ["Lớp Dữ liệu & Lưu trữ (ETL & Storage Layer)"]
        ParquetData["Processed Parquet (train/valid/test/items/reviews)"]
        DuckDB["DuckDB (Query & Metadata Filter)"]
    end

    %% Connections
    UI <--> |HTTP Requests / Web Sockets| API
    EndChat <--> Agent
    Agent <--> SessionMgr
    
    %% API connections to core engines
    EndRecommend --> Fusion
    EndSearch --> Fusion
    EndRefine --> SessionMgr
    
    %% Retrieval flow
    SessionMgr --> |Updated Filter| Reranker
    Fusion --> |Generate Session Query + Item Vectors| FaissItem
    FaissItem --> |Top-K + Popularity/Content Candidates| Reranker
    Reranker --> |Filtered Top-K| ContextBuilder
    
    %% RAG Flow
    ContextBuilder --> |Retrieve Evidence| FaissReview
    ContextBuilder --> |Rich Context Prompt| LLM
    LLM --> |Structured Answer & Explanation| EndChat
    
    %% Storage connections
    FaissItem -.-> |Read Vectors| ParquetData
    FaissReview -.-> |Read Reviews| ParquetData
    Reranker <--> |Run Out-of-Core Queries| DuckDB
    DuckDB -.-> |Read Metadata| ParquetData
```

> **Cập nhật kiến trúc 30/09/2026:** FAISS được thay bằng Qdrant; lớp RAG/Agent đã cài đặt ở `hm/src/datn/{retrieval,rag,agent}` và `hm/apps/rag`. Sơ đồ trên phản ánh luồng hiện tại.

---

## 2. 6 Trụ cột Hệ thống bắt buộc (6 Core Pillars Contract)

Mọi đóng góp mã nguồn (PR/Code Edit) phải phục vụ và tuân thủ định nghĩa của 6 trụ cột dưới đây:

### Trụ cột 1: Pipeline xử lý dữ liệu (ETL & Data Pipeline)
*   **Tiêu chuẩn:** Dữ liệu thô phải được xử lý tự động qua luồng ETL tối ưu bộ nhớ. Tuyệt đối không xử lý ad-hoc bằng Pandas trong RAM lớn hơn giới hạn.
*   **Quy định kỹ thuật:**
    *   Sử dụng [Polars](file:///d:/WorkSpace/Work/DATN/src/datn/data/pipeline.py) streaming và lưu trữ dưới dạng Parquet để phân nhỏ bộ nhớ tạm.
    *   Sử dụng [DuckDB](file:///d:/WorkSpace/Work/DATN/src/datn/data/cli.py) cho việc phân tích và truy vấn out-of-core.
    *   Phải chạy **Chronological leave-last-out split** trên chuỗi tương tác của từng user để tránh rò rỉ tín hiệu tương lai (data leakage) vào tập huấn luyện.
    *   Mọi thông số, seed, và checksum của tập dữ liệu sau khi lọc (K-core, positive interactions $\ge$ 4) phải được lưu trữ trong `dataset_manifest.json` để phục vụ khả năng tái lập.

### Trụ cột 2: Vector Indexing & Hybrid Retrieval
*   **Tiêu chuẩn:** Hệ thống phải hỗ trợ tìm kiếm ngữ nghĩa thời gian thực trên không gian biểu diễn đa phương thức (Multimodal Representation) kết hợp bộ lọc thuộc tính cứng.
*   **Quy định kỹ thuật:**
    *   Embeddings của văn bản (`text_embeddings.npy`) và hình ảnh (`image_embeddings.npy`) phải được chuẩn hóa (normalize) trước khi lưu. Khi có raw media, ưu tiên pretrained CLIP-family encoder; với Coveo, dùng vector 50 chiều chính thức do dataset cung cấp, lưu provenance và mask thiếu dữ liệu thay vì tái mã hóa không thể kiểm chứng.
    *   Index tìm kiếm tương đồng phải dùng vector DB hiệu năng cao. **Đã chọn Qdrant** (thay FAISS, xem `legacy/docs/qdrant_vector_db_design.md`): collection `products` và `reviews`, có payload filter và index HNSW.
    *   Quy trình tìm kiếm bắt buộc phải hỗ trợ **Hybrid Retrieval**: Lọc trước hoặc lọc sau các điều kiện cứng như khoảng giá (price), danh mục (category), thương hiệu (brand) bằng DuckDB/SQL trước khi trả về danh sách ứng viên Top-K.

### Trụ cột 3: Core Recommendation & RAG Engine
*   **Tiêu chuẩn:** Phân tách rõ ràng giữa thuật toán gợi ý (Recommender) và tác vụ sinh ngôn ngữ tự nhiên (RAG).
*   **Quy định kỹ thuật:**
    *   **Candidate Generation (Retrieval):** Baseline Amazon sử dụng công thức phối hợp muộn (Late Fusion):
        $$E_{\text{content}} = \alpha E_{\text{image}} + \beta E_{\text{text}}$$
        $$E_{\text{final}} = \lambda E_{\text{cf}} + (1 - \lambda) E_{\text{content}}$$
        Hệ số $\alpha, \beta, \lambda$ phải được tối ưu trên tập Validation. Pipeline Coveo dùng action-aware two-tower, trong đó item tower cộng ID residual với projection text/image và session tower mã hóa chuỗi hành vi; candidate union có thể bổ sung popularity/content source. Mọi weight hoặc source size đều chỉ được chọn trên Validation.
    *   **Reranking:** Loại bỏ các sản phẩm đã tương tác trong context (nếu giao thức yêu cầu), áp dụng các bộ lọc nghiệp vụ, và báo riêng candidate recall, conditional HR và HR end-to-end. Không được force-add ground-truth target vào candidate pool.
    *   **RAG Context Builder:** Trích xuất metadata sản phẩm + $N$ review có điểm `helpful_vote` cao nhất từ `reviews.parquet` (thông qua Qdrant collection `reviews`) có cùng `item_id`.
    *   **LLM Prompting:** Chỉ chuyển thông tin ngữ cảnh đã truy xuất và profile người dùng vào prompt. **LLM không được tự ý sinh thông tin về giá cả, thông số kỹ thuật hoặc các review không có trong ngữ cảnh được cung cấp (chống Hallucination).**

### Trụ cột 4: Session & State Management
*   **Tiêu chuẩn:** Hội thoại gợi ý phải có tính nhất quán qua các lượt chat (multi-turn conversational recommendation).
*   **Quy định kỹ thuật:**
    *   Hệ thống phải duy trì một `Session State` lưu trữ: `user_profile`, lịch sử hội thoại hiện tại, và cấu trúc preference hiện tại (ví dụ: `color: black, max_price: 100`).
    *   Khi người dùng cập nhật yêu cầu (ví dụ: *"Tìm cái tương tự nhưng rẻ hơn"*), hệ thống phải sử dụng parser để trích xuất intent, cập nhật cấu trúc preference và gọi lại bộ lọc/reranker trên tập ứng viên có sẵn mà không được huấn luyện lại mô hình (retrain).

### Trụ cột 5: API & Serving Layer
*   **Tiêu chuẩn:** Đóng gói toàn bộ chức năng của hệ thống dưới dạng API phi trạng thái (stateless APIs) và xây dựng giao diện tương tác trực quan.
*   **Quy định kỹ thuật:**
    *   Sử dụng **FastAPI** để xây dựng backend với các endpoint được chuẩn hóa:
        *   `POST /recommend`
        *   `POST /search`
        *   `POST /refine`
        *   `POST /explain`
        *   `POST /compare`
        *   `POST /chat`
    *   Sử dụng **Next.js (App Router, TypeScript) + Tailwind CSS** để phát triển frontend demo; FastAPI giữ toàn bộ logic nghiệp vụ, retrieval và RAG.

### Trụ cột 6: Thử nghiệm & Đánh giá (System Evaluation)
*   **Tiêu chuẩn:** Toàn bộ hệ thống phải được đánh giá định lượng bằng các độ đo học thuật chuẩn.
*   **Quy định kỹ thuật:**
    *   **Recommendation Metrics:** Sử dụng `Recall@10`, `NDCG@10`, `HitRate@10`. Thực hiện đánh giá phân rã (ablation study) khi loại bỏ từng modality (CF, Text, Image) và đánh giá riêng cho nhóm sản phẩm ít tương tác (cold-start / sparse items $\le 5$ hoặc $\le 10$ interactions).
    *   **RAG Metrics:** Đánh giá chất lượng sinh bằng các bộ khung kiểm thử tự động (Ragas / TruLens) trên các khía cạnh:
        *   *Faithfulness* (Độ trung thực của câu trả lời so với ngữ cảnh trích xuất).
        *   *Answer Relevance* (Mức độ đáp ứng đúng câu hỏi của người dùng).
        *   *Context Recall* (Mức độ trích xuất đầy đủ thông tin cần thiết từ reviews/metadata).

---

## 3. Ràng buộc Phát triển và Triển khai (Development Constraints)

1.  **Tính độc lập của Core Service:**
    *   Mô hình gợi ý (FAISS, RecBole) và API truy xuất phải hoạt động bình thường ngay cả khi không có kết nối tới LLM (hoặc LLM bị quá tải/gặp lỗi). Trong trường hợp đó, hệ thống sẽ trả về danh sách sản phẩm thuần túy và không kèm lời giải thích tự nhiên.
2.  **Cấu trúc thư mục quy chuẩn:**
    *   Mã nguồn dự án bắt buộc phải tuân theo sơ đồ mô-đun hóa:
        *   [`legacy/src/datn_legacy/data/`](file:///d:/WorkSpace/Work/DATN/src/datn/data/): ETL và data pipeline.
        *   `legacy/src/datn_legacy/features/`: Trích xuất đặc trưng đa phương thức (embeddings).
        *   `hm/src/datn/recommenders/`: Các mô hình baseline và late fusion.
        *   `hm/src/datn/retrieval/`: Qdrant collections (`products`, `reviews`) và truy xuất hybrid.
        *   `hm/src/datn/rag/`: Đóng gói prompt, liên kết LLM và sinh văn bản giải thích.
        *   `hm/src/datn/agent/`: Logic điều phối hội thoại (conversational agent) và quản lý session.
        *   `hm/apps/backend/app/`: FastAPI marketplace độc lập (auth, catalog, cart, orders, Qdrant gateway); không import code train.
        *   `hm/src/datn/recommenders/hm/`: suy luận H&M; `legacy/src/datn_legacy/experiments/`: metrics và ablation.
3.  **Quy trình Commit & Thử nghiệm:**
    *   Không được sửa đổi dữ liệu đã đóng băng trong `data/processed/` mà không cập nhật `dataset_manifest.json` và tạo một phiên bản dataset mới.
    *   Mọi thực nghiệm so sánh mô hình phải sử dụng cấu hình chung (hyperparameters, seed) lưu tại `hm/configs/` (bộ H&M) hoặc `legacy/configs/` (Amazon/Coveo) và xuất kết quả ra tệp tin CSV/JSON kèm theo hình vẽ biểu đồ để đảm bảo khả năng tái lập.

---

## 4. Hướng dẫn cho AI Agent (Agent Execution Guidelines)

Khi nhận được yêu cầu phát triển hoặc gỡ lỗi (debugging) từ người dùng:
1.  **Đọc Hợp đồng:** Luôn tham chiếu đến file [`AGENT.md`](file:///d:/WorkSpace/Work/DATN/AGENT.md) này để kiểm tra xem thay đổi có vi phạm các ràng buộc thiết kế không.
2.  **Phát triển Module:** Viết code có cấu trúc, tách biệt concerns rõ ràng. Tuyệt đối không chèn mã xử lý dữ liệu nặng vào các file API hoặc chèn logic gọi API trực tiếp vào các hàm xử lý dữ liệu.
3.  **Tái cấu trúc (Refactoring):** Khi đề xuất thay đổi kiến trúc lớp gợi ý hoặc lớp RAG, bắt buộc phải cập nhật sơ đồ Mermaid trong tài liệu này để phản ánh chính xác luồng dữ liệu mới.
4.  **Bảo vệ dữ liệu:** Nghiêm cấm mọi hành vi rò rỉ dữ liệu (data leakage) giữa tập train và test. Tuyệt đối không dùng split ngẫu nhiên nếu không được yêu cầu.

---
## 5. PHỤ LỤC H&M (cập nhật 05/10/2026)

H&M là bộ dữ liệu chính mới của đề tài (chi tiết: [`hm/docs/`](hm/docs/README.md)); các điều khoản dưới đây bổ sung — không thay thế — các trụ cột ở trên, vốn mô tả pipeline Amazon.

1.  **Chia dữ liệu:** H&M dùng cửa sổ thời gian toàn cục 7 ngày liên tiếp (`train` → `selection` → `valid` → `test`), không dùng leave-last-out. Nhãn của một cửa sổ chỉ được dùng để chấm cửa sổ đó (và, sau khi chốt cấu hình, để refit cho cửa sổ kế tiếp). Mẫu khách chỉ được chọn bằng dữ liệu trước cửa sổ chọn checkpoint.
2.  **Thống kê item theo thời điểm:** mọi thống kê cấp item (độ phổ biến, bán chạy 7 ngày, ngày xuất hiện đầu tiên, giá) chỉ được tính từ ngày `< cutoff` của cửa sổ đích; không bao giờ chèn nhãn vào tập ứng viên.
3.  **Baseline bắt buộc:** mọi kết quả H&M phải kèm `popularity`, `recent_popularity` (bán chạy 7 ngày trước) và `random`; so sánh quan trọng dùng bootstrap ghép cặp theo khách và chỉ coi là cải thiện khi khoảng tin cậy 95% loại trừ 0.
4.  **Cold-start:** phải báo riêng hai loại — *strict-cold theo tower* và *never-sold* (chưa có giao dịch nào trước cutoff); không dùng một con số "cold" duy nhất.
5.  **Metric:** headline là full-ranking trên test (HitRate/Recall/NDCG/MAP@12, @50, @100); sampled 1+99 chỉ là bảng phụ, luôn đọc cạnh baseline, không so với full-ranking hay với bộ dữ liệu khác.
6.  **Notebook là nguồn chính thức:** `hm/notebooks/00…03` được bảo trì thủ công; `hm/scripts/build_hm_notebooks.py` đã bị vô hiệu hoá. Tham số khai báo bằng biến môi trường `HM_*`; `hm/configs/hm.yaml` chỉ là bảng tham chiếu. Mọi thay đổi phương pháp phải cập nhật `hm/docs/02_methods.md`, thêm mục thực nghiệm vào `hm/docs/03_experiments_and_results.md` và ghi vào `engineering_logs/`.
7.  **Mã suy luận:** logic H&M hiện nằm trong notebook; khi đưa vào hệ thống phải port sang `hm/src/datn/` theo cấu trúc ở mục 3 (kèm kiểm thử đơn vị), không import notebook.
8.  **Tài liệu nhất quán:** không để lại số "kỳ vọng" chưa đo trong tài liệu; mọi bảng số phải ghi nguồn (file JSON/mục thực nghiệm).

---
*Tài liệu này được phê duyệt bởi chủ dự án và là điều khoản bắt buộc cho mọi hoạt động đóng góp mã nguồn.*
