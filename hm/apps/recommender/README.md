# DATN Recommender Service

Standalone FastAPI service that serves the H&M User Tower, its time-aware serving
rule and the LightGBM reranker over HTTP. `app/` is the thin HTTP wrapper
(`app/main.py` loads an `HMRecommender` once at startup and exposes it as
`POST /recommend`); the inference code is the `recsys/` package next to it, also
used by `scripts/` and the tests. The taste-memory maths shared with the chatbot
is `apps/shared/preferences.py`. `apps/backend` imports none of this; it calls
the service through `DATN_RECOMMENDER_URL` and falls back to Qdrant/catalog
popularity when it is unavailable.

| `recsys/` file | Contents |
|---|---|
| `recommender.py` | `HMRecommender`: ranking and the public API |
| `loading.py` | reading the serving bundle |
| `stats.py` | item statistics at the shop clock |
| `candidates.py` | user state and the 7 candidate sources |
| `features.py` | the 24 reranker features |
| `config.py` | constants and data types |
| `feedback_sim.py` | offline simulation of the taste memory |

## API

- `GET /health` — `{status, model_loaded, model_version, catalog_size}`.
- `POST /recommend` — `{history: string[] (catalog SKUs/ASINs, most-recent last), k: int}`
  → `{source: "reranker" | "popularity_fallback", model_version, recommendations: [{item_id, score}]}`.
  Empty or fully-unknown `history` returns a popularity-ranked fallback instead
  of erroring, so callers never need to special-case cold start.

`item_id` is the catalog SKU (Amazon ASIN), matching `Product.sku` in the
marketplace database — `apps/backend` is responsible for translating between
its own `Product.id` and this SKU on both sides of the call.

## Running via Docker Compose

Already wired into `docker-compose.yml` (in `hm/`) as the `recommender`
service. `docker compose up --build` builds it with `hm/` as build context
(so it can copy `apps/shared` and `apps/recommender`) and mounts `data/` read-only at `/data`. Set `RECOMMENDER_DEVICE=cuda` in `.env` to use a
GPU if the Docker host has one; default is `cpu`.

## Running locally (no Docker)

Requires the same Python environment used for training (`pip install -e
".[hm]"` from `hm/` gives you `recsys`, `shared`, torch and lightgbm). From `hm/`:

```powershell
$env:DATN_DATA_DIR = "./data"
uvicorn app.main:app --app-dir apps/recommender --host 127.0.0.1 --port 8100
```

Then point the marketplace backend's `.env` at it:
`DATN_RECOMMENDER_URL=http://localhost:8100`.

## Artifacts this service expects

| Setting | Default (relative to `DATN_DATA_DIR`) | Source |
|---|---|---|
| User Tower checkpoint | `artifacts/user_tower_balanced_v1/` | `datn-user-tower train` |
| Reranker checkpoint | `artifacts/reranker_v2/` | `legacy/notebooks/reranker_training.ipynb` |
| Item catalog / splits | `processed/balanced_u5_i2_v1/` | `datn-balanced-data` |
| Image/text embeddings | `embedding/{image,text}_embeddings.npy` + metadata | `legacy/notebooks/kaggle_*_embeddings.ipynb` |

All configurable via `DATN_*` environment variables — see `app/config.py`.
