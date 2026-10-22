"""Recommender service: the H&M User Tower + serving rule + LightGBM reranker behind `POST /recommend`."""
from contextlib import asynccontextmanager

import numpy as np
from datn.agent.preferences import PreferenceEvent, PreferenceProfile, merge_history
from datn.recommenders.hm import HMRecommender
from fastapi import FastAPI, HTTPException

from .config import settings
from .schemas import HealthOut, RecommendationOut, RecommendIn, RecommendOut

state: dict = {}


def _load() -> HMRecommender:
    d = settings.hm_path
    device = "cpu" if settings.device == "auto" else settings.device
    rec = HMRecommender.from_artifacts(
        tower_path=d / "tower.pt", ranker_path=d / "reranker_lgbm.txt", items_path=d / "items.parquet",
        text_path=d / "text_embeddings.npy", image_path=d / "image_embeddings.npy",
        daily_counts_path=d / "item_daily_counts.parquet", as_of=settings.hm_as_of, device=device,
    )
    # Optional: only recommend article_ids that exist in the shop (written by the catalog import).
    allowed = None
    ids_path = settings.hm_shop_ids_path
    if ids_path.is_file():
        shop = {line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        allowed = np.zeros(rec.n_items + 1, dtype=bool)
        for item_id in shop:
            idx = rec.item2idx.get(item_id)
            if idx:
                allowed[idx] = True
    state["allowed"] = allowed
    return rec


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["pipeline"] = _load()
    yield
    state.clear()


app = FastAPI(title="DATN Recommender Service", version="2.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthOut)
def health():
    pipeline = state.get("pipeline")
    return HealthOut(
        status="ok" if pipeline else "loading",
        model_loaded=pipeline is not None,
        model_version=settings.hm_model_version,
        catalog_size=pipeline.n_items if pipeline else None,
    )


@app.post("/recommend", response_model=RecommendOut)
def recommend(payload: RecommendIn):
    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(503, "Model is not loaded yet")

    cold_every = settings.hm_cold_every if payload.cold_every is None else payload.cold_every
    # Same maths as the chat agent: liked/engaged items count as if they were in the cart, disliked ones are dropped.
    profile = PreferenceProfile.from_events(PreferenceEvent.from_dict(e.model_dump()) for e in payload.events)
    negatives = profile.negatives()
    history = merge_history(payload.history, profile.positives(settings.max_history), negatives, settings.max_history)
    result = pipeline.recommend(
        history,
        k=min(payload.k, settings.max_k),
        cold_every=cold_every,
        exclude_history=payload.exclude_history,
        allowed=state.get("allowed"),
        exclude_item_ids=negatives,
    )
    return RecommendOut(
        source=result.source,
        model_version=settings.hm_model_version,
        recommendations=[RecommendationOut(item_id=r.item_id, score=r.score) for r in result.recommendations],
        history_used=len(history),
        excluded=len(negatives),
    )
