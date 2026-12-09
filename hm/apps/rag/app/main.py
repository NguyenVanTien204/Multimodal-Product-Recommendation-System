"""RAG chat service: one `/chat` endpoint in front of `chatbot.agent.ChatAgent`, plus `/health`."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from chatbot.agent.orchestrator import ChatAgent
from chatbot.agent.recommender_client import RecommenderClient
from chatbot.memory.session import SessionStore
from chatbot.generation.evidence import ReviewRetriever
from chatbot.generation.llm import OpenAICompatLLM
from shared import schema as S
from chatbot.retrieval.encoder import JinaClipEncoder
from chatbot.retrieval.search import HybridSearcher
from fastapi import FastAPI, HTTPException
from qdrant_client import QdrantClient

from .config import settings
from .images import decode_image
from .mapping import to_agent_request, to_chat_out
from .schemas import ChatIn, ChatOut, HealthOut

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag")

state: dict[str, object] = {}


def _agent() -> ChatAgent:
    agent = state.get("agent")
    if agent is None:
        raise HTTPException(503, "RAG service is starting")
    return agent  # type: ignore[return-value]


@asynccontextmanager
async def lifespan(_: FastAPI):
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
    encoder = JinaClipEncoder(device=settings.device) if settings.load_encoder else None
    agent = ChatAgent(
        searcher=HybridSearcher(client),
        encoder=encoder,
        reviews=ReviewRetriever(client),
        recommender=RecommenderClient(settings.recommender_url),
        llm=OpenAICompatLLM(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            timeout_s=settings.llm_timeout_s,
            reasoning_effort=settings.llm_reasoning_effort,
            max_tokens_floor=settings.llm_max_tokens,
            max_retries=settings.llm_max_retries,
        ),
        store=SessionStore(ttl_s=settings.session_ttl_s),
        mode=settings.agent_mode,
    )
    state["agent"] = agent
    # Loading Jina CLIP v2 takes tens of seconds: do it off the event loop so /health answers immediately.
    warm = asyncio.create_task(asyncio.to_thread(agent.warm_up))
    yield
    warm.cancel()
    state.clear()


app = FastAPI(title="DATN RAG Chat Service", version="2.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthOut)
async def health():
    agent = state.get("agent")
    if agent is None:
        return HealthOut(status="starting", encoder_loaded=False, encoder_ok=False, llm="disabled", llm_status={"state": "disabled"}, collections={}, recommender={}, sessions=0)
    collections = await asyncio.to_thread(agent.searcher.ready)
    ready = collections.get(S.PRODUCTS_COLLECTION, 0) > 0
    return HealthOut(
        status="ok" if ready else "degraded",
        encoder_loaded=bool(agent.encoder and agent.encoder.loaded),
        encoder_ok=agent.encoder_ok,
        llm=agent.llm.name,
        agent_mode=getattr(agent, "mode", ""),
        llm_status=agent.llm.status(),
        collections=collections,
        recommender=await agent.recommender.health(),
        sessions=len(agent.store),
    )


@app.post("/chat", response_model=ChatOut)
async def chat(payload: ChatIn):
    image = decode_image(payload.image_base64, settings.max_image_mb)
    k = min(payload.k or settings.default_k, settings.max_k)
    return to_chat_out(await _agent().handle(to_agent_request(payload, image, k)))


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    _agent().store.delete(session_id)
