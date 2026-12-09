"""The conversational shopping assistant: message in -> (LLM ReAct loop | rule router) -> grounded reply out.

    react/             DEFAULT when an LLM is configured: the LLM reads the conversation + memory and calls the tools below
    intent/            rule-based Vietnamese/English router: the fallback when there is no LLM (or it fails) and for UI buttons
    actions/           what the assistant can do: search, recommend, similar, explain, compare, feedback, forget
    personalization.py taste memory -> the model's input history, exclusions and penalties
    answering.py       evidence, reasons and the grounded answer text

Every stage degrades on its own: no LLM -> template text; no recommender -> content similarity; no encoder -> keyword search.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import numpy as np

from ..generation.answer import Answer, AnswerGenerator
from ..generation.evidence import ReviewRetriever
from ..generation.llm import LLM, LLMUnavailable, parse_json_object
from shared import schema as S
from ..retrieval.encoder import JinaClipEncoder
from ..retrieval.search import HybridSearcher
from . import timing
from .actions import ACTIONS
from .answering import plain
from ..intent import Intent, detect_lang, parse_intent
from .react import AgentFailure, run_react, turn_shown_lines
from .recommender_client import PersonalRanking, RecommenderClient
from ..memory.session import Preferences, Session, SessionStore
from .silent import SILENT
from .types import ChatRequest, ChatResponse

log = logging.getLogger(__name__)

HELP_VI = (
    "Mình là trợ lý mua sắm thời trang. Mình có thể:\n"
    "• Tìm sản phẩm theo mô tả hoặc **ảnh bạn tải lên** (vd: “áo sơ mi trắng nam dưới 500k”)\n"
    "• Lọc/tinh chỉnh ngay trong hội thoại: “rẻ hơn”, “màu đỏ”, “cái khác”\n"
    "• Gợi ý cá nhân hoá theo lịch sử mua/xem của bạn (“gợi ý cho tôi”)\n"
    "• Giải thích vì sao gợi ý một sản phẩm và dẫn chứng từ đánh giá người mua (“tại sao sản phẩm 2?”)\n"
    "• So sánh sản phẩm (“so sánh 1 và 3”), tìm sản phẩm tương tự (“giống cái đầu tiên”)\n"
    "• Ghi nhớ gu của bạn: “thích cái 2”, “không thích sản phẩm 3” — mình sẽ ưu tiên đồ gần gu và không gợi ý lại đồ bạn đã loại"
)
HELP_EN = (
    "I'm a fashion shopping assistant. I can search by text or an uploaded photo, refine results (“cheaper”, “red”), "
    "recommend based on your history, explain a pick using buyer reviews (“why #2?”), compare products (“compare 1 and 3”) "
    "and find similar items (“like the first one”). Tell me what you like or dislike (“I like #2”, “not a fan of #3”) and I'll remember your taste."
)


class ChatAgent:
    """Holds the services (search, encoder, reviews, recommender, LLM, sessions) and routes each message to an action."""

    def __init__(
        self,
        searcher: HybridSearcher,
        encoder: JinaClipEncoder | None,
        reviews: ReviewRetriever,
        recommender: RecommenderClient,
        llm: LLM,
        store: SessionStore | None = None,
        mode: str = "react",
    ) -> None:
        self.searcher = searcher
        self.encoder = encoder
        self.reviews = reviews
        self.recommender = recommender
        self.llm = llm
        self.generator = AnswerGenerator(llm)
        self.store = store or SessionStore()
        self.mode = mode  # "react" (LLM agent, needs an LLM) | "rules" (deterministic router only)
        self.known_colours: list[str] = []  # H&M colour_group_name values, e.g. "Dark Blue"
        self.encoder_ok = encoder is not None

    def warm_up(self) -> None:
        """Load the colour vocabulary and (optionally) the encoder. Safe to call repeatedly."""
        self.known_colours = sorted(self.searcher.facet_counts(S.P_COLOUR, limit=200))
        if self.encoder is not None and not self.encoder.loaded:
            try:
                self.encoder.load()
                self.encoder.encode_query(["warm up"])  # the first real encode is ~30 s slower (lazy init): pay it at start-up
                self.encoder_ok = True
            except Exception as exc:  # noqa: BLE001
                log.error("encoder failed to load, falling back to keyword search: %s", exc)
                self.encoder_ok = False

    # ---- one chat turn -------------------------------------------------------------
    async def handle(self, req: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        token = timing.begin()
        session = self.store.get_or_create(req.session_id)
        session.pending_events = []
        session.notes_changed = False
        if req.notes is not None:  # signed-in shopper: the shop DB copy of the notes is the source of truth
            session.notes = list(req.notes)
        lang = detect_lang(req.message, default=session.turns and detect_lang(session.turns[0]["content"]) or "vi") if req.message else "vi"

        resp: ChatResponse | None = None
        react_error = ""
        agent_mode = self.mode == "react" and self.llm.enabled and req.action is None and bool(req.message or req.image is not None)
        if agent_mode:
            resp, react_error = await self._handle_react(session, req, lang)
        if resp is None:
            resp = await self._handle_rules(session, req, lang)
            resp.meta["agent"] = "rules_fallback" if agent_mode else "rules"
            if react_error:
                resp.meta["agent_error"] = react_error
        resp.events = [e.to_dict() for e in session.pending_events]
        resp.notes = [n.to_dict() for n in session.notes]
        resp.notes_changed = session.notes_changed
        resp.meta["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        resp.meta["timings_ms"] = timing.end(token)
        resp.meta.setdefault("llm", self.llm.name if self.llm.enabled else "disabled")
        resp.meta["encoder"] = "jina-clip-v2" if self.encoder_ok else "unavailable(keyword-fallback)"
        return resp

    async def _handle_react(self, session: Session, req: ChatRequest, lang: str) -> tuple[ChatResponse | None, str]:
        """The LLM-driven turn. (None, reason) = the agent could not answer (LLM down / protocol broken): the caller falls back to rules."""
        t = time.perf_counter()
        try:
            resp = await run_react(self, session, req, lang)
        except (LLMUnavailable, AgentFailure) as exc:
            log.warning("ReAct agent unavailable (%s); falling back to the rule router", exc)
            return None, str(exc)[:160]
        finally:
            timing.mark("agent_ms", t)
        session.add_turn("user", req.message or "[ảnh]")
        session.add_turn("assistant", resp.reply, turn_shown_lines(resp))
        return resp, ""

    async def _handle_rules(self, session: Session, req: ChatRequest, lang: str) -> ChatResponse:
        t_intent = time.perf_counter()
        intent = self._intent_from_request(req, session, lang)
        if intent.action == "unknown":
            intent = await self._llm_intent(req.message, intent)
        timing.mark("intent_ms", t_intent)
        session.add_turn("user", req.message or f"[{intent.action}]")

        resp = await self._run(session, intent, req)

        session.add_turn("assistant", resp.reply, turn_shown_lines(resp))
        return resp

    async def _run(self, session: Session, intent: Intent, req: ChatRequest) -> ChatResponse:
        if intent.action == "reset":
            session.prefs = Preferences()
            session.candidate_pool, session.pool_key = [], None
            return plain(session, "reset", intent.lang, "Đã xóa các bộ lọc. Bạn muốn tìm gì tiếp theo?" if intent.lang == "vi" else "Filters cleared. What next?")

        action = ACTIONS.get(intent.action)
        if action is None:  # greet / help / unknown: answered with the capability list
            text = HELP_EN if intent.lang == "en" else HELP_VI
            if intent.action == "greet":
                text = ("Xin chào! " if intent.lang == "vi" else "Hello! ") + text
            if intent.action == "unknown":
                text = ("Mình chưa hiểu rõ ý bạn. " if intent.lang == "vi" else "I didn't quite get that. ") + text
            return plain(session, intent.action, intent.lang, text)

        try:
            t_action = time.perf_counter()
            resp = await action(self, session, intent, req)
            timing.mark("handler_ms", t_action)
            return resp
        except Exception:  # noqa: BLE001 - never leak a stack trace into chat
            log.exception("action %s failed", intent.action)
            resp = plain(
                session,
                intent.action,
                intent.lang,
                "Xin lỗi, hệ thống gặp sự cố khi xử lý yêu cầu này. Bạn thử lại hoặc diễn đạt khác nhé." if intent.lang == "vi" else "Sorry, something went wrong. Please try again.",
            )
            resp.warnings.append("internal_error")
            return resp

    # ---- intent resolution ---------------------------------------------------------
    def _intent_from_request(self, req: ChatRequest, session: Session, lang: str) -> Intent:
        act = req.action or {}
        if act.get("type") in {"explain", "compare", "similar", "recommend", "feedback", "forget"}:  # a UI button: no parsing needed
            ids = [int(i) for i in act.get("product_ids") or ([act["product_id"]] if act.get("product_id") else [])]
            intent = Intent(action=act["type"], lang=lang, query=req.message, display_query=req.message)
            if act["type"] == "feedback":
                intent.feedback = "dislike" if act.get("kind") == "dislike" else "like"
            intent.ordinals = tuple(i + 1 for pid in ids for i, p in enumerate(session.last_results) if p.product_id == pid)
            intent.explicit_product_ids = tuple(ids)
            return intent
        return parse_intent(req.message, has_image=req.image is not None, has_results=bool(session.last_results), default_lang=lang)

    async def _llm_intent(self, message: str, fallback: Intent) -> Intent:
        """Ask the LLM only for messages the rules could not classify."""
        if not self.llm.enabled or not message.strip():
            return fallback
        system = (
            "Phân loại ý định của khách mua hàng. Trả về JSON: "
            '{"action": "search|recommend|greet|help|none", "query": "<mô tả sản phẩm cần tìm hoặc rỗng>"}. Không giải thích.'
        )
        try:
            obj = parse_json_object(await self.llm.complete(system, message, temperature=0, max_tokens=80, json_mode=True))
        except LLMUnavailable:
            return fallback
        if not obj or obj.get("action") not in {"search", "recommend", "greet", "help"}:
            return fallback
        fallback.action = obj["action"]
        if obj["action"] == "search" and obj.get("query"):
            fallback.query = fallback.display_query = str(obj["query"])[:200]
        return fallback

    # ---- services the actions share (each one records its time in `meta.timings_ms`) ---
    async def personal(self, history: list[str]) -> PersonalRanking | None:
        """The checkpointed model's ranking for a purchase/like history; None when the recommender is unreachable."""
        t = time.perf_counter()
        result = await self.recommender.recommend(history, k=self.recommender.max_k)
        timing.mark("personalization_ms", t)
        return result

    async def timed_thread(self, name: str, fn, *args):
        t = time.perf_counter()
        result = await asyncio.to_thread(fn, *args)
        timing.mark(name, t)
        return result

    async def generate(self, task: str, question: str, ctx: Any, *args, **kwargs) -> Answer:
        captured = SILENT.get()
        if captured is not None:  # running as a ReAct tool: hand the evidence to the agent, it writes the reply itself
            captured.append((task, ctx))
            return Answer(ctx.render(), "tool")
        t = time.perf_counter()
        result = await self.generator.generate(task, question, ctx, *args, **kwargs)
        timing.mark("answer_ms", t)
        return result

    async def query_vectors(self, text: str | None, image: Any | None) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(text vector, image vector) of the query; (None, None) when the encoder is unavailable."""
        if not self.encoder_ok or self.encoder is None:
            return None, None
        tv = iv = None
        t_enc = time.perf_counter()
        try:
            if text:
                tv = (await asyncio.to_thread(self.encoder.encode_query, [text]))[0]
            if image is not None:
                iv = (await asyncio.to_thread(self.encoder.encode_images, [image]))[0]
        except Exception as exc:  # noqa: BLE001
            log.error("encoding failed: %s", exc)
            self.encoder_ok = False
        timing.mark("encode_ms", t_enc)
        return tv, iv
