"""The ReAct loop: the LLM reads the whole conversation + memory, then alternates Thought -> Action (tools) -> Observation
until it can give a grounded final answer. Rules decide nothing here; the only hard guarantees are the ones enforced
in code: the step budget, the grounding check of the final reply, and the tools themselves (which wrap the real
retrieval / ranking / review pipeline)."""
from __future__ import annotations

import asyncio
import copy
import logging
import re
from typing import TYPE_CHECKING, Any

from ...generation.answer import template_search
from ...generation.context import EvidenceContext, check_grounding, extract_citations, format_vnd
from ...generation.llm import LLMUnavailable, parse_json_object
from shared import schema as S
from ..answering import suggestions as default_suggestions
from ...memory.personalization import profile_of
from ...memory.session import Session
from ..types import ChatRequest, ChatResponse
from .prompts import render_context, system_prompt
from .tools import TOOLS, ToolCtx, run_tool

if TYPE_CHECKING:
    from ..orchestrator import ChatAgent

log = logging.getLogger(__name__)

MAX_STEPS = 5  # LLM calls per chat turn (tool steps + the final answer)
MAX_ACTIONS_PER_STEP = 3
MAX_CORRECTIONS = 2  # rewrites requested when the final reply fails the grounding check
HISTORY_MESSAGES = 16
_TAG_STRIP = re.compile(r"\s*\[(?:P\d+|R\d+\.\d+)(?:\s*,\s*(?:P\d+|R\d+\.\d+))*\]")


class AgentFailure(RuntimeError):
    """The loop could not produce an answer (LLM unreachable / not following the protocol)."""


def _title(payload: dict[str, Any], limit: int = 70) -> str:
    t = str(payload.get(S.P_TITLE, "") or "")
    return t if len(t) <= limit else t[: limit - 1].rstrip() + "…"


def shown_lines(session: Session) -> list[str]:
    """One line per product on screen, numbered like the UI list ("#1 ..."): the agent's handle for ordinal references."""
    out = []
    for i, p in enumerate(session.last_results, start=1):
        pl = p.payload
        bits = [f"#{i} [id={p.product_id}] {_title(pl)}", format_vnd(pl.get(S.P_PRICE))]
        if pl.get(S.P_COLOUR):
            bits.append(str(pl[S.P_COLOUR]))
        out.append(" — ".join(bits))
    return out


def turn_shown_lines(resp: ChatResponse) -> list[str]:
    return [f"#{i} {_title(p.payload)} — {format_vnd(p.payload.get(S.P_PRICE))}" for i, p in enumerate(resp.products, start=1)]


async def _known_items(agent: "ChatAgent", session: Session, req: ChatRequest) -> tuple[list[str], list[str], list[str]]:
    """(liked/engaged, disliked, recently bought) as short labels with ids, resolved from the SKUs the memory holds."""
    profile = profile_of(session, req)
    liked, disliked, bought = profile.positives(6), profile.negatives(6), req.history_skus[-4:]
    skus = list(dict.fromkeys([*liked, *disliked, *bought]))
    if not skus:
        return [], [], []
    found = await asyncio.to_thread(agent.searcher.products_by_sku, skus)

    def label(sku: str) -> str | None:
        hit = found.get(sku)
        return f"{_title(hit.payload, 55)} [id={hit.product_id}]" if hit is not None else None

    return (
        [x for x in map(label, liked) if x],
        [x for x in map(label, disliked) if x],
        [x for x in map(label, bought) if x],
    )


async def build_messages(agent: "ChatAgent", session: Session, req: ChatRequest) -> list[dict[str, str]]:
    liked, disliked, bought = await _known_items(agent, session, req)
    context = render_context(
        notes=[f"{n.note_id}: {n.text}" for n in session.notes],
        liked=liked,
        disliked=disliked,
        bought=bought,
        standing=session.prefs.summary(),
        shown=shown_lines(session),
        has_image=req.image is not None,
        k=req.k,
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt(TOOLS, MAX_STEPS) + "\n\n" + context}]
    for turn in session.turns[-HISTORY_MESSAGES:]:
        content = turn["content"]
        if turn.get("shown"):
            content += "\n[Sản phẩm đã hiển thị cùng câu trả lời này: " + " | ".join(turn["shown"]) + "]"
        if messages[-1]["role"] == turn["role"]:  # keep user/assistant strictly alternating
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": turn["role"], "content": content})
    text = req.message or "[Khách gửi một ảnh, không kèm chữ]"
    if req.image is not None and req.message:
        text += "\n[Khách có đính kèm một ảnh]"
    if messages[-1]["role"] == "user":
        messages[-1]["content"] += "\n" + text
    else:
        messages.append({"role": "user", "content": text})
    return messages


def _grounding_context(tc: ToolCtx) -> EvidenceContext:
    """The vocabulary the final reply may use: the evidence of the list shown this turn, else the list already on screen."""
    if tc.display_ctx is not None:
        ctx = copy.copy(tc.display_ctx)
    else:
        ctx = EvidenceContext.build([(p.product_id, p.payload) for p in tc.session.last_results])
    f = tc.session.prefs.filters
    ctx.user_thresholds = [*ctx.user_thresholds, *[v for v in (f.min_price, f.max_price) if v]]
    return ctx


_SPLIT = re.compile(r"[\n.!?;]+\s")
_BASE = re.compile(r"[^\w ]+", re.UNICODE)


def _base_name(title: str) -> str:
    """The distinctive part of an H&M title ("Whitney tee – Light Beige" -> "whitney tee")."""
    head = re.split(r"\s[–—-]\s", title, maxsplit=1)[0]
    return " ".join(_BASE.sub(" ", head).casefold().split())


def alignment_issues(reply: str, ctx: EvidenceContext) -> list[str]:
    """Citations that point at a different product than the one the sentence names ("Nissi tee … [P5]" when Nissi is P3).

    Deliberately conservative: only sentences that mention at least one shown product by name are judged, and a cited
    product that the sentence does not name is flagged only then."""
    names = {f.tag: _base_name(f.title) for f in ctx.products}
    names = {tag: n for tag, n in names.items() if len(n) >= 4}
    issues: list[str] = []
    for sentence in _SPLIT.split(reply):
        folded = " ".join(_BASE.sub(" ", sentence).casefold().split())
        mentioned = {tag for tag, n in names.items() if n in folded}
        if not mentioned:
            continue
        for tag in extract_citations(sentence):
            product_tag = "P" + tag[1:].split(".")[0]  # R3.1 belongs to P3
            if product_tag in names and product_tag not in mentioned:
                named = ", ".join(sorted(f"{names[t]} = [{t}]" for t in mentioned))
                issues.append(f"mã [{tag}] không khớp tên sản phẩm trong câu (câu nói về {named})")
    return list(dict.fromkeys(issues))


def _final_parts(obj: dict[str, Any]) -> tuple[str, list[str]] | None:
    final = obj.get("final")
    if final is None and "reply" in obj:
        final = obj
    if isinstance(final, str):
        return final.strip(), []
    if isinstance(final, dict) and str(final.get("reply", "")).strip():
        sugg = final.get("suggestions") or []
        return str(final["reply"]).strip(), [str(s).strip()[:80] for s in sugg if str(s).strip()][:4]
    return None


_ARG_CONTAINERS = ("args", "arguments", "parameters", "params", "input", "action_input")
_NOT_ARGS = {"tool", "name", "function", "thought", "action"}


def _tool_call(a: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """One action as (tool, args). The model sometimes writes the arguments next to the tool name instead of inside
    "args" ({"tool": "search_products", "query": "..."}): accept both, or the arguments are silently lost."""
    name = a.get("tool") or a.get("name") or a.get("function") or a.get("action")
    if not name:
        return None
    for key in _ARG_CONTAINERS:
        if isinstance(a.get(key), dict) and a[key]:
            return str(name), a[key]
    return str(name), {k: v for k, v in a.items() if k not in _NOT_ARGS and k not in _ARG_CONTAINERS}


def _actions(obj: dict[str, Any]) -> list[tuple[str, Any]]:
    raw = obj.get("actions")
    if raw is None and obj.get("action"):
        raw = [obj if isinstance(obj.get("action"), str) else obj["action"]]
    out: list[tuple[str, Any]] = []
    for a in raw if isinstance(raw, list) else []:
        call = _tool_call(a) if isinstance(a, dict) else None
        if call:
            out.append(call)
    return out[:MAX_ACTIONS_PER_STEP]


def _safe_fallback(tc: ToolCtx, lang: str) -> str:
    """Deterministic reply when the agent cannot produce a verified one: the evidence list if there is one."""
    if tc.display_ctx is not None and tc.display_ctx.products:
        prefs = tc.session.prefs
        return template_search(tc.display_ctx, prefs.display_query or "sản phẩm", prefs.summary()["filter_chips"], False, lang)
    return (
        "Xin lỗi, mình chưa thể trả lời chắc chắn lúc này. Bạn mô tả lại điều bạn cần giúp mình nhé."
        if lang == "vi"
        else "Sorry, I can't answer that reliably right now. Could you rephrase?"
    )


def finalize(tc: ToolCtx, reply: str, suggestions: list[str], steps: list[dict[str, Any]], warnings: list[str]) -> ChatResponse:
    s, d = tc.session, tc.display
    meta: dict[str, Any] = {**(d.meta if d else {}), "agent": "react", "steps": steps, "tools": list(tc.used), "answer_source": "llm"}
    return ChatResponse(
        session_id=s.session_id,
        reply=reply,
        action=d.action if d else "chat",
        lang=tc.lang,
        products=d.products if d else [],
        filters=s.prefs.filters.to_dict(),
        filter_chips=s.prefs.summary()["filter_chips"],
        suggestions=suggestions or default_suggestions(s, tc.lang),
        citations=sorted(extract_citations(reply)),
        meta=meta,
        warnings=warnings,
    )


async def run_react(agent: "ChatAgent", session: Session, req: ChatRequest, lang: str) -> ChatResponse:
    """One chat turn as a ReAct episode. Raises `LLMUnavailable`/`AgentFailure` when no answer could be produced at all."""
    tc = ToolCtx(agent=agent, session=session, req=req, lang=lang)
    messages = await build_messages(agent, session, req)
    steps: list[dict[str, Any]] = []
    warnings: list[str] = []
    bad_format = corrections = 0

    for step in range(1, MAX_STEPS + 1):
        if step == MAX_STEPS:
            messages.append({"role": "user", "content": "Đã hết lượt dùng công cụ. Hãy trả lời khách NGAY bằng đối tượng \"final\", dựa trên những gì đã có."})
        raw = await agent.llm.chat(messages, temperature=0.2, max_tokens=1400, json_mode=True)
        obj = parse_json_object(raw)
        if obj is None:
            bad_format += 1
            if bad_format > 2:
                raise AgentFailure("the model did not follow the JSON protocol")
            messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": "Sai định dạng. Chỉ xuất MỘT đối tượng JSON theo giao thức (có \"actions\" hoặc \"final\")."}]
            continue

        thought = str(obj.get("thought", ""))[:300]
        final = _final_parts(obj)
        if final is not None:
            reply, suggestions = final
            grounding_ctx = _grounding_context(tc)
            issues = check_grounding(reply, grounding_ctx) + alignment_issues(reply, grounding_ctx)
            if tc.display is not None and not extract_citations(reply):
                issues.append("thiếu trích dẫn [P#]/[R#.#] cho các sản phẩm vừa tìm được")
            if not issues:
                steps.append({"thought": thought, "final": True})
                return finalize(tc, reply, suggestions, steps, warnings)
            warnings.append("Câu trả lời vi phạm grounding: " + "; ".join(issues))
            corrections += 1
            if corrections > MAX_CORRECTIONS or step == MAX_STEPS:
                steps.append({"thought": thought, "final": True, "ungrounded": True})
                safe = _safe_fallback(tc, lang)
                resp = finalize(tc, safe, [], steps, warnings)
                resp.meta["answer_source"] = "template"
                return resp
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "LƯU Ý: bản trả lời trước sai vì: " + "; ".join(issues) + ". Viết lại \"final\", chỉ dùng dữ liệu đã có (mã [P#] của OBSERVATION gần nhất)."},
            ]
            continue

        actions = _actions(obj)
        if not actions:
            bad_format += 1
            if bad_format > 2:
                raise AgentFailure("the model produced neither actions nor a final answer")
            messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": "Thiếu \"actions\" hoặc \"final\". Hãy xuất lại đúng giao thức."}]
            continue

        observations, previews = [], []
        for name, args in actions:
            if not args:
                log.warning("tool %s called with empty args; raw model output: %s", name, raw[:700])
            result = await run_tool(tc, name, args)
            observations.append(f"OBSERVATION của {name}:\n{result}")
            previews.append({"tool": name, "args": args if isinstance(args, dict) else {}, "result": result[:240]})
        steps.append({"thought": thought, "tools": [n for n, _ in actions], "calls": previews})
        remaining = MAX_STEPS - step
        hint = f"\n\n(Còn {remaining} bước. Nếu đủ thông tin hãy trả lời bằng \"final\".)" if remaining else ""
        messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": "\n\n".join(observations) + hint}]

    raise AgentFailure("step budget exhausted without a final answer")  # unreachable in practice: the last step demands a final
