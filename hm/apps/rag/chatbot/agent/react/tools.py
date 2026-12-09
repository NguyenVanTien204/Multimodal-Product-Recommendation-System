"""The tools of the ReAct agent. Each one wraps an existing action (search, recommend, similar, explain, compare) or
edits the shopper's memory; none of them writes prose for the shopper: they return an OBSERVATION for the agent to read."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from ...generation.context import EvidenceContext
from shared import schema as S
from ..actions import compare, explain, recommend, search, similar
from ...intent import Intent
from ...memory.notes import NOTE_KINDS, add_note, remove_note
from ..silent import SILENT
from ..targets import payloads
from ..types import ChatRequest, ChatResponse

from ...memory.session import Session, ShownProduct

if TYPE_CHECKING:
    from ..orchestrator import ChatAgent

log = logging.getLogger(__name__)

MAX_OBSERVATION_CHARS = 7000
_AUDIENCE_ALIASES = {
    "women": "women", "woman": "women", "female": "women", "nu": "women", "nữ": "women", "ladies": "women",
    "men": "men", "man": "men", "male": "men", "nam": "men",
    "divided": "divided", "teen": "divided", "teens": "divided", "youth": "divided", "giới trẻ": "divided",
    "kids": "kids", "kid": "kids", "children": "kids", "child": "kids", "trẻ em": "kids", "tre em": "kids",
    "baby": "baby", "babies": "baby", "em bé": "baby", "em be": "baby",
}


@dataclass
class ToolCtx:
    """Everything a tool may touch during one chat turn, plus what the turn has produced so far."""

    agent: "ChatAgent"
    session: "Session"
    req: ChatRequest
    lang: str = "vi"
    display: ChatResponse | None = None  # the last tool result that carries products: what the shopper will see
    display_ctx: EvidenceContext | None = None  # evidence behind `display` (the [P#]/[R#.#] vocabulary of the final reply)
    used: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Tool:
    name: str
    signature: str
    description: str
    run: Callable[[ToolCtx, dict[str, Any]], Awaitable[str]]


# ---- argument helpers ------------------------------------------------------------
def _num(v: Any) -> float | None:
    try:
        return float(v) if v not in (None, "", False) else None
    except (TypeError, ValueError):
        return None


def _strs(v: Any) -> tuple[str, ...]:
    if isinstance(v, str):
        v = [v]
    return tuple(str(x).strip() for x in (v or []) if str(x).strip())


def _ints(v: Any) -> list[int]:
    if isinstance(v, (int, float, str)):
        v = [v]
    out: list[int] = []
    for x in v or []:
        try:
            out.append(int(str(x).lstrip("#P").strip()))
        except ValueError:
            continue
    return out


def _audiences(v: Any) -> tuple[str, ...]:
    out = []
    for a in _strs(v):
        key = _AUDIENCE_ALIASES.get(a.lower())
        if key and key not in out:
            out.append(key)
    return tuple(out)


def _resolve_products(tc: ToolCtx, args: dict[str, Any]) -> tuple[list[int], str | None]:
    """Product ids the agent refers to: ordinals of the list on screen (`products`) and/or explicit `product_ids`."""
    shown = tc.session.last_results
    ids: list[int] = []
    for n in _ints(args.get("products")):
        if not 1 <= n <= len(shown):
            have = f"đang hiển thị {len(shown)} sản phẩm" if shown else "chưa hiển thị sản phẩm nào"
            return [], f"Số thứ tự {n} không có trong danh sách ({have}). Hỏi lại khách hoặc tìm kiếm trước."
        ids.append(shown[n - 1].product_id)
    ids += _ints(args.get("product_ids"))
    ids = list(dict.fromkeys(ids))
    return ids, (
        None
        if ids
        else f"Chưa chỉ rõ sản phẩm nào (tham số nhận được: {sorted(args) or 'không có'}). Truyền \"args\": {{\"products\": [số thứ tự]}} hoặc {{\"product_ids\": [id]}}."
    )


def _quiet(tc: ToolCtx, *, keep_image: bool = False) -> ChatRequest:
    """The request an action sees: the shopper's sentence is already understood by the agent, so the action must not re-read it."""
    return replace(tc.req, message="", action=None, image=tc.req.image if keep_image else None)


async def _run_action(tc: ToolCtx, fn: Callable[..., Awaitable[ChatResponse]], intent: Intent, req: ChatRequest) -> str:
    """Run an existing action with LLM answer-writing switched off and turn its result into an observation."""
    captured: list[tuple[str, EvidenceContext]] = []
    token = SILENT.set(captured)
    try:
        resp = await fn(tc.agent, tc.session, intent, req)
    finally:
        SILENT.reset(token)
    if not resp.products:
        return resp.reply or "Không có kết quả."
    ctx = captured[-1][1] if captured else None
    tc.display, tc.display_ctx = resp, ctx
    lines = [f"KẾT QUẢ: {len(resp.products)} sản phẩm (đang hiển thị cho khách, mã [P#] theo đúng thứ tự dưới đây)"]
    if resp.filter_chips:
        lines.append("Bộ lọc đang áp dụng: " + ", ".join(resp.filter_chips))
    if ctx is not None:
        lines.append(ctx.render())
    for i, p in enumerate(resp.products, start=1):
        if p.reasons:
            lines.append(f"[P{i}] lý do hệ thống xếp hạng: " + "; ".join(p.reasons[:3]))
    meta = resp.meta or {}
    if meta.get("cold_start"):
        lines.append("Lưu ý: khách chưa có lịch sử nên đây là xếp hạng phổ biến, chưa cá nhân hóa.")
    return "\n".join(lines)


# ---- tools ------------------------------------------------------------------------
_SEARCH_FILTER_ARGS = ("min_price", "max_price", "min_rating", "colours", "colors", "audiences", "exclude_shown")


async def search_products(tc: ToolCtx, args: dict[str, Any]) -> str:
    query = str(next((args[k] for k in ("query", "q", "search_query", "keywords") if args.get(k)), "")).strip()
    use_image = bool(args.get("use_image")) and tc.req.image is not None
    note = ""
    if not query and not use_image:
        # "show me others" / "cheaper": the agent may change only the filters and keep searching for the same thing.
        # But with NO arguments at all nothing says what it wants, so do not silently repeat the previous search.
        changes_filters = any(args.get(k) not in (None, "", [], False) for k in _SEARCH_FILTER_ARGS)
        query = (tc.session.prefs.query or "").strip() if changes_filters else ""
        if not query:
            return (
                "Thiếu query: mô tả sản phẩm cần tìm (hoặc dùng use_image=true khi khách gửi ảnh). "
                f"Tham số nhận được: {sorted(args) or 'không có'}. Đặt tham số trong \"args\": {{\"query\": \"...\"}}."
            )
        note = f"(Không có query: dùng lại truy vấn hiện tại “{query}”.)\n"
    intent = Intent(
        action="search",
        lang=tc.lang,
        query=query,
        display_query=query,
        min_price=_num(args.get("min_price")),
        max_price=_num(args.get("max_price")),
        min_rating=_num(args.get("min_rating")),
        colors=_strs(args.get("colours") or args.get("colors")),
        audiences=_audiences(args.get("audiences")),
        exclude_shown=bool(args.get("exclude_shown")),
    )
    return note + await _run_action(tc, search, intent, _quiet(tc, keep_image=use_image))


async def recommend_for_me(tc: ToolCtx, args: dict[str, Any]) -> str:
    intent = Intent(
        action="recommend",
        lang=tc.lang,
        min_price=_num(args.get("min_price")),
        max_price=_num(args.get("max_price")),
        colors=_strs(args.get("colours") or args.get("colors")),
        audiences=_audiences(args.get("audiences")),
    )
    return await _run_action(tc, recommend, intent, _quiet(tc))


async def find_similar(tc: ToolCtx, args: dict[str, Any]) -> str:
    ids, err = _resolve_products(tc, args)
    if err:
        return err
    intent = Intent(action="similar", lang=tc.lang, explicit_product_ids=tuple(ids))
    return await _run_action(tc, similar, intent, _quiet(tc))


async def get_product_info(tc: ToolCtx, args: dict[str, Any]) -> str:
    ids, err = _resolve_products(tc, args)
    if err:
        return err
    question = str(args.get("question") or "").strip()
    intent = Intent(action="explain", lang=tc.lang, explicit_product_ids=tuple(ids[:1]))
    req = replace(_quiet(tc), message=question)  # the question only steers which reviews are retrieved
    return await _run_action(tc, explain, intent, req)


async def compare_products(tc: ToolCtx, args: dict[str, Any]) -> str:
    ids, err = _resolve_products(tc, args)
    if err:
        return err
    if len(ids) < 2:
        return "Cần ít nhất 2 sản phẩm để so sánh."
    intent = Intent(action="compare", lang=tc.lang, explicit_product_ids=tuple(ids[:4]))
    return await _run_action(tc, compare, intent, _quiet(tc))


async def save_feedback(tc: ToolCtx, args: dict[str, Any]) -> str:
    kind = "dislike" if str(args.get("kind", "like")).lower().startswith("dis") else "like"
    ids, err = _resolve_products(tc, args)
    if err:
        return err
    shown = {p.product_id: p for p in tc.session.last_results}
    targets = await payloads(tc.agent.searcher, [shown.get(i) or ShownProduct(i, {}) for i in ids])
    if not targets:
        return "Không tìm thấy sản phẩm để ghi nhận."
    for t in targets:
        tc.session.record(str(t.payload.get(S.P_ITEM_ID, "")), kind)
    names = ", ".join(f"“{str(t.payload.get(S.P_TITLE, ''))[:40]}”" for t in targets[:3])
    if kind == "dislike":
        return f"Đã ghi nhận khách KHÔNG thích {names}: sẽ không gợi ý lại và hạ ưu tiên món giống nó ở các lần tìm sau. Muốn danh sách mới, gọi lại search_products."
    return f"Đã ghi nhận khách THÍCH {names}: sẽ ưu tiên món gần gu này khi gợi ý."


async def remember(tc: ToolCtx, args: dict[str, Any]) -> str:
    note = add_note(tc.session.notes, str(args.get("text") or ""), str(args.get("kind") or "other"))
    if note is None:
        return "Bỏ qua: ghi chú trống hoặc đã có ghi chú tương tự."
    tc.session.notes_changed = True
    return f"Đã ghi nhớ (id {note.note_id}): {note.text}"


async def forget_note(tc: ToolCtx, args: dict[str, Any]) -> str:
    removed = remove_note(tc.session.notes, str(args.get("note_id") or ""))
    if removed is None:
        return "Không tìm thấy ghi chú với id đó."
    tc.session.notes_changed = True
    return f"Đã xóa ghi chú: {removed.text}"


TOOLS: list[Tool] = [
    Tool(
        "search_products",
        "query, min_price?, max_price?, colours?, audiences?, min_rating?, exclude_shown?, use_image?",
        "Tìm sản phẩm trong catalog (tìm theo nghĩa văn bản/ảnh rồi tự xếp hạng lại theo gu cá nhân của khách). "
        "query: mô tả ngắn bằng tiếng Anh kèm từ khóa gốc, vd \"white linen shirt, áo sơ mi lanh trắng\". Giá bằng VND (số). "
        "colours: tên màu tiếng Anh (red, black, dark blue…). audiences: women|men|divided (teen)|kids|baby. "
        "exclude_shown=true để lấy món KHÁC các món đã xem. use_image=true để tìm theo ảnh khách gửi. "
        "Kết quả trở thành danh sách đang hiển thị cho khách.",
        search_products,
    ),
    Tool(
        "recommend_for_me",
        "audiences?, min_price?, max_price?, colours?",
        "Gợi ý cá nhân hóa bằng mô hình (dựa trên lịch sử mua và món đã thích; bỏ món đã loại). Dùng khi khách nhờ "
        "\"gợi ý cho tôi\", \"có gì hot\" hoặc chưa nêu loại sản phẩm cụ thể.",
        recommend_for_me,
    ),
    Tool(
        "find_similar",
        "products?, product_ids?",
        "Tìm sản phẩm giống (nội dung/hình ảnh) với các món đang hiển thị (products=[số thứ tự]) hoặc theo id. Kết quả thành danh sách hiển thị.",
        find_similar,
    ),
    Tool(
        "get_product_info",
        "products | product_ids, question?",
        "Lấy chi tiết một sản phẩm: thông tin đầy đủ, nhận xét người mua và lý do hệ thống xếp hạng. Dùng khi khách hỏi vì sao/chất lượng/chi tiết của một món.",
        get_product_info,
    ),
    Tool(
        "compare_products",
        "products | product_ids (2-4)",
        "So sánh 2–4 sản phẩm: giá, đặc điểm, điểm đánh giá, ưu và nhược theo nhận xét.",
        compare_products,
    ),
    Tool(
        "save_feedback",
        "kind (like|dislike), products | product_ids",
        "Ghi nhận khách thích/không thích sản phẩm (ảnh hưởng gợi ý sau này).",
        save_feedback,
    ),
    Tool(
        "remember",
        f"text, kind ({'|'.join(NOTE_KINDS)})",
        "Lưu một ghi chú ngắn (≤160 ký tự) về sở thích bền vững của khách để nhớ ở các lượt/phiên sau, vd \"Thích phong cách tối giản, màu trung tính\".",
        remember,
    ),
    Tool("forget_note", "note_id", "Xóa một ghi chú sở thích đã nhớ (khi khách đổi ý hoặc yêu cầu quên).", forget_note),
]
TOOL_BY_NAME = {t.name: t for t in TOOLS}


async def run_tool(tc: ToolCtx, name: str, args: Any) -> str:
    """Run one tool; never raises (a failing tool becomes an observation the agent can react to)."""
    tool = TOOL_BY_NAME.get(name)
    if tool is None:
        return f"Công cụ '{name}' không tồn tại. Các công cụ hợp lệ: {', '.join(TOOL_BY_NAME)}."
    if not isinstance(args, dict):
        args = {}
    tc.used.append(name)
    try:
        text = await tool.run(tc, args)
    except Exception:  # noqa: BLE001
        log.exception("tool %s failed", name)
        return f"Công cụ {name} gặp lỗi nội bộ. Thử cách khác hoặc báo khách thông tin chưa lấy được."
    return text if len(text) <= MAX_OBSERVATION_CHARS else text[:MAX_OBSERVATION_CHARS] + "\n…(rút gọn)"
