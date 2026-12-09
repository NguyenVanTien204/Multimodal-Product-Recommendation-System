"""The ReAct agent: conversation continuity, tools, taste notes, grounding, and the rule-router fallback.

The LLM is scripted (one JSON object per call), so these tests pin down the *machinery* around the model: what it is
shown, how tool calls are executed, and what is enforced in code. Retrieval/ranking use the fakes of test_preferences."""
from __future__ import annotations

import json

import pytest
from chatbot.memory.notes import TasteNote
from chatbot.agent.orchestrator import ChatAgent, ChatRequest
from chatbot.generation.llm import LLMUnavailable

from .test_preferences import FakeRecommender, FakeReviews, FakeSearcher


class ScriptedLLM:
    name = "scripted"
    enabled = True

    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls: list[list[dict]] = []

    def status(self):
        return {"state": "ok"}

    async def chat(self, messages, **kw):
        self.calls.append([dict(m) for m in messages])
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step if isinstance(step, str) else json.dumps(step, ensure_ascii=False)

    async def complete(self, system, user, **kw):
        raise LLMUnavailable("scripted llm only answers chat()")


def act(*calls, thought="..."):
    return {"thought": thought, "actions": [{"tool": n, "args": a} for n, a in calls]}


def final(reply, suggestions=()):
    return {"thought": "done", "final": {"reply": reply, "suggestions": list(suggestions)}}


def make_agent(llm):
    searcher, rec = FakeSearcher(), FakeRecommender()
    agent = ChatAgent(searcher, None, FakeReviews(), rec, llm)
    agent.fake_searcher, agent.fake_rec = searcher, rec
    return agent


def ids(resp):
    return [p.product_id for p in resp.products]


async def test_follow_up_sees_the_whole_conversation_and_the_list_on_screen():
    llm = ScriptedLLM(
        act(("search_products", {"query": "t-shirt"})),
        final("Mình tìm được vài mẫu áo thun [P1] [P2].", ["Rẻ hơn"]),
        act(("find_similar", {"products": [2]})),
        final("Đây là các món giống mẫu số 2 [P1] [P2]."),
    )
    agent = make_agent(llm)
    first = await agent.handle(ChatRequest(message="áo thun", k=5))
    assert ids(first) == [1, 2, 3, 4, 5] and first.meta["agent"] == "react" and first.meta["tools"] == ["search_products"]
    assert first.suggestions == ["Rẻ hơn"] and first.citations == ["P1", "P2"]

    second = await agent.handle(ChatRequest(message="cho mình xem cái giống số 2", session_id=first.session_id, k=5))
    assert second.action == "similar" and ids(second) == [3, 4]
    assert agent.fake_searcher.similar_calls[-1] == [2]  # "#2" was resolved to product id 2 by the tool, not guessed

    # turn 2's first LLM call saw: the previous exchange, the products shown with it, and the numbered list on screen
    seen = llm.calls[2]
    system, history = seen[0]["content"], seen[1:]
    assert "#2 [id=2] Item 2" in system
    assert [m["role"] for m in history] == ["user", "assistant", "user"]
    assert "áo thun" in history[0]["content"] and "Mình tìm được" in history[1]["content"]
    assert "Sản phẩm đã hiển thị" in history[1]["content"] and "Item 1" in history[1]["content"]
    assert history[2]["content"].endswith("cho mình xem cái giống số 2")


async def test_taste_notes_are_saved_returned_and_read_back_next_turn():
    llm = ScriptedLLM(
        act(("remember", {"text": "Thích phong cách tối giản, màu trung tính", "kind": "style"}), ("search_products", {"query": "minimal top"})),
        final("Mình ưu tiên kiểu tối giản cho bạn [P1]."),
        final("Chào bạn!"),
    )
    agent = make_agent(llm)
    first = await agent.handle(ChatRequest(message="mình thích đồ tối giản, tìm áo giúp", k=5))
    assert first.notes_changed and [n["text"] for n in first.notes] == ["Thích phong cách tối giản, màu trung tính"]
    assert first.notes[0]["kind"] == "style"

    second = await agent.handle(ChatRequest(message="chào", session_id=first.session_id))
    assert not second.notes_changed and len(second.notes) == 1
    assert "Thích phong cách tối giản" in llm.calls[2][0]["content"]
    assert second.products == [] and second.action == "chat"  # no tool needed for small talk


async def test_durable_notes_from_the_shop_replace_the_session_copy():
    llm = ScriptedLLM(final("Xin chào!"))
    agent = make_agent(llm)
    notes = [TasteNote(text="Ngân sách thường dưới 500k", kind="budget", note_id="abc123")]
    resp = await agent.handle(ChatRequest(message="hi", notes=notes))
    assert "abc123: Ngân sách thường dưới 500k" in llm.calls[0][0]["content"]
    assert [n["note_id"] for n in resp.notes] == ["abc123"] and not resp.notes_changed


async def test_forget_note_tool_removes_it():
    llm = ScriptedLLM(act(("forget_note", {"note_id": "abc123"})), final("Đã quên rồi nhé."))
    agent = make_agent(llm)
    resp = await agent.handle(ChatRequest(message="quên chuyện ngân sách đi", notes=[TasteNote(text="Ngân sách dưới 500k", note_id="abc123")]))
    assert resp.notes == [] and resp.notes_changed


async def test_save_feedback_tool_records_the_event_and_the_next_search_excludes_it():
    llm = ScriptedLLM(
        act(("search_products", {"query": "t-shirt"})),
        final("Đây là danh sách [P1]."),
        act(("save_feedback", {"kind": "dislike", "products": [2]}), ("search_products", {"query": "t-shirt"})),
        final("Đã bỏ mẫu số 2 [P1]."),
    )
    agent = make_agent(llm)
    first = await agent.handle(ChatRequest(message="áo thun", k=5))
    resp = await agent.handle(ChatRequest(message="mình không thích cái 2", session_id=first.session_id, k=5))
    assert [(e["sku"], e["kind"]) for e in resp.events] == [("S2", "dislike")]
    assert 2 not in ids(resp) and 3 not in ids(resp)  # the disliked item and its look-alike sink


async def test_out_of_range_reference_is_an_observation_the_agent_can_recover_from():
    llm = ScriptedLLM(
        act(("search_products", {"query": "t-shirt"})),
        final("Đây [P1]."),
        act(("compare_products", {"products": [1, 9]})),
        final("Bạn muốn so sánh hai món nào trong danh sách?"),
    )
    agent = make_agent(llm)
    first = await agent.handle(ChatRequest(message="áo thun", k=5))
    resp = await agent.handle(ChatRequest(message="so sánh 1 và 9", session_id=first.session_id))
    observation = llm.calls[3][-1]["content"]
    assert "Số thứ tự 9 không có trong danh sách" in observation
    assert resp.products == [] and "so sánh" in resp.reply


async def test_ungrounded_final_gets_one_correction_round():
    llm = ScriptedLLM(
        act(("search_products", {"query": "t-shirt"})),
        final("Mẫu này giá 12.345₫ [P1]."),  # a price that is in none of the data
        final("Mẫu đầu tiên đang có sẵn [P1]."),
    )
    agent = make_agent(llm)
    resp = await agent.handle(ChatRequest(message="áo thun", k=5))
    assert resp.reply == "Mẫu đầu tiên đang có sẵn [P1]."
    assert "LƯU Ý" in llm.calls[2][-1]["content"] and "12.345" in llm.calls[2][-1]["content"]
    assert any("grounding" in w for w in resp.warnings) and resp.meta["answer_source"] == "llm"


async def test_repeatedly_ungrounded_final_falls_back_to_the_evidence_template():
    bad = final("Giá chỉ 777.000₫ [P1].")
    agent = make_agent(ScriptedLLM(act(("search_products", {"query": "t-shirt"})), bad, bad, bad))
    resp = await agent.handle(ChatRequest(message="áo thun", k=5))
    assert resp.meta["answer_source"] == "template" and "Item 1" in resp.reply and "777.000₫" not in resp.reply


async def test_missing_citation_after_a_search_is_corrected():
    llm = ScriptedLLM(act(("search_products", {"query": "t-shirt"})), final("Có nhiều mẫu đẹp lắm."), final("Có nhiều mẫu đẹp [P1]."))
    resp = await make_agent(llm).handle(ChatRequest(message="áo thun", k=5))
    assert resp.reply == "Có nhiều mẫu đẹp [P1]." and "thiếu trích dẫn" in llm.calls[2][-1]["content"]


async def test_llm_outage_falls_back_to_the_rule_router():
    agent = make_agent(ScriptedLLM(LLMUnavailable("quota exceeded")))
    resp = await agent.handle(ChatRequest(message="áo thun", k=5))
    assert ids(resp) == [1, 2, 3, 4, 5]
    assert resp.meta["agent"] == "rules_fallback" and "quota exceeded" in resp.meta["agent_error"]


async def test_broken_json_is_retried_then_handled():
    llm = ScriptedLLM("not json at all", final("Chào bạn!"))
    resp = await make_agent(llm).handle(ChatRequest(message="hi"))
    assert resp.reply == "Chào bạn!" and "Sai định dạng" in llm.calls[1][-1]["content"]


async def test_ui_buttons_bypass_the_agent():
    llm = ScriptedLLM()  # any LLM call would raise IndexError
    agent = make_agent(llm)
    resp = await agent.handle(ChatRequest(action={"type": "feedback", "kind": "like", "product_id": 3}))
    assert resp.meta["agent"] == "rules" and llm.calls == []


async def test_rules_mode_never_calls_the_llm():
    llm = ScriptedLLM()
    agent = ChatAgent(FakeSearcher(), None, FakeReviews(), FakeRecommender(), llm, mode="rules")
    resp = await agent.handle(ChatRequest(message="áo thun", k=5))
    assert ids(resp) == [1, 2, 3, 4, 5] and llm.calls == []


async def test_search_without_query_reuses_the_standing_query():
    llm = ScriptedLLM(
        act(("search_products", {"query": "t-shirt"})),
        final("Đây [P1]."),
        act(("search_products", {"exclude_shown": True})),  # "show me others": only the filter changed
        final("Thêm vài mẫu khác [P1]."),
    )
    agent = make_agent(llm)
    first = await agent.handle(ChatRequest(message="áo thun", k=3))
    resp = await agent.handle(ChatRequest(message="cho xem món khác", session_id=first.session_id, k=3))
    assert "dùng lại truy vấn hiện tại" in llm.calls[3][-1]["content"] and "t-shirt" in llm.calls[3][-1]["content"]
    assert ids(resp) == [4, 5, 6] and not set(ids(resp)) & set(ids(first))


@pytest.mark.parametrize("args", [{}, {"query": ""}])
async def test_search_without_query_or_history_is_rejected_as_an_observation(args):
    llm = ScriptedLLM(act(("search_products", args)), final("Bạn muốn tìm gì nhỉ?"))
    resp = await make_agent(llm).handle(ChatRequest(message="tìm giúp mình"))
    assert "Thiếu query" in llm.calls[1][-1]["content"] and resp.products == []


async def test_citation_pointing_at_another_product_is_rejected():
    # P1 = "Item 1", P2 = "Item 2" in the fake catalogue: the sentence names Item 2 but cites [P1]
    llm = ScriptedLLM(
        act(("search_products", {"query": "t-shirt"})),
        final("Mẫu Item 2 rất đẹp [P1]."),
        final("Mẫu Item 2 rất đẹp [P2]."),
    )
    resp = await make_agent(llm).handle(ChatRequest(message="áo thun", k=5))
    assert resp.reply == "Mẫu Item 2 rất đẹp [P2]."
    assert "không khớp tên sản phẩm" in llm.calls[2][-1]["content"]


async def test_arguments_written_next_to_the_tool_name_are_not_lost():
    flat = {"thought": "...", "actions": [{"tool": "search_products", "query": "t-shirt", "max_price": 100003}]}  # no "args" wrapper
    llm = ScriptedLLM(flat, final("Đây là vài mẫu [P1]."))
    resp = await make_agent(llm).handle(ChatRequest(message="áo thun dưới 100k", k=5))
    assert ids(resp) == [1, 2, 3] and resp.meta["steps"][0]["calls"][0]["args"]["max_price"] == 100003


@pytest.mark.parametrize("key", ["arguments", "parameters", "params", "input"])
async def test_other_argument_container_names_are_accepted(key):
    llm = ScriptedLLM({"thought": "...", "actions": [{"tool": "search_products", key: {"query": "t-shirt"}}]}, final("Đây [P1]."))
    assert ids(await make_agent(llm).handle(ChatRequest(message="áo thun", k=5))) == [1, 2, 3, 4, 5]


async def test_empty_search_does_not_silently_repeat_the_previous_query():
    llm = ScriptedLLM(
        act(("search_products", {"query": "t-shirt"})),
        final("Đây [P1]."),
        act(("search_products", {})),  # nothing says what the agent wants this time
        final("Bạn muốn tìm kiểu nào?"),
    )
    agent = make_agent(llm)
    first = await agent.handle(ChatRequest(message="áo thun", k=5))
    resp = await agent.handle(ChatRequest(message="đổi kiểu khác", session_id=first.session_id))
    obs = llm.calls[3][-1]["content"]
    assert "Thiếu query" in obs and "không có" in obs and resp.products == []


async def test_save_feedback_without_products_explains_what_it_received():
    llm = ScriptedLLM(act(("search_products", {"query": "t-shirt"})), final("Đây [P1]."), act(("save_feedback", {"kind": "dislike"})), final("Bạn muốn loại món nào?"))
    agent = make_agent(llm)
    first = await agent.handle(ChatRequest(message="áo thun", k=5))
    await agent.handle(ChatRequest(message="loại cái đó", session_id=first.session_id))
    assert "tham số nhận được: ['kind']" in llm.calls[3][-1]["content"]
