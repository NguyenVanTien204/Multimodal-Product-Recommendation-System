"""The small extractors behind `parse_intent` (agent/intent/entities.py) and the action routing (parser._route)."""
from __future__ import annotations

import pytest

from datn.agent.intent import fold, parse_intent
from datn.agent.intent.entities import find_product_terms, parse_colour, parse_ordinals, parse_rating, strip_spans


@pytest.mark.parametrize(
    "message,lang,expected",
    [
        ("áo thun màu đen", "vi", "black"),
        ("red dress", "en", "red"),
        ("váy xanh navy", "vi", "navy blue"),  # the longest colour phrase wins over plain "xanh"
        ("tôi đỏ mặt", "vi", None),  # "đỏ" alone is also an everyday word: needs "màu" next to it in Vietnamese
        ("áo màu đỏ", "vi", "red"),
        ("áo thun", "vi", None),
    ],
)
def test_parse_colour(message, lang, expected):
    assert parse_colour(fold(message), lang) == expected


def test_parse_rating():
    assert parse_rating(fold("đánh giá cao")) == (4.0, None)
    value, span = parse_rating(fold("áo 4.5 sao trở lên"))
    assert value == 4.5 and span is not None
    assert parse_rating(fold("áo thun")) == (None, None)
    assert parse_rating(fold("9 sao")) == (None, None)  # out of the 1-5 range


def test_parse_ordinals_and_last():
    assert parse_ordinals(fold("so sánh 1 và 3")) == ([1, 3], False)
    assert parse_ordinals(fold("tại sao sản phẩm #2")) == ([2], False)
    assert parse_ordinals(fold("thích cái cuối cùng")) == ([], True)


def test_find_product_terms_translates_and_flags_nouns():
    terms, has_noun = find_product_terms(fold("áo khoác nam"))
    assert "jacket" in terms and "men's" in terms and has_noun
    assert find_product_terms(fold("rẻ hơn")) == ([], False)


def test_strip_spans_cuts_by_folded_positions():
    text = "Áo thun dưới 500k đen"
    folded = fold(text)
    start = folded.index("duoi")
    assert strip_spans(text, [(start, start + len("duoi 500k"))]).split() == ["Áo", "thun", "đen"]


@pytest.mark.parametrize(
    "message,has_results,action",
    [
        ("xin chào", False, "greet"),
        ("áo thun trắng dưới 300k", False, "search"),
        ("rẻ hơn", True, "refine"),
        ("rẻ hơn", False, "search"),  # nothing on screen to refine -> falls through to a plain search
        ("không thích sản phẩm 2", True, "feedback"),
        ("không thích màu đỏ", True, "refine"),  # no result referenced: a catalogue preference, not feedback
        ("so sánh 1 và 2", True, "compare"),
        ("gợi ý cho tôi", False, "recommend"),
    ],
)
def test_route(message, has_results, action):
    assert parse_intent(message, has_results=has_results).action == action


def test_query_keeps_user_words_and_adds_english_gloss():
    intent = parse_intent("tìm cho tôi áo khoác nam màu đen dưới 500k")
    assert intent.display_query == "áo khoác nam"
    assert "jacket" in intent.query and "black" in intent.query and "500" not in intent.query
