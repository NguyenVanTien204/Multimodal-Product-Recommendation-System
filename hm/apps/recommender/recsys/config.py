"""Constants and plain data types of the H&M pipeline."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass


_EPOCH = dt.date(1970, 1, 1)

SOURCES = ["tower", "recent", "repeat", "new", "content", "popular", "cold"]
FEATURES_V2 = [
    "tower_z", "tower_logrank", "log_pop_all", "log_pop_recent", "recent_share", "content_anchor", "content_mean",
    "from_tower", "from_recent", "from_repeat", "from_new", "from_content", "from_popular",
    "is_cold", "repeat_count", "age_days", "seen_before", "type_aff", "dept_aff", "colour_aff", "same_type_last",
    "log_price_ratio", "from_cold", "launch_prior",
]


@dataclass(frozen=True)
class HMConfig:
    maxlen: int = 30
    tower_k: int = 500
    recent_k: int = 200
    repeat_k: int = 100
    new_k: int = 100
    content_k: int = 200
    popular_k: int = 100
    cold_k: int = 100
    prior_days: int = 56
    prior_topk: int = 10
    new_days: int = 28


@dataclass(frozen=True)
class Recommendation:
    item_id: str
    score: float


@dataclass(frozen=True)
class RecommendResult:
    recommendations: list[Recommendation]
    source: str


def date_to_day(value: dt.date) -> int:
    return (value - _EPOCH).days
