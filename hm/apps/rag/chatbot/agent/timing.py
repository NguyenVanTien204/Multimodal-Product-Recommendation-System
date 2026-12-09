"""Per-request stage timings (milliseconds), surfaced as `meta.timings_ms` so slow stages are visible in production."""
from __future__ import annotations

import time
from contextvars import ContextVar, Token

_TIMINGS: ContextVar["dict[str, float] | None"] = ContextVar("rag_timings", default=None)


def begin() -> Token:
    return _TIMINGS.set({})


def end(token: Token) -> dict[str, int]:
    timings = _TIMINGS.get() or {}
    _TIMINGS.reset(token)
    return {name: round(ms) for name, ms in timings.items()}


def mark(name: str, t0: float) -> None:
    """Add the time since `t0` (a `time.perf_counter()` value) to stage `name`."""
    timings = _TIMINGS.get()
    if timings is not None:
        timings[name] = timings.get(name, 0.0) + (time.perf_counter() - t0) * 1000
