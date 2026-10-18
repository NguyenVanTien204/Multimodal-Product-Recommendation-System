"""Switch that lets the ReAct agent reuse the existing actions as *tools*.

An action normally ends by asking the LLM to write the reply (`ChatAgent.generate`). Inside the ReAct loop the agent
itself writes the final reply, so the tool must stop at the evidence: while this context variable holds a list,
`ChatAgent.generate` appends `(task, EvidenceContext)` to it and returns the rendered evidence instead of calling the LLM.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Any

SILENT: ContextVar[list[tuple[str, Any]] | None] = ContextVar("datn_silent_generate", default=None)
