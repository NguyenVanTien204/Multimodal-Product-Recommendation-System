"""ReAct shopping agent: an LLM-driven loop over the shop's retrieval/ranking tools, with persistent taste notes."""
from .loop import AgentFailure, run_react, shown_lines, turn_shown_lines

__all__ = ["AgentFailure", "run_react", "shown_lines", "turn_shown_lines"]
