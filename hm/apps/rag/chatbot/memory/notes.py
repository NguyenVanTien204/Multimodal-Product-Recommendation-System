"""Taste notes: short free-text facts about the shopper that the LLM extracts from the conversation
("thích phong cách tối giản", "ngân sách thường dưới 500k", "không mặc đồ bó") and re-reads on every later turn.

They complement the typed like/dislike events of `preferences.py`: events are about *products*, notes are about the
*person* (style, colours, budget, occasions, things they avoid). Pure data + small helpers, no I/O; the shop DB stores
them for signed-in users (the chat service just returns the full list after each turn that changed it).
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

MAX_NOTES = 20
MAX_NOTE_CHARS = 160
NOTE_KINDS = ("style", "colour", "budget", "fit", "occasion", "avoid", "other")


@dataclass(frozen=True)
class TasteNote:
    text: str
    kind: str = "other"
    ts: float = field(default_factory=time.time)
    note_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict[str, Any]:
        return {"note_id": self.note_id, "text": self.text, "kind": self.kind, "ts": self.ts}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TasteNote":
        kind = str(d.get("kind") or "other")
        return cls(
            text=str(d.get("text", ""))[:MAX_NOTE_CHARS],
            kind=kind if kind in NOTE_KINDS else "other",
            ts=float(d.get("ts") or time.time()),
            note_id=str(d.get("note_id") or uuid.uuid4().hex[:12]),
        )


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def add_note(notes: list[TasteNote], text: str, kind: str = "other") -> TasteNote | None:
    """Append a note unless it is empty or a near-duplicate. The oldest note is dropped when the list is full."""
    text = " ".join(str(text).split())[:MAX_NOTE_CHARS]
    if len(text) < 3:
        return None
    key = _norm(text)
    for n in notes:
        existing = _norm(n.text)
        if existing == key or key in existing or existing in key:
            return None
    note = TasteNote(text=text, kind=kind if kind in NOTE_KINDS else "other")
    notes.append(note)
    del notes[:-MAX_NOTES]
    return note


def remove_note(notes: list[TasteNote], note_id: str) -> TasteNote | None:
    for i, n in enumerate(notes):
        if n.note_id == note_id:
            return notes.pop(i)
    return None


def notes_from_dicts(items: Iterable[Mapping[str, Any]]) -> list[TasteNote]:
    out = [TasteNote.from_dict(d) for d in items if str(d.get("text", "")).strip()]
    out.sort(key=lambda n: n.ts)
    return out[-MAX_NOTES:]
