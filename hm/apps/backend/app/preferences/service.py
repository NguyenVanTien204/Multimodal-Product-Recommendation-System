from __future__ import annotations

import time
import uuid

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..auth.models import User
from ..catalog.models import Product
from .models import PreferenceEvent, TasteNote

KINDS = ("view", "click", "like", "cart", "purchase", "dislike")
WEB_KINDS = ("view", "click", "like", "dislike")  # what the storefront may log itself; cart/orders already feed the model
MAX_LOADED = 300  # newest deliberate events (like/dislike/cart/purchase) sent to the chat service per request
MAX_LOADED_IMPLICIT = 100  # newest passive events (view/click); capped separately so browsing never crowds out a verdict
IMPLICIT_KINDS = ("view", "click")
IMPLICIT_DEDUPE_S = 30 * 60  # reopening the same product within this window is one signal, not several
RETENTION_DAYS = 90
MAX_NOTES = 20


def _newest(db: Session, user: User, kinds: tuple[str, ...], limit: int, negate: bool = False) -> list[tuple[PreferenceEvent, str]]:
    since = time.time() - RETENTION_DAYS * 86400
    kind_filter = PreferenceEvent.kind.not_in(kinds) if negate else PreferenceEvent.kind.in_(kinds)
    return list(
        db.execute(
            select(PreferenceEvent, Product.sku)
            .join(Product, Product.id == PreferenceEvent.product_id)
            .where(PreferenceEvent.user_id == user.id, PreferenceEvent.ts >= since, kind_filter)
            .order_by(PreferenceEvent.ts.desc())
            .limit(limit)
        ).all()
    )


def load_events(db: Session, user: User, limit: int = MAX_LOADED) -> list[dict]:
    """The user's newest events as chat-service payloads (sku-keyed), oldest first."""
    rows = _newest(db, user, IMPLICIT_KINDS, limit, negate=True) + _newest(db, user, IMPLICIT_KINDS, MAX_LOADED_IMPLICIT)
    rows.sort(key=lambda r: r[0].ts)
    return [{"sku": sku, "kind": e.kind, "ts": e.ts, "event_id": e.event_id, "source": e.source} for e, sku in rows]


def record_event(db: Session, user: User, product_id: int, kind: str, source: str = "web") -> tuple[str, bool]:
    """Store one web event. Returns (event_id, created). A repeated view/click inside the dedupe window is not stored again."""
    now = time.time()
    if kind in IMPLICIT_KINDS:
        recent = db.scalar(
            select(PreferenceEvent)
            .where(
                PreferenceEvent.user_id == user.id,
                PreferenceEvent.product_id == product_id,
                PreferenceEvent.kind == kind,
                PreferenceEvent.ts >= now - IMPLICIT_DEDUPE_S,
            )
            .order_by(PreferenceEvent.ts.desc())
        )
        if recent is not None:
            return recent.event_id, False
    event_id = uuid.uuid4().hex
    db.add(PreferenceEvent(user_id=user.id, product_id=product_id, event_id=event_id, kind=kind, ts=now, source=source))
    db.commit()
    return event_id, True


def delete_event(db: Session, user: User, event_id: str) -> bool:
    """Undo a single event (the 'Hoàn tác' of a like/hide). Other events about the same product stay."""
    removed = db.execute(delete(PreferenceEvent).where(PreferenceEvent.user_id == user.id, PreferenceEvent.event_id == event_id)).rowcount
    db.commit()
    return bool(removed)


def persist_events(db: Session, user: User, events: list[dict]) -> int:
    """Store events returned by the chat service (sku-keyed). Unknown SKUs and already-stored ids are skipped."""
    events = [e for e in events if e.get("kind") in KINDS and e.get("sku")]
    if not events:
        return 0
    product_by_sku = {sku: pid for pid, sku in db.execute(select(Product.id, Product.sku).where(Product.sku.in_({e["sku"] for e in events}))).all()}
    known = set(db.scalars(select(PreferenceEvent.event_id).where(PreferenceEvent.user_id == user.id, PreferenceEvent.event_id.in_([e["event_id"] for e in events if e.get("event_id")]))))
    added = 0
    for e in events:
        pid = product_by_sku.get(e["sku"])
        event_id = e.get("event_id") or uuid.uuid4().hex
        if pid is None or event_id in known:
            continue
        known.add(event_id)
        db.add(PreferenceEvent(user_id=user.id, product_id=pid, event_id=event_id, kind=e["kind"], ts=float(e.get("ts") or time.time()), source=str(e.get("source") or "chat")[:16]))
        added += 1
    db.commit()
    return added


def explicit_state(db: Session, user: User) -> dict[int, str]:
    """product_id -> latest explicit verdict ('like' | 'dislike'); the newest explicit event wins."""
    rows = db.execute(
        select(PreferenceEvent.product_id, PreferenceEvent.kind)
        .where(PreferenceEvent.user_id == user.id, PreferenceEvent.kind.in_(("like", "dislike")))
        .order_by(PreferenceEvent.ts.asc(), PreferenceEvent.id.asc())
    ).all()
    return {pid: kind for pid, kind in rows}


def forget(db: Session, user: User, product_id: int | None = None) -> int:
    stmt = delete(PreferenceEvent).where(PreferenceEvent.user_id == user.id)
    if product_id is not None:
        stmt = stmt.where(PreferenceEvent.product_id == product_id)
    removed = db.execute(stmt).rowcount or 0
    if product_id is None:  # "forget everything" also clears what the assistant learned about the person
        db.execute(delete(TasteNote).where(TasteNote.user_id == user.id))
    db.commit()
    return removed


# ---- taste notes (free-text facts the chat agent learned about the user) ---------------------------------------------
def load_notes(db: Session, user: User) -> list[dict]:
    rows = db.scalars(select(TasteNote).where(TasteNote.user_id == user.id).order_by(TasteNote.ts.asc())).all()
    return [{"note_id": n.note_id, "text": n.text, "kind": n.kind, "ts": n.ts} for n in rows]


def replace_notes(db: Session, user: User, notes: list[dict]) -> int:
    """The chat service returns the complete list after a turn that changed it: store exactly that (newest MAX_NOTES)."""
    clean = []
    seen: set[str] = set()
    for n in notes:
        text = " ".join(str(n.get("text", "")).split())[:200]
        note_id = str(n.get("note_id") or uuid.uuid4().hex[:12])[:32]
        if len(text) < 3 or note_id in seen:
            continue
        seen.add(note_id)
        clean.append(TasteNote(user_id=user.id, note_id=note_id, text=text, kind=str(n.get("kind") or "other")[:16], ts=float(n.get("ts") or time.time())))
    db.execute(delete(TasteNote).where(TasteNote.user_id == user.id))
    db.add_all(clean[-MAX_NOTES:])
    db.commit()
    return len(clean[-MAX_NOTES:])


def delete_note(db: Session, user: User, note_id: str) -> bool:
    removed = db.execute(delete(TasteNote).where(TasteNote.user_id == user.id, TasteNote.note_id == note_id)).rowcount
    db.commit()
    return bool(removed)
