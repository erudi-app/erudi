"""The approval cards of a conversation: answer, settle, close at start (#902).

A turn whose step asks pauses (``src.agents.permission_middleware``): its
answer row is written with ``APPROVAL_PENDING_MESSAGE`` and the
``approval_request`` event in its trace, and the step's calls wait in
``tool_approvals``. Everything that ends the wait goes through here:

* the card's answer (``answer``): the pending rows flip to ``approved`` or
  ``refused`` -- with the "this conversation" or "always" rule written in the
  same transaction -- and the turn resumes (the conversation service streams
  it);
* a gesture that writes to the thread while the card waits (``settle``):
  Stop, a model or mode change, a compaction, a new message -- the rows flip
  to ``refused``, the paused step is closed in the thread with one error
  result per call and the interrupted answer, and the answer row says so;
  a take-back, a regenerate or an edit flips them to ``superseded``, and its
  own truncation removes the step;
* the next start (``close_interrupted_at_start``): a card that waited when
  Erudi was closed is ``interrupted``, closed the same way. Read from the
  table, never from the graph's state, which no longer sees an interrupt
  whose node was renamed by a newer version.

Each flip is ``UPDATE ... WHERE status = 'pending'``: of two answers, or an
answer and a settle, one wins and the other finds nothing to do.
"""

from __future__ import annotations

from typing import Optional

from fastapi.concurrency import run_in_threadpool

from src.agents.runner import INTERRUPTED_ANSWER_MESSAGE, AgentRunner
from src.core.exceptions import StateConflictException
from src.core.logging import logger
from src.domains.permissions.repository import PermissionRepository
from src.entities.Message import Message
from src.entities.ToolApproval import (
    APPROVAL_APPROVED,
    APPROVAL_INTERRUPTED,
    APPROVAL_PENDING,
    APPROVAL_REFUSED,
    APPROVAL_SUPERSEDED,
)

# The content of a paused turn's answer row while its card waits (never
# shown: the interface shows the card). Replaced by the answer when the turn
# resumes, by ``INTERRUPTED_ANSWER_MESSAGE`` when the card is settled. ASCII.
APPROVAL_PENDING_MESSAGE = "[Waiting for the user's approval.]"

# The stream and trace events of a card.
APPROVAL_REQUEST_EVENT = "approval_request"
APPROVAL_DECISION_EVENT = "approval_decision"

# Why a 409 refuses an answer to a card that no longer waits.
APPROVAL_NOT_PENDING = "approval_not_pending"

# The gestures that settle a card, and what the model reads in place of the
# results of its asked calls. ASCII, addressed to the model.
CAUSE_STOP = "stop"
CAUSE_MODEL_CHANGE = "model_change"
CAUSE_MODE_CHANGE = "mode_change"
CAUSE_COMPACTION = "compaction"
CAUSE_NEW_MESSAGE = "new_message"
CAUSE_QUIT = "quit"
CAUSE_SUPERSEDED = "superseded"
# A resumed step whose tools the conversation no longer offers (its web
# search was switched off while the card waited): never a user's refusal.
CAUSE_UNAVAILABLE = "unavailable"
SETTLE_RESULTS = {
    CAUSE_STOP: "Refused by the user: the user stopped the request.",
    CAUSE_MODEL_CHANGE: "Refused: the model was changed while this request waited.",
    CAUSE_MODE_CHANGE: "Refused: the permission mode was changed while this request waited.",
    CAUSE_COMPACTION: "Refused: the conversation was compacted while this request waited.",
    CAUSE_NEW_MESSAGE: "Refused: a new message was sent while this request waited.",
    CAUSE_QUIT: "[Request interrupted: Erudi was closed while this request waited.]",
    CAUSE_UNAVAILABLE: "Not run: this tool is no longer offered in this conversation.",
}

# The answer to a card, as the route takes it: the row status, and the rule
# it writes (``scope``).
DECISIONS = {
    "allow_once": (APPROVAL_APPROVED, "once"),
    "allow_conversation": (APPROVAL_APPROVED, "conversation"),
    "allow_always": (APPROVAL_APPROVED, "always"),
    "refuse": (APPROVAL_REFUSED, None),
}


def not_pending_conflict() -> StateConflictException:
    return StateConflictException(
        "This request was already answered.",
        status_code=409,
        detail={"reason": APPROVAL_NOT_PENDING},
    )


def decision_event(
    approval_id: str,
    decision: str,
    by: str,
    scope: Optional[str] = None,
    reason: Optional[str] = None,
) -> dict:
    """The ``approval_decision`` event: ``allowed``, ``refused`` or
    ``interrupted``, who decided, the rule it wrote and the user's reason."""
    return {
        "t": APPROVAL_DECISION_EVENT,
        "approval_id": approval_id,
        "decision": decision,
        "by": by,
        "scope": scope,
        "reason": reason,
    }


def pending_approval_of(db, conversation_id: int) -> Optional[dict]:
    """The card waiting in a conversation, from its pending rows: its id,
    its answer row, the mode in effect and the asked calls (what the
    ``approval_request`` event carried)."""
    from src.agents.permissions import call_kind, effective_mode, explanation

    repo = PermissionRepository(db)
    rows = repo.pending(conversation_id)
    if not rows:
        return None
    first = rows[0]
    calls = [
        {
            "tool_call_id": row.tool_call_id,
            "tool": row.tool_name,
            "tool_key": row.tool_key,
            "kind": call_kind(row.tool_name),
            "args": dict(row.args or {}),
            "explanation": explanation(row.tool_name, row.args or {}, row.effects),
        }
        for row in rows
        if row.approval_id == first.approval_id
    ]
    return {
        "approval_id": first.approval_id,
        "assistant_message_id": first.assistant_message_id,
        "mode": effective_mode(repo.conversation_mode(conversation_id), repo.global_mode()),
        "calls": calls,
    }


def _flip(db, conversation_id, status, by, approval_id=None, reason=None) -> list:
    return PermissionRepository(db).flip_pending(
        conversation_id, status, by, approval_id=approval_id, reason=reason
    )


def answer(db, conversation_id: int, approval_id: str, decision: str, reason: Optional[str]):
    """Flip the card's pending rows for its answer and write the rule it
    asks for, in one transaction (committed here). Returns what was
    flipped; raises the 409 when nothing waited.

    The rule ("In this conversation", "Always allow") is written only for a
    key that can hold one: a row exists only for a tool the turn offered
    (the permission step records nothing else), and its key must be a valid
    rule key (``is_tool_key``); a key that is not gets the one-time answer
    alone, never a 400 after the flip. A card that installs a skill is allowed
    once, whatever the answer."""
    from src.agents.permissions import always_asks, is_tool_key

    status, scope = DECISIONS[decision]
    reason = (reason or "").strip() or None if status == APPROVAL_REFUSED else None
    repo = PermissionRepository(db)
    try:
        flipped = repo.flip_pending(
            conversation_id, status, "user", approval_id=approval_id, reason=reason
        )
        if not flipped:
            db.rollback()
            raise not_pending_conflict()
        # Every key a shell command's card asked under (``rule_keys``), else the
        # row's own.
        keys = {key for row in flipped for key in (row.rule_keys or (row.tool_key,))}
        if scope is not None and any(map(always_asks, keys)):
            scope = "once"  # such a card is only ever allowed once
        if scope in ("conversation", "always"):
            for key in sorted(key for key in keys if is_tool_key(key)):
                repo.set_rule(conversation_id if scope == "conversation" else None, key, "allow")
        db.commit()
    except Exception:
        db.rollback()
        raise
    logger.info(
        f"Approval answered: conversation={conversation_id}, approval_id={approval_id}, "
        f"decision={decision}, calls={len(flipped)}, reason={'yes' if reason else 'no'}"
    )
    return flipped, decision_event(
        approval_id,
        "allowed" if status == APPROVAL_APPROVED else "refused",
        "user",
        scope=scope,
        reason=reason,
    )


def _mark_answer(db, answer_id: Optional[int], event: dict) -> None:
    """The paused answer row once its card is settled: the interrupted line
    in place of the pending one, and the decision in its trace."""
    if answer_id is None:
        return
    row = db.get(Message, answer_id)
    if row is None:
        return
    content = (row.content or "").replace(APPROVAL_PENDING_MESSAGE, "").rstrip()
    row.content = (
        f"{content}\n\n{INTERRUPTED_ANSWER_MESSAGE}" if content else INTERRUPTED_ANSWER_MESSAGE
    )
    row.trace = [*(row.trace or []), event]


def close_lost(db, conversation_id: int, approval_id: str) -> None:
    """Close a waiting card whose paused step is no longer in the thread
    (nothing left to resume): its rows ``interrupted``, its answer row
    marked, committed."""
    try:
        flipped = _flip(db, conversation_id, APPROVAL_INTERRUPTED, CAUSE_SUPERSEDED, approval_id)
        event = decision_event(approval_id, "interrupted", CAUSE_SUPERSEDED)
        for answer_id in {row.assistant_message_id for row in flipped}:
            _mark_answer(db, answer_id, event)
        db.commit()
    except Exception:
        db.rollback()
        raise


def mark_if_settled(db, conversation_id: int, approval_id: str, answer_id: int) -> bool:
    """The paused turn wrote its answer row (pending line) after a gesture
    settled its card: the settle found no row to mark then, so the row is
    marked here, from the card's rows. Returns whether it was; committed."""
    rows = PermissionRepository(db).approval_rows(conversation_id, approval_id)
    if not rows or any(row.status == APPROVAL_PENDING for row in rows):
        return False
    settled = next((r for r in rows if r.decided_by not in (None, "rule", "user")), None)
    if settled is None:
        return False
    try:
        row = db.get(Message, answer_id)
        if row is None or APPROVAL_PENDING_MESSAGE not in (row.content or ""):
            return False
        _mark_answer(
            db,
            answer_id,
            decision_event(
                approval_id,
                "interrupted" if settled.status == APPROVAL_INTERRUPTED else "refused",
                settled.decided_by,
            ),
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    return True


def mark_answer_interrupted(db, answer_id: int, event: dict) -> bool:
    """Mark a paused answer row interrupted (its pending line replaced, the
    event appended) when it still holds the pending line; committed.
    Returns whether it did."""
    try:
        row = db.get(Message, answer_id)
        if row is None or APPROVAL_PENDING_MESSAGE not in (row.content or ""):
            db.rollback()
            return False
        _mark_answer(db, answer_id, event)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise


def has_pending(db, conversation_id: int, approval_id: Optional[str] = None) -> bool:
    """Whether a card waits in the conversation (``approval_id`` when given)."""
    return any(
        approval_id is None or row.approval_id == approval_id
        for row in PermissionRepository(db).pending(conversation_id)
    )


def needs_settle(db, conversation_id: int) -> bool:
    """Whether a new message may find something to settle, read cheaply
    before any thread read: a card waits, or the conversation's last row is
    the answer of a card (a resume that never ended may have left its step
    open). Every other send skips the settle."""
    return PermissionRepository(db).may_hold_open_step(conversation_id)


async def settle(
    db,
    runner: AgentRunner,
    conversation_id: int,
    cause: str,
    *,
    approval_id: Optional[str] = None,
) -> Optional[str]:
    """End the wait of the conversation's card (of ``approval_id`` when
    given) for ``cause``; returns the settled card's id, or None when none
    waited. ``superseded`` only flips the rows (the gesture's truncation
    removes the step); every other cause also closes the paused step in the
    thread and marks the answer row. The rows stay locked until the closure
    is written: a failed write rolls the flip back, and the card still
    waits. A new message also closes a step left open with no card (a
    resume that never ran), so the thread never holds unanswered calls
    before a question."""
    status = APPROVAL_SUPERSEDED if cause == CAUSE_SUPERSEDED else APPROVAL_REFUSED
    if cause == CAUSE_QUIT:
        status = APPROVAL_INTERRUPTED
    try:
        flipped = await run_in_threadpool(
            _flip, db, conversation_id, status, cause, approval_id, None
        )
        if not flipped:
            # Nothing was written: the caller's session keeps its own work.
            if cause == CAUSE_NEW_MESSAGE and runner.checkpointer is not None:
                await runner.aclose_paused_turn(
                    str(conversation_id),
                    frozenset(),
                    SETTLE_RESULTS[CAUSE_NEW_MESSAGE],
                    INTERRUPTED_ANSWER_MESSAGE,
                )
            return None
        settled_id = flipped[0].approval_id
        if status != APPROVAL_SUPERSEDED and runner.checkpointer is not None:
            await runner.aclose_paused_turn(
                str(conversation_id),
                frozenset(row.tool_call_id for row in flipped),
                SETTLE_RESULTS[cause],
                INTERRUPTED_ANSWER_MESSAGE,
            )
        if status != APPROVAL_SUPERSEDED:
            event = decision_event(
                settled_id,
                "interrupted" if status == APPROVAL_INTERRUPTED else "refused",
                cause,
            )
            answer_ids = {row.assistant_message_id for row in flipped}
            await run_in_threadpool(
                lambda: [_mark_answer(db, answer_id, event) for answer_id in answer_ids]
            )
        await run_in_threadpool(db.commit)
    except Exception:
        await run_in_threadpool(db.rollback)
        raise
    logger.info(
        f"Approval settled: conversation={conversation_id}, approval_id={settled_id}, "
        f"cause={cause}, calls={len(flipped)}"
    )
    return settled_id


async def close_interrupted_at_start(checkpointer, session_factory=None) -> int:
    """Close every card that waited when Erudi was closed (the lifespan,
    before the routes serve): ``interrupted``, the step closed in the thread
    and the answer row marked. Returns how many conversations were closed.
    A conversation whose closure fails keeps its card for the next start,
    with one ERROR."""
    from src.domains.permissions.store import _default_session_factory

    db = (session_factory or _default_session_factory())()
    closed = 0
    try:
        conversations = sorted(PermissionRepository(db).conversations_pending())
        db.rollback()
        runner = AgentRunner(checkpointer)
        for conversation_id in conversations:
            try:
                if await settle(db, runner, conversation_id, CAUSE_QUIT):
                    closed += 1
            except Exception:
                logger.exception(
                    f"Could not close the approval card left waiting in conversation "
                    f"{conversation_id}; it is closed at the next start"
                )
    finally:
        db.close()
    if closed:
        logger.info(f"Approval cards left waiting at the last quit closed: {closed}")
    return closed
