"""Truncation of a conversation: where it starts, and what refuses it.

Editing a message (and, on the same primitive, regenerating an answer or
taking an exchange back) removes a user row and everything after it from the
two stores. This module decides, from the table and the thread, where that
removal is anchored and when it must be refused instead -- always by
identity, never by position:

* **the summarized zone** (``summarized_zone_boundary_row_id``): a row above
  the conversation's summarized-zone boundary is part of the summarized
  history -- the thread only holds its summary -- and the conversation
  cannot go back before a summary. The boundary is read from the last
  compaction marker (a ``compaction`` event in a row's trace), from the
  table alone: the marker's ``kept_from`` names the first user message the
  compaction KEPT (``src.agents.runner.COMPACTION_KEPT_FROM``), and the
  boundary is that row -- it stays editable, regenerable and retractable,
  and so does every row after it, slipped-in rows of the same turn
  included; the message of the turn the compaction fired in is at or after
  it, since the cutoff never absorbs the current question. A marker whose
  ``kept_from`` resolves to nothing reads conservatively -- rows the thread
  may still hold can be refused, but a row whose question the summary
  absorbed is NEVER allowed. Three markers read that way: one stored by
  1.4.x and a ``/compact`` separator carry no ``kept_from`` at all, and
  bound the zone at their own row (the ``/compact`` separator sits under
  the last answer and deliberately freezes everything above it, the kept
  last exchange included: only an automatic compaction leaves its own
  message editable); a marker a truncation moved -- every moved copy,
  those included -- bounds the zone at the deletion point it remembers
  (``removed_from``): the marker row alone would unfreeze an absorbed
  question that survived after it without an answer row. The rule
  never reads the thread: a question that never reached it (its turn was
  stopped while the model loaded) sits below the boundary and stays
  editable, even though it is absent from the thread;
* **the thread anchor** (``locate_at``): the edited row's own question when
  it reached the thread, else the first later question that did (the rows
  between them never entered the thread, there is nothing of them to
  remove), else nothing at all -- the thread is left untouched and the table
  alone is truncated. A row without a turn name (stored before 1.4.0), or a
  later row without one when the anchor must be read from the later rows, is
  refused ``history_unclear``: nothing ties it to the thread safely.

The refusal reasons ride ``refused`` on the stream's ``error`` event, or
``detail.reason`` of the endpoint's 409; the English line is the wire's, the
interface translates the reason.
"""

from __future__ import annotations

from typing import Optional, Sequence

from src.agents.runner import (
    COMPACTION_EVENT,
    COMPACTION_KEPT_FROM,
    COMPACTION_REMOVED_FROM,
    ThreadQuestion,
)
from src.core.exceptions import StateConflictException
from src.domains.conversations.regenerate import HISTORY_UNCLEAR, TURN_IN_PROGRESS

# The named message is gone, is no user row of the conversation, or was
# removed by a truncation that finished at this gesture's entry.
NOTHING_TO_EDIT = "nothing_to_edit"
# The named message is above the conversation's summarized-zone boundary
# (``summarized_zone_boundary_row_id``): the thread only holds its summary,
# and the conversation cannot go back before a summary.
SUMMARIZED_ZONE = "summarized_zone"

# The red line of each refusal (English: the interface translates the reason).
EDIT_REFUSAL_MESSAGES = {
    NOTHING_TO_EDIT: "There is no message to edit here; nothing was changed.",
    SUMMARIZED_ZONE: (
        "This message is in the summarized part of the conversation; the conversation "
        "cannot go back before a summary, and nothing was changed."
    ),
    TURN_IN_PROGRESS: (
        "An answer is still being written in this conversation; nothing was changed."
    ),
    HISTORY_UNCLEAR: (
        "This older message cannot be matched with the conversation's history, so it "
        "cannot be edited; nothing was changed."
    ),
}


# The ``nothing_to_edit`` line of an edit refused right after a repair
# deleted the stale rows a half-done truncation left: "nothing was changed"
# would be false there.
NOTHING_TO_EDIT_AFTER_REPAIR_MESSAGE = (
    "This message is no longer there: an interrupted edit or regenerate was finished "
    "first; nothing else was changed."
)

# The ``summarized_zone`` line of a gesture refused right after such a
# repair, for the same reason.
SUMMARIZED_ZONE_AFTER_REPAIR_MESSAGE = (
    "This message is in the summarized part of the conversation; an interrupted "
    "edit or regenerate was finished first, and nothing else was changed."
)

# The ``summarized_zone`` line of a gesture refused right after such a
# repair, for the same reason.
SUMMARIZED_ZONE_AFTER_REPAIR_MESSAGE = (
    "This message is in the summarized part of the conversation; an interrupted "
    "edit was finished first, and nothing else was changed."
)


def edit_conflict(reason: str, message: Optional[str] = None) -> StateConflictException:
    """The refusal of an edit: a 409 carrying ``reason``, with ``message`` in
    place of the reason's usual line when given."""
    return StateConflictException(
        message or EDIT_REFUSAL_MESSAGES[reason], status_code=409, detail={"reason": reason}
    )


def summarized_zone_boundary_row_id(rows: Sequence) -> Optional[int]:
    """The id of the first row of ``rows`` (the conversation's messages in
    insertion order) that is NOT in the summarized zone, or ``None`` when no
    row carries a compaction marker (no zone at all).

    The last compaction marker decides -- the last ``compaction`` event, in
    trace order, of the last answer whose trace holds one: an automatic
    separator, a ``/compact`` run, or a marker a truncation moved there (a
    moved marker is appended after the events its new row already carried,
    so the latest compaction's event always reads last). When that event's
    ``kept_from`` names a user row still in ``rows``, the boundary is that
    row: the first user message the compaction kept, everything before it
    absorbed. When it resolves to nothing (a 1.4.x marker or a ``/compact``
    separator, which never carry one; a marker whose named row a truncation
    deleted), the boundary is where the last truncation that moved the
    marker started, which every moved copy remembers (``removed_from``: an
    absorbed question that never got an answer row can survive AFTER the
    marker's new row, so the marker row alone would unfreeze it) -- and the
    marker row itself for a marker that never moved. Both fallbacks are conservative: they may
    refuse rows the thread still holds, never allow a row whose question a
    summary absorbed. A moved marker with no answer left to carry it is
    parked on the last remaining row whatever its sender
    (``_move_compaction_markers``), so the scan reads every row's trace."""
    marker_row_id = None
    marker_event = None
    for row in rows:
        for event in row.trace or []:
            if event.get("t") == COMPACTION_EVENT:
                marker_row_id, marker_event = row.id, event
    if marker_row_id is None:
        return None
    kept_from = marker_event.get(COMPACTION_KEPT_FROM)
    if kept_from is not None:
        for row in rows:
            if row.sender == "user" and row.client_turn_id == kept_from:
                return row.id
    removed_from = marker_event.get(COMPACTION_REMOVED_FROM)
    if removed_from is not None:
        return removed_from
    return marker_row_id


def in_summarized_zone(rows: Sequence, target_row_id: int) -> bool:
    """Whether the row ``target_row_id`` sits above the conversation's
    summarized-zone boundary (``summarized_zone_boundary_row_id``) -- the
    position rule of the ``summarized_zone`` refusal, shared by the edit,
    the regenerate and the take-back, read from the table alone."""
    boundary_row_id = summarized_zone_boundary_row_id(rows)
    return boundary_row_id is not None and target_row_id < boundary_row_id


def locate_at(
    thread: Sequence[ThreadQuestion],
    target_turn_id: Optional[str],
    later_turn_ids: Sequence[Optional[str]],
) -> Optional[str]:
    """The id of the thread question a truncation at the target removes from
    (that question and everything after it leave the thread), or None when
    nothing of the target or of the rows after it ever reached the thread
    (the table alone is truncated).

    ``target_turn_id`` is the edited row's turn name; ``later_turn_ids`` the
    turn names of the conversation's user rows after it, in insertion order.
    Refused ``history_unclear`` (``edit_conflict``): a target without a turn
    name (pre-1.4.0), or -- when the target is not in the thread and the
    anchor must be read from the later rows -- a later row without one.
    """
    if target_turn_id is None:
        raise edit_conflict(HISTORY_UNCLEAR)
    thread_ids = [question.id for question in thread]
    if target_turn_id in thread_ids:
        return target_turn_id
    if any(turn_id is None for turn_id in later_turn_ids):
        raise edit_conflict(HISTORY_UNCLEAR)
    later = set(later_turn_ids)
    for thread_id in thread_ids:
        if thread_id in later:
            return thread_id
    return None
