"""Truncation of a conversation: where it starts, and what refuses it.

Editing a message (and, on the same primitive, regenerating an answer or
taking an exchange back) removes a user row and everything after it from the
two stores. This module decides, from the table and the thread, where that
removal is anchored and when it must be refused instead -- always by
identity, never by position:

* **the summarized zone** (``last_compaction_marker_row_id``): a row above
  the row that carries the conversation's last compaction marker is part of
  the summarized history -- the thread only holds its summary -- and the
  conversation cannot go back before a summary. The rule reads the table
  alone: a question that never reached the thread (its turn was stopped
  while the model loaded) sits below the marker and stays editable, even
  though it is absent from the thread;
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

from src.agents.runner import COMPACTION_EVENT, ThreadQuestion
from src.core.exceptions import StateConflictException
from src.domains.conversations.regenerate import HISTORY_UNCLEAR, TURN_IN_PROGRESS

# The named message is gone, is no user row of the conversation, or was
# removed by a truncation that finished at this gesture's entry.
NOTHING_TO_EDIT = "nothing_to_edit"
# The named message is above the conversation's last compaction marker: the
# thread only holds its summary, and the conversation cannot go back before
# a summary.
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


def edit_conflict(reason: str, message: Optional[str] = None) -> StateConflictException:
    """The refusal of an edit: a 409 carrying ``reason``, with ``message`` in
    place of the reason's usual line when given."""
    return StateConflictException(
        message or EDIT_REFUSAL_MESSAGES[reason], status_code=409, detail={"reason": reason}
    )


def last_compaction_marker_row_id(rows: Sequence) -> Optional[int]:
    """The id of the conversation's row carrying the last compaction marker
    (a ``compaction`` event in an answer's trace: an automatic separator, a
    ``/compact`` run, or a marker a take-back moved there), or None when no
    row does. ``rows`` are the conversation's messages in insertion order."""
    marker_row_id = None
    for row in rows:
        if row.sender == "user":
            continue
        if any(event.get("t") == COMPACTION_EVENT for event in (row.trace or [])):
            marker_row_id = row.id
    return marker_row_id


def in_summarized_zone(rows: Sequence, target_row_id: int) -> bool:
    """Whether the user row ``target_row_id`` sits above the row carrying the
    conversation's last compaction marker -- the position rule of the
    ``summarized_zone`` refusal, read from the table alone."""
    marker_row_id = last_compaction_marker_row_id(rows)
    return marker_row_id is not None and target_row_id < marker_row_id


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
