"""What a scenario step does, by name (`"do"`). The registry is extensible: a
gesture (regenerate, stop, compact, ...) is one function with the same signature,
added with the scenarios that use it.

An action drives the session and returns the recorded `Turn` its checks read.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from .session_api import Session, SessionError
from .turn import Turn

LOCK_POLL_INTERVAL_S = 0.1
LOCK_POLL_LIMIT_S = 10.0  # S6 fails beyond 5 s; polling stops here and records "still busy"


def _wait_for_lock(session: Session, clock: Callable[[], float], sleep) -> dict[str, Any]:
    start = clock()
    while True:
        if not session.generation_busy():
            return {"lock_release_s": clock() - start, "lock_released": True}
        if clock() - start >= LOCK_POLL_LIMIT_S:
            return {"lock_release_s": clock() - start, "lock_released": False}
        sleep(LOCK_POLL_INTERVAL_S)


def ask(
    session: Session,
    conversation: Any,
    step: Any,
    question: str,
    *,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    first_load: bool,
) -> Turn:
    """Send the question as a new turn, record every line, wait for the
    generation lock to be released, then read the conversation's rows back."""
    payload = {**step.payload, "question": question, "client_turn_id": str(uuid.uuid4())}
    start = clock()
    lines = [(clock() - start, line) for line in session.query(conversation, payload)]
    measures = {"first_load": first_load, **_wait_for_lock(session, clock, sleep)}
    rows = session.fetch_messages(conversation)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise SessionError("fetch_messages did not return a list of rows")
    return Turn.from_lines(payload, lines, persisted=rows, measures=measures)


ACTIONS: dict[str, Callable[..., Turn]] = {"ask": ask}
