"""Messages slipped into the answer being written (#798): the runner's side.

While an answer is written, the messages the user sends wait in the queue the
renderer mirrors to the backend (``src.domains.conversations.queue``). At
every tool boundary of that answer -- a model call whose state ends with a
tool result -- the compaction middleware's ``abefore_model`` (the one
``before_model`` hook of a turn, run once per model call) takes the messages
sent while this answer is written, in the order they were sent, out of the
queue and into the answer: each one becomes a user row of the conversation
and a ``HumanMessage`` of its own in the thread, named by its ``queue_id``,
exactly as if it had been sent after the tool results. The model call that
follows reads them; the renderer shows each one as a bubble above the answer
(``user_injected``).

This module holds what the runner needs and nothing of the database: the
protocol the conversation service implements (``MidTurnSource``, in
``src.domains.conversations.mid_turn``), the turn's registry of the messages
that slipped in (``TurnSlipped``) and the turn scope its bounds read
(``bounds_a_turn``).

The turn scope
--------------
During the turn, a slipped message is NOT a turn boundary: the turn's own
bounds -- its tool results sent whole, the compaction's cutoff, its pause,
the measured hops, the refusal of a message too long -- are the bounds of
the turn's question, the message the turn started with. Every one of them
finds the turn's question through ``token_accounting.last_human_index``,
which skips the messages of the running turn's registry. Outside the turn
(the next turn, the context gauge, a take-back), a slipped message is an
ordinary user message: nothing marks it anywhere. The registry reaches the
turn's code through a context variable the runner sets in the task that
iterates the agent (``enter_turn``): every node and middleware of the turn
runs in a copy of that task's context and sees the same registry object,
and nothing outside the turn does.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, List, Optional, Protocol

# The stream event of the messages that slipped into the answer: one per
# tool boundary that took some, written on the turn's custom stream once
# their rows are committed. Wire only: the rows are their record.
USER_INJECTED_EVENT = "user_injected"


@dataclass(frozen=True)
class SlippedCandidate:
    """A queued message the source read, ready to slip in: its ``queue_id``
    and what the model reads (``content``: its text, the blocks of its
    documents, its images), plus what only the source reads back when it
    takes it (``facts``: what the message looked like when it was read, its
    row's content, record and notices)."""

    queue_id: str
    content: Any
    facts: Any = None


@dataclass(frozen=True)
class SlippedMessage:
    """A queued message that slipped in: its row is committed. ``content``
    is the row's (what the screen shows), ``notices`` the ``{kind, params}``
    of what the model did not get from it (``src.agents.answer_notices``),
    which its row's trace holds too."""

    queue_id: str
    user_message_id: int
    content: str
    notices: List[dict] = field(default_factory=list)


class MidTurnSource(Protocol):
    """Where the messages that slip into a turn come from (the conversation
    service's queue, ``src.domains.conversations.mid_turn``)."""

    async def read(self) -> List[SlippedCandidate]:
        """The messages that may slip in now, in the order they were sent:
        the head of the conversation's queue sent while this answer is
        written. ``[]`` when none may (a stopping backend, a busy
        database)."""

    async def take(self, candidates: List[SlippedCandidate]) -> List[SlippedMessage]:
        """Take ``candidates`` out of the queue into the conversation, in
        order, in one transaction: the leading ones still queued as they
        were read (a message edited or removed meanwhile, and every one
        after it, stays queued). ``[]`` when the database cannot take them
        now: they stay queued for the next boundary."""


class TurnSlipped:
    """The messages slipped into one turn, in order: their
    ``HumanMessage``s, each written once, filled as soon as its row is
    committed. The turn's closures write the ones the committed thread does
    not hold (``missing_from``), so a message whose row exists is never
    absent from the thread, whatever ended the turn."""

    def __init__(self) -> None:
        self._humans: list = []

    @property
    def humans(self) -> list:
        return list(self._humans)

    def ids(self) -> frozenset:
        return frozenset(getattr(h, "id", None) for h in self._humans)

    def add(self, humans: list) -> None:
        known = self.ids()
        self._humans.extend(h for h in humans if getattr(h, "id", None) not in known)

    def missing_from(self, messages: list) -> list:
        """The slipped messages ``messages`` does not hold, in order."""
        present = {getattr(m, "id", None) for m in messages}
        return [h for h in self._humans if h.id not in present]


# The registry of the turn whose code is running, None outside a turn.
_RUNNING: ContextVar[Optional[TurnSlipped]] = ContextVar("erudi_turn_slipped", default=None)


def enter_turn(slipped: TurnSlipped) -> None:
    """Make ``slipped`` the running turn's registry in the CURRENT context:
    called in the task that iterates the turn's agent, whose context every
    node of the turn copies. Never in a request's own task: the registry
    would outlive the turn there."""
    _RUNNING.set(slipped)


def bounds_a_turn(message: Any) -> bool:
    """Whether ``message`` is a user message that bounds a turn: every
    ``human`` message, except one slipped into the turn being run, whose
    bounds are its question's."""
    if getattr(message, "type", None) != "human":
        return False
    running = _RUNNING.get()
    return running is None or getattr(message, "id", None) not in running.ids()


def user_injected_event(messages: List[SlippedMessage]) -> dict:
    """The ``user_injected`` event of the messages that slipped in at one
    boundary."""
    return {
        "t": USER_INJECTED_EVENT,
        "items": [
            {
                "queue_id": m.queue_id,
                "user_message_id": m.user_message_id,
                "content": m.content,
                "notices": [dict(n) for n in m.notices],
            }
            for m in messages
        ],
    }
