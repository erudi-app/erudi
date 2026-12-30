"""Messages slipped into the answer being written (#798): the runner's side.

While an answer is written, the messages the user sends wait in the queue the
renderer mirrors to the backend (``src.domains.conversations.queue``). At
every tool boundary of that answer -- a model call whose state ends with a
tool result -- the compaction middleware's ``abefore_model`` (run before
every model call of a conversation turn) takes the messages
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
    bounds are its question's, and the one a request carries for the images of
    a tool result (``middleware.show_images``)."""
    if getattr(message, "type", None) != "human":
        return False
    if (getattr(message, "additional_kwargs", None) or {}).get("erudi_shown_images"):
        return False
    running = _RUNNING.get()
    return running is None or getattr(message, "id", None) not in running.ids()


# What the model reads after the last message that slipped into the running
# turn, in that turn's requests only (``pending_notes``): without it, it takes
# that message alone as its question and drops the one the turn started with.
# In the user's voice; ASCII, addressed to the model.
#
# A message often drops an earlier one in passing ("laisse tomber le bitcoin,
# dis-moi plutot..."), and a small model told to answer them all still answers
# the dropped one, even when its thinking says it should not. Measured on
# Qwen3 4B (MLX, thinking on, #909), a note saying "if this message cancels
# them, do only what it says, otherwise answer all of these" left the dropped
# question out in 18 turns of 60 (loose cancels and corrections), this one in
# 52, with no fewer unrelated second questions answered. Both notes have it decide,
# for each message, whether a later one drops, corrects or replaces it, first,
# with the ways people say so in French and English (``DROP_CUES``), then
# answer only the ones still wanted: an unrelated second question or an
# addition ("Et au passage...", "Also...") is still answered with the first.
DROP_CUES = (
    '("laisse tomber", "oublie", "plutot", "en fait non", "je voulais dire", '
    '"never mind", "instead")'
)
PENDING_NOTE_OPENING = "[You have not answered my earlier messages yet."
PENDING_NOTE = (
    PENDING_NOTE_OPENING + " First decide, for each one, whether a later message drops, "
    "corrects or replaces it " + DROP_CUES + ". Then answer only the ones I still want, "
    "one after the other, searching again for what the results above do not cover, and "
    "say nothing about the dropped ones:\n{messages}]"
)
# What it reads after the result of a search made since then: that result comes
# after the note, and the model answers what it searched for alone. At the end
# of the request, before the result's answer-language line when it has one:
# that line stays last, the spot small models honour. A reminder that only
# names the messages without an answer makes it answer a question the user
# cancelled: this one has it read them in order and decide first.
PENDING_REMINDER_OPENING = "[Before you answer, read my messages in order:"
PENDING_REMINDER = (
    PENDING_REMINDER_OPENING + "\n{messages}\nFor each one, decide whether a later message "
    "drops, corrects or replaces it " + DROP_CUES + ". Answer now every one I still want, "
    "and say nothing about the dropped ones.]"
)
# How much of a message the notes quote, at most, ellipsis included: enough
# to name it, the message itself is in the request.
PENDING_QUOTE_CHARS = 300
# What the quotes of one note share: each gets an equal part of it, at most
# ``PENDING_QUOTE_CHARS`` and at least ``PENDING_QUOTE_FLOOR``, under which a
# quote no longer names its message (so very many messages exceed the total).
PENDING_QUOTES_CHARS = 1500
PENDING_QUOTE_FLOOR = 80
_ELLIPSIS = "..."
# A message without text of its own (an image, a document) in that list.
NO_WORDS = "(what I attached)"


def _parts_text(message: Any) -> str:
    """The text of ``message``'s content, each part on a line of its own: the
    words of two parts stay apart, and what ``message_words`` reads line by
    line (a quoted line) still starts one."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = (p if isinstance(p, str) else p.get("text") for p in content)
    return "\n".join(p for p in parts if isinstance(p, str))


def _quoted(message: Any, limit: int = PENDING_QUOTE_CHARS) -> str:
    """What ``message`` says (``language.message_words``: no document, no
    code block, no quoted line), or, when that leaves nothing, all it holds
    besides its documents (a message that is only a code block); on one line
    and bounded to ``limit`` characters, ellipsis included, cut between two
    words when it has a space to cut at; ``""`` when it holds no text."""
    from src.agents.language import message_words, without_attachments

    text = _parts_text(message)
    words = message_words(text) or " ".join(without_attachments(text).split())
    if len(words) <= limit:
        return words
    head = words[: limit - len(_ELLIPSIS) + 1]
    cut = head.rfind(" ")
    head = head[:cut] if cut > 0 else head[:-1]
    return head.rstrip() + _ELLIPSIS


def slipped_positions(messages: List[Any]) -> List[int]:
    """The positions of the messages that slipped into the running turn, in
    order; ``[]`` outside a turn."""
    running = _RUNNING.get()
    ids = running.ids() if running is not None else frozenset()
    return [i for i, m in enumerate(messages) if getattr(m, "id", None) in ids]


def pending_notes(messages: List[Any]) -> List[tuple[int, str]]:
    """The notes that name to the model every message the running turn still
    has to answer (its question, then the ones that slipped in), each with
    the index of the message it follows: ``PENDING_NOTE`` after the last one
    that slipped in, and ``PENDING_REMINDER`` in the tool result the request
    ends with, when a tool ran since (the middleware puts it before that
    result's answer-language line). ``[]`` when nothing slipped
    into the running turn, and outside a turn."""
    slipped = slipped_positions(messages)
    if not slipped:
        return []
    question = [m for m in messages[: slipped[0]] if bounds_a_turn(m)][-1:]
    pending = [*question, *(messages[i] for i in slipped)]
    limit = max(PENDING_QUOTE_FLOOR, min(PENDING_QUOTE_CHARS, PENDING_QUOTES_CHARS // len(pending)))
    named = "\n".join(f"{n}. {_quoted(m, limit) or NO_WORDS}" for n, m in enumerate(pending, 1))
    notes = [(slipped[-1], PENDING_NOTE.replace("{messages}", named))]
    if getattr(messages[-1], "type", None) == "tool":
        notes.append((len(messages) - 1, PENDING_REMINDER.replace("{messages}", named)))
    return notes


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
