"""The work in flight on each conversation, the deletes that wait for it, and
the sections that rewrite it alone.

A turn (``ConversationService.query_and_respond_stream``), a title
(``generate_title_stream``) and a manual compaction (``compact_conversation``)
write a conversation's rows and its checkpointer thread. Some of those writes
happen after the generation lock is released: the ``finally`` of a turn
persists its answer once the runner has let the model go, and a client that
left mid-answer (an ephemeral conversation the user just left) reaches that
``finally`` only when the server has seen the disconnect -- possibly after
the DELETE that followed the abort has arrived.

So each of them is registered here from its first statement to its last, and
``ConversationService.delete_conversation`` closes the conversation before it
deletes anything:

* ``closing`` marks the conversation as closing, then waits for every
  registered piece of work on it to end (but the caller's own, ``exclude``);
* while it is closing, ``begin`` refuses new work on it (``None``), which then
  writes nothing, and ``is_closing`` lets a read answer as if it were gone
  (the page a user navigates back to during the wait does not reload it);
* the delete runs inside ``closing``, so once it returns every write that
  could have touched the conversation is behind it, and the next one finds no
  row.

A new turn also waits for the conversation's earlier work before it writes
its question (``wait_for_open``): a turn the client stopped persists its
answer after the generation lock is released, and the question of the turn
sent right after it would otherwise be written first, putting the rows out of
the order of the exchanges. The wait covers the work registered before the
caller only -- never the caller itself, never the work that came after it --
so two turns sent together cannot wait for each other. It is bounded
(``OPEN_WORK_WAIT_S``): a turn whose end never comes (a stream closed only
when its generator is finalized) costs the next one that long, never the
conversation. Each piece of work is registered with its kind (``turn``,
``title``, ``compact``): only a turn writes message rows, so only an earlier
turn still open past the bound can put rows out of order (a WARNING); a title
or a compaction still running is an INFO.

An exclusive section (``exclusive``, kind ``exclusive``) rewrites the
conversation's tail alone (``ConversationService.retract_turn``): it is
registered like any work, waits -- bounded the same way -- for the work
registered before it (but the caller's own, ``exclude``), and runs its body.
New work is never refused for it: a turn (``wait_for_open``), a title or a
compaction (``wait_for_sections``) registered after it waits for it to end,
without a bound, since the section's own wait is bounded and its body writes
a few rows and one checkpoint. A delete waits for it like for any work, and a
conversation already closing gets no section.

One registry per process, on the event loop: no lock is needed, since
``begin`` and the start of ``closing`` run without awaiting. Each turn's
``asyncio.Event`` is created by the turn itself, on the loop that runs it.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import AsyncIterator, Dict, List, Literal, Optional, Tuple

from src.core.logging import logger

# How long a new turn waits for the conversation's earlier work before it
# writes its question anyway (``ConversationTurns.wait_for_open``), and an
# exclusive section before its body runs. The work it waits for is a turn
# already ending -- the thread closure of a stopped turn is bounded at 10 s,
# then its answer is persisted -- or a title.
OPEN_WORK_WAIT_S = 15.0

# What a registered piece of work is: a turn (``query_and_respond_stream``,
# the only one that writes message rows), a title, a manual compaction, or an
# exclusive section (``ConversationTurns.exclusive``).
WorkKind = Literal["turn", "title", "compact", "exclusive"]
_KIND_NAMES = {"title": "title", "compact": "manual compaction"}
_SECTION: WorkKind = "exclusive"


class ConversationTurns:
    """Registry of the work in flight per conversation id."""

    def __init__(self) -> None:
        # The work in flight per conversation and its kind, in registration
        # order: ``wait_for_open`` waits for what came before its caller only.
        self._open: Dict[int, Dict[asyncio.Event, WorkKind]] = {}
        # Conversations a delete is closing, with the number of deletes
        # closing each (two DELETEs of one id may overlap).
        self._closing: Dict[int, int] = {}

    def begin(self, conversation_id: int, kind: WorkKind = "turn") -> Optional[asyncio.Event]:
        """Register work of ``kind`` on the conversation; ``None`` while it is
        closing."""
        if conversation_id in self._closing:
            return None
        turn = asyncio.Event()
        self._open.setdefault(conversation_id, {})[turn] = kind
        return turn

    def is_closing(self, conversation_id: int) -> bool:
        """Whether a delete of the conversation is under way: it is read as
        already deleted (``GET /conversations/{id}`` answers 404)."""
        return conversation_id in self._closing

    def end(self, conversation_id: int, turn: asyncio.Event) -> None:
        """The work registered by ``begin`` is over (idempotent)."""
        turn.set()
        open_turns = self._open.get(conversation_id)
        if open_turns is None:
            return
        open_turns.pop(turn, None)
        if not open_turns:
            del self._open[conversation_id]

    def _earlier(
        self, conversation_id: int, before: Optional[asyncio.Event]
    ) -> List[Tuple[asyncio.Event, WorkKind]]:
        """The conversation's work still open that was registered before
        ``before`` (all of it when ``before`` is None or not registered)."""
        registered = self._open.get(conversation_id, {})
        open_work = list(registered.items())
        if before in registered:
            open_work = open_work[: list(registered).index(before)]
        return [(work, kind) for work, kind in open_work if not work.is_set()]

    async def wait_for_sections(
        self, conversation_id: int, exclude: Optional[asyncio.Event] = None
    ) -> None:
        """Wait, without a bound, for the exclusive sections registered on the
        conversation before ``exclude`` (all of them when ``exclude`` is None
        or not registered) to end. A title or a compaction waits here: it
        never runs while a section rewrites the conversation."""
        for work, kind in self._earlier(conversation_id, exclude):
            if kind == _SECTION:
                await work.wait()

    async def wait_for_open(
        self,
        conversation_id: int,
        exclude: Optional[asyncio.Event] = None,
        timeout: float = OPEN_WORK_WAIT_S,
    ) -> None:
        """Wait for the conversation's work registered before ``exclude``
        (all of it when ``exclude`` is None or not registered) to end.

        An exclusive section is waited for without a bound
        (``wait_for_sections``). The rest never refuses and never ends
        anyone's work: past ``timeout`` seconds it logs one line and returns,
        and the caller goes on -- a WARNING when an earlier turn is still
        open (its rows may land after the caller's), an INFO when only a
        title or a compaction is (they write no message row; the generation
        lock orders the model calls). A caller cancelled while it waits is
        cancelled (nothing is logged).
        """
        earlier = self._earlier(conversation_id, exclude)
        await self.wait_for_sections(conversation_id, exclude)
        await self._wait_bounded(
            conversation_id,
            [(work, kind) for work, kind in earlier if kind != _SECTION],
            timeout,
            "the new turn goes on without waiting for them (its rows may land before theirs)",
        )

    async def _wait_bounded(
        self,
        conversation_id: int,
        earlier: List[Tuple[asyncio.Event, WorkKind]],
        timeout: float,
        turns_outcome: str,
    ) -> None:
        """Wait for ``earlier`` to end, at most ``timeout`` seconds; past it,
        one line: a WARNING naming ``turns_outcome`` when a turn is still
        open, an INFO when only a title or a compaction is."""
        earlier = [(work, kind) for work, kind in earlier if not work.is_set()]
        if not earlier:
            return
        try:
            async with asyncio.timeout(timeout):
                for work, _ in earlier:
                    await work.wait()
        except TimeoutError:
            still_open = [kind for work, kind in earlier if not work.is_set()]
            turns = still_open.count("turn")
            if turns:
                logger.warning(
                    f"Conversation {conversation_id}: {turns} earlier turn(s) still open "
                    f"after {timeout:g} s; {turns_outcome}"
                )
            else:
                names = " and ".join(sorted({_KIND_NAMES[kind] for kind in still_open}))
                logger.info(
                    f"Conversation {conversation_id}: its {names} still runs after "
                    f"{timeout:g} s; the work goes on (the generation lock orders "
                    f"the model calls)"
                )

    @contextlib.asynccontextmanager
    async def exclusive(
        self,
        conversation_id: int,
        *,
        exclude: Optional[asyncio.Event] = None,
        timeout: float = OPEN_WORK_WAIT_S,
    ) -> AsyncIterator[bool]:
        """Run the body alone on the conversation; yields whether it got the
        section (``False``: the conversation is closing, nothing was waited
        for and the body must write nothing).

        The section is registered as work (kind ``exclusive``), so new work
        registered after it waits for it to end and a delete waits for it.
        Before the body it waits for the work registered before it, but
        ``exclude`` (the caller's own registration, which would otherwise
        wait on itself): an earlier section without a bound, the rest at
        most ``timeout`` seconds, past which the body runs anyway (one
        WARNING when a turn is still open: its rows may land after the
        body's writes).
        """
        section = self.begin(conversation_id, kind=_SECTION)
        if section is None:
            yield False
            return
        try:
            earlier = [
                (work, kind)
                for work, kind in self._earlier(conversation_id, section)
                if work is not exclude
            ]
            for work, kind in earlier:
                if kind == _SECTION:
                    await work.wait()
            await self._wait_bounded(
                conversation_id,
                [(work, kind) for work, kind in earlier if kind != _SECTION],
                timeout,
                "the exclusive section goes on (their rows may land after its writes)",
            )
            yield True
        finally:
            self.end(conversation_id, section)

    @contextlib.asynccontextmanager
    async def closing(
        self, conversation_id: int, *, exclude: Optional[asyncio.Event] = None
    ) -> AsyncIterator[None]:
        """Refuse new work on the conversation and wait for the work in
        flight to end, but ``exclude`` (the caller's own registration); the
        body runs once nothing else writes to it any more."""
        self._closing[conversation_id] = self._closing.get(conversation_id, 0) + 1
        try:
            in_flight = [
                turn for turn in self._open.get(conversation_id, ()) if turn is not exclude
            ]
            if in_flight:
                logger.info(
                    f"Conversation {conversation_id}: waiting for {len(in_flight)} "
                    f"turn(s) in flight to end before deleting it"
                )
                for turn in in_flight:
                    await turn.wait()
            yield
        finally:
            remaining = self._closing[conversation_id] - 1
            if remaining:
                self._closing[conversation_id] = remaining
            else:
                del self._closing[conversation_id]


# The process-wide registry the conversation service uses.
conversation_turns = ConversationTurns()
