"""The work in flight on each conversation, and the deletes that wait for it.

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
  registered piece of work on it to end;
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
conversation.

One registry per process, on the event loop: no lock is needed, since
``begin`` and the start of ``closing`` run without awaiting. Each turn's
``asyncio.Event`` is created by the turn itself, on the loop that runs it.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import AsyncIterator, Dict, Optional

from src.core.logging import logger

# How long a new turn waits for the conversation's earlier work before it
# writes its question anyway (``ConversationTurns.wait_for_open``). The work it
# waits for is a turn already ending -- the thread closure of a stopped turn is
# bounded at 10 s, then its answer is persisted -- or a title.
OPEN_WORK_WAIT_S = 15.0


class ConversationTurns:
    """Registry of the work in flight per conversation id."""

    def __init__(self) -> None:
        # The work in flight per conversation, in registration order (a dict
        # used as an ordered set): ``wait_for_open`` waits for what came
        # before its caller only.
        self._open: Dict[int, Dict[asyncio.Event, None]] = {}
        # Conversations a delete is closing, with the number of deletes
        # closing each (two DELETEs of one id may overlap).
        self._closing: Dict[int, int] = {}

    def begin(self, conversation_id: int) -> Optional[asyncio.Event]:
        """Register work on the conversation; ``None`` while it is closing."""
        if conversation_id in self._closing:
            return None
        turn = asyncio.Event()
        self._open.setdefault(conversation_id, {})[turn] = None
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

    async def wait_for_open(
        self,
        conversation_id: int,
        exclude: Optional[asyncio.Event] = None,
        timeout: float = OPEN_WORK_WAIT_S,
    ) -> None:
        """Wait for the conversation's work registered before ``exclude``
        (all of it when ``exclude`` is None or not registered) to end.

        Never refuses and never ends anyone's work: past ``timeout`` seconds
        it logs one WARNING and returns, and the caller goes on. A caller
        cancelled while it waits is cancelled (nothing is logged).
        """
        open_turns = list(self._open.get(conversation_id, ()))
        if exclude in open_turns:
            open_turns = open_turns[: open_turns.index(exclude)]
        earlier = [turn for turn in open_turns if not turn.is_set()]
        if not earlier:
            return
        try:
            async with asyncio.timeout(timeout):
                for turn in earlier:
                    await turn.wait()
        except TimeoutError:
            still_open = sum(1 for turn in earlier if not turn.is_set())
            logger.warning(
                f"Conversation {conversation_id}: {still_open} earlier turn(s) still open "
                f"after {timeout:g} s; the new turn goes on without waiting for them "
                f"(its rows may land before theirs)"
            )

    @contextlib.asynccontextmanager
    async def closing(self, conversation_id: int) -> AsyncIterator[None]:
        """Refuse new work on the conversation and wait for the work in
        flight to end; the body runs once nothing writes to it any more."""
        self._closing[conversation_id] = self._closing.get(conversation_id, 0) + 1
        try:
            in_flight = list(self._open.get(conversation_id, ()))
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
