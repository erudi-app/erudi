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
conversation. Each piece of work is registered with its kind (``turn``,
``title``, ``compact``): only a turn writes message rows, so only an earlier
turn still open past the bound can put rows out of order (a WARNING); a
compaction still running is an INFO. A title is waited for by a delete alone:
it writes the name and nothing else, and one of a cloud conversation runs
beside its answer.

An exclusive section (``exclusive``, kind ``exclusive``) rewrites the
conversation's tail alone (``ConversationService.retract_turn``, the
settle of its queued messages, ``src.domains.conversations.queue``, and a
turn that regenerates its answer): it is registered like any work, waits --
bounded the same way (60 s for a settle) -- for the work registered before
it, and runs its body. A regenerating turn registers its section together
with itself (``begin_section``), so all the work that came after the turn
waits for the section, and the section waits for the work that came before
the turn only. New work is never refused for it: a
turn (``wait_for_open``), a title or a compaction (``wait_for_sections``)
registered after it waits for it to end, bounded by ``SECTION_WAIT_S`` (one
WARNING past it). A delete waits for it like for any work, and a conversation
already closing gets no section. A section that empties its conversation
supersedes the titles still running for it (``supersede_titles``): they
name a message that is gone and are not saved.

A backend asked to stop (#817) stops the turns before anything they write
to: ``interrupt_turns`` (``interrupt_active_turns``, called by every
shutdown path of ``backend/run.py``, from any thread) stops each turn
(``stop_of``, a ``TurnStop``); a turn asked for from then on
(``is_stopping``), or one stopped before its question was written, is
refused before it writes anything. The stop reaches the model call the way a client's Stop
does (an anyio cancellation: a turn waiting for its model to load leaves at
once and the load goes on in the background, #818, until the shutdown
stops it -- ``request_load_stop``, right after the turns are interrupted),
and the turn ends like a Stop (what it streamed is persisted, or the
interrupted marker) but still says ``done``.
The lifespan's first shutdown step (``stop_conversation_work``) interrupts
them again and waits, bounded, for every piece of work registered here and
every delete closing a conversation to end (``drain``): a title, a
compaction, a section or a delete is not interrupted, only waited for.

One registry per process, on the event loop: no lock is needed, since
``begin`` and the start of ``closing`` run without awaiting. Each turn's
``asyncio.Event`` is created by the turn itself, on the loop that runs it;
the interrupt reaches that loop through ``call_soon_threadsafe``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Set, Tuple

import anyio

from src.core.logging import logger

# How long a new turn waits for the conversation's earlier work before it
# writes its question anyway (``ConversationTurns.wait_for_open``), and an
# exclusive section before its body runs. The work it waits for is a turn
# already ending -- the thread closure of a stopped turn is bounded at 10 s,
# then its answer is persisted.
OPEN_WORK_WAIT_S = 15.0

# How long the work registered after an exclusive section waits for it
# before it goes on anyway (``ConversationTurns.wait_for_sections``): the
# section's own wait (``OPEN_WORK_WAIT_S``), its thread write
# (``runner.RETRACT_WRITE_TIMEOUT_S``) and the clear of a pending truncation
# its entry may repair (``runner.PENDING_CLEAR_TIMEOUT_S``) are bounded --
# 15 + 10 + 2 < 30 -- so only a section stuck on something else (a database
# that hangs) reaches it. The deletion of the thread's older checkpoints
# that follows a take-back, a regenerate or an edit, and an edit's own clear
# of the pending key, run after the section, outside this budget.
SECTION_WAIT_S = 30.0

# How often the shutdown's drain reads the registry again while only
# conversation deletes (``closing``) are left: they register no event.
_CLOSING_POLL_S = 0.05

# What a registered piece of work is: a turn (``query_and_respond_stream``,
# the only one that writes message rows), a title, a manual compaction, or an
# exclusive section (``ConversationTurns.exclusive``).
WorkKind = Literal["turn", "title", "compact", "exclusive"]
_SECTION: WorkKind = "exclusive"


class TurnStopped(Exception):
    """The turn was stopped because the backend is stopping
    (``TurnStop.next_of``): its model call has unwound."""


class TurnStop:
    """A turn's stop: requested once, when the backend is stopping.

    The turn reads its model call's stream through ``next_of``. Each read
    runs in an anyio cancel scope that the stop cancels -- the same
    cancellation a client's Stop delivers (Starlette's task group), honoured
    at the same points: the call closes the turn in the thread and unwinds,
    then ``next_of`` raises ``TurnStopped``. A stop that comes while the turn
    is not reading (it is sending what it read) is seen at the next read. The
    scope never spans a ``yield``: it opens and closes inside one read.
    """

    def __init__(self, requested: bool = False) -> None:
        self.requested = requested
        self._scope: Optional[anyio.CancelScope] = None

    def request(self) -> None:
        """Stop the turn (on its loop): the read in progress is cancelled."""
        self.requested = True
        if self._scope is not None:
            self._scope.cancel()

    async def next_of(self, source: AsyncIterator[Any]) -> Any:
        """The next item of ``source``; ``StopAsyncIteration`` at its end,
        ``TurnStopped`` once the stop was requested (an item ``source``
        produced as the stop came is returned first)."""
        if self.requested:
            raise TurnStopped()
        with anyio.CancelScope() as scope:
            self._scope = scope
            try:
                return await source.__anext__()
            finally:
                self._scope = None
        # The scope swallowed its own cancellation: the source unwound.
        raise TurnStopped()


class ConversationTurns:
    """Registry of the work in flight per conversation id."""

    def __init__(self) -> None:
        # The work in flight per conversation and its kind, in registration
        # order: ``wait_for_open`` waits for what came before its caller only.
        self._open: Dict[int, Dict[asyncio.Event, WorkKind]] = {}
        # Conversations a delete is closing, with the number of deletes
        # closing each (two DELETEs of one id may overlap).
        self._closing: Dict[int, int] = {}
        # Titles a take-back made pointless while they ran (``supersede_titles``),
        # until they end.
        self._superseded: Set[asyncio.Event] = set()
        # Each open turn's stop (``interrupt_turns``), by its registration.
        self._stops: Dict[asyncio.Event, TurnStop] = {}
        # Set once by ``interrupt_turns``, from any thread: the backend is
        # stopping, and a turn registered from then on is stopped at once.
        self._stopping = False
        # The loop the registered work runs on, for an interrupt from another
        # thread.
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def begin(self, conversation_id: int, kind: WorkKind = "turn") -> Optional[asyncio.Event]:
        """Register work of ``kind`` on the conversation; ``None`` while it is
        closing. A turn gets its stop, already requested when the backend is
        stopping."""
        if conversation_id in self._closing:
            return None
        self._loop = asyncio.get_running_loop()
        turn = asyncio.Event()
        self._open.setdefault(conversation_id, {})[turn] = kind
        if kind == "turn":
            self._stops[turn] = TurnStop(requested=self._stopping)
        return turn

    def stop_of(self, turn: asyncio.Event) -> Optional[TurnStop]:
        """The stop of an open turn (``None`` for any other work), requested
        when the backend is stopping."""
        return self._stops.get(turn)

    def interrupt_turns(self) -> None:
        """Stop every turn because the backend is stopping, and every turn
        registered from now on. Safe from any thread and more than once: the
        stops are requested on the registry's loop."""
        self._stopping = True
        loop = self._loop
        if loop is None or loop.is_closed():
            # No turn ever ran here (or its loop is gone): none to stop.
            return
        try:
            on_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            self._set_stops()
            return
        try:
            loop.call_soon_threadsafe(self._set_stops)
        except RuntimeError:
            # The loop closed since the check above: its turns are gone.
            pass

    def _set_stops(self) -> None:
        stopping = [stop for stop in self._stops.values() if not stop.requested]
        for stop in stopping:
            stop.request()
        if stopping:
            logger.info(
                f"Interrupting {len(stopping)} conversation turn(s): the backend is stopping"
            )

    def is_stopping(self) -> bool:
        """Whether the backend is stopping (``interrupt_turns`` ran): a turn
        asked for from then on is refused before anything is written."""
        return self._stopping

    async def drain(self, timeout: float) -> None:
        """Wait for every piece of work registered here, and every delete
        closing a conversation (``closing``), to end, at most ``timeout``
        seconds; past it, one WARNING and the caller goes on."""
        deadline = time.monotonic() + timeout
        announced = False
        while True:
            open_work = [work for works in self._open.values() for work in works]
            running = len(open_work) + sum(self._closing.values())
            if not running:
                return
            if not announced:
                announced = True
                logger.info(
                    f"Waiting for {running} piece(s) of conversation work to end "
                    f"before stopping the services"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning(
                    f"{running} piece(s) of conversation work still running "
                    f"{timeout:g} s after the shutdown began; stopping without them "
                    f"(what they still write may be lost)"
                )
                return
            if not open_work:
                # Only deletes are left: they register no event, so the
                # registry is read again shortly.
                await asyncio.sleep(min(_CLOSING_POLL_S, remaining))
                continue
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(remaining):
                    for work in open_work:
                        await work.wait()

    def is_closing(self, conversation_id: int) -> bool:
        """Whether a delete of the conversation is under way: it is read as
        already deleted (``GET /conversations/{id}`` answers 404)."""
        return conversation_id in self._closing

    def end(self, conversation_id: int, turn: asyncio.Event) -> None:
        """The work registered by ``begin`` is over (idempotent)."""
        turn.set()
        self._superseded.discard(turn)
        self._stops.pop(turn, None)
        open_turns = self._open.get(conversation_id)
        if open_turns is None:
            return
        open_turns.pop(turn, None)
        if not open_turns:
            del self._open[conversation_id]

    async def wait_current(self) -> None:
        """Wait for every piece of work registered now, on any conversation,
        to end; work registered meanwhile is not waited for. Unbounded: for a
        caller that nobody waits on (the deletion of an updated model, whose
        turns may still be about to load it)."""
        for work in [work for works in self._open.values() for work in works]:
            await work.wait()

    def _earlier(
        self, conversation_id: int, before: Optional[asyncio.Event]
    ) -> List[Tuple[asyncio.Event, WorkKind]]:
        """The conversation's work still open that was registered before
        ``before`` (all of it when ``before`` is None or not registered),
        its titles aside: they write only its name."""
        registered = self._open.get(conversation_id, {})
        open_work = list(registered.items())
        if before in registered:
            open_work = open_work[: list(registered).index(before)]
        return [(work, kind) for work, kind in open_work if kind != "title" and not work.is_set()]

    async def wait_for_sections(
        self, conversation_id: int, exclude: Optional[asyncio.Event] = None
    ) -> None:
        """Wait for the exclusive sections registered on the conversation
        before ``exclude`` (all of them when ``exclude`` is None or not
        registered) to end, at most ``SECTION_WAIT_S`` seconds; past it, one
        WARNING and the caller goes on. A title or a compaction waits here: it
        never runs while a section rewrites the conversation."""
        sections = [
            work for work, kind in self._earlier(conversation_id, exclude) if kind == _SECTION
        ]
        if not sections:
            return
        timeout = SECTION_WAIT_S
        try:
            async with asyncio.timeout(timeout):
                for work in sections:
                    await work.wait()
        except TimeoutError:
            logger.warning(
                f"Conversation {conversation_id}: an exclusive section (a take-back or a "
                f"queue settle) still runs after {timeout:g} s; "
                f"the work after it goes on without waiting for it"
            )

    async def wait_for_open(
        self,
        conversation_id: int,
        exclude: Optional[asyncio.Event] = None,
        timeout: Optional[float] = None,
    ) -> None:
        """Wait for the conversation's work registered before ``exclude``
        (all of it when ``exclude`` is None or not registered) to end, at most
        ``timeout`` seconds (``OPEN_WORK_WAIT_S`` when None).

        An exclusive section is waited for first, past this bound
        (``wait_for_sections``, ``SECTION_WAIT_S``). The rest never refuses
        and never ends anyone's work: past ``timeout`` seconds it logs one
        line and returns, and the caller goes on -- a WARNING when an earlier
        turn is still open (its rows may land after the caller's), an INFO
        when only a compaction is (it writes no message row; the generation
        lock orders the model calls). A caller cancelled while it
        waits is cancelled (nothing is logged).
        """
        earlier = self._earlier(conversation_id, exclude)
        await self.wait_for_sections(conversation_id, exclude)
        await self._wait_bounded(
            conversation_id,
            [(work, kind) for work, kind in earlier if kind != _SECTION],
            # Read at the call, never frozen at definition time.
            OPEN_WORK_WAIT_S if timeout is None else timeout,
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
        open, an INFO when only a compaction is."""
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
                logger.info(
                    f"Conversation {conversation_id}: its manual compaction still runs "
                    f"after {timeout:g} s; the work goes on (the generation lock orders "
                    f"the model calls)"
                )

    @contextlib.asynccontextmanager
    async def exclusive(
        self,
        conversation_id: int,
        exclude: Optional[asyncio.Event] = None,
        section: Optional[asyncio.Event] = None,
        open_work_wait: Optional[float] = None,
        turns_outcome: str = (
            "the take-back goes on (what they still write must find its question)"
        ),
    ) -> AsyncIterator[Optional[asyncio.Event]]:
        """Run the body alone on the conversation; yields the section's
        registration, or ``None`` when the conversation is closing (nothing
        was waited for and the body must write nothing).

        The section is registered as work (kind ``exclusive``), so new work
        registered after it waits for it to end and a delete waits for it.
        Before the body it waits for the work registered before it: an
        earlier section at most ``SECTION_WAIT_S`` seconds, the rest at most
        ``open_work_wait`` (``OPEN_WORK_WAIT_S`` when None: a take-back), past
        which the body runs anyway (one WARNING ending with ``turns_outcome``
        when a turn is still open: it may still write after the body). The
        take-back (``retract_turn``) and the settle of a queue
        (``src.domains.conversations.queue``) run in one.

        A turn that regenerates its answer is itself registered work, and
        registers its section together with its turn (``begin_section``,
        with no await between the two): it passes that ``section`` and its
        turn as ``exclude``. The section then waits for the work registered
        before the turn only -- never for the turn itself, which ends after
        the section -- within ``OPEN_WORK_WAIT_S`` for all of it, earlier
        sections included, logging nothing (the caller refuses what is
        still open, ``open_before``); and every piece of work registered
        after the turn (a title, a compaction, a query) is registered after
        the section and waits for it: nothing rewrites the conversation
        alongside it. A conversation a delete started closing, before the
        wait or during it, gives ``None``. The section ends when the body
        does.
        """
        registered = section is not None
        if section is None:
            section = self.begin(conversation_id, kind=_SECTION)
        elif self.is_closing(conversation_id):
            self.end(conversation_id, section)
            section = None
        if section is None:
            yield None
            return
        try:
            before = exclude if exclude is not None else section
            earlier = self._earlier(conversation_id, before)
            if registered:
                # A regenerate: one budget for all the earlier work, sections
                # included, and no line -- the caller reads ``open_before``
                # and refuses. The work registered after it waits for the
                # section ``SECTION_WAIT_S``; the section lasts at most this
                # wait, ``OPEN_WORK_WAIT_S``, then its thread write,
                # ``runner.RETRACT_WRITE_TIMEOUT_S``: 15 + 10 < 30, so that
                # work never goes on while the section still rewrites.
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(OPEN_WORK_WAIT_S):
                        for work, _ in earlier:
                            await work.wait()
                if self.is_closing(conversation_id):
                    # A delete started while it waited: it rewrites nothing.
                    yield None
                    return
            else:
                await self.wait_for_sections(conversation_id, before)
                await self._wait_bounded(
                    conversation_id,
                    [(work, kind) for work, kind in earlier if kind != _SECTION],
                    OPEN_WORK_WAIT_S if open_work_wait is None else open_work_wait,
                    turns_outcome,
                )
            yield section
        finally:
            self.end(conversation_id, section)

    def begin_section(self, conversation_id: int) -> Optional[asyncio.Event]:
        """Register an exclusive section now, for a body that runs later
        (``exclusive``, ``section``); ``None`` while the conversation is
        closing. Called right after the caller's own ``begin``, with no
        await between them, so no work is registered in between."""
        return self.begin(conversation_id, kind=_SECTION)

    def open_before(self, conversation_id: int, before: asyncio.Event) -> List[WorkKind]:
        """The kinds of the conversation's work registered before ``before``
        and still open (a turn or a section past the bounded waits)."""
        return [kind for _, kind in self._earlier(conversation_id, before)]

    def open_work(self, conversation_id: int) -> List[WorkKind]:
        """The kinds of the conversation's work still open: what a read-only
        caller (the pending-truncation detection of
        ``fetch_messages``) asks to know a gesture or a turn is in flight."""
        return [kind for _, kind in self._earlier(conversation_id, None)]

    def supersede_titles(self, conversation_id: int, before: asyncio.Event) -> None:
        """The section ``before`` empties the conversation (a take-back of its
        first message): the titles registered before it, still being
        generated, name a message that is gone and must not be saved
        (``is_superseded``). A title registered after it waits for it and
        names the next first message: it stays."""
        for work, kind in self._open.get(conversation_id, {}).items():
            if work is before:
                break
            if kind == "title":
                self._superseded.add(work)

    def is_superseded(self, work: Optional[asyncio.Event]) -> bool:
        """Whether ``work`` (a title) was superseded by a take-back that
        emptied its conversation."""
        return work is not None and work in self._superseded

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


def interrupt_active_turns() -> None:
    """Stop every conversation turn because the backend is stopping (see
    ``ConversationTurns.interrupt_turns``). Safe from any thread and more than
    once: ``backend/run.py`` calls it the moment a shutdown is requested, the
    lifespan again before it stops anything (``stop_conversation_work``)."""
    conversation_turns.interrupt_turns()


async def stop_conversation_work(timeout: float) -> None:
    """The lifespan's first shutdown step: interrupt the turns and wait, at
    most ``timeout`` seconds, for every piece of conversation work to end --
    a turn's ``finally`` persists its answer, even when uvicorn cancelled its
    request -- before the engine, the checkpointer and the database stop."""
    interrupt_active_turns()
    await conversation_turns.drain(timeout)
