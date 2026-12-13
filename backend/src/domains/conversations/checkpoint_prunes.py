"""The deletion of a thread's older checkpoints after every turn (#815).

Every turn writes new checkpoints to the conversation's thread, each holding
the whole message list as it was then, and only the latest one is ever read
(``src.agents.checkpoint``). A turn that ends normally queues a prune of its
thread here (``CheckpointPrunes.schedule``), never awaited by the turn, so
neither its ``done`` event nor the next turn waits for it. A turn the client
stopped, or the backend stopped, queues none: the next turn that ends
normally prunes what it left.

* One worker task for the whole process runs the passes one at a time, in
  the order they were asked for: every batch of a pass holds the saver's
  lock, which every conversation's reads and writes share, so another
  conversation's turn waits for one batch at most, never for one batch of
  each conversation that ended at the same time.
* A thread is queued once: asked for again while it waits, nothing changes
  (its pass reads the latest checkpoint when it runs). Asked for while its
  own pass runs (a turn of the same conversation ended meanwhile), it gets
  one more pass after that one: the running pass may already be past the
  blobs the newer checkpoint no longer reads.
* One pass works ``PRUNE_PASS_SECONDS`` at most (``prune_thread``'s budget),
  in batches that each commit, so a thread holding thousands of older
  checkpoints is pruned over a few turns, each pass going on from where the
  last one stopped.
* Routine progress is logged at ``DEBUG``; a pass that fails (a batch of one
  row past its statement timeout, a database error) is one ``WARNING``: the
  older checkpoints stay until the next pass, nothing else depends on them.
* No pass is queued once the backend is stopping
  (``conversation_turns.is_stopping``) or the cancel was asked for. The
  lifespan asks for the cancel as its shutdown begins
  (``request_checkpoint_prune_cancel``: the worker is cancelled, the batch in
  flight cancelled on the server and rolled back, the queue dropped), and
  waits for the worker before the ephemeral purge and the checkpointer close
  (``cancel_checkpoint_prunes``), within ``CHECKPOINT_PRUNE_CANCEL_SECONDS``
  counted from that request, so the wait overlaps the conversation drain.

One registry per process, on the event loop: ``schedule`` and the worker's
choice of its next thread run without awaiting, so no lock is needed.
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from src.agents.checkpoint import prune_thread
from src.core.logging import logger
from src.domains.conversations.turns import conversation_turns

# How long one pass may work before it leaves the rest to the next turn's:
# no batch starts past it (a batch is bounded by
# ``checkpoint.PRUNE_BATCH_TIMEOUT_MS``). Measured on the real cluster: a
# 300-turn thread never compacted (1,200 checkpoints, 285 MB of message lists)
# is pruned in 0.85 s, and in 1 ms one turn later.
PRUNE_PASS_SECONDS = 5.0

# How long the shutdown waits for the prune worker it cancelled, counted from
# the cancel request at the start of the lifespan shutdown: the batch in
# flight is cancelled on the server and rolled back. Part of the shutdown
# budget shared with Electron (backend/tests/fixtures/shutdown_budget.json).
CHECKPOINT_PRUNE_CANCEL_SECONDS = 2.0


class CheckpointPrunes:
    """The queue of threads to prune and the one worker that prunes them."""

    def __init__(self) -> None:
        # Threads waiting for their pass, in the order they were asked for,
        # with the saver to prune them on.
        self._queue: Dict[str, BaseCheckpointSaver] = {}
        # The thread whose pass runs, and the threads asked for again while
        # their own pass ran (one more pass each).
        self._current: Optional[str] = None
        self._again: Dict[str, BaseCheckpointSaver] = {}
        self._worker: Optional[asyncio.Task] = None
        # When the shutdown asked for the cancel (``time.monotonic``).
        self._cancel_requested_at: Optional[float] = None

    def schedule(
        self, checkpointer: BaseCheckpointSaver, conversation_id
    ) -> Optional[asyncio.Task]:
        """Queue a pass over the thread of ``conversation_id``; returns the
        worker that will run it, or ``None`` when nothing was queued: the
        thread already waits, the backend is stopping, the cancel was asked
        for, or the saver keeps nothing on disk (the in-memory saver of the
        tests)."""
        if not isinstance(checkpointer, AsyncPostgresSaver):
            return None
        if conversation_turns.is_stopping() or self._cancel_requested_at is not None:
            return None
        thread_id = str(conversation_id)
        if thread_id in self._queue:
            return None
        if thread_id == self._current:
            self._again[thread_id] = checkpointer
        else:
            self._queue[thread_id] = checkpointer
        if self._worker is None or self._worker.done():
            self._worker = asyncio.get_running_loop().create_task(
                self._work(), name="checkpoint-prunes"
            )
        return self._worker

    def running(self) -> List[asyncio.Task]:
        """The worker, while it has passes to run."""
        worker = self._worker
        return [worker] if worker is not None and not worker.done() else []

    async def _work(self) -> None:
        try:
            while self._queue and not conversation_turns.is_stopping():
                thread_id = next(iter(self._queue))
                checkpointer = self._queue.pop(thread_id)
                self._current = thread_id
                try:
                    await self._pass(checkpointer, thread_id)
                finally:
                    self._current = None
                again = self._again.pop(thread_id, None)
                if again is not None:
                    self._queue.setdefault(thread_id, again)
        finally:
            # Stopping, or cancelled by the shutdown: what waits is dropped.
            self._queue.clear()
            self._again.clear()

    async def _pass(self, checkpointer: BaseCheckpointSaver, thread_id: str) -> None:
        # The worker's boundary: nobody awaits it, so a pass's failure is
        # written here, and the worker goes on with the next thread. A
        # cancellation (the shutdown) passes through, unlogged: the step that
        # waits for it says what it left.
        try:
            outcome = await prune_thread(checkpointer, thread_id, budget_s=PRUNE_PASS_SECONDS)
        except Exception:
            logger.warning(
                f"Thread {thread_id}: deleting the older checkpoints failed; they stay "
                f"until the next turn",
                exc_info=True,
            )
            return
        rows = ", ".join(f"{table}={count}" for table, count in outcome.deleted.items())
        if outcome.finished:
            logger.debug(f"Thread {thread_id}: older checkpoints deleted: {rows}")
        else:
            logger.debug(
                f"Thread {thread_id}: older checkpoints deleted: {rows}; the rest goes "
                f"with the next turn ({PRUNE_PASS_SECONDS:g} s per pass)"
            )

    def request_cancel(self) -> None:
        """Cancel the worker and drop what waits; no pass is queued from now
        on. Returns at once; the first request starts the wait's clock."""
        if self._cancel_requested_at is None:
            self._cancel_requested_at = time.monotonic()
        self._queue.clear()
        self._again.clear()
        for worker in self.running():
            worker.cancel()

    async def wait_cancelled(self, timeout: float) -> None:
        """Wait for the cancelled worker to end, at most ``timeout`` seconds
        from the cancel request (asked for here when it was not yet); past
        it, one WARNING and the caller goes on."""
        self.request_cancel()
        tasks = self.running()
        if not tasks:
            return
        remaining = timeout - (time.monotonic() - self._cancel_requested_at)
        _, pending = await asyncio.wait(tasks, timeout=max(0.0, remaining))
        if pending:
            logger.warning(
                f"The checkpoint prune still runs {timeout:g} s after it was cancelled; "
                f"stopping without it"
            )


# The process-wide registry the conversation service uses.
checkpoint_prunes = CheckpointPrunes()


def request_checkpoint_prune_cancel() -> None:
    """The shutdown step, right after the model load is told to stop, that
    cancels the prune running and refuses new ones, without waiting."""
    checkpoint_prunes.request_cancel()


async def cancel_checkpoint_prunes() -> None:
    """The shutdown step, before the ephemeral purge and the checkpointer
    close, that waits for the cancelled prune, bounded by
    ``CHECKPOINT_PRUNE_CANCEL_SECONDS`` from the cancel request."""
    await checkpoint_prunes.wait_cancelled(CHECKPOINT_PRUNE_CANCEL_SECONDS)
