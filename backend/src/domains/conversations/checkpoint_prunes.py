"""The deletion of a thread's older checkpoints after every turn (#815).

Every turn writes new checkpoints to the conversation's thread, each holding
the whole message list as it was then, and only the latest one is ever read
(``src.agents.checkpoint``). A turn that ends normally schedules a prune of
its thread here (``CheckpointPrunes.schedule``): a detached task, never
awaited by the turn, so neither its ``done`` event nor the next turn waits
for it. A turn the client stopped, or the backend stopped, schedules none:
the next turn that ends normally prunes what it left.

* At most one prune per conversation: one already running for it refuses the
  next (``schedule`` returns ``None``); it picks the latest checkpoint again
  in every batch, so it covers what was written meanwhile, and what it has no
  time left for goes with the next turn's.
* One pass works ``PRUNE_PASS_SECONDS`` at most (``prune_thread``'s budget),
  in batches that each commit, so a thread holding thousands of older
  checkpoints is pruned over a few turns, each pass going on from where the
  last one stopped.
* Routine progress is logged at ``DEBUG``; a pass that fails (a batch of one
  row past its statement timeout, a database error) is one ``WARNING``: the
  older checkpoints stay until the next pass, nothing else depends on them.
* No prune starts once the backend is stopping
  (``conversation_turns.is_stopping``), and the lifespan cancels the ones
  still running (``cancel_checkpoint_prunes``) before the ephemeral purge and
  the checkpointer close, within ``CHECKPOINT_PRUNE_CANCEL_SECONDS``: the
  batch in flight rolls back, the ones committed before stay deleted.

One registry per process, on the event loop: ``schedule`` runs without
awaiting, so no lock is needed.
"""

from __future__ import annotations

import asyncio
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

# How long the shutdown waits for the prunes it cancelled: the batch in
# flight is cancelled on the server and rolled back. Part of the shutdown
# budget shared with Electron (backend/tests/fixtures/shutdown_budget.json).
CHECKPOINT_PRUNE_CANCEL_SECONDS = 2.0


class CheckpointPrunes:
    """Registry of the prunes running, per conversation thread id."""

    def __init__(self) -> None:
        self._running: Dict[str, asyncio.Task] = {}

    def schedule(
        self, checkpointer: BaseCheckpointSaver, conversation_id
    ) -> Optional[asyncio.Task]:
        """Start a pass over the thread of ``conversation_id``; ``None`` when
        none starts: one already runs for it, the backend is stopping, or the
        saver keeps nothing on disk (the in-memory saver of the tests)."""
        if not isinstance(checkpointer, AsyncPostgresSaver):
            return None
        if conversation_turns.is_stopping():
            return None
        thread_id = str(conversation_id)
        if thread_id in self._running:
            return None
        task = asyncio.get_running_loop().create_task(
            self._pass(checkpointer, thread_id), name=f"checkpoint-prune-{thread_id}"
        )
        self._running[thread_id] = task
        task.add_done_callback(lambda done: self._forget(thread_id, done))
        return task

    def running(self) -> List[asyncio.Task]:
        """The prunes still running."""
        return list(self._running.values())

    def _forget(self, thread_id: str, task: asyncio.Task) -> None:
        if self._running.get(thread_id) is task:
            del self._running[thread_id]

    async def _pass(self, checkpointer: BaseCheckpointSaver, thread_id: str) -> None:
        # The task's boundary: nobody awaits it, so its failure is written
        # here. A cancellation (the shutdown) passes through, unlogged: the
        # step that cancelled it says what it left.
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

    async def cancel_all(self, timeout: float) -> None:
        """Cancel every prune running and wait for them, at most ``timeout``
        seconds; past it, one WARNING and the caller goes on."""
        tasks = self.running()
        if not tasks:
            return
        for task in tasks:
            task.cancel()
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        if pending:
            logger.warning(
                f"{len(pending)} checkpoint prune(s) still running {timeout:g} s after "
                f"they were cancelled; stopping without them"
            )


# The process-wide registry the conversation service uses.
checkpoint_prunes = CheckpointPrunes()


async def cancel_checkpoint_prunes() -> None:
    """The shutdown step that cancels the prunes still running, before the
    ephemeral purge and the checkpointer close, bounded by
    ``CHECKPOINT_PRUNE_CANCEL_SECONDS``."""
    await checkpoint_prunes.cancel_all(CHECKPOINT_PRUNE_CANCEL_SECONDS)
