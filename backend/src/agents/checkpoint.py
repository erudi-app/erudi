"""LangGraph PostgreSQL checkpointer wiring.

The agent's conversation state (message history + summaries) is persisted by a
LangGraph ``AsyncPostgresSaver`` in the same embedded-PostgreSQL database as
the business schema (one ``erudi`` database, one cluster backup captures
everything). The LangGraph-managed tables (``checkpoints``,
``checkpoint_writes``, …) live side by side with the SQLAlchemy tables but are
owned exclusively by the saver.

The saver keeps every checkpoint of a thread, each with the full message list
it held: ``checkpoints`` (one row per step, with the step's primitive values
inline), ``checkpoint_blobs`` (the message list, one row per version of it)
and ``checkpoint_writes`` (the pending writes of a step). Only the latest
checkpoint is ever read, so the older ones are deleted (``prune_thread``, in
batches bounded in time): after every turn that ends normally, by the
process's prune worker (``src.domains.conversations.checkpoint_prunes``,
one pass at a time, a few seconds of work each), and right after a take-back or a regenerate,
which removes messages from the latest state while the older checkpoints
still hold the removed text (``keep_latest_checkpoint``, to the end).

The saver is held open for the whole application lifetime (FastAPI
``lifespan`` enters the CM on startup and exits it on shutdown, BEFORE the
cluster stops) and exposed on ``app.state.checkpointer``; endpoints reach it
via ``get_checkpointer``. In tests the ``client`` fixture injects an
``InMemorySaver``.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from fastapi import Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.errors import QueryCanceled
from psycopg.rows import tuple_row

from src.core.logging import logger


@asynccontextmanager
async def open_checkpointer(conn_string: str) -> AsyncIterator[AsyncPostgresSaver]:
    """Open an ``AsyncPostgresSaver`` held for the whole app lifetime.

    ``AsyncPostgresSaver.from_conn_string`` is itself an async context manager
    that CLOSES its psycopg connection on ``__aexit__``, so we wrap it and keep
    it entered across the lifespan (the lifespan enters this CM manually and
    exits it on shutdown). ``setup()`` creates/migrates the LangGraph tables
    (idempotent).

    Args:
        conn_string: Raw psycopg URI (``postgresql://…`` — NOT the
            ``postgresql+psycopg://`` SQLAlchemy form), e.g.
            ``PostgresHandle.psycopg_url``.

    Yields a ready-to-use saver.
    """
    async with AsyncPostgresSaver.from_conn_string(conn_string) as saver:
        await saver.setup()  # creates/migrates LangGraph tables (idempotent)
        logger.info("Conversation checkpointer ready (PostgreSQL)")
        yield saver


def get_checkpointer(request: Request) -> BaseCheckpointSaver:
    """FastAPI dependency returning the app-wide checkpointer from ``app.state``.

    Set during ``lifespan`` startup (``AsyncPostgresSaver``). In tests the
    ``client`` fixture injects an ``InMemorySaver`` onto
    ``app.state.checkpointer``.
    """
    return request.app.state.checkpointer


# The latest checkpoint of each namespace of the thread: the only one read.
_LATEST = """
    SELECT DISTINCT ON (checkpoint_ns) checkpoint_ns, checkpoint_id, checkpoint
    FROM checkpoints WHERE thread_id = %(thread)s
    ORDER BY checkpoint_ns, checkpoint_id DESC
"""

# One channel of the thread's latest root checkpoint: its blob row when the
# saver wrote one (anything but None/str/int/float/bool), else its inline
# value in the checkpoint's own ``channel_values``.
_CHANNEL_SQL = """
    WITH latest AS (
        SELECT checkpoint_ns, checkpoint FROM checkpoints
        WHERE thread_id = %(thread)s AND checkpoint_ns = ''
        ORDER BY checkpoint_id DESC LIMIT 1
    )
    SELECT b.type, b.blob, latest.checkpoint -> 'channel_values' -> %(channel)s
    FROM latest
    LEFT JOIN checkpoint_blobs AS b
      ON b.thread_id = %(thread)s
     AND b.checkpoint_ns = latest.checkpoint_ns
     AND b.channel = %(channel)s
     AND b.version = latest.checkpoint -> 'channel_versions' ->> %(channel)s
"""


# Every stored version of one channel of the thread, overwritten in place.
_OVERWRITE_CHANNEL_SQL = """
    UPDATE checkpoint_blobs SET type = %(type)s, blob = %(blob)s
    WHERE thread_id = %(thread)s AND channel = %(channel)s
"""


async def overwrite_channel_value(
    checkpointer: BaseCheckpointSaver, thread_id: str, channel: str, value
) -> None:
    """Overwrite every stored version of ``channel`` on the thread with
    ``value``, in place: no checkpoint is created.

    This is how the pending-truncation key is cleared on the PostgreSQL
    saver. A clear through ``aupdate_state`` writes a NEW latest checkpoint
    built on the state it read -- under two separate lock acquisitions -- so
    a compaction (or any other thread writer) writing in between would lose
    its own checkpoint to the clear's. Rewriting the channel's blob rows is
    one statement under one lock acquisition: whatever checkpoint is or
    becomes the latest reads the overwritten value through its version
    reference, and no other channel (no message, no summary) is touched. Only
    valid for a channel this application alone writes, whose non-None values
    are never stored inline (a dict always gets a blob row); a value a
    checkpoint stores inline (an earlier clear's None) is already what a
    clear writes. Only for the single-connection ``AsyncPostgresSaver``
    (``TypeError`` otherwise, like ``prune_thread``).
    """
    if not isinstance(checkpointer, AsyncPostgresSaver):
        raise TypeError(f"no in-place channel write on a {type(checkpointer).__name__}")
    if not isinstance(checkpointer.conn, AsyncConnection):
        raise TypeError(
            f"the checkpointer holds a {type(checkpointer.conn).__name__}, not the single "
            f"AsyncConnection a channel is written on"
        )
    blob_type, blob = checkpointer.serde.dumps_typed(value)
    async with checkpointer.lock, checkpointer.conn.transaction():
        async with checkpointer.conn.cursor(row_factory=tuple_row) as cursor:
            await cursor.execute(
                _OVERWRITE_CHANNEL_SQL,
                {
                    "thread": str(thread_id),
                    "channel": channel,
                    "type": blob_type,
                    "blob": blob,
                },
            )


async def read_channel_value(
    checkpointer: BaseCheckpointSaver, thread_id: str, channel: str
) -> Optional[object]:
    """The value of ``channel`` on the thread's latest root checkpoint, or
    None: the channel was never written, holds None, or the thread has no
    checkpoint.

    One indexed read of one channel: ``aget_tuple`` would load and
    deserialize every channel of the checkpoint -- the whole message list --
    on the event loop, which a hot reader of one small key (the
    pending-truncation detection of ``fetch_messages`` and of every turn's
    start, ``AgentRunner.apending_truncation``) must not pay. The saver
    stores ``None``, ``str``, ``int``, ``float`` and ``bool`` inline in the
    checkpoint's own ``channel_values`` and everything else as a blob row
    keyed by the version the checkpoint reads: both are read here, the blob
    deserialized by the saver's own serde. Only for the single-connection
    ``AsyncPostgresSaver`` (``TypeError`` otherwise, like ``prune_thread``);
    runs under the saver's lock, like every read on its connection.
    """
    if not isinstance(checkpointer, AsyncPostgresSaver):
        raise TypeError(f"no targeted channel read on a {type(checkpointer).__name__}")
    if not isinstance(checkpointer.conn, AsyncConnection):
        raise TypeError(
            f"the checkpointer holds a {type(checkpointer.conn).__name__}, not the single "
            f"AsyncConnection a channel is read on"
        )
    async with checkpointer.lock, checkpointer.conn.cursor(row_factory=tuple_row) as cursor:
        await cursor.execute(_CHANNEL_SQL, {"thread": str(thread_id), "channel": channel})
        row = await cursor.fetchone()
    if row is None:
        return None
    blob_type, blob, inline = row
    if blob_type is not None and blob_type != "empty":
        return checkpointer.serde.loads_typed((blob_type, blob))
    return inline


# One batch per table: at most ``%(rows)s`` rows the latest checkpoints do not
# read, picked again by every batch (a turn may have written a newer
# checkpoint since the previous one), deleted by their primary key. The order
# of the tables matters to nobody: the blobs and the writes are told apart by
# the latest checkpoints alone, never by the older ones.
_BATCH_SQL = {
    # A message list (or any other non-primitive value) the kept checkpoint
    # does not read. A blob's key is (thread, namespace, channel, version),
    # with no checkpoint id: it is told apart by the versions the latest
    # checkpoint reads.
    "checkpoint_blobs": f"""
        WITH latest AS ({_LATEST}), doomed AS (
            SELECT b.checkpoint_ns, b.channel, b.version FROM checkpoint_blobs AS b
            WHERE b.thread_id = %(thread)s AND NOT EXISTS (
                SELECT 1 FROM latest
                WHERE latest.checkpoint_ns = b.checkpoint_ns
                  AND latest.checkpoint -> 'channel_versions' ->> b.channel = b.version
            )
            LIMIT %(rows)s
        )
        DELETE FROM checkpoint_blobs AS b USING doomed
        WHERE b.thread_id = %(thread)s AND b.checkpoint_ns = doomed.checkpoint_ns
          AND b.channel = doomed.channel AND b.version = doomed.version
    """,
    # The pending writes of an older step: older than the latest checkpoint
    # of their namespace (checkpoint ids are uuid6, ordered by time, the
    # order the saver itself reads the latest by). A write for a checkpoint
    # not written yet -- a step's write can reach the table before its
    # checkpoint -- is newer, and stays.
    "checkpoint_writes": f"""
        WITH latest AS ({_LATEST}), doomed AS (
            SELECT w.checkpoint_ns, w.checkpoint_id, w.task_id, w.idx
            FROM checkpoint_writes AS w
            JOIN latest ON latest.checkpoint_ns = w.checkpoint_ns
            WHERE w.thread_id = %(thread)s AND w.checkpoint_id < latest.checkpoint_id
            LIMIT %(rows)s
        )
        DELETE FROM checkpoint_writes AS w USING doomed
        WHERE w.thread_id = %(thread)s AND w.checkpoint_ns = doomed.checkpoint_ns
          AND w.checkpoint_id = doomed.checkpoint_id AND w.task_id = doomed.task_id
          AND w.idx = doomed.idx
    """,
    "checkpoints": f"""
        WITH latest AS ({_LATEST}), doomed AS (
            SELECT c.checkpoint_ns, c.checkpoint_id FROM checkpoints AS c
            WHERE c.thread_id = %(thread)s AND NOT EXISTS (
                SELECT 1 FROM latest
                WHERE latest.checkpoint_ns = c.checkpoint_ns
                  AND latest.checkpoint_id = c.checkpoint_id
            )
            LIMIT %(rows)s
        )
        DELETE FROM checkpoints AS c USING doomed
        WHERE c.thread_id = %(thread)s AND c.checkpoint_ns = doomed.checkpoint_ns
          AND c.checkpoint_id = doomed.checkpoint_id
    """,
}

# How long one batch may run (``SET LOCAL statement_timeout``, milliseconds),
# a wait for a row lock included: past it the server cancels the statement,
# the batch's transaction rolls back and the batch is tried again smaller.
# Every read and write of the saver waits for the batch in flight (they share
# its lock), so this is the longest any of them waits for a deletion.
PRUNE_BATCH_TIMEOUT_MS = 1000
# Rows the first batch of a table deletes. A batch that took longer than
# ``PRUNE_BATCH_TARGET_S`` halves the next one, one under a quarter of it
# doubles it, up to ``PRUNE_BATCH_MAX_ROWS``; a batch past the timeout
# quarters it and caps it there for the rest of the call. Measured on the
# real cluster: a message-list version of a 300-turn thread (609 KB, not
# compressible) takes about 1 ms to delete.
PRUNE_BATCH_ROWS = 128
PRUNE_BATCH_MAX_ROWS = 1024
PRUNE_BATCH_TARGET_S = 0.2


@dataclass(frozen=True)
class PruneOutcome:
    """What ``prune_thread`` did: the rows deleted per table, and whether
    nothing is left to delete (``False``: its budget ran out first)."""

    deleted: dict[str, int]
    finished: bool


async def prune_thread(
    checkpointer: BaseCheckpointSaver, thread_id: str, budget_s: Optional[float] = None
) -> PruneOutcome:
    """Delete every checkpoint of the thread ``thread_id`` but the latest of
    each namespace, with the blobs and pending writes only they read, in
    batches; no batch starts once ``budget_s`` seconds have passed (no bound
    when None: the caller bounds the call).

    The latest checkpoint, its blobs and its pending writes are left as they
    are: the thread reads exactly as before, and goes on from there. Nothing
    reads an older checkpoint (no time travel, no state history), and the
    message list is a plain reducer channel (``add_messages``) stored whole
    in each version, so no older row is needed to rebuild the latest state.
    Other threads are never touched: every statement is scoped by
    ``thread_id``.

    langgraph-checkpoint-postgres has no prune (``aprune`` is the base
    class's ``NotImplementedError``), hence the SQL. Each batch is one
    transaction on the saver's connection under the saver's own lock -- the
    one every read and write of the saver takes on that single connection --
    so no checkpoint is written halfway through a batch, and each batch picks
    the latest checkpoint again: a turn of the same conversation may write
    between two batches, and what it reads then is kept. The lock is taken
    per batch, never across the call: the reads and writes of the other
    conversations go between two batches. A batch is bounded by
    ``PRUNE_BATCH_TIMEOUT_MS``; one past it rolls back and is tried again
    with fewer rows, and a single row past it raises the server's
    ``QueryCanceled``. A batch that commits stays deleted: a call cut short
    (its budget, a cancellation, an error) keeps what it deleted, and the
    next call goes on from there. A cancellation rolls the batch in flight
    back (psycopg cancels its statement on the server first).

    Coupled to how ``open_checkpointer`` builds the saver:
    ``AsyncPostgresSaver.from_conn_string`` holds ONE ``AsyncConnection``
    (``checkpointer.conn``), which ``checkpointer.lock`` serializes. A saver
    built on a pool would take a connection per call, outside that lock, so
    a checkpoint could be written in the middle of a batch: such a saver is
    refused (``TypeError``) before anything is deleted. Running on that
    connection, the deletion opens none of its own
    (``src/launcher/postgres_settings.py``, ``CHECKPOINTER_CONNECTIONS``).
    """
    if not isinstance(checkpointer, AsyncPostgresSaver):
        # The in-memory saver the tests inject: nothing of it is on disk.
        return PruneOutcome({}, True)
    if not isinstance(checkpointer.conn, AsyncConnection):
        raise TypeError(
            f"the checkpointer holds a {type(checkpointer.conn).__name__}, not the single "
            f"AsyncConnection its older checkpoints are deleted on"
        )
    deadline = None if budget_s is None else time.monotonic() + budget_s
    deleted = dict.fromkeys(_BATCH_SQL, 0)
    rows, ceiling = PRUNE_BATCH_ROWS, PRUNE_BATCH_MAX_ROWS
    for table, statement in _BATCH_SQL.items():
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                return PruneOutcome(deleted, False)
            started = time.monotonic()
            try:
                count = await _delete_batch(checkpointer, statement, str(thread_id), rows)
            except QueryCanceled:
                # Past the statement timeout: rolled back, nothing deleted.
                if rows == 1:
                    raise
                rows = ceiling = max(1, rows // 4)
                continue
            deleted[table] += count
            if count < rows:
                break
            elapsed = time.monotonic() - started
            if elapsed > PRUNE_BATCH_TARGET_S:
                rows = max(1, rows // 2)
            elif elapsed < PRUNE_BATCH_TARGET_S / 4:
                rows = min(ceiling, rows * 2)
    return PruneOutcome(deleted, True)


async def _delete_batch(
    checkpointer: AsyncPostgresSaver, statement: str, thread_id: str, rows: int
) -> int:
    """One batch of ``statement``: its own transaction under the saver's
    lock, bounded by ``PRUNE_BATCH_TIMEOUT_MS``; returns the rows deleted."""
    async with checkpointer.lock, checkpointer.conn.transaction():
        async with checkpointer.conn.cursor(row_factory=tuple_row) as cursor:
            await cursor.execute(f"SET LOCAL statement_timeout = {int(PRUNE_BATCH_TIMEOUT_MS)}")
            await cursor.execute(statement, {"thread": thread_id, "rows": rows})
            return cursor.rowcount


async def keep_latest_checkpoint(checkpointer: BaseCheckpointSaver, thread_id: str) -> dict:
    """Delete every checkpoint of the thread ``thread_id`` but the latest of
    each namespace, with the blobs and pending writes only they read, to the
    end (``prune_thread`` without a budget: the caller bounds the call);
    returns the rows deleted per table (``{}`` for a saver that is not
    PostgreSQL). Raises what the database raises, and ``TypeError`` for a
    saver that is not on one connection; the batches committed before stay
    deleted."""
    return (await prune_thread(checkpointer, thread_id)).deleted
