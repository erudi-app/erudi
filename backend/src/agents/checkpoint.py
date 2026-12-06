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
checkpoint is ever read. A take-back or a regenerate removes messages from
that latest state, then ``keep_latest_checkpoint`` deletes the older ones,
which still hold the removed text, once the conversation is free again.

The saver is held open for the whole application lifetime (FastAPI
``lifespan`` enters the CM on startup and exits it on shutdown, BEFORE the
cluster stops) and exposed on ``app.state.checkpointer``; endpoints reach it
via ``get_checkpointer``. In tests the ``client`` fixture injects an
``InMemorySaver``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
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

# In this order: the blobs and the writes are told apart by the checkpoints
# kept, which the last statement leaves in place.
_KEEP_LATEST_SQL = {
    # A message list (or any other non-primitive value) the kept checkpoint
    # does not read.
    "checkpoint_blobs": f"""
        WITH latest AS ({_LATEST})
        DELETE FROM checkpoint_blobs AS b
        WHERE b.thread_id = %(thread)s AND NOT EXISTS (
            SELECT 1 FROM latest
            WHERE latest.checkpoint_ns = b.checkpoint_ns
              AND latest.checkpoint -> 'channel_versions' ->> b.channel = b.version
        )
    """,
    # The pending writes of an older step.
    "checkpoint_writes": f"""
        WITH latest AS ({_LATEST})
        DELETE FROM checkpoint_writes AS w
        WHERE w.thread_id = %(thread)s AND NOT EXISTS (
            SELECT 1 FROM latest
            WHERE latest.checkpoint_ns = w.checkpoint_ns
              AND latest.checkpoint_id = w.checkpoint_id
        )
    """,
    "checkpoints": f"""
        WITH latest AS ({_LATEST})
        DELETE FROM checkpoints AS c
        WHERE c.thread_id = %(thread)s AND NOT EXISTS (
            SELECT 1 FROM latest
            WHERE latest.checkpoint_ns = c.checkpoint_ns
              AND latest.checkpoint_id = c.checkpoint_id
        )
    """,
}


async def keep_latest_checkpoint(checkpointer: BaseCheckpointSaver, thread_id: str) -> dict:
    """Delete every checkpoint of the thread ``thread_id`` but the latest of
    each namespace, with the blobs and pending writes only they read; returns
    the rows deleted per table (``{}`` for a saver that is not PostgreSQL).

    The latest checkpoint, its blobs and its pending writes are left as they
    are: the thread reads exactly as before, and goes on from there. Nothing
    reads an older checkpoint (no time travel, no state history), and the
    message list is a plain reducer channel (``add_messages``) stored whole
    in each version, so no older row is needed to rebuild the latest state.
    Other threads are never touched: every statement is scoped by
    ``thread_id``.

    langgraph-checkpoint-postgres has no prune (``aprune`` is the base
    class's ``NotImplementedError``), hence the SQL. It runs in one
    transaction under the saver's own lock -- the one every read and write
    of the saver takes on its single connection -- so no checkpoint is
    written halfway through it. Raises what the database raises; the
    transaction then rolls back and nothing is deleted.

    Coupled to how ``open_checkpointer`` builds the saver:
    ``AsyncPostgresSaver.from_conn_string`` holds ONE ``AsyncConnection``
    (``checkpointer.conn``), which ``checkpointer.lock`` serializes. A saver
    built on a pool would take a connection per call, outside that lock, so
    a checkpoint could be written in the middle of the deletion: such a saver
    is refused (``TypeError``) before anything is deleted.
    """
    if not isinstance(checkpointer, AsyncPostgresSaver):
        # The in-memory saver the tests inject: nothing of it is on disk.
        return {}
    if not isinstance(checkpointer.conn, AsyncConnection):
        raise TypeError(
            f"the checkpointer holds a {type(checkpointer.conn).__name__}, not the single "
            f"AsyncConnection its older checkpoints are deleted on"
        )
    deleted = {}
    async with checkpointer.lock, checkpointer.conn.transaction():
        async with checkpointer.conn.cursor(row_factory=tuple_row) as cursor:
            for table, statement in _KEEP_LATEST_SQL.items():
                await cursor.execute(statement, {"thread": str(thread_id)})
                deleted[table] = cursor.rowcount
    return deleted
