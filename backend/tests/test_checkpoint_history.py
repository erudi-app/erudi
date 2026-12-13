"""A thread's older checkpoints: ``keep_latest_checkpoint``.

The LangGraph ``AsyncPostgresSaver`` keeps every checkpoint of a thread, each
with the full message list it held (``checkpoint_blobs``) and the pending
writes of its step (``checkpoint_writes``). A take-back or a regenerate
removes messages from the latest state only; ``keep_latest_checkpoint`` then
deletes everything older, so the removed text is in no row of the thread.

Run against the real throwaway cluster, on thread ids no conversation uses.
"""

from __future__ import annotations

import asyncio
import uuid

import psycopg
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.checkpoint import keep_latest_checkpoint, open_checkpointer
from src.agents.middleware import CompactionState
from src.agents.runner import COMPACTION_PAUSE_KEY
from tests._helpers import ToolableFakeChatModel
from tests.test_ephemeral_conversations import checkpointer_tables  # noqa: F401

pytestmark = pytest.mark.integration

SECRET = "zebra-cobalt-7731"
TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


def _config(thread_id: str, ns: str = "") -> dict:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns}}


def _agent(saver):
    return create_agent(
        ToolableFakeChatModel(messages=iter([])),
        tools=[],
        checkpointer=saver,
        state_schema=CompactionState,
    )


async def _write(saver, thread_id: str, values: dict) -> None:
    await _agent(saver).aupdate_state(_config(thread_id), values, as_node="model")


async def rows_holding(url: str, thread_id: str, needle: str) -> dict[str, int]:
    """How many rows of each checkpointer table, for ``thread_id``, hold
    ``needle`` -- in a checkpoint's JSON or metadata, or in a blob's bytes
    (the serializer writes text as UTF-8)."""
    found = {}
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        cursor = await conn.execute(
            "SELECT count(*) FROM checkpoints WHERE thread_id = %s "
            "AND (strpos(checkpoint::text, %s) > 0 OR strpos(metadata::text, %s) > 0)",
            (thread_id, needle, needle),
        )
        found["checkpoints"] = (await cursor.fetchone())[0]
        for table in ("checkpoint_blobs", "checkpoint_writes"):
            cursor = await conn.execute(
                f"SELECT count(*) FROM {table} WHERE thread_id = %s "
                "AND blob IS NOT NULL AND position(%s::bytea IN blob) > 0",
                (thread_id, needle.encode()),
            )
            found[table] = (await cursor.fetchone())[0]
    return found


async def row_counts(url: str, thread_id: str) -> dict[str, int]:
    counts = {}
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        for table in TABLES:
            cursor = await conn.execute(
                f"SELECT count(*) FROM {table} WHERE thread_id = %s", (thread_id,)
            )
            counts[table] = (await cursor.fetchone())[0]
    return counts


@pytest.fixture
def threads():
    return f"history-{uuid.uuid4()}", f"other-{uuid.uuid4()}"


async def _seed_removed_turn(saver, thread_id: str) -> None:
    """A thread whose last exchange held ``SECRET``, then was removed by id
    (as a take-back writes it), with a pending write on an older checkpoint
    (a step that finished while nobody read its stream)."""
    await _write(
        saver,
        thread_id,
        {
            "messages": [HumanMessage("q1", id="h1"), AIMessage("a1", id="a1")],
            COMPACTION_PAUSE_KEY: "h1",
        },
    )
    await _write(
        saver,
        thread_id,
        {"messages": [HumanMessage(f"q2 {SECRET}", id="h2"), AIMessage(f"a2 {SECRET}", id="a2")]},
    )
    older = await saver.aget_tuple(_config(thread_id))
    await saver.aput_writes(
        older.config, [("messages", [AIMessage(f"pending {SECRET}", id="p")])], "task-1"
    )
    await _write(saver, thread_id, {"messages": [RemoveMessage(id="h2"), RemoveMessage(id="a2")]})


@pytest.mark.usefixtures("checkpointer_tables")
class TestKeepLatestCheckpoint:
    async def test_only_the_latest_checkpoint_and_what_it_reads_are_left(
        self, pg_test_cluster, threads
    ):
        url = pg_test_cluster.psycopg_url
        thread, other = threads
        async with open_checkpointer(url) as saver:
            try:
                await _seed_removed_turn(saver, thread)
                before = await saver.aget_tuple(_config(thread))
                rows_before = await row_counts(url, thread)
                # The older checkpoints hold the removed exchange; the
                # latest does not.
                assert sum((await rows_holding(url, thread, SECRET)).values()) > 0
                assert SECRET not in str(before.checkpoint["channel_values"])

                deleted = await keep_latest_checkpoint(saver, thread)

                after = await saver.aget_tuple(_config(thread))
                assert after.config == before.config
                assert after.checkpoint["channel_values"] == before.checkpoint["channel_values"]
                assert after.pending_writes == before.pending_writes
                assert await rows_holding(url, thread, SECRET) == dict.fromkeys(TABLES, 0)
                rows_after = await row_counts(url, thread)
                assert rows_after["checkpoints"] == 1
                assert rows_before["checkpoints"] == 3
                assert deleted == {
                    table: rows_before[table] - rows_after[table] for table in TABLES
                }
                assert deleted["checkpoint_blobs"] >= 1
                assert deleted["checkpoint_writes"] >= 1
            finally:
                await saver.adelete_thread(thread)

    async def test_the_state_and_the_compaction_pause_survive_and_the_thread_goes_on(
        self, pg_test_cluster, threads
    ):
        url = pg_test_cluster.psycopg_url
        thread, _ = threads
        async with open_checkpointer(url) as saver:
            try:
                await _seed_removed_turn(saver, thread)
                await keep_latest_checkpoint(saver, thread)

                state = await _agent(saver).aget_state(_config(thread))
                assert [(m.type, m.content) for m in state.values["messages"]] == [
                    ("human", "q1"),
                    ("ai", "a1"),
                ]
                assert state.values[COMPACTION_PAUSE_KEY] == "h1"

                await _write(saver, thread, {"messages": [HumanMessage("q3", id="h3")]})
                state = await _agent(saver).aget_state(_config(thread))
                assert [m.content for m in state.values["messages"]] == ["q1", "a1", "q3"]
            finally:
                await saver.adelete_thread(thread)

    async def test_another_thread_is_never_touched(self, pg_test_cluster, threads):
        url = pg_test_cluster.psycopg_url
        thread, other = threads
        async with open_checkpointer(url) as saver:
            try:
                await _seed_removed_turn(saver, thread)
                await _seed_removed_turn(saver, other)
                other_rows = await row_counts(url, other)
                other_secret = await rows_holding(url, other, SECRET)

                await keep_latest_checkpoint(saver, thread)

                assert await row_counts(url, other) == other_rows
                assert await rows_holding(url, other, SECRET) == other_secret
            finally:
                await saver.adelete_thread(thread)
                await saver.adelete_thread(other)

    async def test_each_namespace_keeps_its_own_latest_checkpoint(self, pg_test_cluster, threads):
        url = pg_test_cluster.psycopg_url
        thread, _ = threads
        async with open_checkpointer(url) as saver:
            try:
                await _write(saver, thread, {"messages": [HumanMessage("q", id="h")]})
                await _write(saver, thread, {"messages": [AIMessage("a", id="a")]})
                parent = None
                for _ in range(2):
                    checkpoint = empty_checkpoint()
                    config = _config(thread, "sub")
                    if parent is not None:
                        config["configurable"]["checkpoint_id"] = parent
                    written = await saver.aput(config, checkpoint, {"source": "loop"}, {})
                    parent = written["configurable"]["checkpoint_id"]

                await keep_latest_checkpoint(saver, thread)

                async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
                    cursor = await conn.execute(
                        "SELECT checkpoint_ns, checkpoint_id FROM checkpoints "
                        "WHERE thread_id = %s ORDER BY checkpoint_ns",
                        (thread,),
                    )
                    kept = await cursor.fetchall()
                assert [ns for ns, _ in kept] == ["", "sub"]
                assert kept[1][1] == parent
                assert (await saver.aget_tuple(_config(thread, "sub"))) is not None
                messages = (await saver.aget_tuple(_config(thread))).checkpoint["channel_values"][
                    "messages"
                ]
                assert [m.content for m in messages] == ["q", "a"]
            finally:
                await saver.adelete_thread(thread)

    async def test_a_thread_without_checkpoints_deletes_nothing(self, pg_test_cluster, threads):
        thread, _ = threads
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            deleted = await keep_latest_checkpoint(saver, thread)

        assert deleted == dict.fromkeys(TABLES, 0)

    async def test_a_deletion_cut_short_deletes_nothing_and_the_saver_goes_on(
        self, pg_test_cluster, threads
    ):
        """The runner bounds the deletion (``asyncio.wait_for``): cancelled
        while its first batch waits on a lock, the batch's transaction rolls
        back and the saver's connection still serves the next read and
        write."""
        url = pg_test_cluster.psycopg_url
        thread, _ = threads
        async with open_checkpointer(url) as saver:
            try:
                await _seed_removed_turn(saver, thread)
                rows_before = await row_counts(url, thread)
                async with await psycopg.AsyncConnection.connect(url) as blocker:
                    await blocker.execute(
                        "SELECT 1 FROM checkpoint_blobs WHERE thread_id = %s FOR UPDATE",
                        (thread,),
                    )
                    with pytest.raises(TimeoutError):
                        await asyncio.wait_for(keep_latest_checkpoint(saver, thread), 0.5)
                    await blocker.rollback()

                assert await row_counts(url, thread) == rows_before
                await _write(saver, thread, {"messages": [HumanMessage("q3", id="h3")]})
                state = await _agent(saver).aget_state(_config(thread))
                assert [m.content for m in state.values["messages"]] == ["q1", "a1", "q3"]
                await keep_latest_checkpoint(saver, thread)
                assert await rows_holding(url, thread, SECRET) == dict.fromkeys(TABLES, 0)
            finally:
                await saver.adelete_thread(thread)

    async def test_a_saver_on_anything_but_one_connection_is_refused(
        self, pg_test_cluster, threads
    ):
        """The deletion holds the saver's lock around a transaction on its
        connection: a saver built on a pool (whose ``conn`` is no
        ``AsyncConnection``) would run it outside that lock. Refused, nothing
        deleted."""
        url = pg_test_cluster.psycopg_url
        thread, _ = threads
        async with open_checkpointer(url) as saver:
            try:
                await _seed_removed_turn(saver, thread)
                rows_before = await row_counts(url, thread)
                connection, saver.conn = saver.conn, object()
                try:
                    with pytest.raises(TypeError):
                        await keep_latest_checkpoint(saver, thread)
                finally:
                    saver.conn = connection
                assert await row_counts(url, thread) == rows_before
            finally:
                await saver.adelete_thread(thread)

    async def test_the_in_memory_saver_is_left_as_it_is(self):
        saver = InMemorySaver()
        await _write(saver, "t", {"messages": [HumanMessage("q", id="h")]})
        await _write(saver, "t", {"messages": [AIMessage("a", id="a")]})
        history = [c async for c in saver.alist(_config("t"))]

        assert await keep_latest_checkpoint(saver, "t") == {}
        assert [c async for c in saver.alist(_config("t"))] == history
