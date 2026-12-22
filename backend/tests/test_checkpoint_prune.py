"""The older checkpoints of a thread go after every turn (#815).

Every turn writes new checkpoints, each holding the whole message list as it
was then, and only the latest is ever read. A turn that ends normally queues
a prune of its thread (``src.domains.conversations.checkpoint_prunes``): one
worker for the whole process runs the passes one at a time, about
``PRUNE_PASS_SECONDS`` of work each, and a turn that ends while its own
thread's pass runs gets one more pass after it. A pass works in batches
(``src.agents.checkpoint.prune_thread``), each its own transaction under the
saver's lock with a statement timeout: a batch past it is rolled back and
retried smaller, and every batch that commits stays deleted, so a thread too
large for one pass finishes over the next ones. The shutdown asks the worker
to stop as its lifespan begins, and waits for it, bounded from that request,
before the ephemeral purge and the checkpointer close.

Run against the real throwaway cluster, on thread ids no other test uses. A
slow disk is played by a statement trigger that sleeps in every DELETE of the
threads under test (``_slow_deletes``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid

import psycopg
import pytest
from fastapi import FastAPI
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.base.id import uuid6

import src.agents.checkpoint as checkpoint_module
import src.domains.conversations.checkpoint_prunes as prunes_module
from src.agents.checkpoint import (
    PruneOutcome,
    keep_latest_checkpoint,
    open_checkpointer,
    prune_thread,
)
from src.agents.middleware import CompactionState
from src.agents.runner import AgentRunner
from src.core import api, config
from src.domains.conversations.checkpoint_prunes import (
    CHECKPOINT_PRUNE_CANCEL_SECONDS,
    cancel_checkpoint_prunes,
    checkpoint_prunes,
    request_checkpoint_prune_cancel,
)
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import conversation_turns
from tests._helpers import ToolableFakeChatModel
from tests.test_checkpoint_history import TABLES, _config, _write, row_counts
from tests.test_download_stop import TestLifespanStopsDownloadsFirst as _LifespanHarness
from tests.test_ephemeral_conversations import checkpointer_tables  # noqa: F401
from tests.test_retract_turn import _answers, _send
from tests.test_turn_lifecycle import (
    TURN_1,
    TURN_2,
    TURN_3,
    _FakeEngine,
    _consume,
    _HangingModel,
    _model,
    _rows,
    _thread,
    settle_checkpoint_prunes,
)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("checkpointer_tables")]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)


@pytest.fixture
def thread():
    return f"prune-{uuid.uuid4()}"


@contextlib.asynccontextmanager
async def _slow_deletes(url: str, thread_ids, seconds: float, over_rows: int = 0):
    """Every DELETE statement that removes more than ``over_rows`` rows of the
    threads ``thread_ids`` (one id or several) from a checkpointer table
    takes ``seconds`` more: a slow disk, played the same way on every
    machine."""
    if isinstance(thread_ids, str):
        thread_ids = [thread_ids]
    listed = ", ".join(f"'{thread_id}'" for thread_id in thread_ids)
    name = f"erudi_test_slow_{uuid.uuid4().hex[:12]}"
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        await conn.execute(
            f"""
            CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                IF (SELECT count(*) FROM gone WHERE thread_id IN ({listed})) > {over_rows}
                THEN
                    PERFORM pg_sleep({seconds});
                END IF;
                RETURN NULL;
            END $$
            """
        )
        for table in TABLES:
            await conn.execute(
                f"CREATE TRIGGER {name}_{table} AFTER DELETE ON {table} "
                f"REFERENCING OLD TABLE AS gone FOR EACH STATEMENT EXECUTE FUNCTION {name}()"
            )
        try:
            yield
        finally:
            for table in TABLES:
                await conn.execute(f"DROP TRIGGER IF EXISTS {name}_{table} ON {table}")
            await conn.execute(f"DROP FUNCTION IF EXISTS {name}()")


async def _seed_long_thread(saver, thread_id: str, turns: int, start: int = 0) -> None:
    """A thread of ``turns`` exchanges, one checkpoint and one message-list
    version each, all but the last never read again."""
    for n in range(start, start + turns):
        await _write(
            saver,
            thread_id,
            {"messages": [HumanMessage(f"q{n}", id=f"h{n}"), AIMessage(f"a{n}", id=f"a{n}")]},
        )


async def _unreferenced(url: str, thread_id: str) -> dict[str, int]:
    """The blobs of ``thread_id`` the latest checkpoint of their namespace
    does not read, and its pending writes older than that checkpoint."""
    latest = (
        "SELECT DISTINCT ON (checkpoint_ns) checkpoint_ns, checkpoint_id, checkpoint "
        "FROM checkpoints WHERE thread_id = %(t)s ORDER BY checkpoint_ns, checkpoint_id DESC"
    )
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        blobs = await conn.execute(
            f"WITH latest AS ({latest}) SELECT count(*) FROM checkpoint_blobs b "
            "WHERE b.thread_id = %(t)s AND NOT EXISTS (SELECT 1 FROM latest l "
            "WHERE l.checkpoint_ns = b.checkpoint_ns "
            "AND l.checkpoint -> 'channel_versions' ->> b.channel = b.version)",
            {"t": thread_id},
        )
        writes = await conn.execute(
            f"WITH latest AS ({latest}) SELECT count(*) FROM checkpoint_writes w "
            "JOIN latest l ON l.checkpoint_ns = w.checkpoint_ns "
            "WHERE w.thread_id = %(t)s AND w.checkpoint_id < l.checkpoint_id",
            {"t": thread_id},
        )
        return {
            "checkpoint_blobs": (await blobs.fetchone())[0],
            "checkpoint_writes": (await writes.fetchone())[0],
        }


async def _messages(saver, thread_id: str) -> list:
    tup = await saver.aget_tuple(_config(thread_id))
    return [(m.type, m.content) for m in tup.checkpoint["channel_values"]["messages"]]


async def _until(predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not await predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.05)


@pytest.fixture
def small_batches(monkeypatch):
    """Batches of 4 rows at most, so a thread of a few dozen checkpoints
    takes many of them."""
    monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_ROWS", 4)
    monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_MAX_ROWS", 4)


@pytest.fixture
def scheduled(monkeypatch):
    """Every prune a turn asks for, as the registry answered (``None`` for
    one it refused)."""
    calls: list = []
    original = checkpoint_prunes.schedule

    def spy(checkpointer, conversation_id):
        task = original(checkpointer, conversation_id)
        calls.append((conversation_id, task))
        return task

    monkeypatch.setattr(checkpoint_prunes, "schedule", spy)
    return calls


# =====================================================================
# After every turn
# =====================================================================


class TestAfterEveryTurn:
    async def test_a_normal_turn_prunes_its_thread_to_one_checkpoint_per_namespace(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine, scheduled
    ):
        url = pg_test_cluster.psycopg_url
        _answers(monkeypatch, "A1", "A2")
        async with open_checkpointer(url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            thread_id = str(conversation.id)
            try:
                # ``_send`` waits for the prune its turn queued.
                events = await _send(service, conversation.id, "q1", TURN_1)
                assert events[-1]["t"] == "done"
                assert (await row_counts(url, thread_id))["checkpoints"] == 1

                await _send(service, conversation.id, "q2", TURN_2)

                counts = await row_counts(url, thread_id)
                unreferenced = await _unreferenced(url, thread_id)
                messages = await _messages(saver, thread_id)
            finally:
                await saver.adelete_thread(thread_id)

        assert [cid for cid, task in scheduled] == [conversation.id, conversation.id]
        assert all(task is not None and not task.cancelled() for _, task in scheduled)
        assert counts["checkpoints"] == 1
        # What is left is what the latest checkpoint reads.
        assert unreferenced == {"checkpoint_blobs": 0, "checkpoint_writes": 0}
        assert messages == [("human", "q1"), ("ai", "A1"), ("human", "q2"), ("ai", "A2")]

    async def test_the_conversation_reloads_intact_and_goes_on_after_the_prune(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine
    ):
        url = pg_test_cluster.psycopg_url
        _answers(monkeypatch, "A1", "A2", "A3")
        async with open_checkpointer(url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            thread_id = str(conversation.id)
            await _send(service, conversation.id, "q1", TURN_1)
            await _send(service, conversation.id, "q2", TURN_2)
            assert (await row_counts(url, thread_id))["checkpoints"] == 1
        # Another saver, as after a restart: the thread is read from disk.
        async with open_checkpointer(url) as reopened:
            service = ConversationService(test_db_session, reopened)
            try:
                before = await _thread(reopened, conversation.id)
                await _send(service, conversation.id, "q3", TURN_3)
                after = await _thread(reopened, conversation.id)
                counts = await row_counts(url, thread_id)
            finally:
                await reopened.adelete_thread(thread_id)

        assert [(m.type, m.content) for m in before] == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2"),
            ("ai", "A2"),
        ]
        assert [(m.type, m.content) for m in after] == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2"),
            ("ai", "A2"),
            ("human", "q3"),
            ("ai", "A3"),
        ]
        assert after[4].id == TURN_3
        assert counts["checkpoints"] == 1
        assert _rows(service, conversation.id)[-2:] == [("user", "q3"), ("llm", "A3")]

    async def test_a_stopped_turn_does_not_prune(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine, scheduled
    ):
        url = pg_test_cluster.psycopg_url
        called = asyncio.Event()
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), called=called))
        async with open_checkpointer(url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            try:
                events: list = []
                task, holder = _consume(
                    service,
                    conversation.id,
                    ConversationQuery(question="A long one", client_turn_id=TURN_1),
                    events,
                )
                await asyncio.wait_for(called.wait(), 5)
                holder["scope"].cancel()
                await asyncio.wait_for(task, 10)
            finally:
                await saver.adelete_thread(str(conversation.id))

        assert scheduled == []

    async def test_a_turn_the_backend_stops_does_not_prune(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine, scheduled
    ):
        url = pg_test_cluster.psycopg_url
        called = asyncio.Event()
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), called=called))
        async with open_checkpointer(url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            try:
                events: list = []
                task, _ = _consume(
                    service,
                    conversation.id,
                    ConversationQuery(question="A long one", client_turn_id=TURN_1),
                    events,
                )
                await asyncio.wait_for(called.wait(), 5)
                conversation_turns.interrupt_turns()
                await asyncio.wait_for(task, 10)
            finally:
                await saver.adelete_thread(str(conversation.id))

        assert events[-1]["t"] == "done"
        assert scheduled == []


# =====================================================================
# The registry
# =====================================================================


class TestTheRegistry:
    async def test_one_prune_runs_at_a_time_for_the_whole_process(
        self, pg_test_cluster, small_batches
    ):
        """Several conversations ending together: their prunes run one after
        the other, so another conversation's read of the saver waits for one
        batch at most, never for one batch of each."""
        url = pg_test_cluster.psycopg_url
        threads = [f"prune-many-{n}-{uuid.uuid4()}" for n in range(6)]
        other = f"other-{uuid.uuid4()}"
        async with open_checkpointer(url) as saver:
            try:
                for thread_id in threads:
                    await _seed_long_thread(saver, thread_id, 3)
                await _seed_long_thread(saver, other, 1)
                async with _slow_deletes(url, threads, 0.3):
                    for thread_id in threads:
                        assert checkpoint_prunes.schedule(saver, thread_id) is not None
                    assert len(checkpoint_prunes.running()) == 1
                    await asyncio.sleep(0.5)
                    waits = []
                    for _ in range(4):
                        started = time.monotonic()
                        await saver.aget_tuple(_config(other))
                        waits.append(time.monotonic() - started)
                        await asyncio.sleep(0.1)
                    await settle_checkpoint_prunes()
                counts = [await row_counts(url, thread_id) for thread_id in threads]
            finally:
                for thread_id in [*threads, other]:
                    await saver.adelete_thread(thread_id)

        assert max(waits) < 1.0
        assert [c["checkpoints"] for c in counts] == [1] * len(threads)

    async def test_a_thread_written_during_its_own_prune_gets_one_more_pass(
        self, pg_test_cluster, thread, small_batches, monkeypatch
    ):
        """A turn that ends while its thread's pass runs: the pass may have
        gone past the blobs the newer checkpoint no longer reads, so one
        more pass follows it, and nothing the latest checkpoint does not
        read is left. The pass budget is lifted: the slowed deletes would
        otherwise end a pass on its budget on a slow runner, which is the
        budget's own test, not this one."""
        monkeypatch.setattr(checkpoint_prunes, "PRUNE_PASS_SECONDS", 120.0)
        url = pg_test_cluster.psycopg_url
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 24)
                async with _slow_deletes(url, thread, 0.15):
                    assert checkpoint_prunes.schedule(saver, thread) is not None

                    async def in_the_checkpoints_table():
                        left = await _unreferenced(url, thread)
                        counts = await row_counts(url, thread)
                        return left["checkpoint_blobs"] == 0 and counts["checkpoints"] > 8

                    # The pass is past the blobs, deleting the checkpoints.
                    await _until(in_the_checkpoints_table)
                    # A turn of the same conversation ends meanwhile.
                    await _seed_long_thread(saver, thread, 2, start=100)
                    checkpoint_prunes.schedule(saver, thread)
                    await settle_checkpoint_prunes()
                counts = await row_counts(url, thread)
                left = await _unreferenced(url, thread)
                messages = await _messages(saver, thread)
            finally:
                await saver.adelete_thread(thread)

        assert counts["checkpoints"] == 1
        assert left == {"checkpoint_blobs": 0, "checkpoint_writes": 0}
        assert messages[-2:] == [("human", "q101"), ("ai", "a101")]

    async def test_no_prune_starts_once_the_backend_is_stopping(self, pg_test_cluster, thread):
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            conversation_turns.interrupt_turns()

            assert checkpoint_prunes.schedule(saver, thread) is None

    async def test_no_prune_starts_once_their_cancel_was_asked_for(self, pg_test_cluster, thread):
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            request_checkpoint_prune_cancel()

            assert checkpoint_prunes.schedule(saver, thread) is None

    async def test_the_in_memory_saver_gets_no_prune(self):
        from langgraph.checkpoint.memory import InMemorySaver

        assert checkpoint_prunes.schedule(InMemorySaver(), "1") is None

    async def test_a_pass_that_fails_is_one_warning(
        self, pg_test_cluster, thread, monkeypatch, caplog
    ):
        async def broken(checkpointer, thread_id, budget_s=None):
            raise RuntimeError("disk gone")

        monkeypatch.setattr(prunes_module, "prune_thread", broken)
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            with caplog.at_level(logging.DEBUG, logger="erudi"):
                checkpoint_prunes.schedule(saver, thread)
                await settle_checkpoint_prunes()

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert thread in warnings[0].getMessage()
        assert "older checkpoints" in warnings[0].getMessage()
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    async def test_a_routine_pass_logs_at_debug_only(self, pg_test_cluster, thread, caplog):
        url = pg_test_cluster.psycopg_url
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 3)
                with caplog.at_level(logging.DEBUG, logger="erudi"):
                    checkpoint_prunes.schedule(saver, thread)
                    await settle_checkpoint_prunes()
            finally:
                await saver.adelete_thread(thread)

        mine = [r for r in caplog.records if thread in r.getMessage()]
        assert mine
        assert all(r.levelno == logging.DEBUG for r in mine)


# =====================================================================
# The batches
# =====================================================================


class TestTheBatches:
    async def test_a_large_thread_finishes_over_two_passes(
        self, pg_test_cluster, thread, small_batches
    ):
        """Each batch commits on its own: a pass cut short by its budget
        keeps what it deleted, and the next pass goes on from there."""
        url = pg_test_cluster.psycopg_url
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 30)
                expected = await _messages(saver, thread)
                before = await row_counts(url, thread)

                async with _slow_deletes(url, thread, 0.1):
                    first = await prune_thread(saver, thread, budget_s=0.25)
                middle = await row_counts(url, thread)
                second = await prune_thread(saver, thread, budget_s=30)

                after = await row_counts(url, thread)
                messages = await _messages(saver, thread)
            finally:
                await saver.adelete_thread(thread)

        assert before["checkpoints"] == 30
        assert not first.finished
        assert sum(first.deleted.values()) > 0
        assert sum(middle.values()) == sum(before.values()) - sum(first.deleted.values())
        assert second.finished
        assert after["checkpoints"] == 1
        assert {t: first.deleted[t] + second.deleted[t] for t in TABLES} == {
            t: before[t] - after[t] for t in TABLES
        }
        assert messages == expected

    async def test_a_batch_past_the_statement_timeout_is_retried_smaller(
        self, pg_test_cluster, thread, monkeypatch
    ):
        url = pg_test_cluster.psycopg_url
        monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_TIMEOUT_MS", 200)
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 12)
                expected = await _messages(saver, thread)
                # A statement deleting more than 3 rows never ends in time.
                async with _slow_deletes(url, thread, 5, over_rows=3):
                    started = time.monotonic()
                    outcome = await prune_thread(saver, thread, budget_s=30)
                    elapsed = time.monotonic() - started
                after = await row_counts(url, thread)
                messages = await _messages(saver, thread)
            finally:
                await saver.adelete_thread(thread)

        assert outcome.finished
        assert after["checkpoints"] == 1
        assert messages == expected
        assert elapsed < 10

    async def test_a_single_row_past_the_timeout_ends_the_pass_with_one_warning(
        self, pg_test_cluster, thread, monkeypatch, caplog
    ):
        url = pg_test_cluster.psycopg_url
        monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_TIMEOUT_MS", 100)
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 3)
                before = await row_counts(url, thread)
                async with _slow_deletes(url, thread, 5):
                    with caplog.at_level(logging.DEBUG, logger="erudi"):
                        checkpoint_prunes.schedule(saver, thread)
                        await settle_checkpoint_prunes()
                after = await row_counts(url, thread)
                # The saver's connection still serves the thread.
                messages = await _messages(saver, thread)
            finally:
                await saver.adelete_thread(thread)

        assert after == before
        assert messages[-1] == ("ai", "a2")
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert thread in warnings[0].getMessage()

    async def test_the_saver_s_lock_is_free_between_two_batches(
        self, pg_test_cluster, thread, small_batches, monkeypatch
    ):
        """Another conversation's read waits for one batch at most, never for
        the whole prune."""
        # Batches stay at the 4 rows of ``small_batches`` however slow the
        # machine: a slow batch would otherwise halve the next one down to a
        # row at a time. The lock is per batch whatever the batch size.
        monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_TARGET_S", 1.0)
        url = pg_test_cluster.psycopg_url
        other = f"other-{uuid.uuid4()}"
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 30)
                await _seed_long_thread(saver, other, 1)
                async with _slow_deletes(url, thread, 0.15):
                    prune = asyncio.create_task(prune_thread(saver, thread, budget_s=30))
                    await asyncio.sleep(0.4)
                    waits = []
                    for _ in range(4):
                        started = time.monotonic()
                        await saver.aget_tuple(_config(other))
                        waits.append(time.monotonic() - started)
                        await asyncio.sleep(0.1)
                    total_started = time.monotonic()
                    outcome = await asyncio.wait_for(prune, 60)
                    remaining = time.monotonic() - total_started
            finally:
                await saver.adelete_thread(thread)
                await saver.adelete_thread(other)

        assert outcome.finished
        # The reads went through while the prune still had a long way to go
        # (under one lock for the whole prune, they would wait for its end),
        # each waiting for one batch at most.
        assert remaining > 1.0
        assert max(waits) < 1.0

    async def test_keep_latest_checkpoint_still_deletes_everything_at_once(
        self, pg_test_cluster, thread, small_batches
    ):
        """A take-back or a regenerate (``keep_latest_checkpoint``) has no
        pass budget: it runs its batches to the end, bounded by its caller."""
        url = pg_test_cluster.psycopg_url
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 20)
                before = await row_counts(url, thread)
                deleted = await keep_latest_checkpoint(saver, thread)
                after = await row_counts(url, thread)
            finally:
                await saver.adelete_thread(thread)

        assert after["checkpoints"] == 1
        assert deleted == {t: before[t] - after[t] for t in TABLES}

    async def test_a_write_for_a_checkpoint_not_written_yet_survives(self, pg_test_cluster, thread):
        """A step's pending write can reach the table before the checkpoint
        it belongs to: only the writes older than the latest checkpoint of
        their namespace go."""
        url = pg_test_cluster.psycopg_url
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 3)
                latest = await saver.aget_tuple(_config(thread))
                latest_id = latest.config["configurable"]["checkpoint_id"]
                next_id = str(uuid6())
                assert next_id > latest_id
                upcoming = {
                    "configurable": {
                        "thread_id": thread,
                        "checkpoint_ns": "",
                        "checkpoint_id": next_id,
                    }
                }
                await saver.aput_writes(
                    upcoming, [("messages", [AIMessage("next", id="n")])], "task-next"
                )

                await prune_thread(saver, thread)

                async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
                    cursor = await conn.execute(
                        "SELECT checkpoint_id FROM checkpoint_writes WHERE thread_id = %s",
                        (thread,),
                    )
                    kept = [row[0] for row in await cursor.fetchall()]
                counts = await row_counts(url, thread)
            finally:
                await saver.adelete_thread(thread)

        assert next_id in kept
        assert counts["checkpoints"] == 1


# =====================================================================
# The graphs
# =====================================================================


class TestNoDeltaChannel:
    """A ``DeltaChannel`` is rebuilt from the older checkpoints of the
    thread: none of the graphs that write it may hold one, since the prune
    deletes them."""

    def _channels(self, graph) -> dict:
        return dict(graph.channels)

    def test_the_turn_graph_holds_none(self):
        model = ToolableFakeChatModel(messages=iter([]))
        middleware = AgentRunner()._build_middleware(model, compaction_threshold=80)
        graph = create_agent(model, tools=[], middleware=middleware)

        channels = self._channels(graph)
        assert "messages" in channels
        assert not [name for name, ch in channels.items() if isinstance(ch, DeltaChannel)]

    def test_the_thread_writer_graph_holds_none(self):
        graph = create_agent(
            ToolableFakeChatModel(messages=iter([])), tools=[], state_schema=CompactionState
        )

        channels = self._channels(graph)
        assert "messages" in channels
        assert not [name for name, ch in channels.items() if isinstance(ch, DeltaChannel)]


# =====================================================================
# The shutdown
# =====================================================================


class TestTheShutdown:
    async def test_the_shutdown_cancels_a_prune_in_progress_as_it_begins(
        self, pg_test_cluster, thread, small_batches, monkeypatch
    ):
        """A prune really running (each batch slowed well under the statement
        timeout) when the lifespan stops: it is cancelled as the lifespan
        shutdown begins, before the conversation drain ends, its batch rolls
        back, and the shutdown does not wait for the rest of the pass."""
        url = pg_test_cluster.psycopg_url
        monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_TIMEOUT_MS", 3000)
        order: list = []
        _LifespanHarness()._arm(monkeypatch, order)

        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 30)
                expected = await _messages(saver, thread)
                before = await row_counts(url, thread)
                async with _slow_deletes(url, thread, 1.5):
                    seen: dict = {}

                    async def drain(timeout):
                        await asyncio.sleep(0.3)
                        seen["done_during_drain"] = task.done()

                    async def purge(_checkpointer):
                        seen["done_at_purge"] = task.done()

                    monkeypatch.setattr(api, "stop_conversation_work", drain)
                    monkeypatch.setattr(api, "purge_at_shutdown", purge)
                    async with api.lifespan(FastAPI()):
                        task = checkpoint_prunes.schedule(saver, thread)
                        assert task is not None

                        async def first_batch_committed():
                            counts = await row_counts(url, thread)
                            return sum(counts.values()) < sum(before.values())

                        # Its first batch committed, its second one runs
                        # (1.5 s each): the shutdown lands in the middle.
                        await _until(first_batch_committed)
                        rows_mid = await row_counts(url, thread)
                        await asyncio.sleep(0.3)
                        assert not task.done()
                        started = time.monotonic()
                    elapsed = time.monotonic() - started
                rows_after = await row_counts(url, thread)
                messages = await _messages(saver, thread)
            finally:
                await saver.adelete_thread(thread)

        assert task.cancelled()
        assert seen == {"done_during_drain": True, "done_at_purge": True}
        assert elapsed < 0.3 + CHECKPOINT_PRUNE_CANCEL_SECONDS
        # The batch it was in rolled back: what committed before stayed.
        assert rows_after == rows_mid
        assert rows_after["checkpoints"] > 1
        assert messages == expected

    async def test_the_lifespan_asks_for_the_cancel_right_after_the_load_stop(self, monkeypatch):
        order: list = []
        _LifespanHarness()._arm(monkeypatch, order)
        monkeypatch.setattr(api, "interrupt_active_turns", lambda: order.append("turns"))
        monkeypatch.setattr(api, "request_load_stop", lambda: order.append("load"))
        monkeypatch.setattr(
            api, "request_checkpoint_prune_cancel", lambda: order.append("prune_cancel")
        )

        async def stop_work(timeout):
            order.append("stop_conversation_work")

        async def wait_prunes():
            order.append("wait_prunes")

        async def purge(_checkpointer):
            order.append("purge")

        monkeypatch.setattr(api, "stop_conversation_work", stop_work)
        monkeypatch.setattr(api, "cancel_checkpoint_prunes", wait_prunes)
        monkeypatch.setattr(api, "purge_at_shutdown", purge)

        async with api.lifespan(FastAPI()):
            pass

        assert order[:4] == ["turns", "load", "prune_cancel", "stop_conversation_work"]
        assert order.index("wait_prunes") == order.index("purge") - 1

    async def test_the_cancel_step_returns_at_once_when_nothing_runs(self):
        started = time.monotonic()
        await cancel_checkpoint_prunes()
        # Far below the 2 s bound it would wait for a running prune.
        assert time.monotonic() - started < 1.0

    async def test_the_wait_is_counted_from_the_cancel_request_and_says_what_it_left(
        self, pg_test_cluster, thread, monkeypatch, caplog
    ):
        """A prune that ignores the cancellation (it never does: a batch is a
        rolled-back transaction) is left once the bound, counted from the
        request, has passed, with one WARNING."""
        release = asyncio.Event()

        async def stubborn(checkpointer, thread_id, budget_s=None):
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return PruneOutcome({}, True)

        monkeypatch.setattr(prunes_module, "prune_thread", stubborn)
        monkeypatch.setattr(prunes_module, "CHECKPOINT_PRUNE_CANCEL_SECONDS", 0.6)
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            task = checkpoint_prunes.schedule(saver, thread)
            await asyncio.sleep(0)
            request_checkpoint_prune_cancel()
            await asyncio.sleep(0.4)
            with caplog.at_level(logging.WARNING, logger="erudi"):
                started = time.monotonic()
                await cancel_checkpoint_prunes()
                elapsed = time.monotonic() - started
            release.set()
            await asyncio.wait_for(task, 5)

        assert elapsed < 0.4
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "prune" in warnings[0].getMessage()
