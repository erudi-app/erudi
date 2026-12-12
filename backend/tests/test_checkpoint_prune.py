"""The older checkpoints of a thread go after every turn (#815).

Every turn writes new checkpoints, each holding the whole message list as it
was then, and nothing reads them again: the thread's storage grew with the
square of its length. Now a turn that ends normally leaves a detached prune
(``src.domains.conversations.checkpoint_prunes``): at most one per
conversation, about ``PRUNE_PASS_SECONDS`` of work per pass, in batches
(``src.agents.checkpoint.prune_thread``) that each run in their own
transaction, under the saver's lock, with a statement timeout -- a batch past
it is rolled back and retried smaller, and every batch that commits stays
deleted, so a thread too large for one pass finishes over the next ones. The
shutdown cancels a prune in progress (``cancel_checkpoint_prunes``) before
the checkpointer closes, within ``CHECKPOINT_PRUNE_CANCEL_SECONDS``.

Run against the real throwaway cluster, on thread ids no other test uses. A
slow disk is played by a statement trigger that sleeps in every DELETE of the
thread under test (``_slow_deletes``).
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
from langchain_core.messages import AIMessage, HumanMessage

import src.agents.checkpoint as checkpoint_module
import src.domains.conversations.checkpoint_prunes as prunes_module
from src.agents.checkpoint import (
    PruneOutcome,
    keep_latest_checkpoint,
    open_checkpointer,
    prune_thread,
)
from src.core import api, config
from src.domains.conversations.checkpoint_prunes import (
    CHECKPOINT_PRUNE_CANCEL_SECONDS,
    cancel_checkpoint_prunes,
    checkpoint_prunes,
)
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import conversation_turns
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
)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("checkpointer_tables")]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)


@pytest.fixture
def thread():
    return f"prune-{uuid.uuid4()}"


@contextlib.asynccontextmanager
async def _slow_deletes(url: str, thread_id: str, seconds: float, over_rows: int = 0):
    """Every DELETE statement that removes more than ``over_rows`` rows of
    ``thread_id`` from a checkpointer table takes ``seconds`` more: a slow
    disk, played the same way on every machine."""
    name = f"erudi_test_slow_{uuid.uuid4().hex[:12]}"
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        await conn.execute(
            f"""
            CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                IF (SELECT count(*) FROM gone WHERE thread_id = '{thread_id}') > {over_rows}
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


async def _seed_long_thread(saver, thread_id: str, turns: int) -> None:
    """A thread of ``turns`` exchanges, one checkpoint and one message-list
    version each, all but the last never read again."""
    for n in range(turns):
        await _write(
            saver,
            thread_id,
            {"messages": [HumanMessage(f"q{n}", id=f"h{n}"), AIMessage(f"a{n}", id=f"a{n}")]},
        )


async def _unreferenced(url: str, thread_id: str) -> dict[str, int]:
    """The blobs and pending writes of ``thread_id`` that the latest
    checkpoint of their namespace does not read."""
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
            "WHERE w.thread_id = %(t)s AND NOT EXISTS (SELECT 1 FROM latest l "
            "WHERE l.checkpoint_ns = w.checkpoint_ns AND l.checkpoint_id = w.checkpoint_id)",
            {"t": thread_id},
        )
        return {
            "checkpoint_blobs": (await blobs.fetchone())[0],
            "checkpoint_writes": (await writes.fetchone())[0],
        }


async def _messages(saver, thread_id: str) -> list:
    tup = await saver.aget_tuple(_config(thread_id))
    return [(m.type, m.content) for m in tup.checkpoint["channel_values"]["messages"]]


@pytest.fixture
def small_batches(monkeypatch):
    """Batches of 4 rows at most, so a thread of a few dozen checkpoints
    takes many of them."""
    monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_ROWS", 4)
    monkeypatch.setattr(checkpoint_module, "PRUNE_BATCH_MAX_ROWS", 4)


@pytest.fixture
def scheduled(monkeypatch):
    """Every prune a turn schedules, as the registry returned it (``None``
    for one it refused)."""
    calls: list = []
    original = checkpoint_prunes.schedule

    def spy(checkpointer, conversation_id):
        task = original(checkpointer, conversation_id)
        calls.append((conversation_id, task))
        return task

    monkeypatch.setattr(checkpoint_prunes, "schedule", spy)
    return calls


async def _settled(calls: list) -> None:
    tasks = [task for _, task in calls if task is not None]
    if tasks:
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)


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
                events = await _send(service, conversation.id, "q1", TURN_1)
                await _settled(scheduled)
                assert events[-1]["t"] == "done"
                assert (await row_counts(url, thread_id))["checkpoints"] == 1

                await _send(service, conversation.id, "q2", TURN_2)
                await _settled(scheduled)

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
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine, scheduled
    ):
        url = pg_test_cluster.psycopg_url
        _answers(monkeypatch, "A1", "A2", "A3")
        async with open_checkpointer(url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            thread_id = str(conversation.id)
            await _send(service, conversation.id, "q1", TURN_1)
            await _send(service, conversation.id, "q2", TURN_2)
            await _settled(scheduled)
            assert (await row_counts(url, thread_id))["checkpoints"] == 1
        # Another saver, as after a restart: the thread is read from disk.
        async with open_checkpointer(url) as reopened:
            service = ConversationService(test_db_session, reopened)
            try:
                before = await _thread(reopened, conversation.id)
                await _send(service, conversation.id, "q3", TURN_3)
                await _settled(scheduled)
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
    async def test_one_prune_per_conversation_at_most(self, pg_test_cluster, thread):
        url = pg_test_cluster.psycopg_url
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 3)
                async with _slow_deletes(url, thread, 0.3):
                    first = checkpoint_prunes.schedule(saver, thread)
                    second = checkpoint_prunes.schedule(saver, thread)
                    assert first is not None
                    assert second is None
                    assert checkpoint_prunes.running() == [first]
                    await asyncio.wait_for(first, 10)
                assert checkpoint_prunes.running() == []
                third = checkpoint_prunes.schedule(saver, thread)
                assert third is not None
                await asyncio.wait_for(third, 10)
            finally:
                await saver.adelete_thread(thread)

    async def test_no_prune_starts_once_the_backend_is_stopping(self, pg_test_cluster, thread):
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            conversation_turns.interrupt_turns()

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
                task = checkpoint_prunes.schedule(saver, thread)
                await asyncio.wait_for(task, 5)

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
                    await asyncio.wait_for(checkpoint_prunes.schedule(saver, thread), 5)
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
                        task = checkpoint_prunes.schedule(saver, thread)
                        await asyncio.wait_for(task, 10)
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
        self, pg_test_cluster, thread, small_batches
    ):
        """Another conversation's read waits for one batch at most, never for
        the whole prune."""
        url = pg_test_cluster.psycopg_url
        other = f"other-{uuid.uuid4()}"
        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 16)
                await _seed_long_thread(saver, other, 1)
                async with _slow_deletes(url, thread, 0.3):
                    prune = asyncio.create_task(prune_thread(saver, thread, budget_s=30))
                    await asyncio.sleep(0.4)
                    waits = []
                    for _ in range(3):
                        started = time.monotonic()
                        await saver.aget_tuple(_config(other))
                        waits.append(time.monotonic() - started)
                    total_started = time.monotonic()
                    outcome = await asyncio.wait_for(prune, 30)
                    remaining = time.monotonic() - total_started
            finally:
                await saver.adelete_thread(thread)
                await saver.adelete_thread(other)

        assert outcome.finished
        # The reads went through while the prune still had a long way to go
        # (under one lock for the whole prune, they would wait for its end),
        # each waiting for one batch at most.
        assert remaining > 0.6
        assert max(waits) < 0.6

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


# =====================================================================
# The shutdown
# =====================================================================


class TestTheShutdown:
    async def test_the_shutdown_cancels_a_prune_in_progress_within_its_budget(
        self, pg_test_cluster, thread, small_batches, monkeypatch
    ):
        """A prune really running (each batch slowed under the statement
        timeout) when the lifespan stops: it is cancelled before the
        ephemeral purge and the checkpointer close, its batch rolls back,
        and the shutdown does not wait for the rest of the pass."""
        url = pg_test_cluster.psycopg_url
        order: list = []
        _LifespanHarness()._arm(monkeypatch, order)

        async with open_checkpointer(url) as saver:
            try:
                await _seed_long_thread(saver, thread, 30)
                expected = await _messages(saver, thread)
                async with _slow_deletes(url, thread, 0.8):
                    seen_at_purge: list = []

                    async def purge(_checkpointer):
                        seen_at_purge.append(task.done())

                    monkeypatch.setattr(api, "purge_at_shutdown", purge)
                    async with api.lifespan(FastAPI()):
                        task = checkpoint_prunes.schedule(saver, thread)
                        assert task is not None
                        # Well inside the pass: its batches are running.
                        await asyncio.sleep(1.2)
                        assert not task.done()
                        rows_mid = await row_counts(url, thread)
                        started = time.monotonic()
                    elapsed = time.monotonic() - started
                rows_after = await row_counts(url, thread)
                messages = await _messages(saver, thread)
            finally:
                await saver.adelete_thread(thread)

        assert task.cancelled()
        assert elapsed < CHECKPOINT_PRUNE_CANCEL_SECONDS
        assert seen_at_purge == [True]
        # The batch it was in rolled back: what committed before stayed.
        assert rows_after == rows_mid
        assert rows_after["checkpoints"] > 1
        assert messages == expected

    async def test_the_cancel_step_returns_at_once_when_nothing_runs(self):
        started = time.monotonic()
        await cancel_checkpoint_prunes()
        assert time.monotonic() - started < 0.1

    async def test_the_cancel_step_is_bounded_and_says_what_it_left(
        self, pg_test_cluster, thread, monkeypatch, caplog
    ):
        """A prune that ignores the cancellation (it never does: a batch is a
        rolled-back transaction) is left after the step's bound, with one
        WARNING."""
        release = asyncio.Event()

        async def stubborn(checkpointer, thread_id, budget_s=None):
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return PruneOutcome({}, True)

        monkeypatch.setattr(prunes_module, "prune_thread", stubborn)
        monkeypatch.setattr(prunes_module, "CHECKPOINT_PRUNE_CANCEL_SECONDS", 0.2)
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            task = checkpoint_prunes.schedule(saver, thread)
            await asyncio.sleep(0)
            with caplog.at_level(logging.WARNING, logger="erudi"):
                started = time.monotonic()
                await cancel_checkpoint_prunes()
                elapsed = time.monotonic() - started
            release.set()
            await asyncio.wait_for(task, 5)

        assert elapsed < 1
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "prune" in warnings[0].getMessage()
