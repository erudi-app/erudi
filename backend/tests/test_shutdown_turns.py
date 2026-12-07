"""A backend asked to stop while a conversation turn runs (#817).

Seen on Windows: switching the inference engine during a long answer restarts
the backend; the backend waited for the answer to end before it ran its
lifespan shutdown, Electron killed the process tree first, and the answer was
lost with a database crash recovery at the next start. Now:

* every shutdown path (``run.request_shutdown``) interrupts the turns at once,
  from any thread: each one ends like a Stop -- the text streamed so far is
  persisted, or the interrupted marker when there was none, the thread is
  closed -- and its stream still says ``done`` with both row ids;
* the lifespan's first step interrupts them again and waits, bounded, for
  every piece of conversation work to end before anything they write to (the
  engine, the checkpointer, the database) is stopped -- including a turn whose
  request uvicorn cancelled, whose persistence runs in its ``finally``.

Run against the real throwaway cluster; pk values are never asserted.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
import threading
import time
from types import SimpleNamespace

import anyio
import pytest
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

import run
import src.domains.conversations.turns as turns_module
from src.agents.runner import INTERRUPTED_ANSWER_MESSAGE
from src.core import api, config
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import (
    ConversationTurns,
    conversation_turns,
    TurnStop,
    TurnStopped,
    interrupt_active_turns,
    stop_conversation_work,
)
from src.engines.base_engine import wait_shielded
from tests.test_conversations import _parse_ndjson
from tests.test_download_stop import TestLifespanStopsDownloadsFirst as _LifespanHarness
from tests.test_turn_lifecycle import _FakeEngine, _HangingModel, _model, _rows, _thread


QUEUED = "5b1d7c2e-3a4f-4e6b-9c8d-0e1f2a3b4c5d"
TURN_A = "6f1c2b9e-0d4a-4e7b-8c3f-2a5d9e1b7c40"
TURN_B = "a3d8f0c1-5b2e-4f69-9e7a-0c4b1d2e3f56"


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)


def _consume(service, conversation_id, payload, events: list) -> asyncio.Task:
    """Consume a turn the way Starlette does, inside an anyio cancel scope."""

    async def run_turn():
        with anyio.CancelScope():
            async for chunk in service.query_and_respond_stream(conversation_id, payload):
                events.extend(_parse_ndjson(chunk))

    return asyncio.create_task(run_turn())


async def _until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.02)


# =====================================================================
# UNIT - the registry
# =====================================================================


@pytest.mark.unit
class TestTheRegistry:
    async def test_the_interrupt_stops_every_turn_and_only_turns(self):
        turns = ConversationTurns()
        first = turns.begin(1)
        second = turns.begin(2)
        title = turns.begin(1, kind="title")

        turns.interrupt_turns()

        assert turns.stop_of(first).requested
        assert turns.stop_of(second).requested
        # A title or a compaction is not interrupted: the drain waits for it.
        assert turns.stop_of(title) is None

    async def test_the_registry_says_the_backend_is_stopping_once_interrupted(self):
        """What a query reads before it registers: a turn asked for after
        the stop is refused before anything is written (TestAQueryAfterTheStop)."""
        turns = ConversationTurns()
        turns.begin(1)
        assert not turns.is_stopping()

        turns.interrupt_turns()

        assert turns.is_stopping()

    async def test_the_interrupt_reaches_the_loop_from_another_thread(self):
        turns = ConversationTurns()
        turn = turns.begin(1)

        caller = threading.Thread(target=turns.interrupt_turns)
        caller.start()
        caller.join()

        await _until(lambda: turns.stop_of(turn).requested, timeout=1)

    def test_the_interrupt_before_any_turn_ever_ran_is_harmless(self):
        turns = ConversationTurns()

        turns.interrupt_turns()

    async def test_the_interrupt_logs_how_many_turns_it_stopped(self, caplog):
        turns = ConversationTurns()
        turns.begin(1)
        turns.begin(2)

        with caplog.at_level(logging.INFO, logger="erudi"):
            turns.interrupt_turns()
            turns.interrupt_turns()

        lines = [r.getMessage() for r in caplog.records if "Interrupting" in r.getMessage()]
        assert lines == ["Interrupting 2 conversation turn(s): the backend is stopping"]
        assert all(line.isascii() for line in lines)

    async def test_the_drain_returns_at_once_when_nothing_runs(self):
        turns = ConversationTurns()

        await asyncio.wait_for(turns.drain(10), 0.5)

    async def test_the_drain_waits_for_every_piece_of_work(self):
        turns = ConversationTurns()
        turn = turns.begin(1)
        title = turns.begin(2, kind="title")
        drained = asyncio.create_task(turns.drain(10))

        await asyncio.sleep(0.05)
        turns.end(1, turn)
        await asyncio.sleep(0.05)
        assert not drained.done()
        turns.end(2, title)

        await asyncio.wait_for(drained, 1)

    async def test_the_drain_waits_for_a_conversation_being_deleted(self):
        turns = ConversationTurns()
        deleting = asyncio.Event()

        async def delete():
            async with turns.closing(1):
                await deleting.wait()

        deletion = asyncio.create_task(delete())
        await asyncio.sleep(0.02)
        drained = asyncio.create_task(turns.drain(10))
        await asyncio.sleep(0.1)
        assert not drained.done()

        deleting.set()
        await asyncio.wait_for(drained, 1)
        await deletion

    async def test_the_drain_is_bounded_and_says_what_it_left(self, caplog):
        turns = ConversationTurns()
        turns.begin(1)

        with caplog.at_level(logging.INFO, logger="erudi"):
            await asyncio.wait_for(turns.drain(0.1), 1)

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "1 piece(s) of conversation work still running" in warnings[0].getMessage()
        assert warnings[0].getMessage().isascii()


@pytest.mark.unit
class TestATurnStop:
    async def test_a_read_in_progress_is_cancelled_like_a_stop_and_the_source_unwinds(self):
        stop = TurnStop()
        unwound = []

        async def source():
            yield "first"
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                # The runner closes the turn in the thread, shielded, before
                # the cancellation propagates.
                await wait_shielded(asyncio.ensure_future(asyncio.sleep(0.05)))
                unwound.append("closed")
                raise
            yield "never"

        events = source()
        assert await stop.next_of(events) == "first"
        reading = asyncio.ensure_future(stop.next_of(events))
        await asyncio.sleep(0.05)
        stop.request()

        with pytest.raises(TurnStopped):
            await asyncio.wait_for(reading, 2)
        assert unwound == ["closed"]

    async def test_a_stop_between_two_reads_is_seen_at_the_next_one(self):
        stop = TurnStop()

        async def source():
            yield 1
            yield 2

        events = source()
        assert await stop.next_of(events) == 1
        stop.request()

        with pytest.raises(TurnStopped):
            await stop.next_of(events)
        await events.aclose()

    async def test_a_source_that_ends_says_so(self):
        stop = TurnStop()

        async def source():
            yield 1

        events = source()
        assert await stop.next_of(events) == 1
        with pytest.raises(StopAsyncIteration):
            await stop.next_of(events)

    async def test_an_outer_cancellation_is_never_taken_for_a_stop(self):
        """The client leaving (Starlette's scope) propagates as before."""
        stop = TurnStop()

        async def source():
            await asyncio.sleep(30)
            yield 1

        events = source()

        async def consume():
            with anyio.CancelScope() as outer:
                holder["outer"] = outer
                await stop.next_of(events)
            return outer.cancelled_caught

        holder: dict = {}
        consuming = asyncio.ensure_future(consume())
        await asyncio.sleep(0.05)
        holder["outer"].cancel()

        assert await asyncio.wait_for(consuming, 2) is True
        assert not stop.requested


# =====================================================================
# INTEGRATION - a turn the backend stops
# =====================================================================


@pytest.mark.integration
class TestATurnTheBackendStops:
    async def test_mid_answer_it_keeps_the_streamed_text_and_says_done(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="The partial answer "))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        await _until(lambda: any(e["t"] == "answer" for e in events))
        interrupt_active_turns()
        await asyncio.wait_for(task, 10)

        assert _rows(service, conversation.id) == [("user", "Q"), ("llm", "The partial answer")]
        thread = await _thread(checkpointer, conversation.id)
        assert [(m.type, m.content) for m in thread] == [
            ("human", "Q"),
            ("ai", "The partial answer "),
        ]
        # The stream ends as a finished turn, never as a lost connection.
        assert events[-1]["t"] == "done"
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert events[-1]["user_message_id"] == rows[0].id
        assert events[-1]["assistant_message_id"] == rows[1].id
        assert not [e for e in events if e["t"] == "error"]

    async def test_before_the_first_token_it_keeps_the_interrupted_marker_and_says_done(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        called = asyncio.Event()
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), called=called))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task = _consume(service, conversation.id, ConversationQuery(question="Long"), events)
        await asyncio.wait_for(called.wait(), 5)
        interrupt_active_turns()
        await asyncio.wait_for(task, 10)

        assert _rows(service, conversation.id) == [
            ("user", "Long"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [(m.type, m.content) for m in thread] == [
            ("human", "Long"),
            ("ai", INTERRUPTED_ANSWER_MESSAGE),
        ]
        assert [e["t"] for e in events] == ["turn", "done"]

    async def test_the_interrupt_from_the_stdin_watcher_thread_reaches_the_turn(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="Partial "))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        await _until(lambda: any(e["t"] == "answer" for e in events))
        watcher = threading.Thread(target=interrupt_active_turns)
        watcher.start()
        watcher.join()
        await asyncio.wait_for(task, 10)

        assert events[-1]["t"] == "done"
        assert _rows(service, conversation.id)[-1] == ("llm", "Partial")

    async def test_the_drain_waits_for_a_cancelled_request_to_persist_its_answer(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """uvicorn cancels the requests still open past its graceful timeout
        and starts the lifespan shutdown in the same instant: the drain is
        what keeps the database up until the turn's ``finally`` has written
        its answer."""
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="Kept "))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        real_write = service._persist_assistant_message

        def slow_write(*args, **kwargs):
            time.sleep(0.3)
            return real_write(*args, **kwargs)

        monkeypatch.setattr(service, "_persist_assistant_message", slow_write)
        events: list = []

        task = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        await _until(lambda: any(e["t"] == "answer" for e in events))
        task.cancel()
        await stop_conversation_work(api.CONVERSATION_WORK_STOP_SECONDS)

        assert _rows(service, conversation.id) == [("user", "Q"), ("llm", "Kept")]
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.integration
class TestAQueryAfterTheStop:
    """A turn asked for once the backend is stopping is refused before
    anything is written, like one on a conversation being deleted: no
    question row, no queued message consumed, no regenerate taken back."""

    async def _refused(self, service, conversation_id, payload) -> list:
        events = _parse_ndjson(
            [chunk async for chunk in service.query_and_respond_stream(conversation_id, payload)]
        )
        assert [e["t"] for e in events] == ["error", "done"]
        assert events[-1]["user_message_id"] is None
        assert events[-1]["assistant_message_id"] is None
        return events

    async def test_a_query_sent_after_the_stop_keeps_its_queued_message(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        from src.domains.conversations.queue import ConversationQueueService

        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="never "))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        queue = ConversationQueueService(test_db_session)
        queue.add(conversation.id, QUEUED, "queued question")
        test_db_session.commit()
        interrupt_active_turns()

        await self._refused(
            service,
            conversation.id,
            ConversationQuery(question="queued question", queue_id=QUEUED),
        )

        assert _rows(service, conversation.id) == []
        assert [item.id for item in queue.list(conversation.id)] == [QUEUED]
        assert await _thread(checkpointer, conversation.id) == []

    async def test_a_regenerate_sent_after_the_stop_takes_nothing_back(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        from langchain_core.messages import AIMessage, HumanMessage

        from tests.test_retract_turn import _seed_rows, _seed_thread, _shape

        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="never "))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q0", TURN_A, None), ("llm", "a0", None, None)]
        )
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q0", id=TURN_A), AIMessage("a0")]
        )
        question_id = service.message_repo.get_messages_by_conversation(conversation.id)[0].id
        interrupt_active_turns()

        await self._refused(
            service,
            conversation.id,
            ConversationQuery(
                regenerate=True, client_turn_id=TURN_B, regenerate_user_message_id=question_id
            ),
        )

        assert _rows(service, conversation.id) == [("user", "q0"), ("llm", "a0")]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q0"),
            ("ai", "a0"),
        ]

    async def test_a_turn_still_waiting_for_earlier_work_when_the_stop_comes_writes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="never "))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        earlier = conversation_turns.begin(conversation.id, kind="title")
        events: list = []

        task = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        await asyncio.sleep(0.1)
        interrupt_active_turns()
        conversation_turns.end(conversation.id, earlier)
        await asyncio.wait_for(task, 10)

        assert [e["t"] for e in events] == ["error", "done"]
        assert events[-1]["user_message_id"] is None
        assert _rows(service, conversation.id) == []


# =====================================================================
# UNIT - the lifespan and the launcher
# =====================================================================


@pytest.mark.unit
class TestTheShutdownOrder:
    async def test_the_lifespan_stops_the_conversation_work_before_any_service(self, monkeypatch):
        order: list = []
        _LifespanHarness()._arm(monkeypatch, order)

        async def stop_work(timeout):
            order.append(("stop_conversation_work", timeout))

        monkeypatch.setattr(api, "stop_conversation_work", stop_work)

        async with api.lifespan(FastAPI()):
            pass

        assert order == [
            ("stop_conversation_work", api.CONVERSATION_WORK_STOP_SECONDS),
            "stop_active_downloads",
            "stop_postgres",
        ]

    async def test_the_lifespan_says_its_shutdown_has_begun_before_its_first_step(
        self, monkeypatch
    ):
        """run.py reads it: a loop too stuck to start the lifespan shutdown is
        not waited for until the hard limit."""
        order: list = []
        _LifespanHarness()._arm(monkeypatch, order)
        app = FastAPI()
        app.state.services_stopping = threading.Event()

        async def stop_work(timeout):
            order.append(("begun", app.state.services_stopping.is_set()))

        monkeypatch.setattr(api, "stop_conversation_work", stop_work)

        async with api.lifespan(app):
            assert not app.state.services_stopping.is_set()

        assert order[0] == ("begun", True)

    def test_request_shutdown_interrupts_the_turns_before_the_exit_flag(self, monkeypatch):
        seen: list[bool] = []
        server = SimpleNamespace(should_exit=False)
        monkeypatch.setattr(
            turns_module, "interrupt_active_turns", lambda: seen.append(server.should_exit)
        )

        run.request_shutdown(server)

        assert seen == [False]
        assert server.should_exit is True

    def test_request_shutdown_sets_the_flag_even_if_the_turn_interrupt_fails(self, monkeypatch):
        def broken():
            raise RuntimeError("registry gone")

        monkeypatch.setattr(turns_module, "interrupt_active_turns", broken)
        server = SimpleNamespace(should_exit=False)

        run.request_shutdown(server)

        assert server.should_exit is True

    def test_request_shutdown_stops_the_model_load_right_after_the_turns(self, monkeypatch):
        """After the turns (a turn still waiting for its load leaves it on
        the interrupted path, never on a stopped-load error), before the exit
        flag: a title loading the model no longer holds the drain."""
        from src.engines import base_engine

        order: list = []
        server = SimpleNamespace(should_exit=False)
        monkeypatch.setattr(turns_module, "interrupt_active_turns", lambda: order.append("turns"))
        monkeypatch.setattr(
            base_engine, "request_load_stop", lambda: order.append(("load", server.should_exit))
        )

        run.request_shutdown(server)

        assert order == ["turns", ("load", False)]
        assert server.should_exit is True

    def test_request_shutdown_stops_the_load_even_if_the_turn_interrupt_fails(self, monkeypatch):
        from src.engines import base_engine

        stopped: list = []

        def broken():
            raise RuntimeError("registry gone")

        monkeypatch.setattr(turns_module, "interrupt_active_turns", broken)
        monkeypatch.setattr(base_engine, "request_load_stop", lambda: stopped.append(1))

        run.request_shutdown(SimpleNamespace(should_exit=False))

        assert stopped == [1]

    async def test_the_lifespan_stops_the_load_between_the_turns_and_the_drain(self, monkeypatch):
        order: list = []
        _LifespanHarness()._arm(monkeypatch, order)
        monkeypatch.setattr(api, "interrupt_active_turns", lambda: order.append("turns"))
        monkeypatch.setattr(api, "request_load_stop", lambda: order.append("load"))

        async def stop_work(timeout):
            order.append("stop_conversation_work")

        monkeypatch.setattr(api, "stop_conversation_work", stop_work)

        async with api.lifespan(FastAPI()):
            pass

        assert order[:3] == ["turns", "load", "stop_conversation_work"]


@pytest.mark.integration
async def test_a_title_that_starts_after_the_stop_request_loads_nothing(
    test_db_session, mock_llm, monkeypatch, engine
):
    """A title that took the lock after the request (it was queued behind
    another holder) would start a fresh load and hold the drain: it is
    refused at once, and the conversation keeps its default name."""
    from src.agents import runner as agent_runner
    from src.domains.conversations.services import DEFAULT_CONVERSATION_NAME
    from src.engines.base_engine import request_load_stop

    loads: list = []

    def load(llm, **kwargs):
        loads.append(1)
        time.sleep(10)

    monkeypatch.setattr(agent_runner, "build_chat_model", load)
    service = ConversationService(test_db_session, InMemorySaver())
    conversation = service.create_conversation(llm_id=mock_llm.id)
    request_load_stop()

    async def title():
        async for _ in service.generate_title_stream(conversation.id, "Explain how tides work."):
            pass

    await asyncio.wait_for(title(), 2)

    assert loads == []
    test_db_session.expire_all()
    assert service.conversation_repo.get_conversation_by_id(conversation.id).name == (
        DEFAULT_CONVERSATION_NAME
    )


@pytest.mark.integration
async def test_a_title_loading_the_model_does_not_hold_the_shutdown_drain(
    test_db_session, mock_llm, monkeypatch, engine
):
    """The title of a new conversation is what loads the model, and the
    drain only waits for a title: once the shutdown stops the load, the title
    ends at once with the default name."""
    from src.agents import runner as agent_runner
    from src.core.exceptions import ModelLoadCancelledException
    from src.domains.conversations.services import DEFAULT_CONVERSATION_NAME
    from src.engines.base_engine import BaseEngine, load_stop_requested, request_load_stop

    started = threading.Event()

    def load(llm, **kwargs):
        started.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if load_stop_requested():
                raise ModelLoadCancelledException()
            time.sleep(0.01)
        raise AssertionError("the load was never stopped")

    monkeypatch.setattr(agent_runner, "build_chat_model", load)
    BaseEngine._pending_load = None
    service = ConversationService(test_db_session, InMemorySaver())
    conversation = service.create_conversation(llm_id=mock_llm.id)

    async def title():
        async for _ in service.generate_title_stream(conversation.id, "Explain how tides work."):
            pass

    titling = asyncio.create_task(title())
    assert await asyncio.to_thread(started.wait, 5)
    begun = time.monotonic()
    interrupt_active_turns()
    request_load_stop()
    await stop_conversation_work(15)

    assert time.monotonic() - begun < 2
    assert titling.done()
    test_db_session.expire_all()
    assert service.conversation_repo.get_conversation_by_id(conversation.id).name == (
        DEFAULT_CONVERSATION_NAME
    )


# =====================================================================
# INTEGRATION - a real uvicorn server stopping mid-answer
# =====================================================================


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.integration
async def test_a_real_server_stopping_mid_answer_says_done_and_persists_before_its_lifespan(
    test_db_session, mock_llm, monkeypatch, engine
):
    """The launcher's own configuration (``run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS``),
    a shutdown requested from another thread the way the stdin watcher does:
    the stream ends with ``done``, the answer row exists when the lifespan
    shutdown starts, and the server stops long before uvicorn's own timeout
    would cancel anything."""
    import httpx
    import uvicorn
    from fastapi.responses import StreamingResponse

    _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="The partial answer "))
    service = ConversationService(test_db_session, InMemorySaver())
    conversation = service.create_conversation(llm_id=mock_llm.id)
    rows_when_services_stop: list = []

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        await stop_conversation_work(api.CONVERSATION_WORK_STOP_SECONDS)
        rows_when_services_stop.extend(_rows(service, conversation.id))

    app = FastAPI(lifespan=lifespan)

    @app.post("/query")
    async def query():
        return StreamingResponse(
            service.query_and_respond_stream(conversation.id, ConversationQuery(question="Q")),
            media_type="application/x-ndjson",
        )

    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
        )
    )
    serving = asyncio.create_task(server.serve())
    await _until(lambda: server.started)

    events: list = []
    requested_at = None
    async with httpx.AsyncClient(timeout=20) as client:
        async with client.stream("POST", f"http://127.0.0.1:{port}/query") as response:
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                events.append(json.loads(line))
                if events[-1]["t"] == "answer" and requested_at is None:
                    requested_at = time.monotonic()
                    threading.Thread(target=run.request_shutdown, args=(server,)).start()
    await asyncio.wait_for(serving, 15)
    stopped_after = time.monotonic() - requested_at

    assert events[-1]["t"] == "done"
    assert events[-1]["assistant_message_id"] is not None
    assert rows_when_services_stop == [("user", "Q"), ("llm", "The partial answer")]
    assert stopped_after < run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
