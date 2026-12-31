"""The lifecycle of a conversation turn on ``POST /conversations/{id}/query``.

What the stream says about the turn and what it leaves in the two stores (the
``messages`` table and the checkpointer thread):

* the client may name the turn (``client_turn_id``); the name is kept on the
  user row and is the id of the question's ``HumanMessage`` in the thread, so
  a later operation finds the turn by identity, never by position;
* ``{"t": "turn"}`` says the question is persisted, with its row id; ``done``
  carries the ids of both rows (null when one was not written);
* a Stop (the client goes away) before the first word persists the same
  interrupted marker the thread closure writes, and an assistant row is never
  written without its user row;
* a new turn waits for the conversation's earlier work to end before it writes
  its question, so the rows keep the order of the exchanges -- bounded, so a
  turn that never ends cannot freeze the conversation.

Run against the real throwaway cluster; pk values are never asserted.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Optional

import anyio
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
from src.agents.runner import CUT_ANSWER_KWARG, INTERRUPTED_ANSWER_MESSAGE
from src.core import config
from src.core.exceptions import ModelLoadCancelledException
from src.domains.conversations.checkpoint_prunes import checkpoint_prunes
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService, _ConversationCompactionStore
from src.domains.conversations.turns import ConversationTurns, conversation_turns
from src.engines.base_engine import BaseEngine
from tests._helpers import ToolableFakeChatModel
from tests.test_conversations import _parse_ndjson
from tests.test_ephemeral_conversations import checkpointer_tables  # noqa: F401

pytestmark = pytest.mark.integration

TURN_1 = "6f1c2b9e-0d4a-4e7b-8c3f-2a5d9e1b7c40"
TURN_2 = "a3d8f0c1-5b2e-4f69-9e7a-0c4b1d2e3f56"
TURN_3 = "e2b7c4a9-1f3d-4c8e-b5a6-7d9f0e1c2b38"


class _FakeEngine(BaseEngine):
    """Engine stub exposing the generation guard without a real model."""


class _HangingModel(ToolableFakeChatModel):
    """Streams ``first`` (nothing when empty), then hangs until cancelled;
    ``called`` is set when the model is asked."""

    first: str = ""
    called: Optional[Any] = None

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        if self.called is not None:
            self.called.set()
        if self.first:
            yield ChatGenerationChunk(message=AIMessageChunk(content=self.first))
        await asyncio.sleep(30)
        yield ChatGenerationChunk(message=AIMessageChunk(content="never", chunk_position="last"))


class _SlowModel(ToolableFakeChatModel):
    """Answers "answer <question>" in two halves, ``delay`` seconds apart;
    hangs instead (setting ``called``) when the question is ``hang_on``."""

    delay: float = 0.3
    hang_on: str = ""
    called: Optional[Any] = None

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        question = next(m.content for m in reversed(messages) if m.type == "human")
        if question == self.hang_on:
            self.called.set()
            await asyncio.sleep(30)
        yield ChatGenerationChunk(message=AIMessageChunk(content="answer"))
        await asyncio.sleep(self.delay)
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=f" {question}", chunk_position="last")
        )


def _rows(service, conversation_id) -> list[tuple[str, str]]:
    return [
        (m.sender, m.content)
        for m in service.message_repo.get_messages_by_conversation(conversation_id)
    ]


async def _thread(checkpointer, conversation_id) -> list:
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": str(conversation_id)}})
    return [] if tup is None else tup.checkpoint["channel_values"]["messages"]


async def settle_checkpoint_prunes() -> None:
    """Wait for the prune worker (#815) to have nothing left to do: a turn
    that ends normally on the real checkpointer queues a prune of its
    thread, which must end before the test reads the tables or closes the
    saver."""
    running = checkpoint_prunes.running()
    if running:
        await asyncio.wait_for(asyncio.gather(*running), 30)


def _consume(service, conversation_id, payload, events: list):
    """Consume a turn the way Starlette does: inside an anyio cancel scope the
    disconnect cancels. Returns the task and a holder for the scope."""
    holder: dict = {}

    async def run():
        with anyio.CancelScope() as scope:
            holder["scope"] = scope
            async for chunk in service.query_and_respond_stream(conversation_id, payload):
                events.extend(_parse_ndjson(chunk))

    return asyncio.create_task(run()), holder


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)


def _model(monkeypatch, build):
    monkeypatch.setattr(agent_runner, "build_chat_model", lambda llm, **kw: build())


# =====================================================================
# The wire: client_turn_id, the turn event, the ids on done
# =====================================================================


class TestWire:
    async def test_the_turn_event_and_done_carry_the_row_ids(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(
            monkeypatch,
            lambda: ToolableFakeChatModel(messages=iter([AIMessage(content="Hello there.")])),
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        events = _parse_ndjson(
            [
                chunk
                async for chunk in service.query_and_respond_stream(
                    conversation.id, ConversationQuery(question="Hi", client_turn_id=TURN_1)
                )
            ]
        )

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        user, answer = rows
        assert events[0] == {
            "t": "turn",
            "user_message_id": user.id,
            "client_turn_id": TURN_1,
        }
        assert events[-1] == {
            "t": "done",
            "user_message_id": user.id,
            "assistant_message_id": answer.id,
        }
        assert [e["t"] for e in events].count("turn") == 1

    async def test_a_turn_without_a_client_id_says_null(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(
            monkeypatch,
            lambda: ToolableFakeChatModel(messages=iter([AIMessage(content="Hello.")])),
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        events = _parse_ndjson(
            [
                chunk
                async for chunk in service.query_and_respond_stream(
                    conversation.id, ConversationQuery(question="Hi")
                )
            ]
        )

        assert events[0]["t"] == "turn"
        assert events[0]["client_turn_id"] is None
        user = service.message_repo.get_messages_by_conversation(conversation.id)[0]
        assert user.client_turn_id is None

    async def test_a_refused_turn_says_done_with_no_ids(self, test_db_session, mock_llm):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        async with conversation_turns.closing(conversation.id):
            events = _parse_ndjson(
                [
                    chunk
                    async for chunk in service.query_and_respond_stream(
                        conversation.id, ConversationQuery(question="Too late")
                    )
                ]
            )

        assert [e["t"] for e in events] == ["error", "done"]
        assert events[-1]["user_message_id"] is None
        assert events[-1]["assistant_message_id"] is None

    async def test_the_client_turn_id_is_kept_on_the_row_and_in_the_thread(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(
            monkeypatch,
            lambda: ToolableFakeChatModel(messages=iter([AIMessage(content="Hello.")])),
        )
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        turn_id = "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00"

        _ = [
            chunk
            async for chunk in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="Hi", client_turn_id=turn_id)
            )
        ]

        user, answer = service.message_repo.get_messages_by_conversation(conversation.id)
        assert user.client_turn_id == turn_id
        assert answer.client_turn_id is None
        thread = await _thread(checkpointer, conversation.id)
        assert [m.type for m in thread] == ["human", "ai"]
        assert thread[0].id == turn_id

    async def test_a_question_without_a_client_id_still_gets_an_id_in_the_thread(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(
            monkeypatch,
            lambda: ToolableFakeChatModel(messages=iter([AIMessage(content="Hello.")])),
        )
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)

        for question in ("First", "Second"):
            _ = [
                chunk
                async for chunk in service.query_and_respond_stream(
                    conversation.id, ConversationQuery(question=question)
                )
            ]

        humans = [m for m in await _thread(checkpointer, conversation.id) if m.type == "human"]
        assert len(humans) == 2
        assert all(isinstance(m.id, str) and len(m.id) == 36 for m in humans)
        assert humans[0].id != humans[1].id

    @pytest.mark.usefixtures("checkpointer_tables")
    async def test_the_postgres_checkpointer_keeps_the_question_id(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine
    ):
        from src.agents.checkpoint import open_checkpointer

        _model(
            monkeypatch,
            lambda: ToolableFakeChatModel(messages=iter([AIMessage(content="Hello.")])),
        )
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            try:
                _ = [
                    chunk
                    async for chunk in service.query_and_respond_stream(
                        conversation.id,
                        ConversationQuery(question="Hi", client_turn_id=TURN_2),
                    )
                ]
                await settle_checkpoint_prunes()
                thread = await _thread(saver, conversation.id)
            finally:
                await saver.adelete_thread(str(conversation.id))

        assert thread[0].type == "human"
        assert thread[0].id == TURN_2

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "has space",
            "semi;colon",
            "a" * 65,
            "under_score",
            "slash/x",
            "turn-1",
            "erudi-next-request",
            "0b6f2f5e2a434f7e9a517c3d2b1e9f00",
            "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f0",
            "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00-x",
            "zb6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00",
        ],
    )
    def test_an_invalid_client_turn_id_is_rejected(self, client, mock_llm, bad):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()

        response = client.post(
            f"/erudi/conversations/{conversation['id']}/query",
            json={"question": "Hi", "client_turn_id": bad},
        )

        assert response.status_code == 422

    def test_a_uuid_client_turn_id_is_accepted_in_its_lowercase_form(self):
        query = ConversationQuery(
            question="Hi", client_turn_id="0B6F2F5E-2A43-4F7E-9A51-7C3D2B1E9F00"
        )
        assert query.client_turn_id == "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00"


# =====================================================================
# Stop: what an interrupted turn leaves behind
# =====================================================================


class TestStop:
    async def test_a_stop_before_the_first_token_persists_the_interrupted_marker(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        called = asyncio.Event()
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), called=called))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task, holder = _consume(
            service,
            conversation.id,
            ConversationQuery(question="A long one", client_turn_id=TURN_3),
            events,
        )
        await asyncio.wait_for(called.wait(), 5)
        holder["scope"].cancel()
        await asyncio.wait_for(task, 10)

        assert _rows(service, conversation.id) == [
            ("user", "A long one"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [(m.type, m.content) for m in thread] == [
            ("human", "A long one"),
            ("ai", INTERRUPTED_ANSWER_MESSAGE),
        ]
        assert thread[0].id == TURN_3
        # The stream never reached its end: no done, the turn event did go out.
        assert [e["t"] for e in events] == ["turn"]
        # /compact no longer finds an unanswered question.
        await _ConversationCompactionStore(service, conversation.id).refuse_if_open()

    async def test_a_stop_during_reasoning_keeps_the_trace_with_the_marker(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        called = asyncio.Event()
        _model(
            monkeypatch,
            lambda: _HangingModel(messages=iter([]), first="<think>Weighing it", called=called),
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task, holder = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        for _ in range(250):
            if any(e["t"] == "thinking" for e in events):
                break
            await asyncio.sleep(0.02)
        holder["scope"].cancel()
        await asyncio.wait_for(task, 10)

        answer = service.message_repo.get_messages_by_conversation(conversation.id)[-1]
        assert answer.sender == "llm"
        assert answer.content == INTERRUPTED_ANSWER_MESSAGE
        assert any(e["t"] == "thinking" for e in answer.trace or [])

    async def test_a_stop_mid_answer_keeps_the_streamed_text(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), first="The partial answer "))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task, holder = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        for _ in range(250):
            if any(e["t"] == "answer" for e in events):
                break
            await asyncio.sleep(0.02)
        holder["scope"].cancel()
        await asyncio.wait_for(task, 10)

        # The thread holds the stored text exactly, marked as cut.
        assert _rows(service, conversation.id) == [
            ("user", "Q"),
            ("llm", "The partial answer"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert thread[-1].content == "The partial answer"
        assert thread[-1].additional_kwargs.get(CUT_ANSWER_KWARG) is True

    async def test_a_stop_after_a_notice_keeps_the_notice_then_the_marker(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        called = asyncio.Event()
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), called=called))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task, holder = _consume(
            service,
            conversation.id,
            ConversationQuery(question="Look", images=["data:image/png;base64,AAAA"]),
            events,
        )
        await asyncio.wait_for(called.wait(), 5)
        holder["scope"].cancel()
        await asyncio.wait_for(task, 10)

        notice = next(e["text"] for e in events if e["t"] == "answer")
        answer = service.message_repo.get_messages_by_conversation(conversation.id)[-1]
        assert answer.content == f"{notice}{INTERRUPTED_ANSWER_MESSAGE}".strip()

    async def test_a_stop_while_attachments_are_read_writes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        reading = threading.Event()
        release = threading.Event()
        real = conversation_services.resolve_attachments

        def slow_resolve(paths, **kwargs):
            reading.set()
            release.wait(5)
            return real(paths, **kwargs)

        monkeypatch.setattr(conversation_services, "resolve_attachments", slow_resolve)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task, holder = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        while not reading.is_set():
            await asyncio.sleep(0.01)
        holder["scope"].cancel()
        release.set()
        await asyncio.wait_for(task, 10)

        assert _rows(service, conversation.id) == []
        assert events == []

    async def test_a_stop_while_waiting_for_the_previous_turn_writes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        earlier = conversation_turns.begin(conversation.id)
        events: list = []
        try:
            task, holder = _consume(
                service, conversation.id, ConversationQuery(question="Q"), events
            )
            await asyncio.sleep(0.1)
            assert not task.done(), "the turn must wait for the earlier work"
            holder["scope"].cancel()
            await asyncio.wait_for(task, 5)
        finally:
            conversation_turns.end(conversation.id, earlier)

        assert _rows(service, conversation.id) == []
        assert events == []

    async def test_no_assistant_row_without_its_user_row_when_the_question_fails_to_persist(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        def failing(*args, **kwargs):
            raise RuntimeError("disk gone")

        monkeypatch.setattr(service, "_persist_user_message", failing)

        events = _parse_ndjson(
            [
                chunk
                async for chunk in service.query_and_respond_stream(
                    conversation.id, ConversationQuery(question="Q")
                )
            ]
        )

        assert _rows(service, conversation.id) == []
        assert [e["t"] for e in events] == ["error", "done"]
        assert events[-1]["user_message_id"] is None
        assert events[-1]["assistant_message_id"] is None


class TestLeavingAtTheEnd:
    """A client that leaves while the turn writes its answer (after the last
    token, before ``done``) still leaves the answer in the table: the write is
    never skipped by the cancellation, nor retried as interrupted."""

    async def test_a_client_leaving_during_the_final_write_keeps_the_answer(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        async def fake_stream(**kwargs):
            yield {"t": "answer", "text": "The whole answer."}
            # The client leaves as the generation ends: the cancellation is
            # pending when the service writes the answer.
            holder["scope"].cancel()

        service.runner.astream_text = fake_stream
        task, holder_ = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        holder = holder_  # the scope the consumer opens, read when the stream runs
        await asyncio.wait_for(task, 10)

        assert _rows(service, conversation.id) == [
            ("user", "Q"),
            ("llm", "The whole answer."),
        ]

    async def test_a_client_leaving_during_the_error_write_keeps_the_failure(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        async def fake_stream(**kwargs):
            yield {"t": "answer", "text": "Half"}
            holder["scope"].cancel()
            raise ValueError("kaput")

        service.runner.astream_text = fake_stream
        task, holder_ = _consume(service, conversation.id, ConversationQuery(question="Q"), [])
        holder = holder_  # the scope the consumer opens, read when the stream runs
        await asyncio.wait_for(task, 10)

        assert _rows(service, conversation.id) == [
            ("user", "Q"),
            ("llm", f"Half\n\n{agent_runner.ERROR_MESSAGE}"),
        ]


# =====================================================================
# A client_turn_id names one turn of its conversation
# =====================================================================


class TestReusedTurnId:
    def test_a_reused_client_turn_id_is_a_409_and_writes_nothing(
        self, client, mock_llm, test_db_session, monkeypatch
    ):
        from src.entities.Message import Message

        monkeypatch.setattr(
            agent_runner,
            "build_chat_model",
            lambda llm, **kw: ToolableFakeChatModel(messages=iter([AIMessage(content="A1.")])),
        )
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        url = f"/erudi/conversations/{conversation['id']}/query"

        first = client.post(url, json={"question": "q1", "client_turn_id": TURN_1})
        again = client.post(url, json={"question": "q2", "client_turn_id": TURN_1.upper()})

        assert first.status_code == 200
        assert again.status_code == 409
        body = again.json()
        assert body["error"]["type"] == "STATE_CONFLICT"
        assert body["error"]["detail"] == {"reason": "turn_id_reused"}
        rows = (
            test_db_session.query(Message)
            .filter(Message.conversation_id == conversation["id"])
            .order_by(Message.id)
            .all()
        )
        assert [(m.sender, m.content) for m in rows] == [("user", "q1"), ("llm", "A1.")]

    def test_the_same_id_on_another_conversation_is_another_turn(
        self, client, mock_llm, monkeypatch
    ):
        monkeypatch.setattr(
            agent_runner,
            "build_chat_model",
            lambda llm, **kw: ToolableFakeChatModel(messages=iter([AIMessage(content="A.")])),
        )
        one = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        two = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()

        for conversation in (one, two):
            response = client.post(
                f"/erudi/conversations/{conversation['id']}/query",
                json={"question": "q", "client_turn_id": TURN_1},
            )
            assert response.status_code == 200

    async def test_a_reuse_that_slips_past_the_endpoint_is_refused_in_the_stream(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Two requests with one id, the second checked before the first wrote
        its question: the stream checks again once the earlier turn has ended
        and refuses without writing anything -- the thread keeps the first
        question, never replaced in place."""
        _model(monkeypatch, lambda: _SlowModel(messages=iter([])))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        second: list = []

        one, _ = _consume(
            service, conversation.id, ConversationQuery(question="q1", client_turn_id=TURN_1), []
        )
        await asyncio.sleep(0.05)
        two, _ = _consume(
            service,
            conversation.id,
            ConversationQuery(question="q2", client_turn_id=TURN_1),
            second,
        )
        await asyncio.wait_for(asyncio.gather(one, two), 10)

        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "answer q1")]
        assert [e["t"] for e in second] == ["error", "done"]
        assert second[0]["refused"] == "turn_id_reused"
        assert second[-1]["user_message_id"] is None
        assert second[-1]["assistant_message_id"] is None
        thread = await _thread(checkpointer, conversation.id)
        assert [(m.type, m.content) for m in thread] == [("human", "q1"), ("ai", "answer q1")]
        assert thread[0].id == TURN_1

    def test_the_table_holds_one_row_per_turn_id_and_conversation(self, test_db_session, mock_llm):
        import sqlalchemy.exc

        from src.entities.Message import Message

        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        for content in ("a", "b"):
            test_db_session.add(
                Message(
                    conversation_id=conversation.id,
                    sender="user",
                    content=content,
                    client_turn_id=TURN_1,
                )
            )
        with pytest.raises(sqlalchemy.exc.IntegrityError):
            test_db_session.flush()
        test_db_session.rollback()


# =====================================================================
# Order: a turn waits for the conversation's earlier work
# =====================================================================


class TestOrder:
    async def test_two_rapid_queries_keep_the_rows_in_exchange_order(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _model(monkeypatch, lambda: _SlowModel(messages=iter([])))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        first: list = []
        second: list = []

        one, _ = _consume(service, conversation.id, ConversationQuery(question="q1"), first)
        await asyncio.sleep(0.05)
        two, _ = _consume(service, conversation.id, ConversationQuery(question="q2"), second)
        await asyncio.wait_for(asyncio.gather(one, two), 10)

        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "answer q1"),
            ("user", "q2"),
            ("llm", "answer q2"),
        ]
        assert first[-1]["t"] == "done" and second[-1]["t"] == "done"

    async def test_a_send_right_after_a_stop_lands_after_the_stopped_exchange(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        called = asyncio.Event()
        _model(monkeypatch, lambda: _SlowModel(messages=iter([]), hang_on="q1", called=called))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)

        stopped, holder = _consume(service, conversation.id, ConversationQuery(question="q1"), [])
        await asyncio.wait_for(called.wait(), 5)
        holder["scope"].cancel()
        sent, _ = _consume(service, conversation.id, ConversationQuery(question="q2"), [])
        await asyncio.wait_for(asyncio.gather(stopped, sent), 10)

        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
            ("user", "q2"),
            ("llm", "answer q2"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.type for m in thread] == ["human", "ai", "human", "ai"]

    async def test_a_query_waits_for_the_title_in_flight(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        title_started = asyncio.Event()
        title_release = asyncio.Event()
        order: list = []

        async def slow_title(self, conversation_id, question, work):
            title_started.set()
            await title_release.wait()
            order.append("title-end")
            yield "Title"

        monkeypatch.setattr(ConversationService, "_title_stream", slow_title)
        _model(
            monkeypatch,
            lambda: ToolableFakeChatModel(messages=iter([AIMessage(content="Answer.")])),
        )
        real_persist = service._persist_user_message

        def persist(*args, **kwargs):
            order.append("question-persisted")
            return real_persist(*args, **kwargs)

        monkeypatch.setattr(service, "_persist_user_message", persist)

        async def title():
            async for _ in service.generate_title_stream(conversation.id, "Hi"):
                pass

        titling = asyncio.create_task(title())
        await asyncio.wait_for(title_started.wait(), 5)
        query, _ = _consume(service, conversation.id, ConversationQuery(question="Hi"), [])
        await asyncio.sleep(0.1)
        assert order == []
        title_release.set()
        await asyncio.wait_for(asyncio.gather(titling, query), 10)

        assert order == ["title-end", "question-persisted"]


# =====================================================================
# Stop while the model loads (#818): settled at once, the load goes on
# =====================================================================


class _BlockingLoad:
    """``build_chat_model`` whose first call loads until released; every
    later call finds the model loaded. Counts the loads and how many calls
    ever ran at once. Like the real factory, it reads the model's weights
    folder once the child is up (the image costs), which a load left
    running by a stopped request does after that request has ended."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.loaded = False
        self.loads = 0
        self.active = 0
        self.max_active = 0
        self._count = threading.Lock()

    def __call__(self, llm, **kwargs):
        with self._count:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if not self.loaded:
                self.loads += 1
                self.started.set()
                assert self.release.wait(10), "the load was never released"
                self.loaded = True
            _ = llm.link
            return ToolableFakeChatModel(messages=iter([AIMessage(content="Hello.")]))
        finally:
            with self._count:
                self.active -= 1


@pytest.fixture
def blocking_load(monkeypatch):
    load = _BlockingLoad()
    monkeypatch.setattr(agent_runner, "build_chat_model", load)
    BaseEngine._pending_load = None
    BaseEngine._failed_load = None
    yield load
    load.release.set()
    BaseEngine._pending_load = None
    BaseEngine._failed_load = None


async def _load_started(load: _BlockingLoad) -> None:
    assert await asyncio.to_thread(load.started.wait, 5)


async def _load_settled() -> None:
    pending = BaseEngine._pending_load
    if pending is not None:
        await asyncio.wait({pending.task}, timeout=5)


class TestStopDuringTheModelLoad:
    async def test_the_stop_settles_at_once_while_the_load_goes_on(
        self, test_db_session, mock_llm, engine, blocking_load
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task, holder = _consume(
            service, conversation.id, ConversationQuery(question="Q", client_turn_id=TURN_1), events
        )
        await _load_started(blocking_load)
        stopped = time.perf_counter()
        holder["scope"].cancel()
        await asyncio.wait_for(task, 2)

        assert time.perf_counter() - stopped < 0.5
        assert not blocking_load.release.is_set()
        assert _rows(service, conversation.id) == [
            ("user", "Q"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
        ]
        assert [e["t"] for e in events] == ["turn"]
        blocking_load.release.set()
        await _load_settled()

    async def test_the_next_turn_waits_for_the_load_and_uses_it(
        self, test_db_session, mock_llm, engine, blocking_load
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        stopped, holder = _consume(service, conversation.id, ConversationQuery(question="q1"), [])
        await _load_started(blocking_load)
        holder["scope"].cancel()
        await asyncio.wait_for(stopped, 2)
        events: list = []
        sent, _ = _consume(service, conversation.id, ConversationQuery(question="q2"), events)
        await asyncio.sleep(0.3)
        assert not sent.done()
        blocking_load.release.set()
        await asyncio.wait_for(sent, 5)

        assert blocking_load.loads == 1
        assert blocking_load.max_active == 1
        assert events[-1]["t"] == "done"
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
            ("user", "q2"),
            ("llm", "Hello."),
        ]

    async def test_the_next_turn_answers_after_the_stopped_request_let_go_of_its_rows(
        self, test_db_session, mock_llm, engine, blocking_load
    ):
        """The load a stopped turn leaves running ends after that request:
        the stopped answer's commit expired the rows its session held, and
        the session's close detached them. The load must not read one of
        them, or it fails and the next message shows that failure."""
        service = ConversationService(test_db_session, InMemorySaver())
        conversation_id = service.create_conversation(llm_id=mock_llm.id).id

        stopped, holder = _consume(service, conversation_id, ConversationQuery(question="q1"), [])
        await _load_started(blocking_load)
        holder["scope"].cancel()
        await asyncio.wait_for(stopped, 2)
        # The stopped request's session closes before its load ends.
        test_db_session.expunge_all()
        blocking_load.release.set()
        await _load_settled()
        events: list = []
        sent, _ = _consume(service, conversation_id, ConversationQuery(question="q2"), events)
        await asyncio.wait_for(sent, 5)

        assert BaseEngine._failed_load is None
        assert not any(e["t"] == "error" for e in events)
        assert blocking_load.loads == 1
        assert _rows(service, conversation_id) == [
            ("user", "q1"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
            ("user", "q2"),
            ("llm", "Hello."),
        ]

    async def test_a_turn_stopped_while_it_waits_for_the_load_settles_at_once(
        self, test_db_session, mock_llm, engine, blocking_load
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        first, holder = _consume(service, conversation.id, ConversationQuery(question="q1"), [])
        await _load_started(blocking_load)
        holder["scope"].cancel()
        await asyncio.wait_for(first, 2)
        second, holder = _consume(service, conversation.id, ConversationQuery(question="q2"), [])
        await asyncio.sleep(0.3)
        stopped = time.perf_counter()
        holder["scope"].cancel()
        await asyncio.wait_for(second, 2)

        assert time.perf_counter() - stopped < 0.5
        assert not blocking_load.release.is_set()
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
            ("user", "q2"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
        ]
        blocking_load.release.set()
        await _load_settled()

    async def test_a_load_stopped_by_the_shutdown_ends_the_turn_as_interrupted(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Only the shutdown stops a load its turn still waits for: the turn
        ends the way a Stop ends it, never with a red error."""

        def stopped(llm, **kwargs):
            raise ModelLoadCancelledException()

        monkeypatch.setattr(agent_runner, "build_chat_model", stopped)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        events: list = []

        task, _ = _consume(service, conversation.id, ConversationQuery(question="Q"), events)
        await asyncio.wait({task}, timeout=5)

        assert task.done()
        assert not any(e["t"] == "error" for e in events)
        assert _rows(service, conversation.id) == [
            ("user", "Q"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
        ]

    async def test_the_message_after_a_stopped_load_says_why_the_model_reloads(
        self, test_db_session, mock_llm, engine, blocking_load
    ):
        """The stopped turn leaves the reload record alone: the next message,
        waiting for the load that goes on, says why the model reloads."""
        _FakeEngine._idle_unload = {"model_id": mock_llm.id, "reason": "manual"}
        try:
            service = ConversationService(test_db_session, InMemorySaver())
            conversation = service.create_conversation(llm_id=mock_llm.id)
            stopped, holder = _consume(
                service, conversation.id, ConversationQuery(question="q1"), []
            )
            await _load_started(blocking_load)
            holder["scope"].cancel()
            await asyncio.wait_for(stopped, 2)

            events: list = []
            sent, _ = _consume(service, conversation.id, ConversationQuery(question="q2"), events)
            for _ in range(50):
                if any(e["t"] == "memory_reload" for e in events):
                    break
                await asyncio.sleep(0.01)
            assert {"t": "memory_reload", "reason": "manual"} in events
            assert not sent.done()
            blocking_load.release.set()
            await asyncio.wait_for(sent, 5)

            assert sum(1 for e in events if e["t"] == "memory_reload") == 1
            assert _FakeEngine._idle_unload is None
        finally:
            _FakeEngine._idle_unload = None

    async def test_a_title_stopped_during_the_load_ends_at_once_and_the_query_goes_on(
        self, test_db_session, mock_llm, engine, blocking_load
    ):
        question = "Explain how tides work on Earth."
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        title_scope: dict = {}

        async def title():
            with anyio.CancelScope() as scope:
                title_scope["scope"] = scope
                async for _ in service.generate_title_stream(conversation.id, question):
                    pass

        titling = asyncio.create_task(title())
        await _load_started(blocking_load)
        stopped = time.perf_counter()
        title_scope["scope"].cancel()
        await asyncio.wait_for(titling, 2)
        assert time.perf_counter() - stopped < 0.5

        # The renderer sends the message anyway, and ends the turn at its
        # first event: the turn is named before the load ends.
        events: list = []
        query, holder = _consume(
            service, conversation.id, ConversationQuery(question=question), events
        )
        for _ in range(50):
            if events:
                break
            await asyncio.sleep(0.01)
        assert [e["t"] for e in events] == ["turn"]
        holder["scope"].cancel()
        await asyncio.wait_for(query, 2)

        assert time.perf_counter() - stopped < 1.5
        assert not blocking_load.release.is_set()
        assert _rows(service, conversation.id) == [
            ("user", question),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
        ]
        blocking_load.release.set()
        await _load_settled()


# =====================================================================
# The registry: wait_for_open
# =====================================================================


class TestWaitForOpen:
    async def test_it_waits_for_the_work_registered_before_the_caller(self):
        turns = ConversationTurns()
        earlier = turns.begin(7)
        mine = turns.begin(7)

        waiting = asyncio.create_task(turns.wait_for_open(7, exclude=mine, timeout=5))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        turns.end(7, earlier)
        await asyncio.wait_for(waiting, 1)
        turns.end(7, mine)

    async def test_it_never_waits_for_itself_nor_for_later_work(self):
        turns = ConversationTurns()
        mine = turns.begin(7)
        later = turns.begin(7)

        started = time.perf_counter()
        await asyncio.wait_for(turns.wait_for_open(7, exclude=mine, timeout=5), 1)

        assert time.perf_counter() - started < 0.5
        turns.end(7, mine)
        turns.end(7, later)

    async def test_it_ignores_other_conversations(self):
        turns = ConversationTurns()
        other = turns.begin(8)
        mine = turns.begin(7)

        await asyncio.wait_for(turns.wait_for_open(7, exclude=mine, timeout=5), 1)
        turns.end(8, other)
        turns.end(7, mine)

    async def test_a_never_ending_earlier_turn_is_waited_for_at_most_the_timeout(self, caplog):
        turns = ConversationTurns()
        stuck = turns.begin(7)
        mine = turns.begin(7)

        with caplog.at_level(logging.WARNING):
            started = time.perf_counter()
            await turns.wait_for_open(7, exclude=mine, timeout=0.1)
            elapsed = time.perf_counter() - started

        # The wait ends on the event loop's clock, whose step is about 16 ms
        # on Windows: measured with perf_counter it can read a little under
        # the timeout, never far under it.
        assert 0.06 <= elapsed < 1
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "conversation 7" in warnings[0].getMessage().lower()
        assert warnings[0].getMessage().isascii()
        # Still open: the wait never refuses nor ends anyone's work.
        assert not stuck.is_set()
        turns.end(7, stuck)
        turns.end(7, mine)

    @pytest.mark.parametrize("kind", ["title", "compact"])
    async def test_waiting_out_a_title_or_a_compaction_is_said_at_info(self, caplog, kind):
        """A title or a manual compaction writes no message row: waiting it
        out puts no row out of order, so the line is an INFO."""
        turns = ConversationTurns()
        other = turns.begin(7, kind=kind)
        mine = turns.begin(7)

        with caplog.at_level(logging.INFO):
            await turns.wait_for_open(7, exclude=mine, timeout=0.05)

        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
        lines = [
            r.getMessage() for r in caplog.records if "conversation 7" in r.getMessage().lower()
        ]
        assert len(lines) == 1
        assert "row" not in lines[0]
        assert lines[0].isascii()
        turns.end(7, other)
        turns.end(7, mine)

    async def test_the_default_bound_is_fifteen_seconds_read_at_the_call(self, monkeypatch):
        from src.domains.conversations import turns as turns_module

        assert turns_module.OPEN_WORK_WAIT_S == 15.0
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.05)
        turns = ConversationTurns()
        turns.begin(7)
        mine = turns.begin(7)

        await asyncio.wait_for(turns.wait_for_open(7, exclude=mine), 2)

    async def test_a_cancelled_wait_propagates_and_logs_nothing(self, caplog):
        turns = ConversationTurns()
        stuck = turns.begin(7)
        mine = turns.begin(7)

        with caplog.at_level(logging.WARNING):
            waiting = asyncio.create_task(turns.wait_for_open(7, exclude=mine, timeout=5))
            await asyncio.sleep(0.05)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting

        assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
        turns.end(7, stuck)
        turns.end(7, mine)
