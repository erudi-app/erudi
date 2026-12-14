"""``POST /conversations/{id}/compact`` and its service (#585).

The conversation is read without ever re-assigning a model (a conversation
whose model was deleted gets "pick a model first"), and refused while its
last row is a question without an answer. The runner compacts (see
``test_manual_compaction``); the service saves the separator -- a manual
``compaction`` event appended to the LAST answer's trace, never re-capped.
A summary that cannot be written is a 503 and one WARNING; a separator that
cannot be saved after the history was summarized is a 500 and one ERROR.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.runner import ERROR_MESSAGE
from src.core.exceptions import (
    CompactionFailedException,
    CompactionSeparatorException,
    EngineBusyException,
    StateConflictException,
)
from src.domains.conversations.services import TRACE_MAX_BYTES, ConversationService
from src.entities.Conversation import Conversation
from src.entities.Message import Message
from tests.test_compaction_keep import _ScriptedSummaryModel, _seed, _state
from tests.test_manual_compaction import _BrakeEngine, _Builds, _engine  # noqa: F401

pytestmark = pytest.mark.unit


def _exchanges(n: int) -> list:
    out = []
    for i in range(1, n + 1):
        out += [HumanMessage(f"q{i}", id=f"h{i}"), AIMessage(f"a{i}", id=f"a{i}")]
    return out


def _rows(db, conversation_id, n: int, *, last_content: str = "a", last_trace=None):
    """``n`` persisted exchanges; the last answer carries ``last_content``
    and ``last_trace``."""
    for i in range(1, n + 1):
        db.add(Message(conversation_id=conversation_id, sender="user", content=f"q{i}"))
        last = i == n
        db.add(
            Message(
                conversation_id=conversation_id,
                sender="llm",
                content=last_content if last else f"a{i}",
                trace=last_trace if last else [{"t": "thinking", "text": "earlier"}],
            )
        )
    db.commit()


def _answers(db, conversation_id) -> list:
    return (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id, Message.sender == "llm")
        .order_by(Message.id)
        .all()
    )


@pytest.fixture
def setup(test_db_session, mock_llm, monkeypatch):
    """A conversation with two exchanges, in SQL and in the checkpoint."""
    checkpointer = InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    _rows(test_db_session, conversation.id, 2)
    builds = _Builds(
        monkeypatch, _ScriptedSummaryModel(messages=iter([]), script=["Ada lives in Lyon."])
    )
    return service, conversation, checkpointer, builds


# ===================== the service =====================


async def test_a_compaction_saves_its_separator_on_the_last_answer(setup, test_db_session):
    service, conversation, cp, _builds = setup
    await _seed(cp, str(conversation.id), _exchanges(2))

    result = await service.compact_conversation(conversation.id)

    assert result == {"summarized": 1, "reason": "length", "summary": "Ada lives in Lyon."}
    first, last = _answers(test_db_session, conversation.id)
    assert first.trace == [{"t": "thinking", "text": "earlier"}]
    assert last.trace == [
        {
            "t": "compaction",
            "phase": "done",
            "manual": True,
            "reason": "length",
            "summarized": 1,
            "summary": "Ada lives in Lyon.",
            # Never ``kept_from``: everything above a /compact separator is
            # frozen, its own exchange included.
        }
    ]
    state = await _state(cp, str(conversation.id))
    assert [m.id for m in state[1:]] == ["a1", "h2", "a2"]


async def test_the_separator_is_appended_without_recapping_the_trace(
    test_db_session, mock_llm, monkeypatch
):
    cp = InMemorySaver()
    service = ConversationService(test_db_session, cp)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    full = [{"t": "thinking", "text": "x" * 1000} for _ in range(33)]
    assert len(json.dumps(full)) > TRACE_MAX_BYTES
    _rows(test_db_session, conversation.id, 2, last_trace=full)
    _Builds(monkeypatch, _ScriptedSummaryModel(messages=iter([])))
    await _seed(cp, str(conversation.id), _exchanges(2))

    await service.compact_conversation(conversation.id)

    last = _answers(test_db_session, conversation.id)[-1]
    assert last.trace[:-1] == full
    assert last.trace[-1]["manual"] is True


async def test_after_a_failed_turn_the_separator_goes_on_the_error_turn(
    test_db_session, mock_llm, monkeypatch
):
    cp = InMemorySaver()
    service = ConversationService(test_db_session, cp)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    _rows(test_db_session, conversation.id, 2, last_content=ERROR_MESSAGE)
    _Builds(monkeypatch, _ScriptedSummaryModel(messages=iter([])))
    # The thread state as the runner's repair closed the failed turn.
    await _seed(
        cp,
        str(conversation.id),
        [*_exchanges(1), HumanMessage("q2", id="h2"), AIMessage(ERROR_MESSAGE, id="err")],
    )

    result = await service.compact_conversation(conversation.id)

    assert result["summarized"] == 1
    assert _answers(test_db_session, conversation.id)[-1].trace[-1]["manual"] is True


async def test_nothing_to_compact_loads_nothing_and_stores_nothing(
    test_db_session, mock_llm, monkeypatch
):
    cp = InMemorySaver()
    service = ConversationService(test_db_session, cp)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    _rows(test_db_session, conversation.id, 1)
    builds = _Builds(monkeypatch, _ScriptedSummaryModel(messages=iter([])))
    await _seed(cp, str(conversation.id), _exchanges(1))

    assert await service.compact_conversation(conversation.id) == {"summarized": 0}

    assert builds.calls == []
    assert _answers(test_db_session, conversation.id)[-1].trace is None


async def test_an_unanswered_last_question_is_refused(setup, test_db_session):
    service, conversation, cp, builds = setup
    test_db_session.add(Message(conversation_id=conversation.id, sender="user", content="q3"))
    test_db_session.commit()
    await _seed(cp, str(conversation.id), [*_exchanges(2), HumanMessage("q3", id="h3")])

    with pytest.raises(StateConflictException) as raised:
        await service.compact_conversation(conversation.id)

    assert raised.value.status_code == 409
    assert raised.value.detail == {"reason": "unanswered_question"}
    assert builds.calls == []


async def test_queued_messages_put_back_by_the_settle_are_refused_like_an_unanswered_question(
    setup, test_db_session
):
    """The settle ends the conversation on user messages without an answer:
    ``/compact`` refuses it until one is answered (or a new message is)."""
    from src.domains.conversations.queue import ConversationQueueService

    service, conversation, cp, builds = setup
    await _seed(cp, str(conversation.id), _exchanges(2))
    queue = ConversationQueueService(test_db_session, cp)
    queue.add(conversation.id, "11111111-1111-4111-8111-111111111111", "queued")
    await queue.settle()

    with pytest.raises(StateConflictException) as raised:
        await service.compact_conversation(conversation.id)

    assert raised.value.status_code == 409
    assert raised.value.detail == {"reason": "unanswered_question"}
    assert builds.calls == []


async def test_a_conversation_without_a_model_is_refused_and_never_rebound(
    setup, test_db_session, monkeypatch
):
    service, conversation, cp, builds = setup
    test_db_session.query(Conversation).filter(Conversation.id == conversation.id).update(
        {"llm_id": None}
    )
    test_db_session.commit()
    await _seed(cp, str(conversation.id), _exchanges(2))
    commits: list = []
    monkeypatch.setattr(test_db_session, "commit", lambda: commits.append(1))

    with pytest.raises(StateConflictException) as raised:
        await service.compact_conversation(conversation.id)

    assert raised.value.status_code == 409
    assert raised.value.detail == {"reason": "no_model"}
    assert "pick a model" in raised.value.message
    assert commits == []
    test_db_session.expire_all()
    assert test_db_session.get(Conversation, conversation.id).llm_id is None
    assert builds.calls == []


async def test_a_summary_that_cannot_be_written_changes_nothing(
    test_db_session, mock_llm, monkeypatch
):
    cp = InMemorySaver()
    service = ConversationService(test_db_session, cp)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    _rows(test_db_session, conversation.id, 2)
    _Builds(
        monkeypatch,
        _ScriptedSummaryModel(messages=iter([]), script=[ValueError("x"), ValueError("y")]),
    )
    await _seed(cp, str(conversation.id), _exchanges(2))

    with pytest.raises(CompactionFailedException):
        await service.compact_conversation(conversation.id)

    assert _answers(test_db_session, conversation.id)[-1].trace is None
    assert [m.id for m in await _state(cp, str(conversation.id))] == ["h1", "a1", "h2", "a2"]


async def test_a_separator_that_cannot_be_saved_after_the_checkpoint(
    setup, test_db_session, monkeypatch
):
    service, conversation, cp, _builds = setup
    await _seed(cp, str(conversation.id), _exchanges(2))

    def _broken_commit():
        raise RuntimeError("database gone")

    monkeypatch.setattr(test_db_session, "commit", _broken_commit)

    with pytest.raises(CompactionSeparatorException) as raised:
        await service.compact_conversation(conversation.id)

    assert isinstance(raised.value.__cause__, RuntimeError)
    state = await _state(cp, str(conversation.id))
    assert state[0].additional_kwargs.get("lc_source") == "summarization"


async def test_a_busy_engine_is_refused(setup, monkeypatch):
    from src.engines import base_engine

    service, conversation, cp, builds = setup
    monkeypatch.setattr(base_engine, "GENERATION_BUSY_WAIT_S", 0.05)
    await _seed(cp, str(conversation.id), _exchanges(2))

    async with _BrakeEngine.generation_guard():
        with pytest.raises(EngineBusyException):
            await service.compact_conversation(conversation.id)

    assert builds.calls == []


# ===================== the endpoint =====================


def _client_conversation(client, test_db_session, mock_llm, exchanges=2):
    conversation_id = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()[
        "id"
    ]
    _rows(test_db_session, conversation_id, exchanges)
    asyncio.run(_seed(client.app.state.checkpointer, str(conversation_id), _exchanges(exchanges)))
    return conversation_id


def test_the_endpoint_answers_with_what_was_summarized(client, test_db_session, mock_llm, setup):
    conversation_id = _client_conversation(client, test_db_session, mock_llm)

    response = client.post(f"/erudi/conversations/{conversation_id}/compact")

    assert response.status_code == 200
    assert response.json() == {
        "summarized": 1,
        "reason": "length",
        "summary": "Ada lives in Lyon.",
    }


def test_the_endpoint_with_nothing_to_compact(client, test_db_session, mock_llm, setup):
    conversation_id = _client_conversation(client, test_db_session, mock_llm, exchanges=1)

    response = client.post(f"/erudi/conversations/{conversation_id}/compact")

    assert response.status_code == 200
    assert response.json() == {"summarized": 0}


def test_the_endpoint_on_an_unknown_conversation_is_404(client):
    assert client.post("/erudi/conversations/999999/compact").status_code == 404


def test_the_endpoint_says_to_pick_a_model_first(client, test_db_session, mock_llm, setup):
    conversation_id = _client_conversation(client, test_db_session, mock_llm)
    test_db_session.query(Conversation).filter(Conversation.id == conversation_id).update(
        {"llm_id": None}
    )
    test_db_session.commit()

    response = client.post(f"/erudi/conversations/{conversation_id}/compact")

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["type"] == "STATE_CONFLICT"
    assert error["detail"] == {"reason": "no_model"}


def test_a_busy_engine_is_a_409_logged_at_info(
    client, test_db_session, mock_llm, setup, monkeypatch, caplog
):
    from src.agents.runner import AgentRunner

    conversation_id = _client_conversation(client, test_db_session, mock_llm)

    async def _busy(self, **kwargs):
        raise EngineBusyException()

    monkeypatch.setattr(AgentRunner, "acompact", _busy)

    with caplog.at_level(logging.INFO):
        response = client.post(f"/erudi/conversations/{conversation_id}/compact")

    assert response.status_code == 409
    assert response.json()["error"]["type"] == "ENGINE_BUSY"
    assert response.json()["error"]["message"] == "The model is busy; try again in a moment."
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def _records_from(caplog, level=logging.WARNING):
    return [r for r in caplog.records if r.levelno >= level]


@pytest.mark.parametrize(
    "script, cause",
    [
        ([ValueError("a bug"), ValueError("again")], "ValueError"),
        (["", ""], "no text"),
    ],
    ids=["two-failed-calls", "two-empty-summaries"],
)
def test_a_failed_summary_is_a_503_with_exactly_one_warning(
    client, test_db_session, mock_llm, monkeypatch, caplog, script, cause
):
    _Builds(monkeypatch, _ScriptedSummaryModel(messages=iter([]), script=list(script)))
    conversation_id = _client_conversation(client, test_db_session, mock_llm)

    with caplog.at_level(logging.DEBUG):
        response = client.post(f"/erudi/conversations/{conversation_id}/compact")

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["type"] == "COMPACTION_FAILED"
    assert "nothing was changed" in error["message"]
    records = _records_from(caplog)
    assert [r.levelno for r in records] == [logging.WARNING]
    assert records[0].exc_info is None
    assert cause in records[0].getMessage()
    assert "retry attempt" in records[0].getMessage()


def test_a_thread_that_cannot_be_written_is_a_503_with_one_warning(
    client, test_db_session, mock_llm, setup, monkeypatch, caplog
):
    from tests.test_manual_compaction import _FailingWrites

    client.app.state.checkpointer = _FailingWrites()
    conversation_id = _client_conversation(client, test_db_session, mock_llm)
    client.app.state.checkpointer.broken = True

    with caplog.at_level(logging.INFO):
        response = client.post(f"/erudi/conversations/{conversation_id}/compact")

    assert response.status_code == 503
    assert "nothing was changed" in response.json()["error"]["message"]
    records = _records_from(caplog)
    assert [r.levelno for r in records] == [logging.WARNING]
    assert "RuntimeError" in records[0].getMessage()
    client.app.state.checkpointer.broken = False
    state = asyncio.run(_state(client.app.state.checkpointer, str(conversation_id)))
    assert [m.id for m in state] == ["h1", "a1", "h2", "a2"]


def test_a_lost_separator_is_a_500_with_one_error_and_its_traceback(
    client, test_db_session, mock_llm, setup, monkeypatch, caplog
):
    conversation_id = _client_conversation(client, test_db_session, mock_llm)

    def _broken_commit():
        raise RuntimeError("database gone")

    monkeypatch.setattr(test_db_session, "commit", _broken_commit)

    with caplog.at_level(logging.INFO):
        response = client.post(f"/erudi/conversations/{conversation_id}/compact")

    assert response.status_code == 500
    error = response.json()["error"]
    assert error["type"] == "COMPACTION_SEPARATOR_NOT_SAVED"
    assert "summarized" in error["message"]
    records = _records_from(caplog)
    assert [r.levelno for r in records] == [logging.ERROR]
    assert records[0].exc_info is not None


class _DeletingSummaryModel(_ScriptedSummaryModel):
    """A summary client during whose call the user deletes the conversation."""

    delete: object = None

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        await self.delete()
        return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        await self.delete()
        async for chunk in super()._astream(messages, stop=stop, run_manager=run_manager, **kwargs):
            yield chunk


async def test_a_delete_during_the_summary_waits_for_it_and_leaves_no_thread(
    test_db_session, mock_llm, monkeypatch
):
    """The user deletes the conversation while its summary runs: the delete
    waits for the compaction to end (``src.domains.conversations.turns``),
    then removes the rows and the thread the compaction rewrote."""
    cp = InMemorySaver()
    service = ConversationService(test_db_session, cp)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    conversation_id = conversation.id
    _rows(test_db_session, conversation_id, 2)
    await _seed(cp, str(conversation_id), _exchanges(2))
    deletes: list = []

    async def _delete():
        if not deletes:
            deletes.append(
                asyncio.create_task(
                    ConversationService(test_db_session, cp).delete_conversation(conversation_id)
                )
            )
        await asyncio.sleep(0.05)
        assert not deletes[0].done(), "the delete must wait for the compaction"

    _Builds(monkeypatch, _DeletingSummaryModel(messages=iter([]), delete=_delete))

    result = await service.compact_conversation(conversation_id)
    await asyncio.wait_for(deletes[0], 5)

    assert result["summarized"] > 0
    assert await cp.aget_tuple({"configurable": {"thread_id": str(conversation_id)}}) is None
    test_db_session.expire_all()
    assert test_db_session.get(Conversation, conversation_id) is None


async def test_the_separator_goes_on_the_answer_read_under_the_guard(
    test_db_session, mock_llm, monkeypatch
):
    """A turn persists its answer only after it releases the guard: a
    /compact queued meanwhile reads the conversation's last row once it holds
    the guard, so the answer that just landed is neither refused as an open
    question nor skipped by the separator."""
    from src.engines import base_engine

    monkeypatch.setattr(base_engine, "GENERATION_BUSY_WAIT_S", 2.0)
    cp = InMemorySaver()
    service = ConversationService(test_db_session, cp)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    _rows(test_db_session, conversation.id, 2)
    _Builds(monkeypatch, _ScriptedSummaryModel(messages=iter([])))
    await _seed(cp, str(conversation.id), _exchanges(3))

    async with _BrakeEngine.generation_guard():
        # The third turn: its question is persisted, its answer is not yet.
        test_db_session.add(Message(conversation_id=conversation.id, sender="user", content="q3"))
        test_db_session.commit()
        compact = asyncio.create_task(service.compact_conversation(conversation.id))
        await asyncio.sleep(0.1)
    # The turn released the guard; its answer lands before /compact runs.
    test_db_session.add(Message(conversation_id=conversation.id, sender="llm", content="a3"))
    test_db_session.commit()

    result = await compact

    assert result["summarized"] > 0
    last = _answers(test_db_session, conversation.id)[-1]
    assert last.content == "a3"
    assert last.trace[-1]["manual"] is True
