"""Approval cards in a conversation: pause, answer, settle, close at start (#902).

The service's half of the T6 recipes (work/160/trial-t6): a step whose rule
asks pauses the turn -- the answer row holds the pending line and the card in
its trace, the card's rows wait in ``tool_approvals``; the card's answer
resumes the turn on the same answer row (and writes its rule); a second
answer is a 409; Stop, a new message, a model or mode change and a compaction
refuse the card and close its step in the thread (E3, E5, E6); a take-back
supersedes it (E4); the next start closes it as interrupted, from the table
(E8); the queue settle leaves a waiting conversation's queue alone (X4).

Run against the real throwaway cluster (the turn's sessions join the test's
transaction) with an in-memory checkpointer and a scripted model.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
from src.agents.kb_mode import TurnPlan
from src.agents.runner import INTERRUPTED_ANSWER_MESSAGE
from src.agents.tools import calculator
from src.core import config
from src.core.exceptions import StateConflictException
from src.domains.conversations import approvals
from src.domains.conversations.approvals import APPROVAL_PENDING_MESSAGE
from src.domains.conversations.queue import ConversationQueueService
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.permissions import store as permission_store
from src.domains.permissions.repository import PermissionRepository
from src.entities.ConversationQueueItem import ConversationQueueItem
from src.entities.ToolApproval import ToolApproval
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_keep import _WindowEngine
from tests.test_conversations import _parse_ndjson
from tests.test_turn_lifecycle import TURN_1, TURN_2, _thread, settle_checkpoint_prunes

pytestmark = pytest.mark.integration

CALL = {"name": "calculator", "args": {"expression": "6*7"}, "id": "abcdefghi"}
CALL_2 = {"name": "calculator", "args": {"expression": "1+1"}, "id": "bcdefghij"}


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    _WindowEngine.window = None
    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    yield
    _WindowEngine._last_used = None


@pytest.fixture(autouse=True)
def tools_turn(monkeypatch):
    def plan(llm, **kwargs):
        return TurnPlan(
            system_prompt="s",
            tools=[calculator],
            kb_context_block=None,
            kb_language_line="",
            context=None,
        )

    monkeypatch.setattr(conversation_services, "plan_turn", plan)
    monkeypatch.setattr(conversation_services, "detect_supports_vision", lambda link: False)


def _model(monkeypatch, replies):
    model = ToolableFakeChatModel(messages=iter(replies))
    monkeypatch.setattr(agent_runner, "build_chat_model", lambda llm, **kw: model)
    return model


def _setup(test_db_session, mock_llm, *, rule="ask"):
    checkpointer = InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    PermissionRepository(test_db_session).set_rule(None, "calculator", rule)
    test_db_session.commit()
    return service, conversation.id, checkpointer


async def _send(service, conversation_id, question="compute", turn=TURN_1):
    events = _parse_ndjson(
        [
            chunk
            async for chunk in service.query_and_respond_stream(
                conversation_id, ConversationQuery(question=question, client_turn_id=turn)
            )
        ]
    )
    await settle_checkpoint_prunes()
    return events


async def _answer(service, conversation_id, approval_id, decision, reason=None):
    resumed = await service.answer_approval(conversation_id, approval_id, decision, reason)
    events = _parse_ndjson(
        [chunk async for chunk in service.resume_turn_stream(conversation_id, resumed)]
    )
    await settle_checkpoint_prunes()
    return events


def _rows(service, conversation_id):
    return service.message_repo.get_messages_by_conversation(conversation_id)


def _statuses(db, conversation_id):
    return [
        (r.tool_call_id, r.status, r.decided_by)
        for r in db.query(ToolApproval).filter(ToolApproval.conversation_id == conversation_id)
    ]


def _types(messages):
    return [m.type for m in messages]


async def _paused(service, conversation_id, monkeypatch, replies=None):
    _model(monkeypatch, replies or [AIMessage("", tool_calls=[CALL]), AIMessage("42.")])
    events = await _send(service, conversation_id)
    card = next(e for e in events if e["t"] == "approval_request")
    return events, card


async def test_a_step_that_asks_ends_the_turn_on_its_card(test_db_session, mock_llm, monkeypatch):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)

    events, card = await _paused(service, cid, monkeypatch)

    assert [e["t"] for e in events] == ["turn", "tool_call", "approval_request", "done"]
    assert card["calls"][0]["args"] == {"expression": "6*7"}
    assert card["calls"][0]["kind"] == "tool"
    assert card["calls"][0]["explanation"] == {
        "key": "calculator",
        "params": {"expression": "6*7"},
    }
    answer = _rows(service, cid)[-1]
    assert answer.content == APPROVAL_PENDING_MESSAGE
    assert [e["t"] for e in answer.trace] == ["tool_call", "approval_request"]
    assert events[-1]["assistant_message_id"] == answer.id
    pending = approvals.pending_approval_of(test_db_session, cid)
    assert pending["approval_id"] == card["approval_id"]
    assert pending["assistant_message_id"] == answer.id
    assert pending["calls"] == card["calls"]
    assert _statuses(test_db_session, cid) == [("abcdefghi", "pending", None)]
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai"]
    assert service.conversation_repo.get_conversation_by_id(cid).approval_pending is True


async def test_allowing_once_resumes_the_turn_on_the_same_answer(
    test_db_session, mock_llm, monkeypatch
):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    events, card = await _paused(service, cid, monkeypatch)
    paused_answer = events[-1]["assistant_message_id"]

    resumed = await _answer(service, cid, card["approval_id"], "allow_once")

    assert [e["t"] for e in resumed][:2] == ["turn", "approval_decision"]
    assert resumed[0]["resumed"] is True
    assert resumed[1] == {
        "t": "approval_decision",
        "approval_id": card["approval_id"],
        "decision": "allowed",
        "by": "user",
        "scope": "once",
        "reason": None,
    }
    assert "tool_result" in [e["t"] for e in resumed]
    assert resumed[-1]["assistant_message_id"] == paused_answer
    rows = _rows(service, cid)
    assert [r.sender for r in rows] == ["user", "llm"]
    assert rows[-1].content == "42."
    assert [e["t"] for e in rows[-1].trace] == [
        "tool_call",
        "approval_request",
        "approval_decision",
        "tool_result",
    ]
    assert _statuses(test_db_session, cid) == [("abcdefghi", "approved", "user")]
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai", "tool", "ai"]
    assert PermissionRepository(test_db_session).global_rules() == {"calculator": "ask"}


async def test_a_refusal_with_a_reason_reaches_the_model_and_the_tool_never_runs(
    test_db_session, mock_llm, monkeypatch
):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(
        service, cid, monkeypatch, [AIMessage("", tool_calls=[CALL]), AIMessage("As you wish.")]
    )

    resumed = await _answer(service, cid, card["approval_id"], "refuse", "  not now  ")

    decision = next(e for e in resumed if e["t"] == "approval_decision")
    assert (decision["decision"], decision["reason"]) == ("refused", "not now")
    thread = await _thread(checkpointer, cid)
    assert thread[2].type == "tool" and thread[2].status == "error"
    assert thread[2].content == "Refused by the user: not now"
    assert _rows(service, cid)[-1].content == "As you wish."


async def test_a_card_answered_twice_is_a_conflict_the_second_time(
    test_db_session, mock_llm, monkeypatch
):
    service, cid, _ = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    await _answer(service, cid, card["approval_id"], "allow_once")

    with pytest.raises(StateConflictException) as conflict:
        await service.answer_approval(cid, card["approval_id"], "refuse")
    assert conflict.value.detail == {"reason": "approval_not_pending"}


@pytest.mark.parametrize(
    "decision, level", [("allow_always", "global"), ("allow_conversation", "conversation")]
)
async def test_allowing_beyond_once_writes_an_allow_rule(
    test_db_session, mock_llm, monkeypatch, decision, level
):
    service, cid, _ = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)

    await _answer(service, cid, card["approval_id"], decision)

    repo = PermissionRepository(test_db_session)
    if level == "global":
        assert repo.global_rules() == {"calculator": "allow"}
        assert repo.conversation_rules(cid) == {}
    else:
        assert repo.global_rules() == {"calculator": "ask"}
        assert repo.conversation_rules(cid) == {"calculator": "allow"}


async def test_stop_refuses_the_card_and_closes_its_step(test_db_session, mock_llm, monkeypatch):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)

    assert await service.stop_approval(cid, card["approval_id"]) == {
        "approval_id": card["approval_id"],
        "status": "refused",
    }

    thread = await _thread(checkpointer, cid)
    assert _types(thread) == ["human", "ai", "tool", "ai"]
    assert thread[2].content == approvals.SETTLE_RESULTS["stop"]
    assert thread[3].content == INTERRUPTED_ANSWER_MESSAGE
    answer = _rows(service, cid)[-1]
    assert answer.content == INTERRUPTED_ANSWER_MESSAGE
    assert answer.trace[-1] == approvals.decision_event(card["approval_id"], "refused", "stop")
    assert _statuses(test_db_session, cid) == [("abcdefghi", "refused", "stop")]
    assert approvals.pending_approval_of(test_db_session, cid) is None
    with pytest.raises(StateConflictException):
        await service.stop_approval(cid, card["approval_id"])

    # The conversation goes on: the next question alternates.
    _model(monkeypatch, [AIMessage("Hello.")])
    events = await _send(service, cid, "hi", TURN_2)
    assert "".join(e["text"] for e in events if e["t"] == "answer") == "Hello."
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai", "tool", "ai", "human", "ai"]


async def test_a_new_message_refuses_the_waiting_card_first(test_db_session, mock_llm, monkeypatch):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)

    _model(monkeypatch, [AIMessage("Sure.")])
    await _send(service, cid, "never mind", TURN_2)

    assert _statuses(test_db_session, cid) == [("abcdefghi", "refused", "new_message")]
    thread = await _thread(checkpointer, cid)
    assert _types(thread) == ["human", "ai", "tool", "ai", "human", "ai"]
    assert thread[2].content == approvals.SETTLE_RESULTS["new_message"]
    rows = _rows(service, cid)
    assert rows[1].content == INTERRUPTED_ANSWER_MESSAGE
    assert rows[-1].content == "Sure."


@pytest.mark.parametrize("cause", ["model_change", "mode_change"])
async def test_a_model_or_mode_change_refuses_the_waiting_card(
    test_db_session, mock_llm, monkeypatch, cause
):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)

    assert await service.settle_approval_for(cid, cause) is True
    assert await service.settle_approval_for(cid, cause) is False

    assert _statuses(test_db_session, cid) == [("abcdefghi", "refused", cause)]
    assert (await _thread(checkpointer, cid))[2].content == approvals.SETTLE_RESULTS[cause]


async def test_a_compaction_refuses_the_waiting_card_before_it_summarizes(
    test_db_session, mock_llm, monkeypatch
):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    seen = {}

    async def _compact(self, conversation_id):
        seen["thread"] = _types(await _thread(checkpointer, conversation_id))
        return {"summarized": 0}

    monkeypatch.setattr(ConversationService, "_compact", _compact)

    assert await service.compact_conversation(cid) == {"summarized": 0}
    assert seen["thread"] == ["human", "ai", "tool", "ai"]
    assert _statuses(test_db_session, cid) == [("abcdefghi", "refused", "compaction")]


async def test_taking_the_turn_back_supersedes_its_card(test_db_session, mock_llm, monkeypatch):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    await _paused(service, cid, monkeypatch)

    await service.retract_turn(cid, TURN_1)

    assert _statuses(test_db_session, cid) == [("abcdefghi", "superseded", "superseded")]
    assert await _thread(checkpointer, cid) == []
    assert _rows(service, cid) == []


async def test_the_next_start_closes_a_card_left_waiting(test_db_session, mock_llm, monkeypatch):
    """E8: the card is found from the table, not from the graph's state."""
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)

    closed = await approvals.close_interrupted_at_start(
        checkpointer, permission_store._default_session_factory()
    )

    assert closed == 1
    assert _statuses(test_db_session, cid) == [("abcdefghi", "interrupted", "quit")]
    thread = await _thread(checkpointer, cid)
    assert _types(thread) == ["human", "ai", "tool", "ai"]
    assert thread[2].content == approvals.SETTLE_RESULTS["quit"]
    test_db_session.expire_all()
    answer = _rows(service, cid)[-1]
    assert answer.content == INTERRUPTED_ANSWER_MESSAGE
    assert answer.trace[-1] == approvals.decision_event(card["approval_id"], "interrupted", "quit")


async def test_the_queue_of_a_conversation_whose_card_waits_is_kept(
    test_db_session, mock_llm, monkeypatch
):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    await _paused(service, cid, monkeypatch)
    test_db_session.add(
        ConversationQueueItem(
            id="33333333-3333-4333-8333-333333333333",
            conversation_id=cid,
            position=0,
            question="later",
        )
    )
    test_db_session.commit()

    outcome = await ConversationQueueService(test_db_session, checkpointer).settle()

    assert outcome.dumped == {}
    assert test_db_session.query(ConversationQueueItem).count() == 1
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai"]


async def test_a_resume_with_no_paused_step_left_is_refused(test_db_session, mock_llm, monkeypatch):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    await service.runner.aclose_paused_turn(str(cid), frozenset(), "x", "y")

    with pytest.raises(StateConflictException):
        await service.answer_approval(cid, card["approval_id"], "allow_once")
    assert _rows(service, cid)[-1].content == INTERRUPTED_ANSWER_MESSAGE


async def test_a_turn_that_no_longer_offers_a_tool_closes_its_step_instead_of_resuming(
    test_db_session, mock_llm, monkeypatch
):
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    monkeypatch.setattr(
        conversation_services,
        "plan_turn",
        lambda llm, **kw: TurnPlan(
            system_prompt="s", tools=[], kb_context_block=None, kb_language_line="", context=None
        ),
    )

    events = await _answer(service, cid, card["approval_id"], "allow_once")

    assert events[-1]["t"] == "done"
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai", "tool", "ai"]
    assert _rows(service, cid)[-1].content == INTERRUPTED_ANSWER_MESSAGE
