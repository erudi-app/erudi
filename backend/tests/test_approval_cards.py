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
    answer = await service.answer_approval(conversation_id, approval_id, decision, reason)
    events = _parse_ndjson(
        [chunk async for chunk in service.resume_turn_stream(conversation_id, answer)]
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
        await service.answer_approval(cid, card["approval_id"], "allow_always")
    assert _rows(service, cid)[-1].content == INTERRUPTED_ANSWER_MESSAGE
    # N10: an answer that ends in the 409 writes no rule.
    assert PermissionRepository(test_db_session).global_rules() == {"calculator": "ask"}
    assert _statuses(test_db_session, cid) == [("abcdefghi", "interrupted", "superseded")]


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
    thread = await _thread(checkpointer, cid)
    assert _types(thread) == ["human", "ai", "tool", "ai"]
    # N2: the model reads why the call never ran, never a user's Stop.
    assert thread[2].content == approvals.SETTLE_RESULTS[approvals.CAUSE_UNAVAILABLE]
    assert _rows(service, cid)[-1].content == INTERRUPTED_ANSWER_MESSAGE


# ---------------------------------------------------------------- review fixes


async def test_always_allow_writes_a_rule_only_for_the_tool_the_turn_offered(
    test_db_session, mock_llm, monkeypatch
):
    """B1: a call of a tool the turn does not offer (here one a document
    could have told the model to call) gets no row and no card, so "Always
    allow" can never save a rule for it."""
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    invented = {"name": "files.delete", "args": {"path": "/"}, "id": "zzzzzzzzz"}
    _events, card = await _paused(
        service,
        cid,
        monkeypatch,
        [AIMessage("", tool_calls=[invented, CALL]), AIMessage("42.")],
    )

    assert [c["tool"] for c in card["calls"]] == ["calculator"]
    assert [s[0] for s in _statuses(test_db_session, cid)] == ["abcdefghi"]
    await _answer(service, cid, card["approval_id"], "allow_always")

    assert PermissionRepository(test_db_session).global_rules() == {"calculator": "allow"}
    thread = await _thread(checkpointer, cid)
    assert "is not a valid tool" in thread[2].content


async def test_a_rule_is_never_written_for_a_key_that_cannot_hold_one(test_db_session, mock_llm):
    """B1: a key outside the rule-key pattern gets the one-time answer only,
    never a 400 after the flip."""
    from src.agents.permissions import RecordedCall

    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    repo = PermissionRepository(test_db_session)
    approval_id = repo.record_step(
        cid, "m1", [RecordedCall("c1", "My Tool", "my tool", {}, "pending", None)]
    )
    test_db_session.commit()

    flipped, _event = approvals.answer(test_db_session, cid, approval_id, "allow_always", None)

    assert [row.tool_call_id for row in flipped] == ["c1"]
    assert "my tool" not in repo.global_rules()


async def test_allowing_a_skill_writes_no_rule_and_says_once(test_db_session, mock_llm):
    """#542: whatever answer the client sends, the next one asks again, and a
    card that also deletes writes no rule for the deletion."""
    from src.agents.permissions import RecordedCall

    _service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    repo = PermissionRepository(test_db_session)
    effects = {"asked_keys": ["files.delete", "skill.install"]}
    call = RecordedCall("c1", "bash", "skill.install", {}, "pending", None, effects=effects)
    approval_id = repo.record_step(cid, "m1", [call])
    test_db_session.commit()
    before = repo.global_rules()

    _flipped, event = approvals.answer(test_db_session, cid, approval_id, "allow_always", None)

    assert (event["decision"], event["scope"]) == ("allowed", "once")
    assert repo.global_rules() == before


async def test_a_step_with_long_and_repeated_call_ids_never_fails_the_turn(
    test_db_session, mock_llm, monkeypatch
):
    """B1/R2-S1: the strings a model writes are bounded, so recording the step
    never fails the turn; two calls whose ids are the same once bounded would
    ask on one card row, so both are refused and only the shown call runs."""
    from src.agents.permission_middleware import REFUSED_SHARED_ID

    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    calls = [
        {"name": "calculator", "args": {"expression": "6*7"}, "id": "x" * 300},
        {"name": "calculator", "args": {"expression": "1+1"}, "id": "z" * 130 + "1"},
        {"name": "calculator", "args": {"expression": "2+2"}, "id": "z" * 130 + "2"},
    ]
    _events, card = await _paused(
        service, cid, monkeypatch, [AIMessage("", tool_calls=calls), AIMessage("42.")]
    )

    assert [c["args"]["expression"] for c in card["calls"]] == ["6*7"]
    assert [s[1] for s in _statuses(test_db_session, cid)] == ["pending"]
    events = await _answer(service, cid, card["approval_id"], "allow_once")
    assert "".join(e["text"] for e in events if e["t"] == "answer") == "42."
    results = [m.content for m in (await _thread(checkpointer, cid))[2:5]]
    assert results == ["42", REFUSED_SHARED_ID, REFUSED_SHARED_ID]


async def test_a_card_lists_its_calls_in_call_order(test_db_session, mock_llm, monkeypatch):
    """N3: the rows of a step share their transaction's time; their recorded
    position orders them."""
    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    calls = [
        {"name": "calculator", "args": {"expression": str(n)}, "id": f"call{n}xxxxx"}
        for n in (7, 1, 4, 9, 2)
    ]
    await _paused(service, cid, monkeypatch, [AIMessage("", tool_calls=calls)])

    card = approvals.pending_approval_of(test_db_session, cid)

    assert [c["args"]["expression"] for c in card["calls"]] == ["7", "1", "4", "9", "2"]


async def test_the_resumed_turn_answers_the_question_of_its_card(
    test_db_session, mock_llm, monkeypatch
):
    """S11: the resumed turn's question is the one its card's rows name,
    never merely the last user row before the answer (a message that
    slipped into the paused turn is one)."""
    from src.entities.Message import Message

    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    question, paused = _rows(service, cid)
    # A message that slipped into the paused turn, written before its answer.
    slipped = Message(conversation_id=cid, sender="user", content="slipped")
    test_db_session.add(slipped)
    test_db_session.flush()
    later = Message(
        conversation_id=cid, sender="llm", content=paused.content, trace=list(paused.trace)
    )
    test_db_session.add(later)
    test_db_session.flush()
    test_db_session.query(ToolApproval).filter(ToolApproval.conversation_id == cid).update(
        {"assistant_message_id": later.id}
    )
    test_db_session.delete(paused)
    test_db_session.commit()

    events = await _answer(service, cid, card["approval_id"], "allow_once")

    turn = next(e for e in events if e["t"] == "turn")
    assert turn["user_message_id"] == question.id
    assert events[-1]["user_message_id"] == question.id


async def test_an_answer_whose_stream_never_runs_leaves_the_card_waiting(
    test_db_session, mock_llm, monkeypatch
):
    """S3: the rows flip in the resumed stream; a stream the client never
    read (it left before Starlette iterated it) changed nothing."""
    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)

    answer = await service.answer_approval(cid, card["approval_id"], "allow_always")

    assert answer.approval_id == card["approval_id"]
    assert approvals.pending_approval_of(test_db_session, cid)["approval_id"] == card["approval_id"]
    assert PermissionRepository(test_db_session).global_rules() == {"calculator": "ask"}


async def test_a_resume_refused_while_the_backend_stops_leaves_the_card_waiting(
    test_db_session, mock_llm, monkeypatch
):
    """S3: refused before the flip; the next start closes the card."""
    from src.domains.conversations.turns import conversation_turns

    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    answer = await service.answer_approval(cid, card["approval_id"], "allow_once")
    monkeypatch.setattr(conversation_turns, "is_stopping", lambda: True)

    events = _parse_ndjson([c async for c in service.resume_turn_stream(cid, answer)])

    assert events[0]["t"] == "error" and events[-1]["t"] == "done"
    assert approvals.pending_approval_of(test_db_session, cid) is not None
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai"]


async def test_a_card_settled_before_its_stream_runs_ends_the_stream_refused(
    test_db_session, mock_llm, monkeypatch
):
    """S3/N10: another gesture got there between the check and the stream:
    the stream says so, and the answer writes no rule."""
    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    answer = await service.answer_approval(cid, card["approval_id"], "allow_always")
    await service.stop_approval(cid, card["approval_id"])

    events = _parse_ndjson([c async for c in service.resume_turn_stream(cid, answer)])

    assert events[0]["t"] == "error" and events[0]["refused"] == "approval_not_pending"
    assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
    assert PermissionRepository(test_db_session).global_rules() == {"calculator": "ask"}


async def test_a_resume_stopped_while_it_waits_for_the_engine_closes_its_step(
    test_db_session, mock_llm, monkeypatch
):
    """S3: flipped, then stopped before the step ran (here, while the turn
    waits for the engine): the step is closed in the thread and the answer
    row reads interrupted, never the pending line with the card gone."""
    import asyncio

    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    answer = await service.answer_approval(cid, card["approval_id"], "allow_once")
    entered = asyncio.Event()

    async def _waits_for_the_engine(**kwargs):
        entered.set()
        await asyncio.Event().wait()
        yield {}  # pragma: no cover

    monkeypatch.setattr(service.runner, "astream_text", _waits_for_the_engine)

    async def _read():
        return [c async for c in service.resume_turn_stream(cid, answer)]

    task = asyncio.create_task(_read())
    await asyncio.wait_for(entered.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert approvals.pending_approval_of(test_db_session, cid) is None
    assert not await service.runner.ahas_open_step(str(cid))
    thread = await _thread(checkpointer, cid)
    assert _types(thread) == ["human", "ai", "tool", "ai"]
    test_db_session.expire_all()
    answer_row = _rows(service, cid)[-1]
    assert APPROVAL_PENDING_MESSAGE not in answer_row.content
    assert INTERRUPTED_ANSWER_MESSAGE in answer_row.content


async def test_a_second_pause_in_a_resumed_turn_keeps_the_notice_apart(
    test_db_session, mock_llm, monkeypatch
):
    """S8: the pending line is always a paragraph of its own, after the
    notices that open the answer -- also when a resumed turn pauses again."""
    from src.agents.answer_notices import images_ignored_answer

    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    monkeypatch.setattr(
        conversation_services, "attachment_notice_answers", lambda a: [images_ignored_answer()]
    )
    _events, card = await _paused(
        service,
        cid,
        monkeypatch,
        [AIMessage("", tool_calls=[CALL]), AIMessage("", tool_calls=[CALL_2])],
    )
    notice = images_ignored_answer()["text"].strip()
    assert _rows(service, cid)[-1].content == f"{notice}\n\n{APPROVAL_PENDING_MESSAGE}"

    events = await _answer(service, cid, card["approval_id"], "allow_once")

    assert events[-2]["t"] == "approval_request"
    test_db_session.expire_all()
    assert _rows(service, cid)[-1].content == f"{notice}\n\n{APPROVAL_PENDING_MESSAGE}"


async def test_an_ordinary_send_never_reads_the_thread_for_a_card(
    test_db_session, mock_llm, monkeypatch
):
    """S2: with no card and no card's answer last, a send skips the settle
    and its thread read."""
    service, cid, _checkpointer = _setup(test_db_session, mock_llm, rule="allow")
    reads: list = []

    async def _counted(*args, **kwargs):
        reads.append(args)
        return False

    monkeypatch.setattr(service.runner, "aclose_paused_turn", _counted)
    _model(monkeypatch, [AIMessage("Hi.")])

    await _send(service, cid, "hello")

    assert reads == []


async def test_stop_on_a_card_waits_for_the_work_still_open_on_its_conversation(
    test_db_session, mock_llm, monkeypatch
):
    """S2: the settle closes the step in an exclusive section, after the
    work registered before it, never beside it."""
    import asyncio

    from src.domains.conversations.turns import conversation_turns

    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    open_turn = conversation_turns.begin(cid)
    try:
        stop = asyncio.create_task(service.stop_approval(cid, card["approval_id"]))
        await asyncio.sleep(0.2)
        assert not stop.done()
        assert approvals.pending_approval_of(test_db_session, cid) is not None
    finally:
        conversation_turns.end(cid, open_turn)
    assert (await asyncio.wait_for(stop, 10))["status"] == "refused"


async def test_a_turn_that_pauses_while_the_queue_settle_waits_keeps_the_queue(
    test_db_session, mock_llm, monkeypatch
):
    """S1 (X4): the settle reads the card again inside its section; a turn
    that paused while the settle waited for it keeps the queued messages
    off its paused step."""
    import asyncio

    from src.agents.runner import TurnPermissions
    from src.domains.conversations.turns import conversation_turns
    from src.domains.permissions.store import DbPermissionStore

    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    test_db_session.add(
        ConversationQueueItem(
            id="44444444-4444-4444-8444-444444444444",
            conversation_id=cid,
            position=0,
            question="later",
        )
    )
    test_db_session.commit()
    running = conversation_turns.begin(cid)
    try:
        settle = asyncio.create_task(
            ConversationQueueService(test_db_session, checkpointer).settle()
        )
        await asyncio.sleep(0.2)
        # The turn the settle waits for pauses on a card meanwhile.
        _model(monkeypatch, [AIMessage("", tool_calls=[CALL])])
        _ = [
            e
            async for e in service.runner.astream_text(
                llm=mock_llm,
                user_message="compute",
                system_prompt="s",
                params=agent_runner.GenParams(temperature=0.5, top_p=0.9, max_tokens=64),
                thread_id=str(cid),
                tools=[calculator],
                permissions=TurnPermissions(cid, DbPermissionStore()),
                compaction_threshold=80,
            )
        ]
    finally:
        conversation_turns.end(cid, running)
    outcome = await asyncio.wait_for(settle, 30)

    assert outcome.dumped == {}
    assert test_db_session.query(ConversationQueueItem).count() == 1
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai"]


@pytest.mark.parametrize("rule, retrieved", [("refuse", []), ("ask", ["excerpt"])])
async def test_a_refuse_rule_on_the_knowledge_base_stops_its_systematic_retrieval(
    test_db_session, mock_llm, monkeypatch, rule, retrieved
):
    """S6: the systematic path reads the knowledge base with no tool call;
    a Refuse rule stops it, Allow and Ask keep it (attaching the knowledge
    base is the consent, and there is no call to ask about)."""
    service, cid, _checkpointer = _setup(test_db_session, mock_llm, rule="allow")
    PermissionRepository(test_db_session).set_rule(cid, "knowledge_base", rule)
    test_db_session.commit()
    seen: dict = {}

    def plan(llm, **kwargs):
        seen["excerpts"] = kwargs["retrieve"]()
        return TurnPlan(
            system_prompt="s", tools=[], kb_context_block=None, kb_language_line="", context=None
        )

    monkeypatch.setattr(conversation_services, "plan_turn", plan)
    monkeypatch.setattr(
        ConversationService, "_retrieve_kb_excerpts", lambda self, llm, q: ["excerpt"]
    )
    _model(monkeypatch, [AIMessage("Hi.")])

    await _send(service, cid, "hello")

    assert seen["excerpts"] == retrieved


async def test_a_new_message_is_refused_while_earlier_work_still_runs_beside_a_card(
    test_db_session, mock_llm, monkeypatch
):
    """R2-S3: with a card waiting and earlier work still open past the wait,
    the message is refused (``turn_in_progress``) and writes nothing; the
    card still waits."""
    from src.domains.conversations import turns as turns_module
    from src.domains.conversations.turns import conversation_turns

    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    await _paused(service, cid, monkeypatch)
    monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.05)
    compaction = conversation_turns.begin(cid, kind="compact")
    try:
        events = await _send(service, cid, "meanwhile", TURN_2)
    finally:
        conversation_turns.end(cid, compaction)

    assert events[0]["t"] == "error" and events[0]["refused"] == "turn_in_progress"
    assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
    assert [r.content for r in _rows(service, cid) if r.sender == "user"] == ["compute"]
    assert approvals.pending_approval_of(test_db_session, cid) is not None
    assert _types(await _thread(checkpointer, cid)) == ["human", "ai"]


async def test_a_send_after_a_card_s_answer_checks_the_thread_once(
    test_db_session, mock_llm, monkeypatch
):
    """R2-S3: the conversation's last row is a card's answer, so the next
    send may find an open step (a resume that never ended) and reads the
    thread; once another answer follows, sends skip it again."""
    service, cid, _checkpointer = _setup(test_db_session, mock_llm)
    _events, card = await _paused(service, cid, monkeypatch)
    await _answer(service, cid, card["approval_id"], "allow_once")

    assert approvals.pending_approval_of(test_db_session, cid) is None
    assert approvals.needs_settle(test_db_session, cid) is True
    _model(monkeypatch, [AIMessage("Hi.")])
    await _send(service, cid, "hello", TURN_2)
    assert approvals.needs_settle(test_db_session, cid) is False


async def test_a_card_settled_before_its_answer_row_is_written_is_marked_once_written(
    test_db_session, mock_llm, monkeypatch
):
    """R2-S3: a /compact settles the card while the paused turn has not yet
    written its answer row (a compaction does not wait for turns); the
    settle finds no row to mark, so the turn marks it as it writes it."""
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    _model(monkeypatch, [AIMessage("", tool_calls=[CALL])])
    real = service.runner.astream_text

    async def _compacted_at_the_pause(**kwargs):
        async for event in real(**kwargs):
            yield event
        # The compaction's settle, between the pause and the answer row.
        await approvals.settle(test_db_session, service.runner, cid, approvals.CAUSE_COMPACTION)

    monkeypatch.setattr(service.runner, "astream_text", _compacted_at_the_pause)

    events = await _send(service, cid)

    card = next(e for e in events if e["t"] == "approval_request")
    test_db_session.expire_all()
    answer = _rows(service, cid)[-1]
    assert answer.content == INTERRUPTED_ANSWER_MESSAGE
    assert answer.trace[-1] == approvals.decision_event(
        card["approval_id"], "refused", "compaction"
    )
    assert _statuses(test_db_session, cid) == [("abcdefghi", "refused", "compaction")]


async def test_a_settle_gives_its_cause_to_a_call_whose_id_is_longer_than_recorded(
    test_db_session, mock_llm, monkeypatch
):
    """R2 nit: the rows hold ids cut at 128 characters; the closure compares
    in that form, so the model reads the cause, never "not run"."""
    service, cid, checkpointer = _setup(test_db_session, mock_llm)
    call = {"name": "calculator", "args": {"expression": "6*7"}, "id": "y" * 300}
    _events, card = await _paused(service, cid, monkeypatch, [AIMessage("", tool_calls=[call])])

    await service.stop_approval(cid, card["approval_id"])

    assert (await _thread(checkpointer, cid))[2].content == approvals.SETTLE_RESULTS["stop"]
