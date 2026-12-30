"""The shell in a conversation, through the conversation service and the
database (#541).

A shell command's card is a card like any other: its row holds the
command's effects, the waiting card rebuilds its sentences from the row,
"Always allow" writes an allow rule for every key the command asked under,
the resume applies the command to the work folder (what it deletes to the
Trash), and the paths the agent creates are kept for Auto mode.

Run against the real throwaway cluster, with an in-memory checkpointer, a
scripted model, the real bashkit and a home of the test's own.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
from src.agents.kb_mode import TurnPlan
from src.agents.permission_middleware import REFUSED_BY_RULE
from src.agents.tools import TurnToolContext
from src.domains.conversations import approvals, workdirs
from src.domains.conversations.services import ConversationService
from src.domains.permissions.repository import PermissionRepository
from src.entities.ToolApproval import ToolApproval
from src.shell.tool import bash
from tests._helpers import ToolableFakeChatModel
from tests.test_approval_cards import TURN_2, _answer, _engine, _send  # noqa: F401
from tests.test_shell_turns import home  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("home")]


@pytest.fixture(autouse=True)
def shell_plan(monkeypatch):
    """Every turn carries the shell (the plan's own gate is plan_turn's)."""

    def plan(llm, **kwargs):
        return TurnPlan(
            system_prompt="s",
            tools=[bash],
            kb_context_block=None,
            kb_language_line="",
            context=TurnToolContext(shell=kwargs["shell"]),
        )

    monkeypatch.setattr(conversation_services, "plan_turn", plan)
    monkeypatch.setattr(conversation_services, "detect_supports_vision", lambda link: False)


def _model(monkeypatch, replies):
    model = ToolableFakeChatModel(messages=iter(replies))
    monkeypatch.setattr(agent_runner, "build_chat_model", lambda llm, **kw: model)


def _call(command, call_id):
    return {"name": "bash", "args": {"command": command}, "id": call_id}


async def test_a_shell_card_is_answered_applied_and_its_rules_written(
    test_db_session, mock_llm, monkeypatch, fake_trash
):
    service = ConversationService(test_db_session, InMemorySaver())
    conversation = service.create_conversation(llm_id=mock_llm.id)
    folder = workdirs.ensure_workdir(conversation.workdir_id, ephemeral=False)
    (folder / "old.txt").write_text("old")
    (folder / "report.md").write_text("v1")
    _model(
        monkeypatch,
        [
            AIMessage("", tool_calls=[_call("rm old.txt && echo v2 > report.md", "callshell1")]),
            AIMessage("Done."),
        ],
    )

    events = await _send(service, conversation.id)
    card = next(e for e in events if e["t"] == "approval_request")

    # Waiting: nothing applied; the card read back from its row is the same.
    assert (folder / "old.txt").exists() and (folder / "report.md").read_text() == "v1"
    waiting = approvals.pending_approval_of(test_db_session, conversation.id)
    assert waiting["calls"][0]["explanation"] == card["calls"][0]["explanation"]
    assert [s["key"] for s in card["calls"][0]["explanation"]["sentences"]] == [
        "deleted_file",
        "modified_file",
    ]
    row = test_db_session.query(ToolApproval).filter_by(conversation_id=conversation.id).one()
    assert row.tool_key == "files.delete"
    assert sorted(row.effects["asked_keys"]) == ["files.delete", "files.overwrite"]

    await _answer(service, conversation.id, card["approval_id"], "allow_always")

    assert not (folder / "old.txt").exists()
    assert (folder / "report.md").read_text() == "v2\n"
    assert sorted(p.name for p in fake_trash.originals) == ["old.txt", "report.md"]
    rules = PermissionRepository(test_db_session).global_rules()
    assert rules == {"files.delete": "allow", "files.overwrite": "allow"}
    # report.md was the user's: rewritten, it stays theirs (Auto still asks).
    assert "report.md" not in PermissionRepository(test_db_session).created_paths(conversation.id)


async def test_the_created_paths_follow_moves_and_deletions(test_db_session, mock_llm):
    service = ConversationService(test_db_session, None)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    repo = PermissionRepository(test_db_session)

    ident = (1, 2, 3)
    repo.update_created_paths(
        conversation.id, {"out": ident, "out/a.txt": ident, "b.txt": ident}, set(), []
    )
    repo.update_created_paths(conversation.id, {}, {"b.txt"}, [("out", "final")])

    assert repo.created_paths(conversation.id) == {"final": ident, "final/a.txt": ident}


async def test_what_the_user_typed_is_read_from_the_stored_questions(test_db_session, mock_llm):
    from src.entities.Message import Message

    service = ConversationService(test_db_session, None)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.add(Message(conversation_id=conversation.id, sender="user", content="rm a.txt"))
    test_db_session.add(Message(conversation_id=conversation.id, sender="llm", content="b.txt"))
    test_db_session.commit()

    assert PermissionRepository(test_db_session).user_texts(conversation.id) == ["rm a.txt"]


@pytest.mark.parametrize(
    "cause", ["stop", "model_change", "mode_change", "compaction", "new_message", "quit"]
)
async def test_a_settled_shell_card_closes_its_step_and_never_runs_it(
    test_db_session, mock_llm, monkeypatch, fake_trash, cause
):
    # S6: the shell's card pauses in the tools node; every gesture that
    # settles a card, and the startup's closure, closes it the same way.
    from src.domains.conversations import approvals

    checkpointer = InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    folder = workdirs.ensure_workdir(conversation.workdir_id, ephemeral=False)
    (folder / "keep.txt").write_text("the user's")
    _model(monkeypatch, [AIMessage("", tool_calls=[_call("rm keep.txt", "callshell1")])])
    events = await _send(service, conversation.id)
    assert any(e["t"] == "approval_request" for e in events)

    if cause == "quit":
        monkeypatch.setattr(approvals, "AgentRunner", lambda cp: service.runner)
        from tests.test_workdirs import _Unclosed

        closed = await approvals.close_interrupted_at_start(
            checkpointer, lambda: _Unclosed(test_db_session)
        )
        assert closed == 1
    else:
        assert await approvals.settle(test_db_session, service.runner, conversation.id, cause)

    row = test_db_session.query(ToolApproval).filter_by(conversation_id=conversation.id).one()
    assert row.status == ("interrupted" if cause == "quit" else "refused")
    assert (folder / "keep.txt").read_text() == "the user's"
    assert fake_trash.items == []
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": str(conversation.id)}})
    messages = tup.checkpoint["channel_values"]["messages"]
    assert [m.type for m in messages][-2:] == ["tool", "ai"]
    assert messages[-2].tool_call_id == "callshell1"


async def test_a_turn_whose_file_rules_all_refuse_is_not_offered_the_shell(
    test_db_session, mock_llm, monkeypatch, shell_plan
):
    """Not offered, its description costs nothing; a command its card waited
    on is still answered, by the rule."""
    offered = []
    plan = conversation_services.plan_turn

    def spy(llm, **kwargs):
        offered.append(kwargs["shell"] is not None)
        return plan(llm, **kwargs)

    monkeypatch.setattr(conversation_services, "plan_turn", spy)
    checkpointer = InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    folder = workdirs.ensure_workdir(conversation.workdir_id, ephemeral=False)
    (folder / "keep.txt").write_text("the user's")
    _model(
        monkeypatch,
        [
            AIMessage("", tool_calls=[_call("rm keep.txt", "callshell1")]),
            AIMessage("Kept."),
            AIMessage("Hello."),
        ],
    )
    events = await _send(service, conversation.id)
    card = next(e for e in events if e["t"] == "approval_request")
    rules = PermissionRepository(test_db_session)
    for name in ("read", "create", "move", "overwrite", "delete"):
        rules.set_rule(None, f"files.{name}", "refuse")

    await _answer(service, conversation.id, card["approval_id"], "allow_once")
    await _send(service, conversation.id, turn=TURN_2)

    assert offered == [True, True, False]
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": str(conversation.id)}})
    (result,) = [m for m in tup.checkpoint["channel_values"]["messages"] if m.type == "tool"]
    assert result.content == REFUSED_BY_RULE and (folder / "keep.txt").exists()
