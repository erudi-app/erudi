"""The permissions routes, global and per conversation, and the card routes'
refusals (#902)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
from src.agents.kb_mode import TurnPlan
from src.agents.tools import calculator
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.permissions.repository import PermissionRepository
from src.entities.Conversation import Conversation
from src.entities.Llm import Llm
from tests._helpers import ToolableFakeChatModel
from tests.test_turn_lifecycle import TURN_1

pytestmark = pytest.mark.integration


def _conversation(client, llm_id):
    return client.post("/erudi/conversations/", json={"llm_id": llm_id}).json()["id"]


def test_the_global_permissions_list_every_registered_tool_with_its_default(client):
    body = client.get("/erudi/permissions/").json()

    assert body == {
        "mode": "ask",
        "rules": [
            {"tool_key": "files.read", "group": "files", "decision": "allow", "origin": None},
            {"tool_key": "files.create", "group": "files", "decision": "allow", "origin": None},
            {"tool_key": "files.move", "group": "files", "decision": "ask", "origin": None},
            {"tool_key": "files.overwrite", "group": "files", "decision": "ask", "origin": None},
            {"tool_key": "files.delete", "group": "files", "decision": "ask", "origin": None},
            {"tool_key": "web_search", "group": "search", "decision": "allow", "origin": None},
            {"tool_key": "knowledge_base", "group": "search", "decision": "allow", "origin": None},
            {
                "tool_key": "memory.conversation",
                "group": "search",
                "decision": "allow",
                "origin": None,
            },
            {"tool_key": "memory.global", "group": "search", "decision": "ask", "origin": None},
            {"tool_key": "skill.install", "group": "other", "decision": "ask", "origin": None},
            {"tool_key": "calculator", "group": "other", "decision": "allow", "origin": None},
        ],
    }


def test_the_global_mode_and_rules_are_updated_partially(client):
    body = client.put(
        "/erudi/permissions/",
        json={"mode": "never_ask", "rules": [{"tool_key": "web_search", "decision": "ask"}]},
    ).json()
    assert body["mode"] == "never_ask"
    assert {r["tool_key"]: r["decision"] for r in body["rules"]}["web_search"] == "ask"

    body = client.put("/erudi/permissions/", json={"rules": [{"tool_key": "web_search"}]}).json()
    assert body["mode"] == "never_ask"
    assert {r["tool_key"]: r["decision"] for r in body["rules"]}["web_search"] == "allow"


@pytest.mark.parametrize(
    "payload",
    [
        {"mode": "sometimes"},
        {"rules": [{"tool_key": "web_search", "decision": "maybe"}]},
        {"rules": [{"tool_key": "Not A Key", "decision": "allow"}]},
    ],
)
def test_an_invalid_mode_rule_or_key_is_refused(client, payload):
    assert client.put("/erudi/permissions/", json=payload).status_code in (400, 422)


def test_installing_a_skill_is_never_allowed_by_a_rule(client, mock_llm):
    allow = {"rules": [{"tool_key": "skill.install", "decision": "allow"}]}
    refuse = {"rules": [{"tool_key": "skill.install", "decision": "refuse"}]}
    own = f"/erudi/conversations/{_conversation(client, mock_llm.id)}/permissions"
    for path in ("/erudi/permissions/", own):
        assert client.put(path, json=allow).status_code == 422
        assert client.put(path, json=refuse).status_code == 200


def test_a_conversation_has_its_own_mode_and_rules(client, mock_llm):
    cid = _conversation(client, mock_llm.id)
    url = f"/erudi/conversations/{cid}/permissions"

    assert client.get(url).json() == {
        "mode": None,
        "effective_mode": "ask",
        "rules": [],
        "pending_approval_id": None,
        "settled": False,
    }
    body = client.put(
        url, json={"mode": "never_ask", "rules": [{"tool_key": "calculator", "decision": "refuse"}]}
    ).json()
    assert (body["mode"], body["effective_mode"], body["settled"]) == (
        "never_ask",
        "never_ask",
        False,
    )
    assert body["rules"] == [
        {"tool_key": "calculator", "group": "other", "decision": "refuse", "origin": None}
    ]

    body = client.put(
        url, json={"mode": None, "rules": [{"tool_key": "calculator", "decision": None}]}
    ).json()
    assert (body["mode"], body["effective_mode"], body["rules"]) == (None, "ask", [])
    # The global rule is untouched by the conversation's.
    assert {
        r["tool_key"]: r["decision"] for r in client.get("/erudi/permissions/").json()["rules"]
    }["calculator"] == "allow"


def test_a_new_conversation_starts_with_the_mode_its_draft_set(client, mock_llm):
    cid = client.post(
        "/erudi/conversations/", json={"llm_id": mock_llm.id, "permission_mode": "never_ask"}
    ).json()["id"]

    body = client.get(f"/erudi/conversations/{cid}/permissions").json()
    assert (body["mode"], body["effective_mode"]) == ("never_ask", "never_ask")
    assert client.get(f"/erudi/conversations/{cid}").json()["permission_mode"] == "never_ask"
    # Without one it follows the global mode.
    other = _conversation(client, mock_llm.id)
    assert client.get(f"/erudi/conversations/{other}/permissions").json()["mode"] is None
    assert (
        client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "permission_mode": "maybe"}
        ).status_code
        == 422
    )


def test_an_unknown_conversation_has_no_permissions(client):
    assert client.get("/erudi/conversations/999999/permissions").status_code == 404


def test_answering_or_stopping_a_card_that_does_not_wait_is_a_conflict(client, mock_llm):
    cid = _conversation(client, mock_llm.id)

    answer = client.post(
        f"/erudi/conversations/{cid}/approvals/nope", json={"decision": "allow_once"}
    )
    stop = client.post(f"/erudi/conversations/{cid}/approvals/nope/stop")

    for response in (answer, stop):
        assert response.status_code == 409
        assert response.json()["error"]["detail"]["reason"] == "approval_not_pending"
    assert (
        client.post(
            f"/erudi/conversations/{cid}/approvals/nope", json={"decision": "whatever"}
        ).status_code
        == 422
    )


async def _pause_through_the_service(client, test_db_session, cid, monkeypatch):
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
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        {"name": "calculator", "args": {"expression": "1"}, "id": "abcdefghi"}
                    ],
                )
            ]
        )
    )
    monkeypatch.setattr(agent_runner, "build_chat_model", lambda llm, **kw: model)
    PermissionRepository(test_db_session).set_rule(None, "calculator", "ask")
    test_db_session.commit()
    service = ConversationService(test_db_session, client.app.state.checkpointer)
    _ = [
        c
        async for c in service.query_and_respond_stream(
            cid, ConversationQuery(question="go", client_turn_id=TURN_1)
        )
    ]


async def test_the_conversation_shows_its_waiting_card_and_a_mode_change_refuses_it(
    client, test_db_session, mock_llm, monkeypatch
):
    from tests.test_compaction_keep import _WindowEngine
    from src.core import config

    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    cid = _conversation(client, mock_llm.id)
    await _pause_through_the_service(client, test_db_session, cid, monkeypatch)

    conversation = client.get(f"/erudi/conversations/{cid}").json()
    card = conversation["pending_approval"]
    assert card["calls"][0]["tool"] == "calculator"
    assert card["assistant_message_id"] == conversation["messages"][-1]["id"]
    listed = {c["id"]: c for c in client.get("/erudi/conversations/").json()}
    assert listed[cid]["approval_pending"] is True
    assert (
        client.get(f"/erudi/conversations/{cid}/permissions").json()["pending_approval_id"]
        == (card["approval_id"])
    )

    body = client.put(f"/erudi/conversations/{cid}/permissions", json={"mode": "never_ask"}).json()

    assert body["settled"] is True and body["pending_approval_id"] is None
    assert client.get(f"/erudi/conversations/{cid}").json()["pending_approval"] is None


async def test_switching_the_model_refuses_the_waiting_card(
    client, test_db_session, mock_llm, monkeypatch
):
    from tests.test_compaction_keep import _WindowEngine
    from src.core import config

    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    other = Llm(
        name="Other",
        local=1,
        link="other/path",
        type="test",
        is_attached_to_kb=False,
        param_size=7.0,
        quantized=True,
    )
    test_db_session.add(other)
    test_db_session.commit()
    cid = _conversation(client, mock_llm.id)
    await _pause_through_the_service(client, test_db_session, cid, monkeypatch)

    assert client.patch(f"/erudi/conversations/{cid}", json={"llm_id": other.id}).status_code == 200

    assert client.get(f"/erudi/conversations/{cid}").json()["pending_approval"] is None
    trace = client.get(f"/erudi/conversations/{cid}").json()["messages"][-1]["trace"]
    assert trace[-1]["t"] == "approval_decision" and trace[-1]["by"] == "model_change"


async def _paused_conversation(client, test_db_session, mock_llm, monkeypatch):
    from tests.test_compaction_keep import _WindowEngine
    from src.core import config

    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    cid = _conversation(client, mock_llm.id)
    await _pause_through_the_service(client, test_db_session, cid, monkeypatch)
    assert client.get(f"/erudi/conversations/{cid}").json()["pending_approval"] is not None
    return cid


def _pending(client, cid):
    return client.get(f"/erudi/conversations/{cid}").json()["pending_approval"]


async def test_setting_the_mode_a_conversation_already_follows_keeps_its_card(
    client, test_db_session, mock_llm, monkeypatch
):
    """S12: null -> "ask" while the global mode is Ask changes nothing in
    effect, so the card still waits."""
    cid = await _paused_conversation(client, test_db_session, mock_llm, monkeypatch)

    body = client.put(f"/erudi/conversations/{cid}/permissions", json={"mode": "ask"}).json()

    assert body["settled"] is False and body["mode"] == "ask"
    assert _pending(client, cid) is not None


async def test_a_refused_conversation_update_refuses_no_card(
    client, test_db_session, mock_llm, monkeypatch
):
    """S12: the card is settled after the update is committed; a mode change
    that fails on an invalid rule in the same payload leaves it waiting."""
    cid = await _paused_conversation(client, test_db_session, mock_llm, monkeypatch)

    response = client.put(
        f"/erudi/conversations/{cid}/permissions",
        json={"mode": "never_ask", "rules": [{"tool_key": "Not A Key", "decision": "allow"}]},
    )

    assert response.status_code in (400, 422)
    assert _pending(client, cid) is not None
    assert client.get(f"/erudi/conversations/{cid}/permissions").json()["mode"] is None


async def test_a_refused_model_switch_refuses_no_card(
    client, test_db_session, mock_llm, monkeypatch
):
    cid = await _paused_conversation(client, test_db_session, mock_llm, monkeypatch)

    assert client.patch(f"/erudi/conversations/{cid}", json={"llm_id": 999999}).status_code == 404

    assert _pending(client, cid) is not None


async def test_a_global_mode_change_refuses_the_cards_of_conversations_that_follow_it(
    client, test_db_session, mock_llm, monkeypatch
):
    """S12: a conversation with no mode of its own follows the global one, so
    its card was asked under the old global mode; a conversation with its
    own mode keeps its card."""
    following = await _paused_conversation(client, test_db_session, mock_llm, monkeypatch)
    own = await _paused_conversation(client, test_db_session, mock_llm, monkeypatch)
    PermissionRepository(test_db_session).set_conversation_mode(
        test_db_session.get(Conversation, own), "ask"
    )
    test_db_session.commit()

    assert client.put("/erudi/permissions/", json={"mode": "never_ask"}).status_code == 200

    assert _pending(client, following) is None
    trace = client.get(f"/erudi/conversations/{following}").json()["messages"][-1]["trace"]
    assert trace[-1]["t"] == "approval_decision" and trace[-1]["by"] == "mode_change"
    assert _pending(client, own) is not None
    # The same mode again changes nothing.
    assert client.put("/erudi/permissions/", json={"mode": "never_ask"}).status_code == 200
    assert _pending(client, own) is not None
