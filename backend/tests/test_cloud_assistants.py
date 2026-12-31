"""Knowledge-base assistants on a provider's model (#901): their documents are
indexed and searched here, their model answers there."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import cloud_model, kb_mode
from src.agents.runner import AgentRunner, GenParams
from src.cloud import keys, reachability
from src.core import config
from src.domains.knowledge_base import endpoints as kb_endpoints
from src.domains.providers import repository
from src.domains.providers.repository import remember_facts
from src.entities.Conversation import Conversation
from src.entities.KBJob import KBJobModel
from src.entities.Llm import Llm
from src.utils.kb_utils import KbExcerpt
from tests._provider_mock import KEY, mock, running_provider

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, memory_keyring):
    monkeypatch.setattr(keys, "_read", {})
    monkeypatch.setattr(reachability, "_known", {})
    monkeypatch.setattr(cloud_model, "_refused", {})
    # The ingestion is the local assistants': it knows nothing of the model.
    monkeypatch.setattr(kb_endpoints, "_run_kb_creation_task", lambda **_: None)
    monkeypatch.setattr(kb_endpoints, "_run_kb_update_task", lambda **_: None)


@pytest.fixture
def server():
    with running_provider() as running:
        yield running


@pytest.fixture
def provider(client, server):
    """The provider's id; ``mock-large`` and four others are in the picker."""
    body = {"name": "Mock", "protocol": "openai", "base_url": server.openai_url, "key": KEY}
    return client.post("/erudi/providers/", json=body).json()["id"]


def models(client):
    return {m["name"]: m for p in client.get("/erudi/providers/picker").json() for m in p["models"]}


def make(client, model_id, name="Docs"):
    body = {"paths": ["/tmp/a.pdf"], "selectedModel": model_id, "modelName": name}
    return client.post("/erudi/knowledge_base/create", json=body)


def installed(client):
    return {m["name"]: m for m in client.get("/erudi/llms/local").json()}


@pytest.fixture
def assistant(client, provider):
    answer = make(client, models(client)["mock-large"]["id"])
    assert answer.status_code == 200, answer.text
    return installed(client)["Docs"]


def test_an_assistant_is_made_from_a_cloud_model(client, provider, assistant):
    assert assistant["is_attached_to_kb"] and assistant["kb_id"]
    assert assistant["provider"] == {
        "id": provider,
        "name": "Mock",
        "protocol": "openai",
        "reach": "computer",
    }
    assert assistant["provider_model"] == "mock-large"
    assert assistant["weights_available"] is None  # it has none to lose
    assert (assistant["supports_vision"], assistant["supports_tools_wire"]) == (True, True)
    assert assistant["context_window"] == 128_000  # the list gives none
    assert client.get(f"/erudi/llms/{assistant['id']}").json()["name"] == "Docs"
    # The user's, not one of the provider's models.
    assert "Docs" not in models(client)
    listed = client.get(f"/erudi/providers/{provider}/models").json()
    assert listed["total"] == 6
    (card,) = client.get("/erudi/providers/").json()["providers"]
    assert (card["models_listed"], card["models_shown"], card["assistants"]) == (6, 5, 1)


def test_several_assistants_share_a_model_and_none_its_name(client, assistant):
    model = models(client)["mock-large"]["id"]
    assert make(client, model, "Other").status_code == 200
    assert make(client, model, "docs ").status_code == 409
    assert make(client, model, "Mock-Large").status_code == 409


def test_documents_are_added_to_it(client, assistant, test_db_session):
    test_db_session.query(KBJobModel).update({"status": "completed"})
    answer = make(client, assistant["id"], "Docs")
    assert answer.json()["model_id"] == assistant["id"]


def test_what_is_learnt_of_a_model_holds_for_its_assistants(
    client, provider, assistant, test_db_session, monkeypatch
):
    monkeypatch.setattr(repository.core, "SessionLocal", lambda: test_db_session)
    monkeypatch.setattr(test_db_session, "close", lambda: None)
    remember_facts(assistant["id"], {"tools": False, "images": False})
    base = models(client)["mock-large"]
    assert (base["supports_tools"], base["supports_vision"]) == (False, False)
    after = installed(client)["Docs"]
    assert (after["supports_tools_wire"], after["supports_vision"]) == (False, False)

    url = f"/erudi/providers/{provider}/models/{base['id']}"
    client.patch(url, json={"context_window": 9000})
    # Reading the list again is how a wrong verdict is undone; the window is the
    # user's own.
    client.post(f"/erudi/providers/{provider}/refresh")
    after = installed(client)["Docs"]
    assert (after["context_window"], after["supports_tools"], after["supports_vision"]) == (
        9000,
        True,
        True,
    )
    assert after["name"] == "Docs"


def test_switching_its_model_off_leaves_it(client, provider, assistant):
    base = models(client)["mock-large"]
    client.patch(f"/erudi/providers/{provider}/models/{base['id']}", json={"in_picker": False})
    assert "mock-large" not in models(client)
    assert installed(client)["Docs"]["provider"]["id"] == provider


@pytest.mark.parametrize("gone", ["provider", "model"])
def test_without_its_model_it_is_an_orphan_that_can_be_bound_again(
    client, provider, assistant, gone, monkeypatch, test_db_session
):
    conversation = client.post("/erudi/conversations/", json={"llm_id": assistant["id"]}).json()
    assert conversation["provider"] == {"name": "Mock", "reach": "computer"}
    other = models(client)["mock-small"]["id"]
    if gone == "provider":
        assert client.delete(f"/erudi/providers/{provider}").status_code == 204
    else:
        rest = [m for m in mock.MODELS if m["id"] != "mock-large"]
        monkeypatch.setattr(mock, "MODELS", rest)
        client.post(f"/erudi/providers/{provider}/refresh")

    orphan = installed(client)["Docs"]
    assert (orphan["id"], orphan["kb_id"]) == (assistant["id"], assistant["kb_id"])
    assert (orphan["weights_available"], orphan["provider"], orphan["local"]) == (False, None, 1)
    # Its conversation is still its own.
    test_db_session.expire_all()
    assert test_db_session.get(Conversation, conversation["id"]).llm_id == assistant["id"]

    if gone == "model":
        url = f"/erudi/llms/{assistant['id']}/rebind"
        bound = client.post(url, json={"new_base_llm_id": other})
        assert bound.status_code == 200, bound.text
        assert (bound.json()["provider_model"], bound.json()["name"]) == ("mock-small", "Docs")


def test_an_assistant_goes_from_a_provider_to_this_computer(
    client, assistant, mock_llm, tmp_path, test_db_session
):
    mock_llm.link = str(tmp_path)
    test_db_session.flush()
    url = f"/erudi/llms/{assistant['id']}/rebind"
    bound = client.post(url, json={"new_base_llm_id": mock_llm.id}).json()
    assert (bound["local"], bound["link"], bound["provider"]) == (1, str(tmp_path), None)
    # The unique model of its provider is still that provider's.
    assert "mock-large" in models(client)


def test_deleting_it_leaves_its_model(client, assistant, test_db_session):
    assert client.delete(f"/erudi/llms/{assistant['id']}").status_code == 200
    assert "Docs" not in installed(client) and "mock-large" in models(client)
    assert test_db_session.query(Llm).filter(Llm.name == "Docs").count() == 0


class OutOfReach:
    def __getattr__(self, name):
        raise AssertionError(f"a cloud assistant asked the local engine for {name}")


async def _ask(llm, question, monkeypatch):
    """A turn as the conversation service plans it, over two excerpts."""
    excerpts = [KbExcerpt(source_file="a.pdf", text="The office is in Lyon.")]
    monkeypatch.setattr(config, "LLM_Engine", OutOfReach())
    monkeypatch.setattr("src.agents.tools.retrieve_kb_excerpts", lambda *a, **k: excerpts)
    plan = kb_mode.plan_turn(llm, question=question, retrieve=lambda: excerpts)
    events = []
    async for event in AgentRunner(InMemorySaver()).astream_text(
        llm=llm,
        user_message=question,
        system_prompt=plan.system_prompt,
        params=GenParams(temperature=0.2, top_p=0.95, max_tokens=4096),
        thread_id="1",
        compaction_threshold=80,
        tools=plan.tools,
        context=plan.context,
        kb_context_block=plan.kb_context_block,
        kb_language_line=plan.kb_language_line,
        supports_vision=True,
    ):
        events.append(event)
    return plan, events


@pytest.mark.parametrize("tools", [True, False])
async def test_only_the_excerpts_leave(
    client, server, assistant, test_db_session, monkeypatch, tools
):
    """The search tool for a model that calls tools, the excerpts beside the
    question for another; no lock and no engine of this computer for either."""
    llm = test_db_session.get(Llm, assistant["id"])
    repository.set_tools(llm, tools)
    test_db_session.flush()
    question = "Where?"
    if tools:
        question += ' [CLOUD:tool=search_knowledge_base][CLOUD:args={"query": "office"}]'
    plan, events = await _ask(llm, question, monkeypatch)
    assert plan.systematic_kb is not tools
    assert "".join(e["text"] for e in events if e["t"] == "answer").startswith("tok1")
    sent = [r["body"] for r in server.requests if r["method"] == "POST"]
    assert "The office is in Lyon." in json.dumps(sent[-1])
    assert all(body["model"] == "mock-large" for body in sent)
    if tools:
        assert "The office is in Lyon." not in json.dumps(sent[0])
