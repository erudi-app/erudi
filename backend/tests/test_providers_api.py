"""The routes of the cloud providers (#901), against the provider double."""

import asyncio
import json
import logging
import socket

import pytest
from sqlalchemy import event
from sqlalchemy.orm import sessionmaker

from src.cloud import failures, keys, reachability
from src.cloud.listing import ListedModel
from src.core.exceptions import CloudCallException
from src.domains.providers import repository, services
from src.domains.providers.repository import remember_facts
from src.domains.providers.schemas import ProviderCreate, ProviderUpdate
from src.entities.Conversation import Conversation
from src.entities.Llm import CLOUD, Llm
from src.entities.Provider import Provider
from tests._provider_mock import KEY, running_provider

pytestmark = pytest.mark.integration

STARTING = ["mock-blind", "mock-large", "mock-reasoner", "mock-small", "mock-strict"]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, memory_keyring):
    monkeypatch.setattr(keys, "_read", {})
    monkeypatch.setattr(reachability, "_known", {})


@pytest.fixture
def provider():
    with running_provider() as server:
        yield server


def _nobody() -> str:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{free.getsockname()[1]}/v1"


def add(client, base_url, *, protocol="openai", key=KEY, name="Mock"):
    body = {"name": name, "protocol": protocol, "base_url": base_url, "key": key}
    return client.post("/erudi/providers/", json=body)


def reason(response):
    return response.json()["error"]["detail"]["reason"]


def shown_models(client, provider_id):
    (found,) = [p for p in client.get("/erudi/providers/picker").json() if p["id"] == provider_id]
    return sorted(m["name"] for m in found["models"])


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_a_provider_is_added_with_its_newest_models_in_the_picker(
    client, provider, protocol, memory_keyring, test_db_session
):
    answer = add(client, getattr(provider, f"{protocol}_url"), protocol=protocol)
    assert answer.status_code == 201
    added = answer.json()
    assert added["reach"] == "computer"
    assert (added["reachable"], added["has_key"], added["key_hint"]) == (True, True, "sk-...0000")
    # The embedding model is not one to chat with.
    assert (added["models_listed"], added["models_shown"]) == (6, 5)
    names = shown_models(client, added["id"])
    assert names == (
        STARTING
        if protocol == "openai"
        else ["Mock Blind", "Mock Large", "Mock Reasoner", "Mock Small", "Mock Strict"]
    )
    # The key: in the store, nowhere else.
    assert [v.split(":", 2)[2] for v in memory_keyring.entries.values()] == [KEY]
    row = test_db_session.query(Provider).one()
    assert KEY not in json.dumps({c.name: str(getattr(row, c.name)) for c in row.__table__.columns})
    assert KEY not in client.get("/erudi/providers/").text


def test_a_provider_without_a_key_reaches_no_store(client, memory_keyring):
    with running_provider(key=None) as server:
        answer = add(client, server.openai_url, key="")
        assert (answer.status_code, answer.json()["has_key"]) == (201, False)
        assert memory_keyring.entries == {}


def test_one_that_does_not_answer_is_added_without_models(client):
    added = add(client, _nobody(), key=None).json()
    assert (added["reachable"], added["models_listed"]) == (False, 0)


def test_a_refused_key_is_not_kept(client, provider, memory_keyring, test_db_session):
    answer = add(client, provider.openai_url, key="sk-wrong-key-123456")
    assert (answer.status_code, reason(answer)) == (502, "cloud_key_refused")
    assert "sk-wrong-key-123456" not in answer.text
    assert memory_keyring.entries == {} and test_db_session.query(Provider).count() == 0


def test_a_store_that_fails_adds_no_provider(client, provider, memory_keyring, test_db_session):
    memory_keyring.fail["set"] = RuntimeError("no")
    assert add(client, provider.openai_url).status_code == 500
    assert test_db_session.query(Provider).count() == 0


@pytest.mark.parametrize(
    "base_url, key, why",
    [
        ("http://api.example.com/v1", KEY, "http_on_the_internet"),
        ("https://user:secret@api.example.com/v1", KEY, "address_with_credentials"),
        ("http://169.254.169.254/v1", KEY, "forbidden_address"),
        ("not an address", KEY, "invalid_address"),
        ("https://api.example.com/v1", "sk with spaces", "invalid_key"),
    ],
)
def test_what_is_refused_is_not_quoted(client, base_url, key, why):
    answer = add(client, base_url, key=key)
    assert (answer.status_code, reason(answer)) == (422, why)
    assert "secret" not in answer.text and "spaces" not in answer.text


def test_a_body_with_nothing_but_a_key_is_not_quoted_back(client):
    for route in ("", "test"):
        answer = client.post(f"/erudi/providers/{route}", json={"key": KEY})
        assert answer.status_code == 422 and KEY not in answer.text


def test_the_key_does_not_follow_the_address_elsewhere(client, provider, memory_keyring):
    added = add(client, provider.openai_url).json()
    url = f"/erudi/providers/{added['id']}"
    with running_provider(key="sk-another-key-11112222") as elsewhere:
        refused = client.patch(url, json={"base_url": elsewhere.openai_url})
        assert (refused.status_code, reason(refused)) == (409, "key_needed_again")
        tried = {"protocol": "openai", "base_url": elsewhere.openai_url, "provider_id": added["id"]}
        assert client.post("/erudi/providers/test", json=tried).json()["result"] == (
            "cloud_key_refused"
        )
        assert KEY not in json.dumps(elsewhere.requests)
        assert client.get("/erudi/providers/").json()["providers"][0]["base_url"] == (
            provider.openai_url
        )

        moved = client.patch(
            url, json={"base_url": elsewhere.openai_url, "key": "sk-another-key-11112222"}
        )
        assert moved.json()["key_hint"] == "sk-...2222"
    assert len(memory_keyring.entries) == 1


def test_a_change_that_is_not_written_keeps_the_old_key_alone(
    client, provider, memory_keyring, monkeypatch
):
    added = add(client, provider.openai_url).json()
    before = dict(memory_keyring.entries)

    def fail(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(repository.Provider_Repository, "take_list", fail)
    assert client.patch(f"/erudi/providers/{added['id']}", json={"key": KEY}).status_code == 500
    assert memory_keyring.entries == before


def test_another_path_of_the_same_origin_keeps_the_key(client, provider):
    added = add(client, provider.openai_url).json()
    base = provider.openai_url.removesuffix("/v1")
    changed = client.patch(f"/erudi/providers/{added['id']}", json={"base_url": f"{base}/v2"})
    assert changed.status_code == 200 and changed.json()["has_key"] is True
    # No list there: the models stay.
    assert changed.json()["models_listed"] == 6


def test_renaming_asks_the_provider_nothing(client, provider):
    added = add(client, provider.openai_url).json()
    asked = len(provider.requests)
    renamed = client.patch(f"/erudi/providers/{added['id']}", json={"name": "Office"})
    assert renamed.json()["name"] == "Office" and len(provider.requests) == asked


def test_the_table_of_models(client, provider):
    added = add(client, provider.anthropic_url, protocol="anthropic").json()
    url = f"/erudi/providers/{added['id']}/models"
    page = client.get(url).json()
    assert (page["total"], page["pages"]) == (6, 1)
    assert [m["name"] for m in page["models"]][-1] == "Mock Old"
    old = page["models"][-1]
    assert (old["in_picker"], old["context_window"], old["context_known"]) == (False, 32000, True)
    assert [m["name"] for m in client.get(url, params={"q": "MOCK-OL"}).json()["models"]] == [
        "Mock Old"
    ]
    assert client.get(url, params={"q": "100%"}).json()["total"] == 0

    on = client.patch(f"{url}/{old['id']}", json={"in_picker": True}).json()
    assert on["in_picker"] is True and "Mock Old" in shown_models(client, added["id"])


def test_a_window_set_by_hand_holds_against_the_list(client, provider):
    added = add(client, provider.anthropic_url, protocol="anthropic").json()
    url = f"/erudi/providers/{added['id']}"
    model = client.get(f"{url}/models").json()["models"][0]
    client.patch(f"{url}/models/{model['id']}", json={"context_window": 9000})
    assert client.post(f"{url}/refresh").status_code == 200
    again = client.get(f"{url}/models", params={"q": model["model"]}).json()["models"][0]
    assert again["context_window"] == 9000


def test_refreshing_adds_removes_and_keeps_the_switches(
    client, provider, monkeypatch, test_db_session
):
    from tests import _provider_mock

    added = add(client, provider.openai_url).json()
    url = f"/erudi/providers/{added['id']}"
    by_hand = client.post(f"{url}/models", json={"model": "hidden-model"}).json()
    assert (by_hand["in_picker"], by_hand["by_hand"]) == (True, True)
    assert by_hand["context_known"] is False
    again = client.post(f"{url}/models", json={"model": "hidden-model"})
    assert (again.status_code, reason(again)) == (409, "model_known")

    kept = [m for m in _provider_mock.mock.MODELS if m["id"] != "mock-large"]
    newer = {"id": "mock-next", "name": "Mock Next", "created": 1_800_000_000}
    monkeypatch.setattr(_provider_mock.mock, "MODELS", [newer, *kept])
    client.post(f"{url}/refresh")
    models = {m["model"]: m["in_picker"] for m in client.get(f"{url}/models").json()["models"]}
    assert models["mock-next"] is False
    assert models["hidden-model"] is True and models["mock-small"] is True
    assert "mock-large" not in models

    monkeypatch.setattr(_provider_mock.mock, "MODELS", [{**newer, "id": "text-embedding-x"}] * 5)
    provider.lists = False
    assert client.post(f"{url}/refresh").status_code == 200
    assert test_db_session.query(Llm).filter(Llm.local == CLOUD).count() == 7


def test_one_added_while_it_was_off_gets_its_newest_models_when_it_answers(client, provider):
    added = add(client, _nobody()).json()
    moved = {"base_url": provider.openai_url, "key": KEY}
    client.patch(f"/erudi/providers/{added['id']}", json=moved)
    assert shown_models(client, added["id"]) == STARTING


def test_a_provider_too_busy_to_list_its_models_did_answer(client, monkeypatch):
    async def busy(*_args):
        raise CloudCallException(failures.RATE_LIMITED, "")

    monkeypatch.setattr(services, "list_models", busy)
    assert add(client, _nobody()).json()["reachable"] is True


def test_only_a_model_added_by_hand_can_be_removed(client, provider):
    added = add(client, provider.openai_url).json()
    url = f"/erudi/providers/{added['id']}/models"
    by_hand = client.post(url, json={"model": "x"}).json()
    listed = client.get(url).json()["models"][0]
    assert client.delete(f"{url}/{listed['id']}").status_code == 422
    assert client.delete(f"{url}/{by_hand['id']}").status_code == 204


def test_deleting_takes_the_key_and_the_models_and_leaves_the_conversations(
    client, provider, memory_keyring, test_db_session
):
    added = add(client, provider.openai_url).json()
    (picked, *_rest) = client.get("/erudi/providers/picker").json()[0]["models"]
    conversation = client.post("/erudi/conversations/", json={"llm_id": picked["id"]}).json()
    assert conversation["provider"] == {"name": "Mock", "reach": "computer"}
    assert client.get("/erudi/providers/").json()["providers"][0]["conversations"] == 1

    assert client.delete(f"/erudi/providers/{added['id']}").status_code == 204
    assert memory_keyring.entries == {}
    assert test_db_session.query(Llm).filter(Llm.local == CLOUD).count() == 0
    left = client.get(f"/erudi/conversations/{conversation['id']}").json()
    assert (left["llm_id"], left["provider"]) == (None, None)
    assert client.delete(f"/erudi/providers/{added['id']}").status_code == 404


def test_a_key_that_cannot_be_deleted_keeps_its_provider(client, provider, memory_keyring):
    added = add(client, provider.openai_url).json()
    memory_keyring.fail["delete"] = RuntimeError("locked")
    assert client.delete(f"/erudi/providers/{added['id']}").status_code == 500
    assert len(client.get("/erudi/providers/").json()["providers"]) == 1


def test_a_model_switched_off_stays_known_while_a_conversation_is_on_it(client, provider):
    added = add(client, provider.openai_url).json()
    model = client.get("/erudi/providers/picker").json()[0]["models"][0]
    client.post("/erudi/conversations/", json={"llm_id": model["id"]})
    client.patch(f"/erudi/providers/{added['id']}/models/{model['id']}", json={"in_picker": False})
    models = {m["id"]: m for m in client.get("/erudi/providers/picker").json()[0]["models"]}
    assert models[model["id"]]["in_picker"] is False


def test_the_picker_reads_no_key_and_asks_no_provider(client, provider, memory_keyring):
    add(client, provider.openai_url)
    keys._read.clear()
    memory_keyring.fail["get"] = AssertionError("read")
    asked = len(provider.requests)
    assert client.get("/erudi/providers/picker").status_code == 200
    assert len(provider.requests) == asked
    assert client.post("/erudi/providers/check").json()[0]["reachable"] is True
    assert "Authorization" not in provider.requests[-1]["headers"]


def test_a_card_whose_key_cannot_be_read_is_still_shown(client, provider, memory_keyring):
    add(client, provider.openai_url)
    keys._read.clear()
    memory_keyring.fail["get"] = RuntimeError("locked")
    (shown,) = client.get("/erudi/providers/").json()["providers"]
    assert (shown["has_key"], shown["key_hint"]) == (True, None)


def test_trying_a_provider_saves_nothing(client, provider, test_db_session):
    def tried(**body):
        return client.post("/erudi/providers/test", json={"protocol": "openai", **body}).json()

    assert tried(base_url=provider.openai_url, key=KEY) == {
        "result": "ok",
        "models": 6,
        "detail": None,
    }
    assert tried(base_url=provider.openai_url, key="sk-no")["result"] == "cloud_key_refused"
    assert tried(base_url=_nobody())["result"] == "cloud_unreachable"
    provider.lists = False
    assert tried(base_url=provider.openai_url, key=KEY)["result"] == "no_list"
    assert test_db_session.query(Provider).count() == 0


def test_cloud_models_are_not_models_of_this_computer(client, provider):
    add(client, provider.openai_url)
    model = client.get("/erudi/providers/picker").json()[0]["models"][0]
    for route in ("/erudi/llms/", "/erudi/llms/local", "/erudi/llms/remote"):
        assert model["id"] not in [m["id"] for m in client.get(route).json()]
    assert client.get("/erudi/llms/search", params={"name": "mock-"}).json() == []
    assert client.get(f"/erudi/llms/{model['id']}").status_code == 404
    assert client.delete(f"/erudi/llms/{model['id']}").status_code == 404
    assert client.post(f"/erudi/llms/{model['id']}/download").status_code == 404
    # What a conversation on it starts from is a question it answers.
    assert client.get(f"/erudi/llms/{model['id']}/conversation_defaults").status_code == 200


def test_what_a_refusal_says_of_a_model_is_kept(client, provider, test_db_session, monkeypatch):
    add(client, provider.openai_url)
    model = client.get("/erudi/providers/picker").json()[0]["models"][0]
    monkeypatch.setattr(repository.core, "SessionLocal", lambda: test_db_session)
    monkeypatch.setattr(test_db_session, "close", lambda: None)
    remember_facts(model["id"], {"context_length": 8192, "images": False})
    (after,) = [
        m
        for m in client.get("/erudi/providers/picker").json()[0]["models"]
        if m["id"] == model["id"]
    ]
    assert (after["context_window"], after["supports_vision"]) == (8192, False)
    remember_facts(10**6, {"images": False})


def test_refreshing_forgets_what_refusals_told_and_nothing_else(
    client, provider, test_db_session, monkeypatch
):
    """With or without a list: a provider that gives none has models too."""

    async def listed(*_args):
        return found

    found = [ListedModel("said", "Said", images=False, tools=False), ListedModel("told", "Told")]
    monkeypatch.setattr(services, "list_models", listed)
    monkeypatch.setattr(repository.core, "SessionLocal", lambda: test_db_session)
    monkeypatch.setattr(test_db_session, "close", lambda: None)
    added = add(client, provider.openai_url).json()
    client.post(f"/erudi/providers/{added['id']}/models", json={"model": "by hand"})

    def can():
        test_db_session.expire_all()
        rows = test_db_session.query(Llm).filter(Llm.provider_id == added["id"])
        return {
            r.provider_model: (r.generation_hints.get("images"), r.supports_tools) for r in rows
        }

    ids = {r.provider_model: r.id for r in test_db_session.query(Llm).filter(Llm.local == CLOUD)}
    before = can()
    assert before == {"said": (False, False), "told": (None, True), "by hand": (None, True)}
    for found in ([], found):
        for name in ("told", "by hand"):
            remember_facts(ids[name], {"images": False})
            remember_facts(ids[name], {"tools": False})
        assert can()["told"] == can()["by hand"] == (False, False)
        assert client.post(f"/erudi/providers/{added['id']}/refresh").status_code == 200
        assert can() == before


def test_a_long_list_is_read_in_a_few_queries(test_db_session):
    repo = repository.Provider_Repository(test_db_session)
    provider = repo.add(name="x", protocol="openai", base_url="https://h.example/v1")
    listed = [ListedModel(f"m{i}", f"m{i}") for i in range(300)]
    repo.take_list(provider.id, listed)
    test_db_session.commit()
    asked = []
    connection = test_db_session.connection()
    count = lambda *args: asked.append(args[2])  # noqa: E731
    event.listen(connection, "before_cursor_execute", count)
    try:
        repo.take_list(provider.id, listed)
        repo.take_list(provider.id, listed[:10])
        test_db_session.flush()
    finally:
        event.remove(connection, "before_cursor_execute", count)
    assert len(asked) < 20
    assert test_db_session.query(Llm).filter(Llm.provider_id == provider.id).count() == 10


class TestTogether:
    """Requests on one provider that overlap, each with its own session."""

    OLD, NEW = "https://old.example/v1", "https://new.example/v1"

    @pytest.fixture
    def lists(self, monkeypatch):
        """The lists of models asked for; one waits while its key is in ``held``."""
        asked, held = [], {}

        async def listed(url, _protocol, key):
            asked.append((url, key))
            if key in held:
                await held[key].wait()
            return []

        monkeypatch.setattr(services, "list_models", listed)
        return asked, held

    @pytest.fixture
    async def saved(self, test_db_engine, lists):
        """A service per call, and the provider they work on."""
        sessions = []

        def service():
            sessions.append(sessionmaker(bind=test_db_engine)())
            return services.Provider_Service(sessions[-1])

        made = await service().create(
            ProviderCreate(name="x", protocol="openai", base_url=self.OLD, key="key-old-0")
        )
        yield service, made.id
        for session in sessions:
            session.close()
        with sessionmaker(bind=test_db_engine)() as db:
            db.query(Provider).delete()
            db.commit()

    @staticmethod
    def rows(test_db_engine):
        """The address and the key name of each provider."""
        with sessionmaker(bind=test_db_engine)() as db:
            return [(row.base_url, row.secret_name) for row in db.query(Provider)]

    @staticmethod
    def stored(memory_keyring):
        return sorted(value.split(":", 2)[2] for value in memory_keyring.entries.values())

    async def test_a_key_stays_with_the_address_it_was_given_for(
        self, saved, lists, test_db_engine, memory_keyring
    ):
        service, provider_id = saved
        _asked, held = lists
        held["key-old-1"] = asyncio.Event()
        first = asyncio.create_task(
            service().update(provider_id, ProviderUpdate(base_url=self.OLD, key="key-old-1"))
        )
        await asyncio.sleep(0.1)
        second = asyncio.create_task(
            service().update(provider_id, ProviderUpdate(base_url=self.NEW, key="key-new"))
        )
        await asyncio.sleep(0.1)
        held["key-old-1"].set()
        await asyncio.gather(first, second)
        ((base_url, name),) = self.rows(test_db_engine)
        assert (base_url, await keys.read(name)) == (self.NEW, "key-new")
        assert self.stored(memory_keyring) == ["key-new"]

    async def test_a_delete_during_a_change_leaves_no_key(
        self, saved, lists, test_db_engine, memory_keyring
    ):
        service, provider_id = saved
        _asked, held = lists
        held["key-old-1"] = asyncio.Event()
        change = asyncio.create_task(service().update(provider_id, ProviderUpdate(key="key-old-1")))
        await asyncio.sleep(0.1)
        delete = asyncio.create_task(service().delete(provider_id))
        await asyncio.sleep(0.1)
        held["key-old-1"].set()
        await asyncio.gather(change, delete)
        assert self.rows(test_db_engine) == [] and memory_keyring.entries == {}

    async def test_a_refresh_during_a_change_asks_the_new_address(self, saved, lists):
        service, provider_id = saved
        asked, held = lists
        held["key-new"] = asyncio.Event()
        change = asyncio.create_task(
            service().update(provider_id, ProviderUpdate(base_url=self.NEW, key="key-new"))
        )
        await asyncio.sleep(0.1)
        refresh = asyncio.create_task(service().refresh(provider_id))
        await asyncio.sleep(0.1)
        held["key-new"].set()
        await asyncio.gather(change, refresh)
        assert asked[-1] == (self.NEW, "key-new")

    @pytest.mark.parametrize("new", [True, False])
    async def test_a_request_cancelled_while_its_key_is_written(
        self, saved, test_db_engine, memory_keyring, monkeypatch, new
    ):
        """The app quits: what was begun ends, or leaves nothing."""
        service, provider_id = saved
        writing = asyncio.Event()
        save = keys.save

        async def slowly(name, key):
            writing.set()
            await asyncio.sleep(0.1)
            await save(name, key)

        monkeypatch.setattr(keys, "save", slowly)
        change = ProviderCreate(name="y", protocol="openai", base_url=self.NEW, key="key-new")
        request = asyncio.create_task(
            service().create(change)
            if new
            else service().update(provider_id, ProviderUpdate(key="key-new"))
        )
        await writing.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        named = [await keys.read(name) for _url, name in self.rows(test_db_engine)]
        assert self.stored(memory_keyring) == sorted(named)
        assert "key-new" in named

    async def test_an_old_key_that_cannot_be_deleted_changes_nothing(
        self, saved, test_db_engine, memory_keyring
    ):
        service, provider_id = saved
        before = self.rows(test_db_engine)
        delete, refused = memory_keyring.delete_password, []

        def once(*args):
            if not refused:
                refused.append(args)
                raise RuntimeError("locked")
            delete(*args)

        memory_keyring.delete_password = once
        with pytest.raises(Exception):
            await service().update(provider_id, ProviderUpdate(key="key-new"))
        assert self.rows(test_db_engine) == before
        assert self.stored(memory_keyring) == ["key-old-0"]


def test_no_route_logs_a_key(client, provider, caplog):
    caplog.set_level(logging.DEBUG)
    added = add(client, provider.openai_url).json()
    client.patch(f"/erudi/providers/{added['id']}", json={"key": KEY})
    client.post(f"/erudi/providers/{added['id']}/refresh")
    client.get("/erudi/providers/")
    client.delete(f"/erudi/providers/{added['id']}")
    assert KEY not in caplog.text


def test_a_conversation_on_a_local_model_has_no_provider(client, mock_llm, test_db_session):
    created = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
    assert created["provider"] is None
    assert test_db_session.get(Conversation, created["id"]).llm.local == 1
