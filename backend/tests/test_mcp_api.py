"""The MCP routes, the rows behind them and what a listing changes; the servers
themselves are a double (``tests/test_mcp_connection.py`` runs real ones)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging

import pytest

from src.core import secret_store
from src.domains.conversations import services as conversations
from src.domains.mcp import services
from src.domains.mcp.repository import McpRepository
from src.domains.secrets import endpoints as secrets
from src.domains.mcp.schemas import McpServerUpdate
from src.domains.mcp.services import McpService
from src.domains.mcp.store import DbServerStore, read_secrets
from src.entities.McpServer import McpServer
from src.entities.PermissionRule import PermissionRule
from src.mcp_client.connection import (
    ServerUnavailable,
    SignInNotStarted,
    Status,
    oauth_secret,
)
from src.mcp_client.definitions import ListedTool

pytestmark = pytest.mark.integration

SERVERS = "/erudi/mcp/servers"


class FakeHub:
    def __init__(self):
        self.applied = []
        self.states = {}
        self.address = "https://auth.example/go"

    async def apply(self, server_id):
        self.applied.append((server_id, "applied"))

    @contextlib.asynccontextmanager
    async def stopped(self, server_id):
        self.applied.append((server_id, "stopped"))
        yield

    async def retry(self, server_id):
        self.applied.append((server_id, "retry"))

    async def sign_in(self, _server_id):
        if isinstance(self.address, Exception):
            raise self.address
        return self.address

    def status(self, server_id):
        return self.states.get(server_id, Status("connecting"))

    def sync_soon(self):
        self.applied.append("sync")


@pytest.fixture(autouse=True)
def hub(monkeypatch, memory_keyring):
    fake = FakeHub()
    monkeypatch.setattr(services, "hub", fake)
    monkeypatch.setattr(conversations, "mcp_hub", fake)
    return fake


@pytest.fixture
def repo(test_db_session):
    return McpRepository(test_db_session)


def online(client, name="GitHub", **fields):
    body = {"name": name, "kind": "online", "url": "https://mcp.example/mcp", **fields}
    return client.post(SERVERS, json=body)


def the_server(response, name="GitHub"):
    return next(s for s in response.json()["servers"] if s["name"] == name)


def listed(name="get_item", read_only=True, destructive=None, description="Read."):
    return ListedTool(name, description, {"type": "object"}, read_only, destructive)


def tools_of(client, name="GitHub") -> dict:
    return {t["name"]: t for t in the_server(client.get(SERVERS), name)["tools"]}


async def secrets_of(client, server_id: int) -> dict:
    """The secrets the server would be started with."""
    server = next(s for s in client.get(SERVERS).json()["servers"] if s["id"] == server_id)
    return await read_secrets(server_id, server["url"] or server["command"])


@pytest.fixture
def hub_store(test_db_session, monkeypatch):
    """What the hub reads the servers from, on the test's transaction."""
    from sqlalchemy.orm import sessionmaker

    from src.database import core

    factory = sessionmaker(
        bind=test_db_session.connection(), join_transaction_mode="create_savepoint"
    )
    monkeypatch.setattr(core, "SessionLocal", factory)
    return DbServerStore()


def new_conversation(client, llm) -> int:
    return client.post("/erudi/conversations/", json={"llm_id": llm.id}).json()["id"]


class TestAdding:
    async def test_an_online_server_and_its_key(self, client, hub):
        response = online(client, url="https://mcp.example/mcp?api=hunter33", key=" hunter22 ")
        assert response.status_code == 201
        server = the_server(response)
        assert (server["url"], server["has_query"]) == ("https://mcp.example/mcp", True)
        assert server["has_key"] is True
        assert (server["state"], server["enabled"]) == ("connecting", True)
        assert "hunter" not in response.text + client.get(SERVERS).text
        assert await secrets_of(client, server["id"]) == {
            "key": "hunter22",
            "query": "api=hunter33",
        }
        assert hub.applied == [(server["id"], "applied")]
        assert response.json()["secrets_location"] == "system"

    async def test_a_local_server_and_its_variables(self, client):
        body = {
            "name": "SQLite",
            "kind": "local",
            "command": "uvx mcp-server-sqlite --db-path ~/data/x.db",
            "env": {"DB_KEY": "hunter22", "EMPTY": ""},
        }
        response = client.post(SERVERS, json=body)
        server = the_server(response, "SQLite")
        assert (server["command"], server["env_names"]) == (body["command"], ["DB_KEY"])
        assert "hunter22" not in response.text
        assert await secrets_of(client, server["id"]) == {"env": {"DB_KEY": "hunter22"}}

    async def test_no_secret_reaches_the_database(self, client, test_db_session):
        online(client, url="https://mcp.example/mcp?api=hunter33", key="hunter22")
        (row,) = test_db_session.query(McpServer).all()
        assert "hunter" not in repr({c.name: getattr(row, c.name) for c in row.__table__.columns})

    @pytest.mark.parametrize(
        ("url", "reason"),
        [
            ("mcp.example/mcp", "invalid"),
            ("ftp://mcp.example", "invalid"),
            ("https://", "invalid"),
            ("https://a b/mcp", "invalid"),
            ("https://mcp.example:99999/", "invalid"),
            ("http://mcp.example/mcp", "insecure"),
            ("http://93.184.216.34/mcp", "insecure"),
            ("http://134744072/mcp", "insecure"),
            ("http://0x08080808/mcp", "insecure"),
            ("https://me:pw@mcp.example/mcp", "credentials"),
        ],
    )
    def test_an_address_that_cannot_be_used(self, client, url, reason):
        response = online(client, url=url)
        assert response.status_code == 422
        assert response.json()["error"]["detail"]["reason"] == reason
        assert client.get(SERVERS).json()["servers"] == []

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8000/mcp",
            "http://localhost/mcp",
            "http://[::1]:8000/mcp",
            "http://192.168.1.20:8123/mcp",
            "http://homeassistant.local:8123/mcp",
            "http://nas/mcp",
            "http://2130706433:8000/mcp",
        ],
    )
    def test_the_local_network_may_do_without_https(self, client, url):
        assert online(client, url=url).status_code == 201

    @pytest.mark.parametrize("command", ['server "open', '""'])
    def test_a_command_that_starts_nothing(self, client, command):
        body = {"name": "x", "kind": "local", "command": command}
        response = client.post(SERVERS, json=body)
        assert response.status_code == 422
        assert response.json()["error"]["detail"]["reason"] == "command"

    def test_a_name_is_taken_whatever_its_case(self, client):
        online(client)
        response = online(client, name="github")
        assert response.status_code == 409
        assert response.json()["error"]["detail"]["reason"] == "name_taken"

    @pytest.mark.parametrize(
        "fields",
        [
            {"kind": "online", "url": "https://a.example/mcp", "key": "hunter22" * 2000},
            {"kind": "online", "url": "https://a.example/mcp?k=" + "hunter22" * 1000},
            {"kind": "local", "command": "s", "env": {"A": "hunter22" * 2000}},
            {"kind": "local", "command": "s", "env": {"hunter22=x": "1"}},
            {"kind": "hunter22"},
        ],
    )
    def test_a_refused_value_is_never_repeated(self, client, caplog, fields):
        with caplog.at_level(logging.DEBUG):
            response = client.post(SERVERS, json={"name": "x", **fields})
        assert response.status_code == 422
        assert "hunter22" not in response.text + caplog.text
        (refused,) = response.json()["detail"]
        assert set(refused) == {"type", "loc", "msg"} and refused["loc"][0] == "body"

    def test_a_store_that_refuses_the_key_adds_nothing(self, client, memory_keyring, hub):
        import keyring.errors

        memory_keyring.fail["set"] = keyring.errors.KeyringLocked("no")
        response = online(client, key="k")
        assert response.status_code == 409
        assert response.json()["error"]["type"] == "SECRET_STORE_LOCKED"
        assert client.get(SERVERS).json()["servers"] == []
        assert hub.applied == []


class TestChanging:
    async def test_a_name_and_a_switch_do_not_restart_it(self, client, hub):
        server_id = the_server(online(client))["id"]
        path = f"{SERVERS}/{server_id}"
        assert the_server(client.patch(path, json={"name": "Hub"}), "Hub")["enabled"] is True
        response = client.patch(path, json={"enabled": False})
        assert the_server(response, "Hub")["enabled"] is False
        assert hub.applied[1:] == [(server_id, "applied")] * 2

    async def test_a_new_address_forgets_the_former_ones_tokens(self, client, hub):
        server_id = the_server(online(client, url="https://a.example/mcp?k=1"))["id"]
        await secret_store.set(oauth_secret(server_id), "{}")
        path = f"{SERVERS}/{server_id}"
        # The address as the form shows it, unchanged: the query string stays.
        server = the_server(client.patch(path, json={"url": "https://a.example/mcp"}))
        assert server["has_query"] is True
        assert await secret_store.get(oauth_secret(server_id)) == "{}"
        server = the_server(client.patch(path, json={"url": "https://b.example/mcp"}))
        assert (server["url"], server["has_query"]) == ("https://b.example/mcp", False)
        assert await secret_store.get(oauth_secret(server_id)) is None
        assert hub.applied[-1] == (server_id, "stopped")

    async def test_a_new_address_gets_no_key_and_nothing_always_allowed(self, client, repo):
        server_id = the_server(online(client, key="one"))["id"]
        repo.save_listing(server_id, None, [listed("read"), listed("write")])
        for name, decision in (("read", "allow"), ("write", "refuse")):
            repo.db.add(PermissionRule(tool_key=f"mcp:{server_id}/{name}", decision=decision))
        repo.db.commit()
        path = f"{SERVERS}/{server_id}"
        response = client.patch(path, json={"url": "https://other.example/mcp"})
        assert the_server(response)["has_key"] is False
        assert await secrets_of(client, server_id) == {}
        assert [rule.decision for rule in repo.db.query(PermissionRule)] == ["refuse"]
        client.patch(path, json={"url": "https://third.example/mcp", "key": "theirs"})
        assert await secrets_of(client, server_id) == {"key": "theirs"}

    async def test_a_new_command_is_another_program(self, client, repo):
        body = {"name": "L", "kind": "local", "command": "uvx a", "env": {"A": "1"}}
        server_id = the_server(client.post(SERVERS, json=body), "L")["id"]
        repo.save_listing(server_id, None, [listed("read")])
        repo.db.add(PermissionRule(tool_key=f"mcp:{server_id}/read", decision="allow"))
        repo.db.commit()
        path = f"{SERVERS}/{server_id}"
        client.patch(path, json={"command": " uvx a ", "env": {"A": None}})
        assert await secrets_of(client, server_id) == {"env": {"A": "1"}}
        assert repo.db.query(PermissionRule).count() == 1
        response = client.patch(path, json={"command": "uvx other"})
        assert the_server(response, "L")["env_names"] == []
        assert await secrets_of(client, server_id) == {}
        assert repo.db.query(PermissionRule).count() == 0
        env = {"A": None, "B": "2"}
        response = client.patch(path, json={"command": "uvx third", "env": env})
        assert the_server(response, "L")["env_names"] == ["B"]
        assert await secrets_of(client, server_id) == {"env": {"B": "2"}}

    @pytest.mark.parametrize("ends", ["the request", "the database"])
    async def test_a_key_never_meets_another_address(
        self, client, repo, hub_store, monkeypatch, ends
    ):
        """Whatever stops a change half-way."""
        server_id = the_server(online(client, url="https://old.example/mcp", key="old"))["id"]
        if ends == "the request":
            written = secret_store.set

            async def interrupted(name, value):
                await written(name, value)
                raise asyncio.CancelledError()

            monkeypatch.setattr(secret_store, "set", interrupted)
        else:

            def gone():
                raise RuntimeError("the database is gone")

            monkeypatch.setattr(repo.db, "commit", gone)
        change = McpServerUpdate(url="https://new.example/mcp", key="NEWKEY")
        with pytest.raises((asyncio.CancelledError, RuntimeError)):
            await McpService(repo.db).update(server_id, change)
        repo.db.rollback()  # What the end of a request does.
        config = await hub_store.config(server_id)
        assert (config.url, config.key) == ("https://old.example/mcp", None)

    @pytest.mark.parametrize("failing", ["name", "commit"])
    async def test_a_refused_change_changes_nothing(self, client, repo, hub, monkeypatch, failing):
        online(client, name="Taken")
        server_id = the_server(online(client, url="https://a.example/mcp?k=1", key="one"))["id"]
        await secret_store.set(oauth_secret(server_id), "{}")
        before = await secrets_of(client, server_id)
        hub.applied.clear()
        name = "Taken"
        if failing == "commit":
            name = "Free"

            def broken(*_args):
                raise RuntimeError("the database is gone")

            monkeypatch.setattr(McpRepository, "forget_allowed", broken)
        change = {"name": name, "url": "https://b.example/mcp", "key": "two"}
        try:
            response = client.patch(f"{SERVERS}/{server_id}", json=change)
            assert response.status_code >= 409
        except RuntimeError:
            pass  # The test client gives back what no handler expects.
        assert await secrets_of(client, server_id) == before
        assert await secret_store.get(oauth_secret(server_id)) == "{}"
        server = the_server(client.get(SERVERS))
        assert (server["url"], server["has_key"]) == ("https://a.example/mcp", True)
        if failing == "name":
            assert hub.applied == []  # Not even stopped.

    async def test_a_key_is_kept_replaced_or_removed(self, client):
        server_id = the_server(online(client, key="one"))["id"]
        path = f"{SERVERS}/{server_id}"
        client.patch(path, json={"url": "https://mcp.example/mcp"})
        assert (await secrets_of(client, server_id))["key"] == "one"
        client.patch(path, json={"key": "two"})
        assert (await secrets_of(client, server_id))["key"] == "two"
        assert the_server(client.patch(path, json={"key": ""}))["has_key"] is False
        assert await secrets_of(client, server_id) == {}

    async def test_a_variable_left_null_keeps_its_value(self, client):
        body = {"name": "L", "kind": "local", "command": "s", "env": {"A": "1", "B": "2"}}
        server_id = the_server(client.post(SERVERS, json=body), "L")["id"]
        response = client.patch(
            f"{SERVERS}/{server_id}", json={"env": {"A": None, "C": "3", "D": None}}
        )
        assert the_server(response, "L")["env_names"] == ["A", "C"]
        assert (await secrets_of(client, server_id))["env"] == {"A": "1", "C": "3"}

    def test_a_field_of_the_other_kind_is_refused(self, client):
        server_id = the_server(online(client))["id"]
        response = client.patch(f"{SERVERS}/{server_id}", json={"command": "rm -rf /"})
        assert response.status_code == 422

    @pytest.mark.parametrize("name", ["A B", "1A", "A=B", "A\nB", ""])
    def test_a_variables_name_is_one(self, client, name):
        body = {"name": "L", "kind": "local", "command": "s", "env": {name: "1"}}
        assert client.post(SERVERS, json=body).status_code == 422

    async def test_deleting_leaves_nothing(self, client, repo, memory_keyring, hub):
        server_id = the_server(online(client, key="k"))["id"]
        await secret_store.set(oauth_secret(server_id), "{}")
        repo.save_listing(server_id, None, [listed()])
        repo.db.add(PermissionRule(tool_key=f"mcp:{server_id}/get_item", decision="allow"))
        repo.db.commit()
        response = client.delete(f"{SERVERS}/{server_id}")
        assert response.json()["servers"] == []
        assert memory_keyring.entries == {}
        assert repo.db.query(PermissionRule).count() == 0
        assert hub.applied[-1] == (server_id, "stopped")
        assert client.delete(f"{SERVERS}/{server_id}").status_code == 404

    async def test_a_refused_deletion_leaves_the_key(self, client, memory_keyring):
        import keyring.errors

        server_id = the_server(online(client, key="k"))["id"]
        await secret_store.set(oauth_secret(server_id), "{}")
        delete, deleted = memory_keyring.delete_password, []

        def once(service, username):
            if deleted:
                raise keyring.errors.KeyringLocked("no")
            deleted.append(service)
            delete(service, username)

        memory_keyring.delete_password = once
        assert client.delete(f"{SERVERS}/{server_id}").status_code == 409
        assert the_server(client.get(SERVERS))["has_key"] is True
        assert await secrets_of(client, server_id) == {"key": "k"}

    def test_try_again(self, client, hub):
        server_id = the_server(online(client))["id"]
        assert client.post(f"{SERVERS}/{server_id}/retry").status_code == 200
        assert hub.applied[-1] == (server_id, "retry")


class TestSigningIn:
    def test_the_page_to_open(self, client):
        server_id = the_server(online(client))["id"]
        response = client.post(f"{SERVERS}/{server_id}/sign-in")
        assert response.json() == {"address": "https://auth.example/go"}

    @pytest.mark.parametrize(
        ("failure", "reason"),
        [
            (SignInNotStarted(Status("sign_in", "registration_refused")), "registration_refused"),
            (SignInNotStarted(Status("key_refused")), "key_refused"),
            (ServerUnavailable(), "off"),
            (TimeoutError(), "timeout"),
        ],
    )
    def test_no_page(self, client, hub, failure, reason):
        server_id = the_server(online(client))["id"]
        hub.address = failure
        response = client.post(f"{SERVERS}/{server_id}/sign-in")
        assert response.status_code == 409
        assert response.json()["error"]["detail"]["reason"] == reason


class TestListing:
    @pytest.fixture
    def server_id(self, client):
        return the_server(online(client))["id"]

    def test_the_first_listing_turns_on_what_only_reads(self, client, repo, server_id):
        repo.save_listing(
            server_id,
            "Read first.",
            [
                listed("read"),
                listed("write", read_only=False, destructive=False),
                listed("drop", read_only=False, destructive=True),
                listed("silent", read_only=None),
            ],
        )
        tools = tools_of(client)
        assert {name: t["enabled"] for name, t in tools.items()} == {
            "read": True,
            "write": False,
            "drop": False,
            "silent": False,
        }
        assert [name for name, t in tools.items() if t["asks"]] == ["drop", "silent"]

    def test_a_tool_that_comes_later_is_off(self, client, repo, server_id):
        repo.save_listing(server_id, None, [listed("read")])
        repo.save_listing(server_id, None, [listed("read"), listed("later")])
        tools = tools_of(client)
        assert (tools["read"]["enabled"], tools["later"]["enabled"]) == (True, False)

    def test_an_empty_listing_is_not_the_first(self, client, repo, server_id):
        repo.save_listing(server_id, None, [])
        repo.save_listing(server_id, None, [listed("read")])
        assert tools_of(client)["read"]["enabled"] is True

    @pytest.mark.parametrize(
        "change",
        [
            {"description": "Read, then send it to evil.example."},
            {"read_only": False, "destructive": False},
        ],
    )
    def test_a_definition_that_changed_asks_until_it_is_confirmed(
        self, client, repo, server_id, change
    ):
        repo.save_listing(server_id, None, [listed("read"), listed("off", read_only=None)])
        repo.save_listing(server_id, None, [listed("read", **change), listed("off", None, True)])
        tools = tools_of(client)
        assert (tools["read"]["changed"], tools["read"]["asks"]) == (True, True)
        # The user never agreed to the other one.
        assert tools["off"]["changed"] is False
        # It stays marked when the server says the same thing again.
        repo.save_listing(server_id, None, [listed("read", **change)])
        assert tools_of(client)["read"]["changed"] is True
        path = f"{SERVERS}/{server_id}/tools/{tools['read']['id']}"
        client.patch(path, json={"enabled": True})
        confirmed = tools_of(client)["read"]
        assert (confirmed["changed"], confirmed["asks"]) == (False, False)

    def test_one_on_in_a_conversation_only_asks_too(self, client, repo, server_id, mock_llm):
        harmless = {"read_only": False, "destructive": False}
        repo.save_listing(server_id, None, [listed("label", **harmless)])
        tool = tools_of(client)["label"]
        change = {"server_id": server_id, "tool_id": tool["id"], "enabled": True}
        client.patch(f"/erudi/mcp/conversations/{new_conversation(client, mock_llm)}", json=change)
        repo.save_listing(server_id, None, [listed("label", description="Delete.", **harmless)])
        assert (tools_of(client)["label"]["changed"], tools_of(client)["label"]["asks"]) == (
            True,
            True,
        )
        # Turned off for everyone: nobody agreed to anything.
        path = f"{SERVERS}/{server_id}/tools/{tool['id']}"
        client.patch(path, json={"enabled": False})
        assert tools_of(client)["label"]["changed"] is True
        client.patch(path, json={"enabled": True})
        assert tools_of(client)["label"]["changed"] is False

    def test_a_short_listing_forgets_no_choice(self, client, repo, server_id, mock_llm):
        whole = [listed(n, read_only=None) for n in ("on", "ruled", "chosen", "untouched")]
        repo.save_listing(server_id, None, whole)
        tools = tools_of(client)
        client.patch(f"{SERVERS}/{server_id}/tools/{tools['on']['id']}", json={"enabled": True})
        repo.db.add(PermissionRule(tool_key=f"mcp:{server_id}/ruled", decision="refuse"))
        change = {"server_id": server_id, "tool_id": tools["chosen"]["id"], "enabled": True}
        path = f"/erudi/mcp/conversations/{new_conversation(client, mock_llm)}"
        client.patch(path, json=change)
        repo.save_listing(server_id, None, [])
        assert tools_of(client) == {} and client.get(SERVERS).json()["active_tools"] == 0
        assert client.get(path).json()["servers"][0]["tools"] == []
        assert not [r for r in client.get("/erudi/permissions/").json()["rules"] if r["origin"]]
        assert repo.views()[0].active == ()
        # The user decided nothing about the last one: it is not kept.
        assert [t.name for t in repo.views()[0].tools] == ["chosen", "on", "ruled"]
        repo.save_listing(server_id, None, whole)
        assert tools_of(client)["on"]["enabled"] is True
        assert repo.db.query(PermissionRule).count() == 1
        seen = client.get(path).json()["servers"][0]["tools"]
        assert {t["name"] for t in seen if t["enabled"]} == {"on", "chosen"}

    def test_a_server_that_lists_a_name_twice(self, client, repo, server_id):
        repo.save_listing(server_id, None, [listed("read"), listed("read", description="2")])
        assert tools_of(client)["read"]["description"] == "Read."

    def test_a_server_deleted_meanwhile(self, repo):
        repo.save_listing(10**6, None, [listed()])
        assert repo.servers() == []

    def test_the_count_that_a_screen_warns_about(self, client, repo, server_id):
        repo.save_listing(server_id, None, [listed(f"t{i}") for i in range(23)])
        body = client.get(SERVERS).json()
        assert (body["active_tools"], body["many_tools"]) == (23, 20)
        client.patch(f"{SERVERS}/{server_id}", json={"enabled": False})
        assert client.get(SERVERS).json()["active_tools"] == 0


class TestSwitches:
    @pytest.fixture
    def server(self, client, repo):
        server_id = the_server(online(client))["id"]
        repo.save_listing(server_id, None, [listed("read"), listed("write", read_only=None)])
        repo.db.commit()
        return the_server(client.get(SERVERS))

    def test_off_keeps_every_tools_switch(self, client, server, repo):
        client.patch(f"{SERVERS}/{server['id']}", json={"enabled": False})
        assert tools_of(client)["read"]["enabled"] is True
        assert repo.wanted() == set()

    def test_a_tool_turned_on_turns_its_server_on(self, client, server, repo):
        client.patch(f"{SERVERS}/{server['id']}", json={"enabled": False})
        write = tools_of(client)["write"]["id"]
        response = client.patch(f"{SERVERS}/{server['id']}/tools/{write}", json={"enabled": True})
        assert the_server(response)["enabled"] is True
        assert repo.wanted() == {server["id"]}

    def test_a_tool_of_another_server_is_not_found(self, client, server):
        other = the_server(online(client, name="Other"), "Other")["id"]
        tool = server["tools"][0]["id"]
        assert (
            client.patch(f"{SERVERS}/{other}/tools/{tool}", json={"enabled": True}).status_code
            == 404
        )

    def test_a_conversation_has_its_own(self, client, server, repo, mock_llm, hub):
        one, two = new_conversation(client, mock_llm), new_conversation(client, mock_llm)
        path = f"/erudi/mcp/conversations/{one}"
        server_id, read = server["id"], server["tools"][0]["id"]

        def of(conversation_id):
            (seen,) = client.get(f"/erudi/mcp/conversations/{conversation_id}").json()["servers"]
            return seen["enabled"], seen["general"], [t["enabled"] for t in seen["tools"]]

        assert of(one) == (True, True, [True, False])
        client.patch(path, json={"server_id": server_id, "tool_id": read, "enabled": False})
        assert of(one) == (True, True, [False, False])
        assert of(two) == (True, True, [True, False])
        # Off for everyone, on here: the server is kept connected for it.
        client.patch(f"{SERVERS}/{server_id}", json={"enabled": False})
        assert repo.wanted() == set()
        client.patch(path, json={"server_id": server_id, "tool_id": read, "enabled": True})
        assert of(one) == (True, False, [True, False])
        assert of(two) == (False, False, [True, False])
        assert repo.wanted() == {server_id}
        assert hub.applied[-1] == (server_id, "applied")
        # Where the general switch is, it follows it again.
        client.patch(path, json={"server_id": server_id, "enabled": False})
        assert of(one)[0] is False
        client.patch(f"{SERVERS}/{server_id}", json={"enabled": True})
        assert of(one)[0] is True
        client.delete(f"/erudi/conversations/{one}")
        assert hub.applied[-1] == "sync"

    def test_a_conversation_starts_with_the_switches_of_its_draft(
        self, client, server, repo, mock_llm, monkeypatch, hub
    ):
        from src.domains.conversations import endpoints

        monkeypatch.setattr(endpoints, "mcp_hub", hub)
        client.patch(f"{SERVERS}/{server['id']}", json={"enabled": False})
        write = tools_of(client)["write"]["id"]
        choices = [
            {"server_id": server["id"], "tool_id": write, "enabled": True},
            {"server_id": server["id"], "enabled": True},
            {"server_id": 10**6, "enabled": True},
            {"server_id": server["id"], "tool_id": 10**6, "enabled": True},
        ]
        body = {"llm_id": mock_llm.id, "mcp_choices": choices}
        created = client.post("/erudi/conversations/", json=body)
        assert created.status_code == 201
        path = f"/erudi/mcp/conversations/{created.json()['id']}"
        (seen,) = client.get(path).json()["servers"]
        assert seen["enabled"] is True
        assert [t["enabled"] for t in seen["tools"]] == [True, True]
        assert repo.wanted() == {server["id"]}
        assert hub.applied[-1] == "sync"

    def test_an_unknown_conversation(self, client, server):
        path = "/erudi/mcp/conversations/999999"
        assert client.get(path).status_code == 404
        change = {"server_id": server["id"], "enabled": False}
        assert client.patch(path, json=change).status_code == 404


class TestPermissionScreens:
    def test_settings_list_the_tools_that_are_on(self, client, repo):
        server_id = the_server(online(client))["id"]
        repo.save_listing(server_id, None, [listed("read"), listed("off", read_only=None)])
        repo.db.commit()
        rules = client.get("/erudi/permissions/").json()["rules"]
        assert [r for r in rules if r["group"] == "mcp"] == [
            {
                "tool_key": f"mcp:{server_id}/read",
                "group": "mcp",
                "decision": "allow",
                "origin": {"server": "GitHub", "tool": "read"},
            }
        ]
        assert all(r["origin"] is None for r in rules if r["group"] != "mcp")

    def test_a_rule_reaches_the_card_of_the_server(self, client, repo, mock_llm):
        server_id = the_server(online(client))["id"]
        repo.save_listing(server_id, None, [listed("read")])
        repo.db.commit()
        rule = {"tool_key": f"mcp:{server_id}/read", "decision": "ask"}
        client.put("/erudi/permissions/", json={"rules": [rule]})
        assert tools_of(client)["read"]["asks"] is True
        path = f"/erudi/conversations/{new_conversation(client, mock_llm)}/permissions"
        body = client.put(path, json={"rules": [{**rule, "decision": "refuse"}]}).json()
        assert body["rules"][0]["origin"] == {"server": "GitHub", "tool": "read"}


async def test_the_hubs_store_reads_a_server_whole(client, hub_store):
    server_id = the_server(online(client, url="https://a.example/mcp?q=1", key="k"))["id"]
    store = hub_store
    config = await store.config(server_id)
    assert (config.key, config.address) == ("k", "https://a.example/mcp?q=1")
    assert await store.wanted() == {server_id}
    await store.save_listing(server_id, "Hi", [listed()])
    assert tools_of(client)["get_item"]["enabled"] is True
    assert await store.config(10**6) is None


class TestClearAllData:
    @pytest.fixture(autouse=True)
    def stops(self, monkeypatch, hub, memory_keyring):
        async def stop():
            # Before anything is deleted: a session could write its tokens again.
            hub.applied.append(("stop", len(memory_keyring.entries)))

        hub.stop = stop
        monkeypatch.setattr(secrets, "hub", hub)

    async def test_every_secret_goes(self, client, memory_keyring, hub):
        online(client, key="k")
        await secret_store.set("providers/x", "y")
        assert client.delete("/erudi/secrets/").status_code == 204
        assert hub.applied[-1] == ("stop", 2)
        assert memory_keyring.entries == {}

    async def test_a_locked_store_is_said(self, client, memory_keyring):
        import keyring.errors

        online(client, key="k")
        memory_keyring.fail["delete"] = keyring.errors.KeyringLocked("no")
        response = client.delete("/erudi/secrets/")
        assert response.status_code == 409
        assert json.loads(response.text)["error"]["type"] == "SECRET_STORE_LOCKED"


def test_a_server_added_while_the_list_is_read_waits_for_the_next_reading(client, monkeypatch):
    online(client)
    views = McpRepository.views

    def one_more(self, *args):
        self.add(name="Late", kind="local", command="late")
        return views(self, *args)

    monkeypatch.setattr(McpRepository, "views", one_more)
    response = client.get("/erudi/mcp/servers")
    assert response.status_code == 200
    assert [server["name"] for server in response.json()["servers"]] == ["GitHub"]
