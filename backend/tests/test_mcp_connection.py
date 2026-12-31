"""The connections of the MCP client, on the double (``tools/inference-mock/mcp_server.py``):
real processes and a loopback server, no store but one in memory."""

from __future__ import annotations

import asyncio
import gzip
import json
import shlex
import sys
import time
import urllib.parse
import urllib.request
from types import SimpleNamespace

import pytest

from src.core import secret_store
from src.mcp_client import connection as connections
from src.mcp_client import hub as hubs
from src.mcp_client import answers, definitions, oauth, session, stdio
from src.mcp_client.connection import (
    ServerConfig,
    ServerLost,
    ServerUnavailable,
    SignInNotStarted,
    oauth_secret,
)
from src.mcp_client.hub import Hub
from tests._mcp_double import alive, journal, local_argv, online

pytestmark = pytest.mark.integration


class Store:
    """The servers of a test, as ``src.domains.mcp.store`` keeps the real ones."""

    def __init__(self, *configs: ServerConfig):
        self.configs = {config.id: config for config in configs}
        self.on = set(self.configs)
        self.listings: list = []

    async def wanted(self) -> set:
        return set(self.on)

    async def config(self, server_id):
        return self.configs.get(server_id)

    async def save_listing(self, server_id, instructions, tools):
        self.listings.append((server_id, instructions, [tool.name for tool in tools]))


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path, memory_keyring):
    monkeypatch.setattr(connections, "RETRY_DELAYS_S", (0.05, 0.05, 0.2))
    paths = SimpleNamespace(data_dir=tmp_path)
    monkeypatch.setattr(stdio, "get_runtime_paths", lambda: paths)
    monkeypatch.setattr(secret_store, "get_runtime_paths", lambda: paths)


@pytest.fixture
async def started():
    hubs_started = []

    async def start(*configs: ServerConfig):
        store = Store(*configs)
        hub = Hub(store)
        hubs_started.append(hub)
        await hub.start()
        return hub, store

    yield start
    for hub in hubs_started:
        await hub.stop()


def local(*options: str, server_id: int = 1, **fields) -> ServerConfig:
    line = " ".join(
        f'"{word}"' if sys.platform == "win32" else shlex.quote(word)
        for word in local_argv(*options)
    )
    return ServerConfig(id=server_id, name="Items", kind="local", command=line, **fields)


def remote(url: str, server_id: int = 1, **fields) -> ServerConfig:
    return ServerConfig(id=server_id, name="Items", kind="online", url=url, **fields)


async def reach(hub: Hub, state: str, server_id: int = 1, reason=None):
    deadline = time.monotonic() + 10
    while True:
        status = hub.status(server_id)
        if status.state == state and (reason is None or status.reason == reason):
            return status
        assert time.monotonic() < deadline, status
        await asyncio.sleep(0.01)


def text_of(result) -> str:
    return result.content[0].text


class TestLocal:
    async def test_connects_lists_and_calls(self, started):
        hub, store = await started(local(env={"MY_KEY": "k"}))
        await reach(hub, "ready")
        ((server_id, instructions, tools),) = store.listings
        assert server_id == 1 and instructions.startswith("Items") and "get_item" in tools
        assert text_of(await hub.call(1, "get_item", {"id": "7"})) == "item 7"
        seen = text_of(await hub.call(1, "environment", {})).split(",")
        assert "MY_KEY" in seen
        assert not [name for name in seen if name.startswith("ERUDI_") or name == "HF_TOKEN"]

    async def test_a_missing_program_waits_for_the_user(self, started, monkeypatch):
        hub, store = await started(
            ServerConfig(id=1, name="SQLite", kind="local", command="uvx-erudi-test server")
        )
        status = await reach(hub, "missing_program")
        assert status.detail == "uvx-erudi-test"
        await asyncio.sleep(0.3)
        assert hub.status(1).state == "missing_program"
        # Installed, then "Try again": found on a PATH read afresh.
        asked = []
        real = connections.command.search_path
        monkeypatch.setattr(
            connections.command,
            "search_path",
            lambda refresh=False: asked.append(refresh) or real(),
        )
        monkeypatch.setattr(connections.command, "find_program", lambda *_a: sys.executable)
        monkeypatch.setattr(
            connections.command, "split_command", lambda _line: ["python", *local_argv()[1:]]
        )
        await hub.retry(1)
        await reach(hub, "ready")
        assert asked == [True]

    async def test_a_storm_of_changes_is_listed_once_in_a_while(
        self, started, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(connections, "RELIST_AFTER_S", 0.2)
        asked, list_tools = [], session.Session.list_tools
        monkeypatch.setattr(
            session.Session, "list_tools", lambda *args: asked.append(1) or list_tools(*args)
        )
        state = tmp_path / "state"
        hub, store = await started(local("--state", str(state), "--announce-changes"))
        await reach(hub, "ready")
        await asyncio.sleep(1)
        assert 2 <= len(asked) <= 6  # The first one, then one every 0.2 s.
        assert len(store.listings) == 1  # Nothing changed: nothing is written.
        state.write_text(json.dumps({"extra": 1}))
        await asyncio.sleep(0.6)
        assert len(store.listings) == 2 and "extra_1" in store.listings[1][2]
        assert hub.status(1).state == "ready"

    async def test_a_server_that_dies_is_started_again(self, started):
        hub, _store = await started(local())
        await reach(hub, "ready")
        with pytest.raises(Exception):
            await hub.call(1, "crash", {})
        await reach(hub, "ready")
        assert text_of(await hub.call(1, "get_item", {"id": "1"})) == "item 1"

    async def test_what_it_said_before_it_left_hides_its_secrets(self, started):
        hub, _store = await started(
            local("--refuse", "cannot open with hunter22", env={"DB_KEY": "hunter22"})
        )
        status = await reach(hub, "failed", reason="stopped")
        assert status.detail == "cannot open with ***"

    @pytest.mark.parametrize(
        ("line", "reason"), [('server "open', "bad_command"), ("", "bad_command")]
    )
    async def test_a_line_that_starts_nothing(self, started, line, reason):
        hub, _store = await started(ServerConfig(id=1, name="x", kind="local", command=line))
        await reach(hub, "failed", reason=reason)

    async def test_a_line_that_cmd_would_change_says_so(self, started, monkeypatch):
        def refuse(_argv):
            raise connections.command.ReadByCmd()

        monkeypatch.setattr(connections.command, "check_batch_file", refuse)
        hub, _store = await started(local())
        await reach(hub, "failed", reason="read_by_cmd")

    async def test_the_stop_leaves_no_process_and_is_bounded(self, started, tmp_path):
        calls = [tmp_path / f"calls{i}" for i in range(3)]
        hub, _store = await started(
            *(
                local("--ignore-eof", "--child", "--calls", str(path), server_id=i)
                for i, path in enumerate(calls)
            )
        )
        for i in range(3):
            await reach(hub, "ready", i)
        children = [journal(path)[0]["child"] for path in calls]
        before = time.monotonic()
        await hub.stop()
        assert time.monotonic() - before < hubs.MCP_STOP_SECONDS
        await asyncio.sleep(0.05)
        assert not [pid for pid in children if alive(pid)]
        assert hub.status(0).state == "off"

    async def test_a_slow_call_ends_at_its_bound(self, started, monkeypatch):
        monkeypatch.setattr(connections, "CALL_TIMEOUT_S", 0.3)
        hub, _store = await started(local())
        await reach(hub, "ready")
        before = time.monotonic()
        with pytest.raises(Exception, match="(?i)timed out"):
            await hub.call(1, "slow", {"s": 20})
        assert time.monotonic() - before < 2
        # The session outlives the call.
        assert text_of(await hub.call(1, "get_item", {"id": "1"})) == "item 1"


class TestWanted:
    async def test_the_hub_follows_the_switches(self, started):
        hub, store = await started(local())
        await reach(hub, "ready")
        store.on.clear()
        await hub.apply(1)
        assert hub.status(1).state == "off"
        with pytest.raises(ServerUnavailable):
            await hub.call(1, "get_item", {"id": "1"})
        store.on.add(1)
        await hub.apply(1)
        await reach(hub, "ready")

    async def test_what_the_conversations_changed_is_followed_in_the_background(self, started):
        hub, store = await started(local(server_id=1), local(server_id=2))
        await reach(hub, "ready", 1)
        store.on = {2}
        hub.sync_soon()
        await reach(hub, "off", 1)
        store.on = {1, 2}
        hub.sync_soon()
        await reach(hub, "ready", 1)

    async def test_one_server_down_does_not_hold_the_others(self, started):
        hub, _store = await started(
            remote("http://127.0.0.1:9/mcp", server_id=1), local(server_id=2)
        )
        await reach(hub, "ready", 2)
        await reach(hub, "failed", 1, reason="unreachable")

    async def test_the_credential_store_that_refuses(self, started):
        hub, store = await started()
        store.on.add(5)

        async def locked(_id):
            raise secret_store.SecretStoreException(locked=True)

        store.config = locked
        await hub.apply(5)
        assert (hub.status(5).state, hub.status(5).reason) == ("failed", "secrets")
        store.configs[5] = local(server_id=5)
        store.config = lambda server_id: Store.config(store, server_id)
        await hub.retry(5)
        await reach(hub, "ready", 5)


@pytest.fixture(params=["local", "online"])
def slow_one(request):
    """A server of each kind, on which a call can be left running."""
    if request.param == "local":
        yield local()
    else:
        with online() as url:
            yield remote(url)


async def bounded(work) -> float:
    before = time.monotonic()
    await asyncio.wait_for(work, hubs.MCP_STOP_SECONDS)
    return time.monotonic() - before


async def test_a_try_that_ignores_its_end_holds_nothing(started, monkeypatch):
    """Whatever the library makes of a cancellation."""
    release = asyncio.Event()

    async def stubborn(_self, _refresh_path):
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass

    monkeypatch.setattr(connections, "END_TIMEOUT_S", 0.2)
    monkeypatch.setattr(connections.Connection, "_hold", stubborn)
    hub, store = await started(local())
    await asyncio.sleep(0)
    store.on.clear()
    assert await bounded(hub.apply(1)) < 0.5
    assert hub.status(1).state == "off"
    release.set()
    await asyncio.sleep(0.05)
    assert not connections._ABANDONED


async def test_a_reading_nobody_waits_for_any_more_stops(started, monkeypatch):
    read = []

    def slow(_self, tool):
        read.append(tool.name)
        time.sleep(0.03)
        raise definitions.UnreadableTool("name")

    monkeypatch.setattr(definitions.Listing, "_readable", slow)
    monkeypatch.setattr(connections, "LOCAL_CONNECT_TIMEOUT_S", 1.5)
    hub, _store = await started(local("--extra", "180"))
    await reach(hub, "failed", reason="timeout")
    await hub.stop()
    await asyncio.sleep(0.1)
    seen = len(read)
    await asyncio.sleep(0.3)
    assert 0 < len(read) == seen


async def test_a_local_server_that_never_lists_its_tools_is_tried_again(started, monkeypatch):
    monkeypatch.setattr(connections, "LOCAL_CONNECT_TIMEOUT_S", 0.5)
    hub, _store = await started(local("--silent-list"))
    for _ in range(2):
        await reach(hub, "failed", reason="timeout")
        await reach(hub, "connecting")


class TestASessionThatEndsDuringACall:
    """What the user changes takes effect, and the call learns it, whatever the server does."""

    @pytest.fixture
    async def calling(self, started, slow_one):
        hub, store = await started(slow_one, local(server_id=2))
        await reach(hub, "ready", 1)
        await reach(hub, "ready", 2)
        call = asyncio.create_task(hub.call(1, "slow", {"s": 8}))
        await asyncio.sleep(0.3)
        return hub, store, call

    async def test_a_switch_ends_both(self, calling):
        hub, store, call = calling
        store.on.discard(1)
        await bounded(hub.apply(1))
        with pytest.raises(ServerLost):
            await asyncio.wait_for(call, 0.1)
        assert hub.status(1).state == "off"
        await asyncio.sleep(0.5)
        assert hub.status(1).state == "off" and len(store.listings) == 2

    async def test_a_new_setup_starts_again(self, calling):
        hub, _store, call = calling
        async with hub.stopped(1):
            assert hub.status(1).state == "off"
            with pytest.raises(ServerLost):
                await asyncio.wait_for(call, 0.1)
        await reach(hub, "ready", 1)

    async def test_a_stop_during_a_change_waits_for_it_too(self, calling):
        hub, store, call = calling
        store.on.discard(1)
        change = asyncio.create_task(hub.apply(1))
        await asyncio.sleep(0)
        await bounded(hub.stop())
        await asyncio.wait_for(change, 0.1)
        assert call.done() and call.exception()

    async def test_a_call_given_up_is_cancelled_at_the_server(self, started, tmp_path, monkeypatch):
        calls = tmp_path / "calls"
        hub, _store = await started(local("--calls", str(calls)))
        await reach(hub, "ready")
        call = asyncio.create_task(hub.call(1, "slow", {"s": 5}))
        await asyncio.sleep(0.3)
        call.cancel()
        monkeypatch.setattr(connections, "CALL_TIMEOUT_S", 0.2)
        with pytest.raises(Exception, match="(?i)timed out"):
            await hub.call(1, "slow", {"s": 5})
        deadline = time.monotonic() + 5
        while len(told := [e for e in journal(calls) if "cancelled" in e]) < 2:
            assert time.monotonic() < deadline, told
            await asyncio.sleep(0.05)
        assert len(told) == 2


class TestOnline:
    async def test_a_server_that_never_answers_a_goodbye_holds_nothing(self, started):
        with online("--silent-delete") as url:
            hub, store = await started(remote(url), local(server_id=2))
            await reach(hub, "ready", 1)
            await reach(hub, "ready", 2)
            store.on.clear()
            first = asyncio.create_task(hub.apply(1))
            await asyncio.sleep(0)
            # A stop of its own, not one after the other's.
            assert await bounded(hub.apply(2)) < connections.GOODBYE_TIMEOUT_S
            await bounded(first)

    async def test_a_server_that_hangs_is_tried_again(self, started, monkeypatch):
        """It answers neither the listing nor the goodbye."""
        monkeypatch.setattr(connections, "ONLINE_CONNECT_TIMEOUT_S", 0.4)
        monkeypatch.setattr(connections, "GOODBYE_TIMEOUT_S", 0.2)
        with online("--silent-list", "--silent-delete") as url:
            hub, _store = await started(remote(url))
            for _ in range(2):
                await reach(hub, "failed", reason="timeout")
                await reach(hub, "connecting")

    async def test_a_session_ended_from_inside_waits_for_no_goodbye(self, started, monkeypatch):
        monkeypatch.setattr(answers, "MAX_MESSAGE_BYTES", 20_000)
        with online("--silent-delete") as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            with pytest.raises(ServerLost):
                await asyncio.wait_for(hub.call(1, "long", {"n": 30_000}), 2)
            await reach(hub, "ready")
            assert text_of(await hub.call(1, "get_item", {"id": "1"})) == "item 1"

    async def test_an_answer_larger_than_a_message_ends_the_session(self, started, monkeypatch):
        monkeypatch.setattr(answers, "MAX_MESSAGE_BYTES", 20_000)
        with online() as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            assert len(text_of(await hub.call(1, "long", {"n": 10_000}))) == 10_000
            with pytest.raises(ServerLost):
                await asyncio.wait_for(hub.call(1, "long", {"n": 30_000}), 2)
            await reach(hub, "ready")

    async def test_a_call_answered_by_a_failure_ends_at_once(self, started):
        with online() as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            with pytest.raises(ServerLost):
                await asyncio.wait_for(hub.call(1, "crash", {}), 2)
            await reach(hub, "ready")

    async def test_an_answer_that_is_no_message_ends_the_session(self, started):
        with online() as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            with pytest.raises(ServerLost):
                await asyncio.wait_for(hub.call(1, "nonsense", {}), 2)
            await reach(hub, "ready")

    async def test_a_call_that_learns_late_of_a_forgotten_session_ends_no_other(self, started):
        with online("--forget-sessions") as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            connection = hub._connections[1]
            forgotten = connection._open
            await hub.call(1, "get_item", {"id": "1"})
            reopened = connection._open
            assert reopened is not forgotten
            await connection._reopen(forgotten)
            await asyncio.sleep(0.05)
            assert connection._usable is reopened

    async def test_two_calls_on_a_forgotten_session_are_both_made(self, started, tmp_path):
        calls = tmp_path / "calls"
        with online("--forget-sessions", "--calls", str(calls)) as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            both = [hub.call(1, "create_item", {"name": name}) for name in "ab"]
            assert [text_of(r) for r in await asyncio.gather(*both)] == ["created a", "created b"]
        assert len(journal(calls)) == 2

    async def test_a_key_is_sent_and_a_wrong_one_waits_for_the_user(self, started):
        with online("--key", "good") as url:
            hub, _store = await started(remote(url, key="good"), remote(url, 2, key="bad"))
            await reach(hub, "ready", 1)
            assert text_of(await hub.call(1, "get_item", {"id": "1"})) == "item 1"
            await reach(hub, "key_refused", 2)

    async def test_an_address_that_is_no_mcp_server(self, started):
        with online() as url:
            hub, _store = await started(remote(url.replace("/mcp", "/other")))
            await reach(hub, "failed", reason="not_mcp")

    async def test_a_forgotten_session_is_opened_again_and_the_call_made_once(
        self, started, tmp_path
    ):
        calls = tmp_path / "calls"
        with online("--forget-sessions", "--calls", str(calls)) as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            assert text_of(await hub.call(1, "create_item", {"name": "a"})) == "created a"
        assert len(journal(calls)) == 1

    async def test_no_secret_in_a_log_or_a_repr(self, started, caplog):
        with online("--key", "good") as url:
            config = remote(url, key="hunter22", query="token=hunter33")
            hub, _store = await started(config)
            await reach(hub, "key_refused")
        assert "hunter" not in repr(config)
        assert "hunter" not in caplog.text


async def test_a_compressed_answer_is_refused():
    import httpx

    asked = []

    def answer(request):
        asked.append(request.headers["Accept-Encoding"])
        packed = gzip.compress(b"{}")
        return httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=packed)

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        answers.bound_answers(client, lambda: None)
        with pytest.raises(httpx.DecodingError):
            await client.get("https://mcp.example/mcp")
    assert asked == ["identity"]


def _browse(address: str) -> str:
    """The user's browser: follow the authorization server back to Erudi."""
    with urllib.request.urlopen(address, timeout=5) as page:
        return page.read().decode("utf-8")


class TestSignIn:
    async def test_from_the_401_to_a_token_that_survives_a_restart(self, started, memory_keyring):
        with online("--oauth") as url:
            config = remote(url, language="fr")
            hub, _store = await started(config)
            # The background never registers nor opens anything by itself.
            await reach(hub, "sign_in")
            address = await hub.sign_in(1)
            assert address.startswith(url.replace("/mcp", "/authorize?"))
            assert "Connexion réussie" in await asyncio.to_thread(_browse, address)
            await reach(hub, "ready")
            assert text_of(await hub.call(1, "get_item", {"id": "1"})) == "item 1"
            assert "at-" in await secret_store.get(oauth_secret(1))
            await hub.stop()
            again, _store = await started(config)
            await reach(again, "ready")

    async def test_an_expired_token_is_refreshed_after_a_restart(self, started):
        with online("--oauth", "--token-seconds", "1") as url:
            hub, _store = await started(remote(url))
            await reach(hub, "sign_in")
            await asyncio.to_thread(_browse, await hub.sign_in(1))
            await reach(hub, "ready")
            await hub.stop()
            before = json.loads(await secret_store.get(oauth_secret(1)))["tokens"]
            await asyncio.sleep(1.1)
            again, _store = await started(remote(url))
            await reach(again, "ready")
            after = json.loads(await secret_store.get(oauth_secret(1)))["tokens"]
            assert after["access_token"] != before["access_token"]

    async def test_a_token_the_server_no_longer_takes_asks_the_user(self, started):
        with online("--oauth") as url:
            stale = {
                "address": url,
                "tokens": {"access_token": "at-gone", "refresh_token": "rt-gone"},
                "expires_at": time.time() + 3000,
                "client": {"client_id": "c", "redirect_uris": ["http://127.0.0.1/callback"]},
                "server": {
                    "issuer": url.replace("/mcp", ""),
                    "authorization_endpoint": url.replace("/mcp", "/authorize"),
                    "token_endpoint": url.replace("/mcp", "/grant"),
                },
            }
            await secret_store.set(oauth_secret(1), json.dumps(stale))
            hub, _store = await started(remote(url))
            await reach(hub, "sign_in")

    @pytest.fixture
    async def signed_in(self, started):
        with online("--oauth") as url:
            hub, _store = await started(remote(url))
            await reach(hub, "sign_in")
            page = await hub.sign_in(1)
            await asyncio.to_thread(_browse, page)
            await reach(hub, "ready")

            async def revoke(how=""):
                asked = urllib.request.Request(url.replace("/mcp", f"/revoke{how}"), b"")
                await asyncio.to_thread(urllib.request.urlopen, asked)

            yield hub, revoke, page

    async def test_a_token_revoked_after_the_sign_in_is_refreshed(self, signed_in):
        hub, revoke, page = signed_in
        await revoke()
        many = [hub.call(1, "get_item", {"id": str(i)}) for i in range(5)]
        answers = await asyncio.wait_for(asyncio.gather(*many), 5)
        assert [text_of(answer) for answer in answers] == [f"item {i}" for i in range(5)]
        back = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(page).query))["redirect_uri"]
        with pytest.raises(OSError):  # Nothing listens for a browser any more.
            await asyncio.to_thread(urllib.request.urlopen, back)

    async def test_a_slow_call_holds_no_other(self, signed_in):
        hub, _revoke, _page = signed_in
        slow = asyncio.create_task(hub.call(1, "slow", {"s": 2}))
        await asyncio.sleep(0.2)
        assert text_of(await asyncio.wait_for(hub.call(1, "get_item", {"id": "1"}), 1)) == "item 1"
        assert text_of(await slow) == "done"

    async def test_an_authorization_server_that_is_down_asks_the_user_nothing(self, signed_in):
        hub, revoke, _page = signed_in
        await revoke("?refresh=503")
        with pytest.raises(ServerLost):
            await asyncio.wait_for(hub.call(1, "get_item", {"id": "1"}), 5)
        await reach(hub, "failed", reason="server_error")
        await revoke()
        await reach(hub, "ready")

    async def test_a_second_sign_in_replaces_the_first(self, started):
        with online("--oauth") as url:
            hub, _store = await started(remote(url))
            await reach(hub, "sign_in")
            first = await hub.sign_in(1)
            second = await hub.sign_in(1)
            with pytest.raises(OSError):
                await asyncio.to_thread(_browse, first)
            await asyncio.to_thread(_browse, second)
            await reach(hub, "ready")

    async def test_a_server_without_a_sign_in_lets_erudi_in(self, started):
        with online() as url:
            hub, _store = await started(remote(url))
            await reach(hub, "ready")
            assert await hub.sign_in(1) is None
            await reach(hub, "ready")

    async def test_a_sign_in_nobody_can_finish_any_more_says_so(self, started):
        with online("--oauth") as url:
            hub, store = await started(remote(url))
            await reach(hub, "sign_in")
            waiting = asyncio.create_task(hub.sign_in(1))
            await asyncio.sleep(0)
            store.on.clear()
            await hub.apply(1)
            with pytest.raises(SignInNotStarted):
                await asyncio.wait_for(waiting, 5)

    async def test_a_server_that_cannot_be_reached_gives_no_address(self, started):
        hub, _store = await started(remote("http://127.0.0.1:9/mcp"))
        await reach(hub, "failed")
        with pytest.raises(SignInNotStarted) as raised:
            await hub.sign_in(1)
        assert raised.value.status.reason == "unreachable"


class TestSavedTokens:
    ADDRESS = "https://mcp.example/mcp"

    async def _saved(self, *tokens: dict) -> oauth.SavedSignIn:
        saved = oauth.SavedSignIn(oauth_secret(1), self.ADDRESS)
        oauth.ServerSignIn(self.ADDRESS, saved, None)
        for given in tokens:
            await saved.set_tokens(oauth.OAuthToken(token_type="Bearer", **given))
        return saved

    async def test_a_refresh_token_that_is_not_repeated_is_kept(self):
        saved = await self._saved(
            {"access_token": "one", "refresh_token": "again"}, {"access_token": "two"}
        )
        assert saved.provider.context.current_tokens.refresh_token == "again"
        stored = json.loads(await secret_store.get(oauth_secret(1)))["tokens"]
        assert (stored["access_token"], stored["refresh_token"]) == ("two", "again")

    async def test_they_go_to_no_other_address(self):
        await self._saved({"access_token": "one"})
        for address, found in ((self.ADDRESS, True), ("https://other.example/mcp", False)):
            saved = oauth.SavedSignIn(oauth_secret(1), address)
            await saved.load()
            assert (await saved.get_tokens() is not None) is found


class TestTheListener:
    async def _get(self, base: str, path: str) -> int:
        def get() -> int:
            try:
                with urllib.request.urlopen(base + path, timeout=5) as page:
                    return page.status
            except urllib.error.HTTPError as exc:
                return exc.code

        return await asyncio.to_thread(get)

    async def test_only_the_expected_state_is_an_answer(self):
        async with oauth.SignIn("en") as sign_in:
            base = sign_in.redirect_uri.removesuffix("/callback")
            assert await self._get(base, "/callback?code=x&state=s") == 400
            await sign_in.open_browser("https://auth.example/go?state=s")
            assert await self._get(base, "/callback?code=x&state=other") == 400
            assert await self._get(base, "/elsewhere?code=x&state=s") == 404
            assert await self._get(base, "/callback?code=x&state=s") == 200
            assert await sign_in.answer() == ("x", "s")
            assert await self._get(base, "/callback?code=y&state=s") == 400

    async def test_a_refusal_is_told(self):
        async with oauth.SignIn("en") as sign_in:
            await sign_in.open_browser("https://auth.example/go?state=s")
            base = sign_in.redirect_uri.removesuffix("/callback")
            assert await self._get(base, "/callback?error=access_denied&state=s") == 200
            with pytest.raises(oauth.SignInRefused):
                await sign_in.answer()

    @pytest.mark.parametrize("address", ["javascript:alert(1)", "file:///etc/passwd"])
    async def test_only_a_web_page_is_opened(self, address):
        async with oauth.SignIn("en") as sign_in:
            with pytest.raises(oauth.UnsafeAddress):
                await sign_in.open_browser(address)


@pytest.mark.parametrize(
    ("server", "asked", "refused"),
    [
        ("https://mcp.example/mcp", "http://192.168.1.1/register", True),
        ("https://mcp.example/mcp", "http://127.0.0.1:11434/api", True),
        ("https://mcp.example/mcp", "http://mcp.example/token", True),
        ("https://mcp.example/mcp", "https://auth.example/token", False),
        ("http://127.0.0.1:8000/mcp", "http://127.0.0.1:8000/token", False),
        ("http://127.0.0.1:8000/mcp", "http://127.0.0.1:9000/token", True),
    ],
)
def test_where_a_sign_in_may_send_its_requests(server, asked, refused):
    import httpx

    provider = oauth.ServerSignIn(server, oauth.SavedSignIn("mcp/1/oauth", server), None)
    if refused:
        with pytest.raises(oauth.UnsafeAddress):
            provider._refuse_unsafe(httpx.URL(asked))
    else:
        provider._refuse_unsafe(httpx.URL(asked))
