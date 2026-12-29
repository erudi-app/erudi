"""The local API refuses every request without the launch's session token (#89).

The harness reads it in the app window over CDP (the packaged app mints it and
takes none from outside) and presents it on every call; a 401 means the app was
relaunched with a new token, read once more before one retry.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from erudi_eval import api as api_mod
from erudi_eval.api import ErudiApi, SessionTokenCache
from erudi_eval.runner import Run as Runner, Skip


class _Response:
    def __init__(self, status: int, body: bytes = b"{}"):
        self.status = status
        self._body = io.BytesIO(body)

    def read(self, *a):
        return self._body.read(*a)

    def readline(self):
        return self._body.readline()

    def getheader(self, name):
        return None


class _Server:
    """Answers like the backend: 200 with the right token, 401 otherwise."""

    def __init__(self, token: str):
        self.token = token
        self.seen: list[dict[str, str]] = []

    def connection(self, host, port, timeout=None):
        server = self

        class _Conn:
            def request(self, method, path, body=None, headers=None):
                server.seen.append(dict(headers or {}))
                self.headers = headers or {}

            def getresponse(self):
                ok = self.headers.get("X-Erudi-Session") == server.token
                return _Response(200 if ok else 401, b'{"t":"done"}\n' if ok else b"{}")

            def close(self):
                pass

        return _Conn()


@pytest.fixture
def server(monkeypatch):
    srv = _Server("a" * 43)
    monkeypatch.setattr(api_mod.http.client, "HTTPConnection", srv.connection)
    return srv


def test_every_call_carries_the_token(server):
    api = ErudiApi(session_token=lambda refresh=False: "a" * 43)
    assert api.get("/llms/").status == 200
    assert server.seen[0]["X-Erudi-Session"] == "a" * 43


def test_a_refusal_reads_the_token_again_and_retries_once(server):
    reads = []

    def source(refresh=False):
        reads.append(refresh)
        return "stale" * 9 if not refresh else "a" * 43

    api = ErudiApi(session_token=source)
    assert api.get("/llms/").status == 200
    assert reads == [False, True]
    assert len(server.seen) == 2


def test_a_stream_reads_the_token_again_too(server):
    calls = iter(["stale" * 9, "a" * 43])
    api = ErudiApi(session_token=lambda refresh=False: next(calls))
    lines = [line for _, line in api.stream_lines("/conversations/1/query", {"q": 1})]
    assert json.loads(lines[-1]) == {"t": "done"}


def test_without_a_token_the_call_is_refused_once(server):
    api = ErudiApi()
    assert api.get("/llms/").status == 401
    assert "X-Erudi-Session" not in server.seen[0]
    assert len(server.seen) == 1


def test_a_refusal_is_still_an_answer(server):
    # The status command's "answering": the app runs, whatever the token.
    assert ErudiApi().answers() is True


def test_health_needs_the_token(server):
    assert ErudiApi().health_ok() is False
    assert ErudiApi(session_token=lambda refresh=False: "a" * 43).health_ok() is True


def test_answers_never_asks_for_the_token(server):
    # Whether the app runs says nothing of the window: no CDP read for it.
    asked = []
    api = ErudiApi(session_token=lambda refresh=False: asked.append(refresh) or "a" * 43)
    assert api.answers() is True
    assert asked == []
    assert "X-Erudi-Session" not in server.seen[0]


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_the_token_is_read_once_the_window_answers_then_kept():
    clock, reads = _Clock(), []
    answers = iter([None, None, "a" * 43, "b" * 43])

    def read():
        reads.append(clock.now)
        return next(answers)

    cache = SessionTokenCache(read, retry_s=2.0, clock=clock)
    assert cache() is None  # no window yet
    for _ in range(20):  # a 0.1 s poll for 1.9 s: no second CDP read
        clock.now += 0.1
        assert cache() is None
    assert reads == [100.0]
    clock.now = 102.5
    assert cache() is None
    clock.now = 105.0
    assert cache() == "a" * 43
    clock.now = 500.0
    assert cache() == "a" * 43  # kept: no read until a 401
    assert len(reads) == 3
    assert cache(refresh=True) == "b" * 43  # after a 401
    assert len(reads) == 4


def test_a_refresh_is_bounded_too():
    clock = _Clock()
    reads = []
    cache = SessionTokenCache(lambda: reads.append(1) or "a" * 43, retry_s=2.0, clock=clock)
    cache()
    clock.now += 0.5
    assert cache(refresh=True) == "a" * 43
    assert len(reads) == 1  # a 401 right after a read does not read again at once


def _runner(answers: bool, token: str | None):
    calls = []
    return SimpleNamespace(
        cfg=SimpleNamespace(api_port=27182, cdp_port=9222),
        api=SimpleNamespace(answers=lambda: answers, health_ok=lambda: token is not None),
        session_token=lambda refresh=False: token,
        prepare_app=lambda: calls.append("prepared"),
        calls=calls,
    )


def test_an_app_that_does_not_answer_is_said_so():
    with pytest.raises(Skip, match="not answering on 127.0.0.1:27182"):
        Runner.require_app(_runner(answers=False, token=None))


def test_an_app_without_a_debugging_port_is_named_as_such():
    # It answers (401), but its session token is read in the window over CDP.
    with pytest.raises(Skip) as caught:
        Runner.require_app(_runner(answers=True, token=None))
    message = str(caught.value)
    assert "answers" in message and "--remote-debugging-port=9222" in message
    assert "not answering" not in message


def test_an_app_with_its_token_is_prepared():
    run = _runner(answers=True, token="a" * 43)
    Runner.require_app(run)
    assert run.calls == ["prepared"]
