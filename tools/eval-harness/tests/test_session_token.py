"""The local API refuses every request without the launch's session token (#89).

The harness reads it in the app window over CDP (the packaged app mints it and
takes none from outside) and presents it on every call; a 401 means the app was
relaunched with a new token, read once more before one retry.
"""

from __future__ import annotations

import io
import json

import pytest

from erudi_eval import api as api_mod
from erudi_eval.api import ErudiApi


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
