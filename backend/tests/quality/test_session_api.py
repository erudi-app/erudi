"""The live session the engine drives: the five things it asks of a running
backend, over HTTP, with the backend's own answers mapped to what the engine
expects (a transport failure or an unexpected status is a `SessionError`,
which fails the step that asked)."""

import json
import threading
from http.server import BaseHTTPRequestHandler

import pytest

from tests.quality.engine import SessionError
from tests.quality.session.api import BackendApi, LiveSession
from tests._helpers import LoopbackThreadingHTTPServer


def _error(kind):
    """The backend's error body (src/core/exceptions.py, app_error_response)."""
    return {"success": False, "error": {"type": kind, "message": "..."}}


class _Backend:
    def __init__(self):
        self.loaded = None  # the llm_id whose child is up
        self.busy_unloads = 0  # unloads answered 409 ENGINE_BUSY before one goes through
        self.swap_to = None  # the first unload finds this model loaded instead
        self.flap = False  # every unload finds another model loaded
        self.sticky = False  # an unload answers 204, and the model is loaded again
        self.unloads = []
        self.created = []
        self.queries = []
        self.query_status = 200
        self.busy = False

        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _body(self):
                return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

            def _send(self, status, body=None, *, null=False):
                data = b"null" if null else b"" if body is None else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = self._body()
                if self.path == "/erudi/llms/loaded/unload":
                    backend.unloads.append(body)
                    if backend.busy_unloads:
                        backend.busy_unloads -= 1
                        return self._send(409, _error("ENGINE_BUSY"))
                    if backend.flap:
                        backend.loaded = body["llm_id"] + 1
                        return self._send(409, _error("LOADED_MODEL_CHANGED"))
                    if backend.swap_to is not None:
                        backend.loaded, backend.swap_to = backend.swap_to, None
                    if backend.loaded is None:
                        return self._send(204)
                    if body["llm_id"] != backend.loaded:
                        return self._send(409, _error("LOADED_MODEL_CHANGED"))
                    if not backend.sticky:
                        backend.loaded = None
                    return self._send(204)
                if self.path == "/erudi/conversations/":
                    backend.created.append(body)
                    return self._send(201, {"id": 42, "llm_id": body["llm_id"]})
                if self.path == "/erudi/conversations/42/query":
                    backend.queries.append(body)
                    if backend.query_status != 200:
                        return self._send(backend.query_status, {"detail": "refused"})
                    lines = [
                        {"t": "turn", "client_turn_id": body["client_turn_id"]},
                        {"t": "answer", "text": "Bonjour"},
                        {"t": "done"},
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for line in lines:
                        data = (json.dumps(line) + "\n").encode()
                        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    return None
                return self._send(404, {"detail": "not found"})

            def do_GET(self):
                if self.path == "/erudi/llms/loaded":
                    loaded = backend.loaded
                    if loaded is None:
                        return self._send(200, null=True)
                    return self._send(200, {"llm_id": loaded})
                if self.path == "/erudi/conversations/42/fetch_messages":
                    return self._send(200, [{"id": 1, "sender": "user", "content": "q"}])
                if self.path == "/erudi/llms/generation/status":
                    return self._send(200, {"busy": backend.busy, "holder": None, "waiting": 0})
                return self._send(404, {"detail": "not found"})

        self._server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def backend():
    fake = _Backend()
    yield fake
    fake.close()


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def _session(backend, clock=None):
    clock = clock or _Clock()
    return LiveSession(BackendApi(backend.url), llm_id=12, clock=clock, sleep=clock.sleep)


@pytest.mark.unit
def test_cold_start_with_nothing_loaded_unloads_nothing(backend):
    _session(backend).cold_start()
    assert backend.unloads == []


@pytest.mark.unit
def test_cold_start_unloads_the_model(backend):
    backend.loaded = 12
    _session(backend).cold_start()
    assert backend.unloads == [{"llm_id": 12}]
    assert backend.loaded is None


@pytest.mark.unit
def test_cold_start_unloads_another_model_left_loaded(backend):
    """The second model of a leg: the first one is still loaded, and an unload
    naming the second would be refused (409 LOADED_MODEL_CHANGED)."""
    backend.loaded = 7
    _session(backend).cold_start()
    assert backend.unloads == [{"llm_id": 7}]
    assert backend.loaded is None


@pytest.mark.unit
def test_cold_start_reads_the_loaded_model_again_when_it_changed(backend):
    backend.loaded, backend.swap_to = 7, 9
    clock = _Clock()
    _session(backend, clock).cold_start()
    assert backend.unloads == [{"llm_id": 7}, {"llm_id": 9}]
    assert backend.loaded is None
    assert 2.0 not in clock.slept  # not a busy engine: no wait


@pytest.mark.unit
def test_cold_start_retries_a_busy_engine_every_two_seconds(backend):
    backend.loaded, backend.busy_unloads = 12, 2
    clock = _Clock()
    _session(backend, clock).cold_start()
    assert len(backend.unloads) == 3
    assert clock.slept == [2.0, 2.0]
    assert backend.loaded is None


@pytest.mark.unit
def test_cold_start_gives_up_after_a_minute_of_busy(backend):
    backend.loaded, backend.busy_unloads = 12, 1000
    with pytest.raises(SessionError) as caught:
        _session(backend).cold_start()
    assert "ENGINE_BUSY" in str(caught.value)
    assert len(backend.unloads) == 31  # at 0, 2, ..., 60 s


@pytest.mark.unit
def test_cold_start_gives_up_on_a_model_that_keeps_changing(backend):
    backend.loaded, backend.flap = 7, True
    with pytest.raises(SessionError) as caught:
        _session(backend).cold_start()
    assert "LOADED_MODEL_CHANGED" in str(caught.value)


@pytest.mark.unit
def test_cold_start_gives_up_after_a_minute_of_unloads_that_do_not_hold(backend):
    """A 204 that leaves a model loaded counts against the same minute."""
    backend.loaded, backend.sticky = 12, True
    clock = _Clock()
    with pytest.raises(SessionError):
        _session(backend, clock).cold_start()
    assert 60.0 <= clock.now <= 62.0
    assert len(backend.unloads) <= 31


@pytest.mark.unit
def test_a_conversation_is_opened_on_the_model_with_the_setup_settings(backend):
    conversation = _session(backend).open_conversation(
        {"conversation": {"reasoning_effort": "none", "web_search_enabled": False}}
    )
    assert conversation == 42
    assert backend.created == [
        {"llm_id": 12, "reasoning_effort": "none", "web_search_enabled": False}
    ]


@pytest.mark.unit
def test_a_setup_key_the_session_does_not_provide_is_a_session_error(backend):
    with pytest.raises(SessionError) as caught:
        _session(backend).open_conversation({"kb": "nimbus"})
    assert "kb" in str(caught.value)


@pytest.mark.unit
def test_a_turn_streams_its_raw_lines(backend):
    payload = {"question": "Salut ?", "client_turn_id": "6f1c1d2e-8a49-4c51-9d0e-3b8f4c2a7e10"}
    lines = list(_session(backend).query(42, payload))
    assert [json.loads(line)["t"] for line in lines if line.strip()] == ["turn", "answer", "done"]
    assert backend.queries == [payload]


@pytest.mark.unit
def test_a_refused_turn_is_a_session_error(backend):
    backend.query_status = 409
    with pytest.raises(SessionError) as caught:
        list(_session(backend).query(42, {"question": "q", "client_turn_id": "x"}))
    assert "409" in str(caught.value)


@pytest.mark.unit
def test_the_rows_and_the_lock_are_read_back(backend):
    session = _session(backend)
    assert session.fetch_messages(42) == [{"id": 1, "sender": "user", "content": "q"}]
    assert session.generation_busy() is False
    backend.busy = True
    assert session.generation_busy() is True


@pytest.mark.unit
def test_a_backend_gone_is_a_session_error(backend):
    session = _session(backend)
    backend.close()
    with pytest.raises(SessionError):
        session.generation_busy()


def _header_server(seen):
    """A server that records each request's headers and answers `{}`."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(dict(self.headers))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.unit
def test_the_session_token_rides_on_every_request():
    # The backend refuses every request without it (#89).
    seen = []
    server = _header_server(seen)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        BackendApi(url, session_token="t" * 43).get_json("/erudi/health/")
        BackendApi(url).get_json("/erudi/health/")
    finally:
        server.shutdown()
        server.server_close()
    assert seen[0]["X-Erudi-Session"] == "t" * 43
    assert "X-Erudi-Session" not in seen[1]
