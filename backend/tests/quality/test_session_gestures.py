"""The live session's gestures, over HTTP: what each one asks of the backend
(take back, queue, title, the loaded model, the engine, the log, ingestion),
the sentinel's own server at temperature 0, and the model the engine is told
about (a capability counts only when the app granted it to the row)."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from tests.quality.engine import SessionError
from tests.quality.session.api import (
    BackendApi,
    LiveSession,
    sentinel_argv,
    sentinel_request,
)
from tests.quality.session.state import SessionState
from tests._helpers import LoopbackThreadingHTTPServer

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class Backend:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.requests = []
        self.embedding = {"available": True, "downloading": False, "error": None}
        self.kb_polls = 2
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _body(self):
                length = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(length)) if length else None

            def _send(self, status, body, *, text=None):
                data = text.encode() if text is not None else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                backend.requests.append(("GET", self.path, None))
                if self.path == "/erudi/diagnostics/":
                    return self._send(
                        200,
                        {
                            "environment": {
                                "platform": "Linux",
                                "engine": "CPU_Engine",
                                "db": "ok",
                                "backend_log_path": str(backend.log_path),
                            },
                            "recent_errors": [],
                        },
                    )
                if self.path == "/erudi/llms/loaded":
                    return self._send(200, {"llm_id": 5, "name": "m"})
                if self.path == "/erudi/llms/5":
                    return self._send(200, {"id": 5, "supports_vision": False})
                if self.path == "/erudi/conversations/8/context":
                    return self._send(200, {"window": {"allocated": 4096, "model_loaded": True}})
                if self.path == "/erudi/conversations/8":
                    return self._send(200, {"id": 8, "name": "Capital of France"})
                if self.path == "/erudi/conversations/8/queue":
                    return self._send(200, [{"queue_id": "q1", "question": "Next?"}])
                if self.path == "/erudi/knowledge_base/embedding-model/status":
                    return self._send(200, backend.embedding)
                if self.path == "/erudi/knowledge_base/31/status":
                    if backend.kb_polls:
                        backend.kb_polls -= 1
                        return self._send(200, {"status": "indexing"})
                    return self._send(
                        200, {"status": "completed", "failed_files": [], "files_by_reason": {}}
                    )
                return self._send(404, {"detail": "no"})

            def do_POST(self):
                body = self._body()
                backend.requests.append(("POST", self.path, body))
                if self.path.startswith("/erudi/conversations/8/turns/"):
                    return self._send(200, {"removed": True, "title_reset": False})
                if self.path == "/erudi/conversations/8/queue":
                    return self._send(201, {"queue_id": body["queue_id"], "position": 0})
                if self.path == "/erudi/conversations/8/compact":
                    return self._send(200, {"summarized": 3, "reason": "manual"})
                if self.path == "/erudi/conversations/9/compact":
                    failed = {"type": "COMPACTION_FAILED", "message": "nothing was changed"}
                    return self._send(503, {"success": False, "error": failed})
                if self.path == "/erudi/conversations/8/generate_title":
                    return self._send(200, None, text="Capital of France")
                if self.path == "/erudi/knowledge_base/embedding-model/download":
                    if not backend.embedding.get("error"):  # a bundled model: a no-op
                        backend.embedding = {"available": True, "downloading": False, "error": None}
                    return self._send(200, backend.embedding)
                if self.path == "/erudi/knowledge_base/create":
                    return self._send(200, {"msg": "ok", "model_id": 31})
                if self.path == "/erudi/conversations/":
                    return self._send(201, {"id": 12, "llm_id": body["llm_id"]})
                return self._send(404, {"detail": "no"})

        self._server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def live(tmp_path):
    log = tmp_path / "backend.log"
    log.write_text("[INFO] before\n", encoding="utf-8")
    backend = Backend(log)
    clock = Clock()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("# A\n", encoding="utf-8")
    session = LiveSession(
        BackendApi(backend.url), 5, clock=clock, sleep=clock.sleep, corpus_dir=corpus
    )
    yield session, backend
    backend.close()


@pytest.mark.unit
def test_take_back_queue_title_and_loaded_model(live):
    session, backend = live
    assert session.retract(8, "6f1c1d2e-8a49-4c51-9d0e-3b8f4c2a7e10")["removed"] is True
    session.enqueue(8, "q1", "Next?")
    assert session.queued(8) == [{"queue_id": "q1", "question": "Next?"}]
    assert session.generate_title(8, "What is the capital of France?") == "Capital of France"
    assert session.conversation_title(8) == "Capital of France"
    assert session.loaded_model() == {"llm_id": 5, "name": "m"}
    assert session.engine_name() == "CPU_Engine"
    posted = {path: body for method, path, body in backend.requests if method == "POST"}
    assert posted["/erudi/conversations/8/queue"] == {"queue_id": "q1", "question": "Next?"}
    assert posted["/erudi/conversations/8/generate_title"] == {
        "question": "What is the capital of France?"
    }


@pytest.mark.unit
def test_the_log_is_read_from_a_mark(live):
    session, backend = live
    mark = session.log_mark()
    with backend.log_path.open("a", encoding="utf-8") as handle:
        handle.write("[ERROR] during the step\n")
    assert session.log_since(mark) == "[ERROR] during the step\n"


@pytest.mark.unit
def test_a_log_that_was_rotated_is_read_from_its_start(live):
    session, backend = live
    mark = session.log_mark()
    backend.log_path.rename(backend.log_path.with_name("backend.log.1"))
    backend.log_path.write_text("[INFO] a new file, longer than the old one\n", encoding="utf-8")
    assert session.log_since(mark) == "[INFO] a new file, longer than the old one\n"


@pytest.mark.unit
def test_ingest_creates_an_assistant_from_the_row_and_waits_for_its_job(live):
    session, backend = live
    backend.embedding = {"available": False, "downloading": False, "error": None}
    status = session.ingest(["a.md"])
    assert status["status"] == "completed"
    posted = {path: body for method, path, body in backend.requests if method == "POST"}
    assert "/erudi/knowledge_base/embedding-model/download" in posted
    create = posted["/erudi/knowledge_base/create"]
    assert create["selectedModel"] == 5
    assert create["paths"] == [str(session.corpus_dir / "a.md")]
    assert create["modelName"].startswith("quality-")


@pytest.mark.unit
def test_an_ingest_that_never_ends_is_a_session_error(live):
    session, backend = live
    backend.kb_polls = 10**6
    with pytest.raises(SessionError, match="did not end"):
        session.ingest(["a.md"])


@pytest.mark.unit
def test_the_sentinel_request_disables_the_prompt_cache_at_temperature_zero():
    body = sentinel_request("Name the capital of France.", "erudi-sentinel", 48)
    assert body["cache_prompt"] is False
    assert body["temperature"] == 0
    assert body["stream"] is False
    assert body["max_tokens"] == 48
    assert body["messages"] == [{"role": "user", "content": "Name the capital of France."}]


@pytest.mark.unit
def test_the_sentinel_server_runs_with_the_engine_argv_of_the_wire_contract(tmp_path):
    contract = json.loads(
        (Path(__file__).resolve().parents[1] / "fixtures" / "wire_contract.json").read_text(
            encoding="utf-8"
        )
    )
    argv = sentinel_argv(["llama-server"], tmp_path / "m.gguf", 4242, "key", "erudi-sentinel")
    template = contract["spawn"]["llama-chat"]["argv"]["cpu"]
    assert len(argv) == len(template)
    for got, want in zip(argv, template):
        if not want.startswith("<"):
            assert got == want
    assert argv[argv.index("--api-key") + 1] == "key"
    assert argv[argv.index("-m") + 1] == str(tmp_path / "m.gguf")


@pytest.mark.unit
def test_the_sentinel_starts_its_server_asks_n_times_and_stops_it(tmp_path):
    model_dir = tmp_path / "w"
    model_dir.mkdir()
    (model_dir / "Llama-3.2-1B-Instruct-Q4_K_M.gguf").write_bytes(b"GGUF")
    calls = tmp_path / "calls.jsonl"
    session = LiveSession(
        BackendApi("http://127.0.0.1:9"),
        5,
        model_dir=model_dir,
        llama_server=[sys.executable, str(FIXTURES / "fake_llama_server.py"), str(calls)],
    )
    outputs = session.sentinel("Name the capital of France.", 3, 32)
    assert outputs == ["Paris."] * 3
    bodies = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
    assert len(bodies) == 3 and all(b["cache_prompt"] is False for b in bodies)
    assert session._sentinel_proc.poll() is not None, "the server is stopped after the runs"


@pytest.mark.unit
def test_a_sentinel_without_its_server_binary_is_a_session_error(tmp_path):
    session = LiveSession(
        BackendApi("http://127.0.0.1:9"),
        5,
        model_dir=tmp_path,
        llama_server=[str(tmp_path / "absent-llama-server")],
    )
    with pytest.raises(SessionError):
        session.sentinel("Q?", 3, 8)


def _state(tmp_path, capabilities, row):
    folder = tmp_path / "session"
    state = SessionState.create(folder, leg="ubuntu-cpu", backend_argv=["x"])
    weights = tmp_path / "weights"
    weights.mkdir()
    state.data["models"]["qwen3-1.7b"] = {
        "row_id": 2,
        "link": str(weights),
        "params_b": 1.7,
        "capabilities": capabilities,
        "files": {},
        "row_capabilities": row,
    }
    return state


@pytest.mark.unit
def test_a_capability_counts_only_when_the_app_granted_it(tmp_path):
    granted = {"supports_tools": True, "supports_tools_wire": True, "supports_vision": None}
    state = _state(tmp_path, ["thinking", "tools"], granted)
    assert state.model_info("qwen3-1.7b").capabilities == {"thinking", "tools"}
    pinned = {"supports_tools": None, "supports_tools_wire": None, "supports_vision": None}
    state = _state(tmp_path / "b", ["thinking", "tools"], pinned)
    assert state.model_info("qwen3-1.7b").capabilities == {"thinking"}


@pytest.mark.unit
def test_a_missing_log_is_no_log_rather_than_an_empty_one(live):
    session, backend = live
    mark = session.log_mark()
    backend.log_path.unlink()
    assert session.log_since(mark) is None


@pytest.mark.unit
def test_a_missing_embedding_model_fails_at_once_by_name(live):
    """Where the embedding model ships with the installation (Windows, Linux),
    the download is a no-op and the status names what is missing: the session
    says so at once instead of waiting for a download that never comes."""
    session, backend = live
    backend.embedding = {"available": False, "downloading": False, "error": "e5 GGUF missing"}

    with pytest.raises(SessionError, match="e5 GGUF missing"):
        session.ingest(["a.md"])
    assert not any(path == "/erudi/knowledge_base/create" for _, path, _ in backend.requests)


@pytest.mark.unit
def test_the_assistant_conversation_is_on_the_assistant_the_ingestion_built(live):
    session, backend = live
    with pytest.raises(SessionError, match="assistant"):
        session.open_assistant_conversation({})
    session.ingest(["a.md"])
    assert session.open_assistant_conversation({}) == 12
    posted = [body for method, path, body in backend.requests if path == "/erudi/conversations/"]
    assert posted[-1]["llm_id"] == 31


@pytest.mark.unit
def test_the_sentinel_server_writes_its_output_beside_the_session(tmp_path):
    model_dir = tmp_path / "w"
    model_dir.mkdir()
    (model_dir / "Llama-3.2-1B-Instruct-Q4_K_M.gguf").write_bytes(b"GGUF")
    logs = tmp_path / "logs"
    session = LiveSession(
        BackendApi("http://127.0.0.1:9"),
        5,
        model_dir=model_dir,
        log_dir=logs,
        llama_server=[
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('no such model'); sys.exit(3)",
        ],
    )
    with pytest.raises(SessionError, match="exited with code 3"):
        session.sentinel("Q?", 3, 8)
    (log,) = logs.glob("sentinel-*.log")
    assert "no such model" in log.read_text(encoding="utf-8")


@pytest.mark.unit
def test_a_log_absent_when_the_step_began_is_no_log(live):
    """No earlier ERROR may be counted: a log that did not exist at the mark is
    not read from its start, the step's log checks are not measured."""
    session, backend = live
    backend.log_path.unlink()
    mark = session.log_mark()
    backend.log_path.write_text("[ERROR] written before the step\n", encoding="utf-8")
    assert session.log_since(mark) is None


@pytest.mark.unit
def test_a_stream_that_falls_silent_aborts_the_run(monkeypatch):
    """The read timeout of a turn's stream: the backend stopped answering, and
    no later step can trust it (SessionAborted ends the run)."""
    import time as _time

    from tests.quality.engine import SessionAborted
    from tests.quality.session import api as api_module

    class Silent(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            data = b'{"t": "turn"}\n'
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()
            _time.sleep(3)

    server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Silent)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(api_module, "STREAM_TIMEOUT_S", 0.5)
    try:
        lines = BackendApi(f"http://127.0.0.1:{server.server_address[1]}").stream_lines("/q", {})
        assert next(lines) == '{"t": "turn"}'
        with pytest.raises(SessionAborted, match="no line"):
            next(lines)
    finally:
        server.shutdown()
        server.server_close()


# ---- the gestures of the capacity scenarios and the remaining contracts ----------


@pytest.mark.unit
def test_compact_context_and_the_model_row(live):
    session, backend = live
    assert session.compact(8) == {"summarized": 3, "reason": "manual"}
    assert session.context(8)["window"]["allocated"] == 4096
    assert session.model_row()["supports_vision"] is False
    assert ("POST", "/erudi/conversations/8/compact", None) in backend.requests
    refused = session.compact(9)
    assert refused == {"failed": "COMPACTION_FAILED", "message": "nothing was changed"}


@pytest.mark.unit
def test_a_corpus_document_is_read_by_name_and_never_outside_the_corpus(live):
    session, _ = live
    assert session.corpus_text("a.md") == "# A\n"
    for name in ("../a.md", "missing.md"):
        with pytest.raises(SessionError):
            session.corpus_text(name)


@pytest.mark.unit
def test_a_knowledge_base_setup_builds_its_assistant_once(live):
    """`setup.kb` names corpus documents: the first conversation builds the
    assistant (an ingestion on the session's model), every later one with the
    same documents opens on it again, with the setup's conversation settings."""
    session, backend = live
    setup = {"kb": ["a.md"], "conversation": {"web_search_enabled": True}}
    assert session.open_conversation(setup) == 12
    assert session.open_conversation(setup) == 12
    creates = [p for _, p, _ in backend.requests if p == "/erudi/knowledge_base/create"]
    assert len(creates) == 1
    opened = [b for _, p, b in backend.requests if p == "/erudi/conversations/"]
    assert opened == [{"llm_id": 31, "web_search_enabled": True}] * 2


@pytest.mark.unit
def test_a_knowledge_base_that_fails_to_build_is_a_session_error(live):
    session, backend = live
    backend.embedding = {"available": False, "downloading": False, "error": "e5 GGUF missing"}
    with pytest.raises(SessionError, match="e5 GGUF missing"):
        session.open_conversation({"kb": ["a.md"]})


@pytest.mark.unit
def test_another_provisioned_model_and_a_closed_port(live):
    import socket

    session, backend = live
    session.others = {"llama3.2-1b": 7}
    assert session.open_other_conversation(["gemma3-1b", "llama3.2-1b"], {}) == (12, 7)
    opened = [b for _, p, b in backend.requests if p == "/erudi/conversations/"]
    assert opened[-1] == {"llm_id": 7}
    with pytest.raises(SessionError, match="gemma3-1b"):
        session.open_other_conversation(["gemma3-1b"], {})
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        assert session.port_answers(port) is True
    assert session.port_answers(port) is False


@pytest.mark.unit
def test_another_model_the_infra_kept_out_is_an_infra_not_a_session_error(live):
    from tests.quality.engine import SessionInfra

    session, _ = live
    session.infra_models = {"llama3.2-1b"}
    with pytest.raises(SessionInfra, match="llama3.2-1b"):
        session.open_other_conversation(["llama3.2-1b", "llama3.2-1b-mlx"], {})


@pytest.mark.unit
def test_a_knowledge_base_is_built_once_per_backend_start_across_runs(live):
    """Each N1 test is a run with its own live session: the assistant built by
    one is reused by the next ones of the same backend start (`kb_cache`)."""
    session, backend = live
    cache = {}
    session.kb_cache = cache
    session.open_conversation({"kb": ["a.md"]})
    again = LiveSession(BackendApi(backend.url), 5, corpus_dir=session.corpus_dir, kb_cache=cache)
    again.open_conversation({"kb": ["a.md"]})
    creates = [p for _, p, _ in backend.requests if p == "/erudi/knowledge_base/create"]
    assert len(creates) == 1 and cache == {"5|a.md": 31}


@pytest.mark.unit
def test_the_run_reuses_the_knowledge_bases_of_its_backend_start(tmp_path):
    state = _state(tmp_path, ["thinking"], {})
    state.data["runs"] = [{"index": 0, "profile": "default", "state": "ready"}]
    cache = state.kb_cache()
    cache["2|a.md"] = 31
    state.save()
    reloaded = SessionState.load(state.folder)
    assert reloaded.kb_cache() == {"2|a.md": 31}
    reloaded.data["runs"].append({"index": 1, "profile": "ctx4096", "state": "ready"})
    assert reloaded.kb_cache() == {}, "a new backend start builds its own"


@pytest.mark.unit
def test_the_engine_is_told_the_matrix_capabilities_beside_the_granted_ones(tmp_path):
    """V1 holds the app's vision verdict to the matrix: the engine is told what
    the matrix declares, beside what the run may use."""
    granted = {"supports_tools": True, "supports_tools_wire": True, "supports_vision": False}
    state = _state(tmp_path, ["thinking", "tools", "vision"], granted)
    info = state.model_info("qwen3-1.7b")
    assert info.capabilities == {"thinking", "tools"}
    assert info.declared == {"thinking", "tools", "vision"}
