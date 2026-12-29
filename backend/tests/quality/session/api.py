"""The backend's HTTP API as the session uses it, and the live `Session` the
engine drives (`engine/session_api.py`).

Requests go to `127.0.0.1` without any proxy: a profile may point the
backend's own web access at a dead proxy, the runner may have one, and
neither concerns the session talking to its backend.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ..engine import Session, SessionAborted, SessionError, SessionInfra
from ..engine.checks import DURATION_FIRST_LOAD_S

QUALITY = Path(__file__).resolve().parents[1]
BACKEND = QUALITY.parents[1]
CORPUS_DIR = QUALITY / "corpus"
# The argv the llama.cpp engines spawn their child with, recorded by the wire
# contract (`docs/dev/contracts.md`): the sentinel's own server runs with it.
WIRE_CONTRACT = BACKEND / "tests" / "fixtures" / "wire_contract.json"
SENTINEL_CTX = 4096
SENTINEL_READY_S = 120.0
SENTINEL_STOP_S = 10.0
SENTINEL_REQUEST_S = 300.0
# A title is one short generation; the model may have to load first.
TITLE_TIMEOUT_S = 600.0
# Ingestion: the embedding model may have to be downloaded first (macOS, a
# fresh data root), then the job reads, chunks and embeds the corpus.
EMBEDDING_LIMIT_S = 1200.0
INGEST_LIMIT_S = 900.0
INGEST_POLL_S = 2.0
# A manual compaction writes a summary with the model, which may load first.
COMPACT_TIMEOUT_S = 600.0
PORT_PROBE_S = 1.0

# A busy engine refuses the unload (409) while it holds the generation lock:
# the session asks again every 2 s, for a minute.
UNLOAD_RETRY_S = 2.0
UNLOAD_LIMIT_S = 60.0
# Another model loaded between the read and the unload: read again, a few times.
MAX_MODEL_CHANGES = 5
# The read timeout of a turn's stream: twice S5's ceiling for the turn that
# loads the model (the backend streams no keep-alive while it loads). S5 judges
# durations; a stream silent this long is a backend no later step can trust,
# and the run is aborted (SessionAborted).
STREAM_TIMEOUT_S = 2 * DURATION_FIRST_LOAD_S


class ApiError(SessionError):
    """The backend answered with a status the session did not expect."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def _error_kind(payload: bytes) -> str:
    """The `error.type` of the backend's error body (`app_error_response`)."""
    try:
        return str(json.loads(payload)["error"]["type"])
    except (ValueError, KeyError, TypeError):
        return "unknown"


# The header the backend's session token rides in (src/core/session_token.py).
SESSION_HEADER = "X-Erudi-Session"


class BackendApi:
    """A client of one HTTP server: the backend, with the session's token
    (the backend refuses every request without it, #89), or the sentinel's
    llama-server, without one."""

    def __init__(self, base_url: str, timeout: float = 30.0, session_token: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session_token = session_token
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _open(self, method: str, path: str, body: Any, timeout: float):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base_url + path, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if self.session_token:
            # add_header: kept on the redirect the trailing-slash routes answer.
            request.add_header(SESSION_HEADER, self.session_token)
        try:
            return self._opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            return exc  # an answer with a status, read by the caller
        except (urllib.error.URLError, OSError) as exc:
            raise SessionError(f"{method} {path}: backend unreachable: {exc}") from exc

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        expect: tuple[int, ...] = (200,),
        timeout: float | None = None,
    ) -> tuple[int, bytes]:
        response = self._open(method, path, body, timeout or self.timeout)
        try:
            payload = response.read()
        except OSError as exc:
            raise SessionError(f"{method} {path}: connection lost: {exc}") from exc
        finally:
            response.close()
        status = response.status if hasattr(response, "status") else response.code
        if status not in expect:
            excerpt = payload[:300].decode("utf-8", "replace")
            raise ApiError(f"{method} {path}: HTTP {status}: {excerpt}", status)
        return status, payload

    def _json(self, method, path, body=None, expect=(200,), timeout=None) -> Any:
        _, payload = self.request(method, path, body, expect, timeout)
        try:
            return json.loads(payload)
        except ValueError as exc:
            raise SessionError(f"{method} {path}: not JSON: {payload[:200]!r}") from exc

    def get_json(self, path: str) -> Any:
        return self._json("GET", path)

    def put_json(self, path: str, body: Any) -> Any:
        return self._json("PUT", path, body)

    def post_json(
        self,
        path: str,
        body: Any,
        expect: tuple[int, ...] = (200, 201),
        timeout: float | None = None,
    ) -> Any:
        return self._json("POST", path, body, expect, timeout)

    def post_text(self, path: str, body: Any, timeout: float) -> str:
        """POST `body` and return the whole text answer (a plain-text stream)."""
        response = self._open("POST", path, body, timeout)
        try:
            status = response.status if hasattr(response, "status") else response.code
            payload = response.read()
        except OSError as exc:
            raise SessionError(f"POST {path}: connection lost: {exc}") from exc
        finally:
            response.close()
        if status != 200:
            raise ApiError(f"POST {path}: HTTP {status}: {payload[:300]!r}", status)
        return payload.decode("utf-8", "replace")

    def stream_lines(self, path: str, body: Any) -> Iterator[str]:
        """POST `body` and yield the response's lines as they arrive. A stream
        silent past STREAM_TIMEOUT_S aborts the run (SessionAborted)."""
        silent = f"no line from the backend for {STREAM_TIMEOUT_S:g} s on POST {path}"
        try:
            response = self._open("POST", path, body, STREAM_TIMEOUT_S)
        except SessionError as exc:
            if _timed_out(exc.__cause__):
                raise SessionAborted(silent) from exc
            raise
        try:
            status = response.status if hasattr(response, "status") else response.code
            if status != 200:
                excerpt = response.read()[:300].decode("utf-8", "replace")
                raise ApiError(f"POST {path}: HTTP {status}: {excerpt}", status)
            try:
                for raw in response:
                    yield raw.decode("utf-8", "replace").rstrip("\r\n")
            except OSError as exc:
                if _timed_out(exc):
                    raise SessionAborted(silent) from exc
                raise SessionError(f"POST {path}: stream cut: {exc}") from exc
        finally:
            response.close()


def _timed_out(exc: BaseException | None) -> bool:
    """Whether a transport error is a read timeout (urllib wraps it, or not)."""
    reason = getattr(exc, "reason", None)
    return isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError)


def default_llama_server() -> list[str]:
    """The sentinel's server command: `ERUDI_QUALITY_LLAMA_SERVER`, else the
    CPU build of a source checkout."""
    # The CPU build the source backend runs, unless the variable names another
    # (a frozen backend's, extracted from a draft).
    named = os.environ.get("ERUDI_QUALITY_LLAMA_SERVER")
    if named:
        return [named]
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    return [str(BACKEND / "artifacts" / "llama-cpp" / "cpu" / "bin" / exe)]


def sentinel_argv(
    program: list[str], model: Path, port: int, api_key: str, alias: str
) -> list[str]:
    """The CPU engine's spawn argv (the wire contract's `cpu` template), filled in."""
    contract = json.loads(WIRE_CONTRACT.read_text(encoding="utf-8"))
    template = contract["spawn"]["llama-chat"]["argv"]["cpu"]
    values = {
        "<model>": str(model),
        "<port>": str(port),
        "<alias>": alias,
        "<ctx>": str(SENTINEL_CTX),
        "<api-key>": api_key,
    }
    argv = []
    for item in template:
        if item == "<llama-server>":
            argv.extend(program)
        else:
            argv.append(values.get(item, item))
    return argv


def sentinel_request(prompt: str, alias: str, max_tokens: int) -> dict[str, Any]:
    """One sentinel request: temperature 0 and NO prompt cache, so each run
    computes the whole prompt again and the runs are comparable (a cached
    prefix changes the arithmetic, and the tokens, of the next run)."""
    return {
        "model": alias,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "stream": False,
    }


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class LiveSession(Session):
    """The engine's session on a running backend, for one provisioned model row.

    `model_dir` holds the model's files (the sentinel's server loads its GGUF);
    `llama_server` is the sentinel's server command; `corpus_dir` the documents
    an ingestion step names; `log_dir` where the sentinel's server writes its
    output (the session folder); `others` the row ids of the other models the
    session provisioned, by key (a switch to another model's weights, M2).

    A scenario's `setup` holds `conversation` (the settings a new conversation
    is created with) and `kb` (corpus documents: the conversation opens on a
    knowledge-base assistant of the model built from them, once per backend
    start and set of documents: `kb_cache`, which the runs of a start share)."""

    SETUP_KEYS = frozenset({"conversation", "kb"})

    def __init__(
        self,
        api: BackendApi,
        llm_id: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        model_dir: Path | None = None,
        llama_server: list[str] | None = None,
        corpus_dir: Path = CORPUS_DIR,
        log_dir: Path | None = None,
        others: dict[str, int] | None = None,
        infra_models: set[str] | None = None,
        kb_cache: dict[str, int] | None = None,
    ):
        self.api = api
        self.others = dict(others or {})
        self.infra_models = set(infra_models or ())
        # The knowledge bases built on this backend start, by "<model row>|<documents>":
        # shared by the runs (one per N1 test) of that start (`SessionState.kb_cache`).
        self.kb_cache = {} if kb_cache is None else kb_cache
        self.llm_id = llm_id
        self.clock = clock
        self.sleep = sleep
        self.model_dir = model_dir
        self.llama_server = llama_server or default_llama_server()
        self.corpus_dir = Path(corpus_dir)
        self._log_path: Path | None = None
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.assistant_id: int | None = None
        self._sentinel_proc: subprocess.Popen | None = None

    def cold_start(self) -> None:
        """Bring the backend to no model child running, so the scenario's
        first turn loads a cold one.

        The unload names the model actually loaded (`GET /erudi/llms/loaded`),
        which may be another one: the previous model of the leg. The backend
        refuses an unload naming a model that is not the loaded one (409
        `LOADED_MODEL_CHANGED`): the loaded model is read again. A busy engine
        (409 `ENGINE_BUSY`, or a lock held with nothing loaded yet, a load in
        progress), or a model loaded again right after its unload, is asked again
        every 2 s; one minute bounds the whole loop.
        """
        started = self.clock()
        changes = 0
        just_unloaded = False
        kind = "none"
        while True:
            # One minute for the whole loop, a 204 that did not hold included.
            if self.clock() - started > UNLOAD_LIMIT_S:
                raise SessionError(f"no cold start after {UNLOAD_LIMIT_S:g} s (last: {kind})")
            loaded = self.api.get_json("/erudi/llms/loaded")
            if loaded is None:
                if not self.generation_busy():
                    return
                kind = "busy with no model loaded (a load in progress)"
            elif just_unloaded:
                # Unloaded (204), and a model is loaded again: wait like a busy engine.
                kind = "a model loaded again right after its unload"
                just_unloaded = False
            else:
                status, payload = self.api.request(
                    "POST",
                    "/erudi/llms/loaded/unload",
                    {"llm_id": loaded["llm_id"]},
                    expect=(204, 409),
                )
                if status == 204:
                    just_unloaded = True
                    continue  # read again: nothing must be loaded now
                kind = _error_kind(payload)
                if kind == "LOADED_MODEL_CHANGED":
                    changes += 1
                    if changes >= MAX_MODEL_CHANGES:
                        raise SessionError(
                            f"the loaded model kept changing under the unload "
                            f"(HTTP 409 LOADED_MODEL_CHANGED, {changes} times)"
                        )
                    continue
            if self.clock() - started >= UNLOAD_LIMIT_S:
                raise SessionError(
                    f"the engine was still busy (HTTP 409 {kind}) after {UNLOAD_LIMIT_S:g} s"
                )
            self.sleep(UNLOAD_RETRY_S)

    def open_conversation(self, setup: dict[str, Any]) -> Any:
        unknown = sorted(set(setup) - self.SETUP_KEYS)
        if unknown:
            raise SessionError(f"setup keys {unknown} are not provided by the session")
        settings = setup.get("conversation", {})
        if not isinstance(settings, dict):
            raise SessionError("setup.conversation must be an object")
        llm_id = self.llm_id
        if "kb" in setup:
            documents = setup["kb"]
            if not isinstance(documents, list) or not documents:
                raise SessionError("setup.kb must list corpus documents")
            llm_id = self._kb_assistant(list(documents))
        created = self.api.post_json(
            "/erudi/conversations/", {"llm_id": llm_id, **settings}, expect=(201,)
        )
        return created["id"]

    def _kb_assistant(self, documents: list[str]) -> int:
        """The knowledge-base assistant of the model built from `documents`:
        built by the first conversation of the backend start that names them,
        reused after."""
        key = "|".join([str(self.llm_id), *documents])
        if key not in self.kb_cache:
            status = self.ingest(documents)
            if status.get("status") != "completed" or status.get("failed_files"):
                raise SessionError(f"the knowledge base of {documents} failed: {status}")
            self.kb_cache[key] = self.assistant_id
        return self.kb_cache[key]

    def query(self, conversation: Any, payload: dict[str, Any]) -> Iterator[str]:
        return self.api.stream_lines(f"/erudi/conversations/{conversation}/query", payload)

    def fetch_messages(self, conversation: Any) -> list[dict[str, Any]]:
        rows = self.api.get_json(f"/erudi/conversations/{conversation}/fetch_messages")
        if isinstance(rows, dict) and isinstance(rows.get("messages"), list):
            return rows["messages"]
        return rows

    def generation_busy(self) -> bool:
        return bool(self.api.get_json("/erudi/llms/generation/status").get("busy"))

    # ---- the gestures ----------------------------------------------------------

    def _log_file(self) -> Path:
        if self._log_path is None:
            environment = self.api.get_json("/erudi/diagnostics/").get("environment") or {}
            self._log_path = Path(environment["backend_log_path"])
        return self._log_path

    def _log_identity(self) -> tuple[int, int] | None:
        """The log file's identity and size, from one call (`Path.stat`) both
        for the mark and the read: a rotation (the file renamed aside, a new
        one begun) is then read from the new file's start."""
        try:
            stat = self._log_file().stat()
        except FileNotFoundError:
            return None
        return (stat.st_ino, stat.st_size)

    def log_mark(self) -> tuple[int, int] | None:
        return self._log_identity()

    def log_since(self, mark: Any) -> str | None:
        """What the log gained since `mark`; None when there is no log to
        read, which leaves the checks that read it `not_measured`."""
        now = self._log_identity()
        if now is None or mark is None:
            # No log now, or none when the step began: what a log begun since
            # holds may predate the step, so nothing is read.
            return None
        same = mark[0] == now[0] and mark[1] <= now[1]
        try:
            with self._log_file().open("rb") as handle:
                handle.seek(mark[1] if same else 0)
                # The backend log is written in text mode: CRLF on Windows.
                # The checks read lines, the same on every OS.
                return handle.read().decode("utf-8", "replace").replace("\r\n", "\n")
        except FileNotFoundError:
            return None

    def retract(self, conversation: Any, client_turn_id: str) -> dict[str, Any]:
        path = f"/erudi/conversations/{conversation}/turns/{client_turn_id}/retract"
        return self.api.post_json(path, None, expect=(200,))

    def enqueue(self, conversation: Any, queue_id: str, question: str) -> None:
        self.api.post_json(
            f"/erudi/conversations/{conversation}/queue",
            {"queue_id": queue_id, "question": question},
            expect=(201,),
        )

    def queued(self, conversation: Any) -> list[dict[str, Any]]:
        return self.api.get_json(f"/erudi/conversations/{conversation}/queue")

    def generate_title(self, conversation: Any, question: str) -> str:
        path = f"/erudi/conversations/{conversation}/generate_title"
        return self.api.post_text(path, {"question": question}, timeout=TITLE_TIMEOUT_S)

    def conversation_title(self, conversation: Any) -> str:
        return self.api.get_json(f"/erudi/conversations/{conversation}").get("name")

    def loaded_model(self) -> dict[str, Any] | None:
        return self.api.get_json("/erudi/llms/loaded")

    def engine_name(self) -> str | None:
        return (self.api.get_json("/erudi/diagnostics/").get("environment") or {}).get("engine")

    def _poll(self, path: str, done: Callable[[dict], bool], limit: float, what: str) -> dict:
        started = self.clock()
        while True:
            answer = self.api.get_json(path)
            if done(answer):
                return answer
            if self.clock() - started >= limit:
                raise SessionError(f"{what} did not end within {limit:g} s (last: {answer})")
            self.sleep(INGEST_POLL_S)

    def ingest(self, documents: list[str]) -> dict[str, Any]:
        """A knowledge-base assistant of the session's model, built from the
        corpus documents; the job's final status. The embedding model is
        fetched first when the data root has none (macOS), as the app does."""
        status_path = "/erudi/knowledge_base/embedding-model/status"
        status = self.api.get_json(status_path)
        if not status.get("available"):
            if not status.get("downloading"):
                # A no-op where the model ships with the installation (the e5
                # GGUF of Windows and Linux): the answer then names what is missing.
                status = self.api.post_json("/erudi/knowledge_base/embedding-model/download", None)
            if not status.get("available") and not status.get("error"):
                status = self._poll(
                    status_path,
                    lambda s: bool(s.get("available")) or bool(s.get("error")),
                    EMBEDDING_LIMIT_S,
                    "the embedding model's download",
                )
            if not status.get("available"):
                raise SessionError(f"no embedding model: {status.get('error')}")
        created = self.api.post_json(
            "/erudi/knowledge_base/create",
            {
                "paths": [str(self.corpus_dir / name) for name in documents],
                "selectedModel": self.llm_id,
                "modelName": f"quality-{uuid.uuid4().hex[:8]}",
                "description": "",
            },
            expect=(200,),
        )
        self.assistant_id = created["model_id"]
        return self._poll(
            f"/erudi/knowledge_base/{created['model_id']}/status",
            lambda s: s.get("status") in ("completed", "failed"),
            INGEST_LIMIT_S,
            "the ingestion job",
        )

    def corpus_text(self, name: str) -> str:
        path = (self.corpus_dir / name).resolve()
        if self.corpus_dir.resolve() not in path.parents:
            raise SessionError(f"{name} is not a corpus document")
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(f"no corpus document {name}: {exc}") from exc

    def compact(self, conversation: Any) -> dict[str, Any]:
        """The compaction's answer; a summary the model could not write
        (503 `COMPACTION_FAILED`: nothing changed) is an answer too,
        `{"failed", "message"}`, which C4 judges."""
        status, payload = self.api.request(
            "POST",
            f"/erudi/conversations/{conversation}/compact",
            None,
            expect=(200, 503),
            timeout=COMPACT_TIMEOUT_S,
        )
        try:
            body = json.loads(payload)
        except ValueError as exc:
            raise SessionError(f"/compact answered no JSON: {payload[:200]!r}") from exc
        if status == 200:
            return body
        error = (body.get("error") or {}) if isinstance(body, dict) else {}
        if error.get("type") != "COMPACTION_FAILED":
            raise ApiError(f"POST /compact: HTTP 503: {payload[:300]!r}", status)
        return {"failed": error["type"], "message": error.get("message")}

    def context(self, conversation: Any) -> dict[str, Any]:
        return self.api.get_json(f"/erudi/conversations/{conversation}/context")

    def model_row(self) -> dict[str, Any]:
        return self.api.get_json(f"/erudi/llms/{self.llm_id}")

    def open_other_conversation(self, models: list[str], setup: dict[str, Any]) -> tuple[Any, Any]:
        other = next((key for key in models if key in self.others), None)
        if other is None:
            kept_out = sorted(set(models) & self.infra_models)
            if kept_out:
                raise SessionInfra(f"{kept_out} kept out of the session by the infrastructure")
            raise SessionError(f"none of {models} is provisioned in this session")
        created = self.api.post_json(
            "/erudi/conversations/",
            {"llm_id": self.others[other], **setup.get("conversation", {})},
            expect=(201,),
        )
        return created["id"], self.others[other]

    def port_answers(self, port: int) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=PORT_PROBE_S):
                return True
        except OSError:
            return False

    def open_assistant_conversation(self, setup: dict[str, Any]) -> Any:
        if self.assistant_id is None:
            raise SessionError("no knowledge-base assistant was built in this sample")
        created = self.api.post_json(
            "/erudi/conversations/", {"llm_id": self.assistant_id, **setup}, expect=(201,)
        )
        return created["id"]

    def _sentinel_model(self) -> Path:
        if self.model_dir is None:
            raise SessionError("the sentinel needs the model's folder")
        weights = sorted(
            p
            for p in Path(self.model_dir).glob("*.gguf")
            if not p.name.lower().startswith("mmproj")
        )
        if not weights:
            raise SessionError(f"no GGUF weights in {self.model_dir}")
        return weights[0]

    def sentinel(self, prompt: str, runs: int, max_tokens: int) -> list[str]:
        """Start the model's own llama-server with the CPU engine's argv, ask
        it `runs` times (`sentinel_request`), stop it."""
        model = self._sentinel_model()
        port, key, alias = _free_port(), secrets.token_hex(16), "erudi-sentinel"
        argv = sentinel_argv(self.llama_server, model, port, key, alias)
        log_dir = self.log_dir or Path(self.model_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"sentinel-{port}.log"
        self._sentinel_log = log_path
        try:
            with log_path.open("wb") as log:
                # Its output goes to a file: a server that fails says why there.
                self._sentinel_proc = subprocess.Popen(
                    argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
                )
        except OSError as exc:
            raise SessionError(f"the sentinel's server did not start: {exc}") from exc
        server = BackendApi(f"http://127.0.0.1:{port}", timeout=SENTINEL_REQUEST_S)
        try:
            self._wait_sentinel(server)
            return [self._ask_sentinel(server, key, prompt, alias, max_tokens) for _ in range(runs)]
        finally:
            self._sentinel_proc.terminate()
            try:
                self._sentinel_proc.wait(timeout=SENTINEL_STOP_S)
            except subprocess.TimeoutExpired:
                self._sentinel_proc.kill()
                self._sentinel_proc.wait()

    def _wait_sentinel(self, server: BackendApi) -> None:
        started = time.monotonic()
        while True:
            if self._sentinel_proc.poll() is not None:
                raise SessionError(
                    f"the sentinel's server exited with code {self._sentinel_proc.returncode} "
                    f"(its output: {self._sentinel_log})"
                )
            try:
                server.request("GET", "/health")
                return
            except SessionError:
                pass
            if time.monotonic() - started >= SENTINEL_READY_S:
                raise SessionError(f"the sentinel's server was not ready in {SENTINEL_READY_S:g} s")
            time.sleep(0.25)

    def _ask_sentinel(self, server, key, prompt, alias, max_tokens) -> str:
        request = urllib.request.Request(
            server.base_url + "/v1/chat/completions",
            data=json.dumps(sentinel_request(prompt, alias, max_tokens)).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with server._opener.open(request, timeout=server.timeout) as response:
                answer = json.loads(response.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise SessionError(f"the sentinel's request failed: {exc}") from exc
        try:
            return str(answer["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise SessionError(f"the sentinel's answer has no content: {answer!r}") from exc
