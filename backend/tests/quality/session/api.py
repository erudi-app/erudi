"""The backend's HTTP API as the session uses it, and the live `Session` the
engine drives (`engine/session_api.py`).

Requests go to `127.0.0.1` without any proxy: a profile may point the
backend's own web access at a dead proxy, the runner may have one, and
neither concerns the session talking to its backend.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

from ..engine import Session, SessionError

# A busy engine refuses the unload (409) while it holds the generation lock:
# the session asks again every 2 s, for a minute.
UNLOAD_RETRY_S = 2.0
UNLOAD_LIMIT_S = 60.0
# Another model loaded between the read and the unload: read again, a few times.
MAX_MODEL_CHANGES = 5
# The read timeout of a turn's stream: S5 judges durations, this only keeps a
# stream that never ends from holding the run.
STREAM_TIMEOUT_S = 900.0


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


class BackendApi:
    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _open(self, method: str, path: str, body: Any, timeout: float):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base_url + path, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            return self._opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            return exc  # an answer with a status, read by the caller
        except (urllib.error.URLError, OSError) as exc:
            raise SessionError(f"{method} {path}: backend unreachable: {exc}") from exc

    def request(
        self, method: str, path: str, body: Any = None, expect: tuple[int, ...] = (200,)
    ) -> tuple[int, bytes]:
        response = self._open(method, path, body, self.timeout)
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

    def _json(self, method, path, body=None, expect=(200,)) -> Any:
        _, payload = self.request(method, path, body, expect)
        try:
            return json.loads(payload)
        except ValueError as exc:
            raise SessionError(f"{method} {path}: not JSON: {payload[:200]!r}") from exc

    def get_json(self, path: str) -> Any:
        return self._json("GET", path)

    def put_json(self, path: str, body: Any) -> Any:
        return self._json("PUT", path, body)

    def post_json(self, path: str, body: Any, expect: tuple[int, ...] = (200, 201)) -> Any:
        return self._json("POST", path, body, expect)

    def stream_lines(self, path: str, body: Any) -> Iterator[str]:
        """POST `body` and yield the response's lines as they arrive."""
        response = self._open("POST", path, body, STREAM_TIMEOUT_S)
        try:
            status = response.status if hasattr(response, "status") else response.code
            if status != 200:
                excerpt = response.read()[:300].decode("utf-8", "replace")
                raise ApiError(f"POST {path}: HTTP {status}: {excerpt}", status)
            try:
                for raw in response:
                    yield raw.decode("utf-8", "replace").rstrip("\r\n")
            except OSError as exc:
                raise SessionError(f"POST {path}: stream cut: {exc}") from exc
        finally:
            response.close()


class LiveSession(Session):
    """The engine's session on a running backend, for one provisioned model row."""

    SETUP_KEYS = frozenset({"conversation"})

    def __init__(
        self,
        api: BackendApi,
        llm_id: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api = api
        self.llm_id = llm_id
        self.clock = clock
        self.sleep = sleep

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
        created = self.api.post_json(
            "/erudi/conversations/", {"llm_id": self.llm_id, **settings}, expect=(201,)
        )
        return created["id"]

    def query(self, conversation: Any, payload: dict[str, Any]) -> Iterator[str]:
        return self.api.stream_lines(f"/erudi/conversations/{conversation}/query", payload)

    def fetch_messages(self, conversation: Any) -> list[dict[str, Any]]:
        rows = self.api.get_json(f"/erudi/conversations/{conversation}/fetch_messages")
        if isinstance(rows, dict) and isinstance(rows.get("messages"), list):
            return rows["messages"]
        return rows

    def generation_busy(self) -> bool:
        return bool(self.api.get_json("/erudi/llms/generation/status").get("busy"))
