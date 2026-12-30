"""Abstract base for engines that wrap an OpenAI-compatible HTTP server child.

Currently shared by:
- `MLX_Engine`        spawns `mlx_vlm.server` via `multiprocessing.Process`
- `BaseLlamaCppEngine` → `CPU_Engine` / `CUDA_Engine`  spawn `llama-server`
  via `subprocess.Popen`

The pattern:

1. Pick a free port in a configurable range.
2. Spawn the child via the abstract `_spawn_child` hook.
3. Two-stage probe: `GET /health` (poll until 200, the upstream `503 loading`
   contract handles model warm-up), then a single `POST /v1/chat/completions`
   with `max_tokens=1` to validate chat template + tokenizer + sampling.
4. Register an `atexit` handler stored on the class so we can unregister it
   before a model switch (fixes the original closure leak — without this,
   every swap would leak a stale handler holding a dead `proc`).
5. Hand back the child's `base_url` + a per-engine `_translate_payload_kwargs`
   hook (mlx_vlm.server uses HF/transformers names, llama-server uses its own).
   The agent layer streams tokens over this `base_url` via `ChatOpenAI`; the
   engine no longer parses SSE itself.

Generation serialization + idle-cleanup suppression live in
`BaseEngine.generation_guard`, which the agent layer wraps around model
resolution + the whole token stream. The idle-cleanup tick shares the guard's
asyncio lock, so the child is never terminated mid-generation.
"""

from __future__ import annotations

import asyncio
import atexit
import functools
import socket
import time
from abc import abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, NamedTuple, Optional, Tuple, Union

import requests

from src.core.exceptions import EngineException, ModelLoadCancelledException
from src.engines.cuda_compatibility import classify_cuda_failure
from src.core.logging import logger
from src.core.subprocess_flags import signed_exit_code
from src.engines import memory_brake
from src.engines.base_engine import (
    BaseEngine,
    _log_monitor_death,
    load_in_progress,
    load_stop_requested,
    raise_if_load_stopped,
    run_reset_shielded,
)
from src.engines.memory_brake import BrakeState


class ChildDeath(NamedTuple):
    """An inference child found dead: `cause` names it (`mlx_vlm.server child
    is dead (pid 61112, port 27300, exit code -9)`), `report` adds its last
    output."""

    cause: str
    report: str


class BaseChatServerEngine(BaseEngine):
    """Subprocess + OpenAI-compat HTTP + SSE common pattern.

    Subclasses must override the class attributes marked `# must override` and
    implement the four `@abstractmethod` hooks. The rest of the lifecycle (port
    pick, probe, atexit, SSE parsing, idle cleanup) is provided here.
    """

    # ====================== Overridable class attributes ======================
    _port_range_start: ClassVar[int] = 0  # must override
    _port_range_count: ClassVar[int] = 100
    _server_name: ClassVar[str] = ""  # must override — used in error messages
    _server_alias_prefix: ClassVar[str] = "erudi-"
    _tokenizer_provider: ClassVar[str] = ""  # must override
    _probe_timeout_s: ClassVar[float] = 120.0
    _probe_poll_interval_s: ClassVar[float] = 0.4

    # ====================== Per-class state ======================
    # Stored separately from `_model` so we can unregister the atexit handler
    # before swapping models — see `_stop_server_if_running`.
    _atexit_handler: ClassVar[Optional[Callable[[], None]]] = None

    # ====================== Abstract hooks ======================
    @classmethod
    @abstractmethod
    def _spawn_child(cls, *, model_path: Path, alias: str, port: int, **ctx: Any) -> Dict[str, Any]:
        """Spawn the OpenAI-compat child and return the handle dict.

        The handle MUST contain at least: `pid`, `proc`, `port`, `base_url`,
        `alias`, `model_path`. Extra keys (e.g., `gpu_layers`, `ctx_size`)
        are allowed and preserved.

        Implementations may receive subclass-specific context via `**ctx`
        (populated by `_prepare_spawn_context`). For example, CUDA injects
        `gpu_layers` and the window it sized here.
        """

    @classmethod
    @abstractmethod
    def _terminate_process(cls, proc: Any) -> None:
        """Idempotently terminate the child process.

        API differs by spawn type: `mp.Process` for MLX (`terminate`, `kill`,
        `join`); `subprocess.Popen` for llama-cpp engines (`send_signal`,
        `terminate`, `kill`, `wait`). Must accept `None` as a no-op.
        """

    @classmethod
    @abstractmethod
    def _proc_is_alive(cls, proc: Any) -> bool:
        """Whether the spawned child is still alive.

        `mp.Process.is_alive()` vs `subprocess.Popen.poll() is None`. Used by
        `_probe_ready` to catch early subprocess crashes.
        """

    @classmethod
    def _read_child_output(cls, proc: Any) -> str:
        """Best-effort tail of what the child printed before it died.

        Default: nothing to show, for a subclass that captures nothing. Both
        shipped families override it -- `BaseLlamaCppEngine` returns the tail
        its drainer collected from the child's pipe (#360, #361), `MLX_Engine`
        the tail of the file its child redirects itself into, having no pipe.
        """
        return "No child output is captured for this engine."

    @classmethod
    def _child_exit_code(cls, proc: Any) -> Optional[int]:
        """The child's exit status, or None while it runs or when unknown.

        `subprocess.Popen` exposes `returncode`, `multiprocessing.Process`
        exposes `exitcode`; both are read so the record of a death names the
        code whichever child type the subclass spawns.
        """
        for attr in ("returncode", "exitcode"):
            code = getattr(proc, attr, None)
            if isinstance(code, int) and not isinstance(code, bool):
                return signed_exit_code(code)
        return None

    @classmethod
    def _describe_child(cls, proc: Any, port: Any = None) -> str:
        """`pid 1234, port 27200, exit code 139` -- what identifies a dead child."""
        parts = []
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int):
            parts.append(f"pid {pid}")
        if port is not None:
            parts.append(f"port {port}")
        code = cls._child_exit_code(proc)
        parts.append(f"exit code {code}" if code is not None else "exit code unknown")
        return ", ".join(parts)

    @classmethod
    def child_death(cls) -> Optional[ChildDeath]:
        """The loaded child's death, read once; None when it runs or when
        nothing is loaded.

        The agent layer calls this when a stream fails: a generation that
        breaks because the child died mid-request surfaces as an HTTP
        connection error ("peer closed connection...", a bare `ReadError` on
        Windows). `cause` is the line the failed turn's Details shows, `report`
        what the backend log's record of the failure ends with (the cause and
        the child's last lines), both from the same liveness check -- the
        subclass's (`mp.Process.is_alive` for MLX, `Popen.poll` for
        llama-server). The engine does not notice the death by itself; the next
        request for the same model does (see `_should_not_reload_model`).
        """
        proc = cls._model.get("proc") if isinstance(cls._model, dict) else None
        if proc is None or cls._proc_is_alive(proc):
            return None
        port = cls._model.get("port")
        cause = f"{cls._server_name} child is dead ({cls._describe_child(proc, port)})"
        return ChildDeath(cause=cause, report=f"{cause}. {cls._read_child_output(proc)}")

    @classmethod
    def serves_artifact_under(cls, link: Path) -> bool:
        """True when the loaded child runs on weights at or under ``link``.

        The handle's ``model_path`` is the resolved artifact: a file inside the
        model folder for GGUF, the folder itself for MLX. Two model rows (a base
        and a KB assistant) can share one folder while the engine knows only the
        id it was loaded under, so "is this folder in use" is answered from the
        path.
        """
        model_path = cls._model.get("model_path") if isinstance(cls._model, dict) else None
        return cls._artifact_under(model_path, link)

    @classmethod
    def child_output_mark(cls) -> Optional[int]:
        """A position in the loaded child's output, for `child_output_tail`'s
        ``since_mark``; None when the engine cannot tell (no captured file)."""
        return None

    @classmethod
    def child_output_tail(cls, since_mark: Optional[int] = None) -> str:
        """The loaded child's last output, running or not; "" when nothing is
        loaded.

        A failure the child survives (the GPU ran out of memory mid-answer)
        leaves its cause only here, never in the exception the client raises:
        the agent layer reads it to recognise such a cause
        (`src.engines.metal_oom`). With ``since_mark`` (a `child_output_mark`
        taken when the turn started) an engine that can only returns what the
        child wrote after it, so an earlier failure's line is never read as
        this one's.
        """
        proc = cls._model.get("proc") if isinstance(cls._model, dict) else None
        if proc is None:
            return ""
        return cls._read_child_output(proc)

    @classmethod
    @abstractmethod
    def _resolve_model_artifact(cls, llm_local_path: Union[str, Path]) -> Path:
        """Resolve the artifact handed to `_spawn_child`.

        MLX returns a directory containing weights + tokenizer; llama-cpp
        engines return a single `.gguf` file (picked by quant-priority
        heuristic in `_select_gguf`).
        """

    @classmethod
    def validate_local_artifact(cls, llm_local_path: Union[str, Path]) -> None:
        """Integrity gate for the on-disk artifact (#88).

        Raise :class:`EngineException` with an explicit, user-facing message if
        the model's ESSENTIAL files are missing, empty, or corrupt; return None
        when the artifact looks loadable. Concrete engine families override this
        to check exactly what they consume (a valid GGUF container for
        llama.cpp; a config + tokenizer + weights snapshot for MLX).

        Called BOTH after a download completes (before the model can become
        selectable) and once more just before spawn (so a broken local model
        yields a precise load error instead of an opaque child crash). The
        default is a no-op so a bare ``BaseChatServerEngine`` subclass (tests)
        needs no override.
        """
        return None

    @staticmethod
    def _payload_model_value(handle: Dict[str, Any]) -> str:
        """Value to send as the `"model"` field in `/v1/chat/completions`.

        Default: use the handle's `alias` (llama-server convention). MLX
        overrides to return the real preloaded model path, since mlx_vlm.server
        resolves every request's model via `get_cached_model(request.model)`.
        """
        return handle["alias"]

    @classmethod
    def _prepare_spawn_context(
        cls,
        model_path: Path,
        alias: str,
        *,
        brake_cap: Optional[int] = None,
        respawn_from: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build per-spawn context passed to `_spawn_child` as `**ctx`, for the
        artifact ``model_path`` served under ``alias``.

        Default: empty. CPU sizes the window (`-c`) from the GGUF and the
        machine's RAM, CUDA from the GGUF and the GPU's memory (NVML), both
        folding in the memory brake's cap -- ``brake_cap`` (a brake respawn,
        or CUDA's out-of-memory retry), else the cap remembered for that
        artifact. ``respawn_from`` is the live handle a brake respawn replaces,
        passed explicitly (never inferred from ``cls._model``, which during
        a load still holds the PREVIOUS model): CUDA reuses its window facts.
        """
        return {}

    @classmethod
    def _translate_payload_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Translate engine-agnostic kwarg names (HF/transformers vocabulary)
        into the names the upstream server expects.

        Default: identity. LlamaCpp engines override to translate
        `repetition_penalty → repeat_penalty` and `repetition_context_size →
        repeat_last_n`; MLX keeps the HF names (mlx_vlm.server reads them
        natively) but stamps a fresh random `seed` per request, since
        mlx_vlm.server otherwise replays a fixed default seed.
        """
        return kwargs

    @classmethod
    def _read_server_properties(cls, handle: Dict[str, Any]) -> None:
        """Read runtime facts off the freshly probed child into `handle`.

        Called by `_start_server` exactly once, right after `_probe_ready`
        succeeds -- the only moment the ALLOCATED window can be read, because
        it belongs to a running child, not to a model file or a config value.

        Default: no-op. The two shipped families split here on purpose:

        * llama-server allocates its window AT LOAD (the `-c` it was given, or
          its own fit without one), so `BaseLlamaCppEngine` overrides this
          with one bounded `GET /props` and stamps `context_tokens`,
          `chat_template_caps` and `chat_template` on the handle.
        * mlx_vlm.server has no fit and no fixed allocation: MLX stamps its
          preflight bound (`--max-kv-size`) on the handle AT SPAWN, so its
          implementation of this hook stays this no-op.

        Implementations MUST degrade, never raise: a failure here costs
        metadata (`context_tokens=None`), never the model load.
        """
        return None

    # ====================== Shared concrete methods ======================
    @classmethod
    def _assert_requests(cls) -> None:
        """Confirm the `requests` library is importable."""
        try:
            import requests  # noqa: F401
        except ImportError as e:
            raise EngineException(
                message=f"`requests` is required to talk to {cls._server_name}",
                trace=str(e),
            )

    @classmethod
    def _assert_required_attrs(cls) -> None:
        """Raise if a subclass forgot to override required class attrs."""
        missing = []
        if cls._port_range_start == 0:
            missing.append("_port_range_start")
        if not cls._server_name:
            missing.append("_server_name")
        if not cls._tokenizer_provider:
            missing.append("_tokenizer_provider")
        if missing:
            raise EngineException(
                message=f"{cls.__name__} did not override required class attrs: {missing}",
            )

    @classmethod
    def _pick_free_port(cls) -> int:
        """Find a free TCP port in `[start, start+count)`.

        TOCTOU caveat: the socket is closed before we hand the port to the
        child, so a racing process could grab it between. `_probe_ready`
        surfaces a hint in the error message when this happens.
        """
        cls._assert_required_attrs()
        for offset in range(cls._port_range_count):
            port = cls._port_range_start + offset
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    s.bind(("127.0.0.1", port))
                logger.info(f"[{cls.__name__}] Picked free port {port} for {cls._server_name}")
                return port
            except OSError:
                continue
        raise EngineException(
            message=(
                f"No free port for {cls._server_name} in range "
                f"{cls._port_range_start}-{cls._port_range_start + cls._port_range_count - 1}"
            ),
        )

    @classmethod
    def _wait_port_closed(cls, port: int, timeout_s: float = 3.0) -> None:
        """Block until the OS releases `port` (TIME_WAIT) or `timeout_s` elapses."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    s.bind(("127.0.0.1", port))
                return  # port free
            except OSError:
                time.sleep(0.1)
        # If we time out, downstream port pick will skip this port anyway.

    @classmethod
    def _probe_ready(
        cls,
        base_url: str,
        proc: Any = None,
        model_field: str = "default_model",
        api_key: Optional[str] = None,
        probe_timeout_s: Optional[float] = None,
    ) -> None:
        """Two-stage readiness probe.

        Stage 1: poll `GET /health` until 200 OK. Readiness contract:
        - a non-200 (e.g. 503) means "still loading" → keep polling;
        - 200 means ready (mlx-vlm returns `{"status": "healthy", ...}` once the
          preloaded model is up; llama-server returns its own 200 body).
        Only the status code is read, so the exact body is irrelevant.
        If `proc` is provided, `_proc_is_alive(proc)` is checked each iteration
        so a child that crashes early (e.g., DLL_NOT_FOUND on Windows) is
        reported immediately rather than timing out at `_probe_timeout_s`.

        Stage 2: send a single `POST /v1/chat/completions` with `max_tokens=1`.
        This validates the chat template + tokenizer + sampling chain — a
        broken model (missing chat template) returns 200 on `/health` but 400
        on the first chat call. `model_field` is the value each subclass sends
        for real inference (`_start_server` computes it via
        `_payload_model_value(handle)`: llama-cpp returns the alias, MLX returns
        the preloaded model path mlx_vlm.server resolves with `get_cached_model`).

        `api_key` is the child's own credential, minted at spawn: both
        llama-server and mlx_vlm.server are started with `--api-key` so nothing
        else on the loopback interface can drive them, and the probe would
        otherwise get a 401 from a perfectly healthy server. `/health` stays
        public in llama-server, so the header is redundant on its stage 1;
        mlx_vlm.server gates `/health` behind the key, so there it is required.
        Sending it uniformly keeps the two calls symmetric. Without a key
        (`None`) no header is sent at all.

        `probe_timeout_s` bounds stage 1 for this call only (the memory
        brake's respawn, under the generation lock); `None` is
        `_probe_timeout_s`.

        A model load stopped on purpose (``base_engine.run_load_detached``:
        the next holder wants another model, an unload, the shutdown) raises
        ``ModelLoadCancelledException`` at the next poll, before the
        liveness check, and before stage 2: no failure code, no crash report.
        """
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        port = base_url.rsplit(":", 1)[-1]
        timeout_s = cls._probe_timeout_s if probe_timeout_s is None else probe_timeout_s
        probe_start = time.monotonic()
        deadline = probe_start + timeout_s
        last_status: Optional[int] = None
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            # A load stopped on purpose (a background load the next holder
            # does not want, an unload, the shutdown) ends here, before the
            # liveness check: its child dying now is the stop, not a crash.
            raise_if_load_stopped()
            if proc is not None and not cls._proc_is_alive(proc):
                # The tail is the only diagnostic there is, so it is shown to
                # the user AND classified: a CUDA failure the app can propose a
                # remedy for gets a code, everything else stays generic. The
                # exit code, pid and port identify the process in the log.
                child_output = cls._read_child_output(proc)
                raise EngineException(
                    message=(
                        f"{cls._server_name} child exited before becoming ready "
                        f"(early crash; {cls._describe_child(proc, port)}, "
                        f"model {model_field}). {child_output}"
                    ),
                    trace=child_output,
                    engine_code=classify_cuda_failure(child_output),
                )
            try:
                resp = requests.get(f"{base_url}/health", timeout=2.0, headers=headers)
                last_status = resp.status_code
                if resp.status_code == 200:
                    health_ms = (time.monotonic() - probe_start) * 1000
                    logger.info(
                        f"[{cls.__name__}] {cls._server_name} /health ok "
                        f"after {health_ms:.0f}ms"
                    )
                    break
                # 503 (or anything else) → keep polling.
            except requests.RequestException as e:
                last_err = e
            time.sleep(cls._probe_poll_interval_s)
        else:
            # The child is alive but never answered: its output is the only
            # clue to what it was doing (a model still loading, a bind that
            # went to the wrong interface), and the caller kills it next.
            raise EngineException(
                message=(
                    f"{cls._server_name} did not become ready within "
                    f"{timeout_s:.0f}s (last status: {last_status}, "
                    f"last err: {last_err}; {cls._describe_child(proc, port)}, "
                    f"model {model_field}). If another process bound the port "
                    f"between pick and spawn, the request may be hitting the wrong "
                    f"server - check `lsof -i :{port}`."
                ),
                trace=cls._read_child_output(proc) if proc is not None else None,
            )
        # Stage 2 — cheap chat-completions ping (1 token). `model_field` is the
        # real per-subclass model identifier computed by `_start_server`.
        raise_if_load_stopped()
        ping_start = time.monotonic()
        try:
            resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": model_field,
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=30.0,
                headers=headers,
            )
        except requests.RequestException as e:
            raise EngineException(
                message=(
                    f"{cls._server_name} chat-completions probe failed "
                    f"({cls._describe_child(proc, port)}, model {model_field}): {e}"
                ),
                trace=cls._read_child_output(proc) if proc is not None else str(e),
            )
        if resp.status_code >= 400:
            raise EngineException(
                message=(
                    f"{cls._server_name} chat-completions probe returned "
                    f"HTTP {resp.status_code} ({cls._describe_child(proc, port)}, "
                    f"model {model_field}): {resp.text[:200]}"
                ),
                trace=cls._read_child_output(proc) if proc is not None else None,
            )
        ping_ms = (time.monotonic() - ping_start) * 1000
        logger.info(f"[{cls.__name__}] {cls._server_name} chat-ping ok after {ping_ms:.0f}ms")

    @classmethod
    def _stop_server_if_running(cls) -> None:
        """Tear down the cached subprocess (if any) and unregister its atexit handler."""
        model = cls._model
        if isinstance(model, dict):
            proc = model.get("proc")
            port = model.get("port")
            if proc is not None:
                logger.info(f"[{cls.__name__}] Stopping {cls._server_name} on port {port}")
                cls._terminate_process(proc)
                if port is not None:
                    cls._wait_port_closed(port)
            # A stopped child holds no KV memory: its ALLOCATED window dies
            # with it, so `effective_context_tokens()` must answer None even
            # while the stale handle lingers until the next swap/cleanup.
            model["context_tokens"] = None
        # Always clear the atexit handler — even if the proc was already dead,
        # the registered lambda still holds a reference to it.
        if cls._atexit_handler is not None:
            try:
                atexit.unregister(cls._atexit_handler)
            except Exception:
                pass
            cls._atexit_handler = None

    @classmethod
    def cleanup(cls) -> None:
        """Terminate the child and reset cached engine state; a pending brake
        reload is forgotten with it (an idle reap, a manual unload, a shutdown
        -- the brake's own unload records its reload after this call).

        Called by `BaseEngine._cleanup_monitor` once the model has been idle
        past the Settings delay (checked every 30 s), by `BaseEngine.unload`
        (the Unload button), or explicitly when switching models.
        """
        cls._brake_reload = None
        cls._stop_server_if_running()
        return super().cleanup()

    @classmethod
    def _should_not_reload_model(cls, llm_id: str) -> bool:
        """Extend the base cache check with child-process liveness.

        `BaseEngine`'s version only compares `llm_id` against cached state --
        it never notices when the child behind that state has died. A
        `llama-server` that crashes mid-generation (native abort, OOM, driver
        reset) leaves `_model`/`_model_id` untouched, so every following
        request for the same `llm_id` would keep reusing the dead handle and
        fail with a connection error forever, until a *different* model is
        loaded or the app is restarted. Reproduced on a real packaged build
        during QA: llama-server hard-crashed (0xc0000409 in ucrtbase.dll)
        while emitting a tool call, and the conversation stayed broken for
        every subsequent turn.
        """
        if not super()._should_not_reload_model(llm_id):
            return False
        proc = cls._model.get("proc") if isinstance(cls._model, dict) else None
        if not cls._proc_is_alive(proc):
            port = cls._model.get("port") if isinstance(cls._model, dict) else None
            logger.warning(
                f"[{cls.__name__}] Cached child for model {llm_id} is no "
                f"longer running ({cls._describe_child(proc, port)}); forcing a "
                f"respawn instead of reusing a dead handle. "
                f"{cls._read_child_output(proc)}"
            )
            return False
        return True

    # ====================== Template methods ======================
    @classmethod
    def _start_server(
        cls,
        *,
        model_path: Path,
        alias: str,
        port: int,
        probe_timeout_s: Optional[float] = None,
        brake_cap: Optional[int] = None,
        respawn_from: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Spawn the child, probe, and register a stable atexit handler.

        The atexit handler is stored on `cls._atexit_handler` so a subsequent
        `_stop_server_if_running` (during a model swap) can unregister it.
        `probe_timeout_s` bounds this spawn's readiness probe (`None`:
        `_probe_timeout_s`); `brake_cap` is the window a memory-brake respawn
        applies and `respawn_from` the live handle it replaces (both handed
        to `_prepare_spawn_context`).
        """
        cls._assert_required_attrs()
        cls._assert_requests()
        ctx = cls._prepare_spawn_context(
            model_path, alias, brake_cap=brake_cap, respawn_from=respawn_from
        )
        # The spawn context can take seconds (CUDA reads NVML, reads the GGUF
        # header and tensor table -- checked after each read -- and may run
        # ``llama-server --list-devices``): a load stopped meanwhile spawns
        # nothing.
        raise_if_load_stopped()
        handle = cls._spawn_child(model_path=model_path, alias=alias, port=port, **ctx)
        try:
            cls._probe_ready(
                handle["base_url"],
                proc=handle.get("proc"),
                model_field=cls._payload_model_value(handle),
                api_key=handle.get("api_key"),
                probe_timeout_s=probe_timeout_s,
            )
        except Exception as exc:
            cls._terminate_process(handle.get("proc"))
            if load_stop_requested() and not isinstance(exc, ModelLoadCancelledException):
                # Whatever failed once the load was stopped (a request the
                # stop cut short) is the stop, never a failure to classify.
                raise ModelLoadCancelledException() from exc
            raise
        # The child is up: read what it actually allocated (context window,
        # template capabilities) into the handle. Best-effort by contract.
        cls._read_server_properties(handle)
        proc = handle.get("proc")
        if load_stop_requested():
            # Stopped after the chat-ping: the child is up but nobody wants
            # it, and the load must never publish a model after the
            # shutdown's cleanup ran.
            cls._terminate_process(proc)
            raise ModelLoadCancelledException()

        def _atexit_handler() -> None:
            cls._terminate_process(proc)

        atexit.register(_atexit_handler)
        cls._atexit_handler = _atexit_handler
        return handle

    @classmethod
    def get_model_and_tokenizer(
        cls,
        llm_id: str,
        llm_local_path: Union[str, Path],
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        """Spawn (or reuse) the child server for `llm_id`.

        Singleton semantics: a second call with the same `llm_id` reuses the
        existing subprocess, and so does one with a different `llm_id` whose
        weights the live child already serves (a KB assistant and its base
        share one folder, #755): the child is re-keyed to `llm_id`
        (``adopt_loaded_model``), never respawned. Any other `llm_id`
        terminates the old child (including unregistering its atexit handler)
        before spawning.
        """
        # Serialized by the caller's generation_guard (same asyncio lock as the
        # idle-cleanup tick), so no threading lock is needed around the swap.
        # A turn resolves the model twice (the chat client, the summary
        # client): the cached path says nothing at INFO, "Loading" is a spawn.
        if cls._should_not_reload_model(llm_id) and not cls.serves_other_weights(llm_local_path):
            return cls._return_cached_model_and_tokenizer()
        logger.info(
            f"[{cls.__name__}] Loading model '{llm_id}' from {llm_local_path} "
            f"via {cls._server_name}..."
        )
        cls._assert_requests()
        # Pre-spawn integrity gate (#88): surface a precise "the files are
        # incomplete/corrupt" load error here, before the expensive spawn +
        # probe would fail with an opaque child crash. The in-call reuse
        # below validates like a spawn; the same-id cache path above does
        # not, and neither does an adoption taken earlier in the turn (the
        # runner's, before the probes) -- like the cache, those reuse a
        # child already running on weights validated at ITS load.
        cls.validate_local_artifact(llm_local_path)
        if cls.adopt_loaded_model(llm_id, llm_local_path):
            return cls._return_cached_model_and_tokenizer()
        resolved = cls._resolve_model_artifact(llm_local_path)
        # A load stopped before this point keeps the loaded child.
        raise_if_load_stopped()
        # Stop previous child (also unregisters its stale atexit handler).
        cls._stop_server_if_running()
        alias = f"{cls._server_alias_prefix}{llm_id}"
        port = cls._pick_free_port()
        try:
            handle = cls._start_server(model_path=resolved, alias=alias, port=port)
        except ModelLoadCancelledException:
            # The previous child is stopped and the new one never came up:
            # nothing is loaded, and no probe may read the stopped handle as
            # the loaded model.
            cls._model = cls._tokenizer = cls._model_id = None
            raise
        cls._model = handle
        cls._tokenizer = {"type": "remote", "provider": cls._tokenizer_provider}
        cls._model_id = llm_id
        cls._last_used = datetime.now()
        logger.info(f"[{cls.__name__}] Model loaded on {handle['base_url']} alias={alias}")
        return cls._model, cls._tokenizer

    # ======================= The memory brake's plumbing =======================
    #
    # Shared by the engines that bind a memory brake (MLX, and the CPU and
    # CUDA engines through ``BaseLlamaCppEngine``). An engine that does not
    # override ``brake_point`` inherits it and stays inert: no monitor starts,
    # no record is ever written, every answer is the base one.

    # What an unload carries to the next spawn of the same model, or None.
    # Cleared by any successful spawn, by an idle-timeout reap and at
    # shutdown (``cleanup``); expires after ``memory_brake.BRAKE_RELOAD_TTL_S``.
    _brake_reload: ClassVar[Optional[Dict[str, Any]]] = None
    # The pressure sensor was found unreadable: the brake is off, said once
    # (on CUDA once per failure episode: a successful spill reading re-arms it).
    _brake_sensor_warned: ClassVar[bool] = False
    _pressure_task: ClassVar[Optional["asyncio.Task"]] = None
    # Seconds between idle samples. A class attribute so tests run it at speed.
    _pressure_interval_s: ClassVar[float] = float(memory_brake.BRAKE_IDLE_INTERVAL_S)

    @classmethod
    def _brake_bound(cls) -> bool:
        """Whether this engine samples a memory brake: it overrides
        ``brake_point`` (the test the runner applies to its hooks)."""
        hook = getattr(cls.brake_point, "__func__", cls.brake_point)
        return hook is not getattr(BaseEngine.brake_point, "__func__", BaseEngine.brake_point)

    @classmethod
    def loaded_child_for(cls, llm_id: Any) -> bool:
        """Whether the loaded child serves ``llm_id`` and is alive. No side
        effect (``_should_not_reload_model`` logs a dead child's output, and
        the turn calls it again when it resolves its model)."""
        handle = cls._model
        return (
            cls._model_id == llm_id
            and isinstance(handle, dict)
            and cls._proc_is_alive(handle.get("proc"))
        )

    @classmethod
    def loaded_child_serves(cls, llm_id: Any, link: Any = None) -> bool:
        """``loaded_child_for``, unless the child runs other weights than
        ``link``'s, or the sibling case (#755): a live child on weights under
        ``link``. Read-only (see the base docstring)."""
        if cls.loaded_child_for(llm_id):
            return not cls.serves_other_weights(link)
        handle = cls._model
        return (
            isinstance(handle, dict)
            and cls._proc_is_alive(handle.get("proc"))
            and link is not None
            and cls.serves_artifact_under(Path(link))
        )

    @classmethod
    def adopt_loaded_model(cls, llm_id: Any, link: Any) -> bool:
        """Re-key the live child to ``llm_id`` when it serves the weights
        under ``link`` (#755); True when it did.

        The caller holds the generation lock (the runner at turn start,
        ``unload``, ``get_model_and_tokenizer``). The child keeps its alias
        (``{prefix}{first id}``), which is cosmetic from here on: identity
        follows ``_model_id`` and the artifact path. ``_last_used`` is
        stamped, so the idle clock follows the adopting model.

        A child keyed to ``llm_id`` that runs other weights than ``link``'s is
        un-keyed: the id-keyed probes that follow must not read it as this
        model, and the load that follows replaces it.
        """
        if llm_id is None:
            return False
        if cls._model_id == llm_id:
            if cls.serves_other_weights(link):
                logger.info(
                    f"[{cls.__name__}] Model {llm_id} now has other weights than the "
                    f"loaded child: it is not reused"
                )
                cls._model_id = None
            return False
        handle = cls._model
        if not isinstance(handle, dict) or not cls._proc_is_alive(handle.get("proc")):
            return False
        if link is None or not cls.serves_artifact_under(Path(link)):
            return False
        previous = cls._model_id
        cls._model_id = llm_id
        cls._last_used = datetime.now()
        logger.info(
            f"[{cls.__name__}] Model {llm_id} serves the same weights as loaded "
            f"model {previous}: child kept (alias={handle.get('alias')})"
        )
        return True

    @classmethod
    def brake_reload_pending(cls, llm_id: Any, link: Any = None) -> bool:
        """Whether the next turn for ``llm_id`` reloads the model the brake
        unloaded: a record younger than the TTL, no child loaded, and the
        record names ``llm_id``'s alias or -- two rows sharing one artifact
        (#755) -- an artifact under ``link``."""
        record = cls._brake_reload
        if not isinstance(record, dict) or cls._model is not None:
            return False
        unloaded_at = record.get("unloaded_at")
        if (
            not isinstance(unloaded_at, (int, float))
            or time.time() - unloaded_at >= memory_brake.BRAKE_RELOAD_TTL_S
        ):
            return False
        return record.get("alias") == f"{cls._server_alias_prefix}{llm_id}" or cls._artifact_under(
            record.get("model_path"), link
        )

    @classmethod
    def consume_brake_notice(cls) -> Optional[str]:
        """The loaded child's pending brake notice, consumed (``"acted"`` or
        ``"external"``); a stateful turn end shows it."""
        handle = cls._model
        state = handle.get("brake") if isinstance(handle, dict) else None
        return state.take_notice() if isinstance(state, BrakeState) else None

    @classmethod
    def _carried_brake(cls, handle: Dict[str, Any]) -> Optional[BrakeState]:
        """The episode an unload of the same artifact carried (within the
        TTL), or None. Matched by the resolved artifact path, not the alias:
        two model rows can share one artifact (#755)."""
        record = cls._brake_reload
        now = time.time()
        unloaded_at = record.get("unloaded_at") if isinstance(record, dict) else None
        if (
            not isinstance(record, dict)
            or not record.get("model_path")
            or str(record.get("model_path")) != str(handle.get("model_path"))
            or not isinstance(unloaded_at, (int, float))
            or now - unloaded_at >= memory_brake.BRAKE_RELOAD_TTL_S
        ):
            return None
        state = BrakeState.reloaded(record, now=now)
        logger.info(
            f"[{cls.__name__}] Memory brake carried over the reload: cap={state.cap}, "
            f"shrinks_this_episode={state.shrinks_this_episode}"
        )
        return state

    @classmethod
    async def _pressure_tick(cls) -> None:
        """One idle sample, under the generation lock (never during a turn),
        only with a loaded, live child; shielded like a reset. Skipped while
        a model load runs: the tick never holds the lock waiting for one
        (``load_in_progress``)."""
        if load_in_progress():
            return
        async with cls._acquire_generation_lock(settle_load=False):
            if load_in_progress():
                return
            handle = cls._model
            if not isinstance(handle, dict) or not cls._proc_is_alive(handle.get("proc")):
                return
            await run_reset_shielded(functools.partial(cls.brake_point, memory_brake.POINT_IDLE))

    @classmethod
    async def _pressure_monitor(cls) -> None:
        """Every ``_pressure_interval_s``, one idle sample. A tick that raises
        is logged at ERROR with its traceback and the loop goes on (nobody
        awaits this task: an escaped exception would end the brake's idle
        samples without a record)."""
        while True:
            await asyncio.sleep(cls._pressure_interval_s)
            try:
                await cls._pressure_tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(f"Memory pressure tick failed: {exc}", exc_info=True)

    @classmethod
    def start_pressure_task(cls) -> None:
        """Start the idle memory-pressure monitor (idempotent), for an engine
        that binds a brake only."""
        if cls._pressure_task is None and cls._brake_bound():
            cls._pressure_task = asyncio.create_task(
                cls._pressure_monitor(), name="memory-pressure"
            )
            cls._pressure_task.add_done_callback(_log_monitor_death)
            logger.info("Started memory pressure monitor")

    @classmethod
    async def stop_pressure_task(cls) -> None:
        """Cancel the monitor and wait for it: a sample in flight finishes
        first (it is shielded), so the shutdown never stops the child under
        it."""
        task, cls._pressure_task = cls._pressure_task, None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        logger.info("Stopped memory pressure monitor")
