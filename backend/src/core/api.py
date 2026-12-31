"""FastAPI application factory and lifecycle management.

This module provides the core FastAPI application configuration including:
- Router registration for all domain endpoints
- Exception handler setup for application-level errors
- CORS middleware configuration for cross-origin requests
- Application lifespan management (startup/shutdown hooks)

The lifespan context manager orchestrates:
1. Engine initialization and selection (MLX/CUDA/CPU)
2. Database table creation and seeding
3. Background cleanup tasks for model memory management

Architecture:
    Application Bootstrap Flow:
    ┌─────────────────────────────────────────────────────────────┐
    │ lifespan() startup:                                         │
    │  1. Select engine (MLX_Engine/CUDA_Engine/CPU_Engine)       │
    │  2. Create SQLAlchemy tables                                │
    │  3. Seed database with default models                       │
    │  4. Start cleanup task (30s interval)                        │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │ register_routers():                                         │
    │  - /erudi/llms          → Model management                  │
    │  - /erudi/conversations → Chat/streaming                    │
    │  - /erudi/knowledge_base → RAG/vectorization                │
    │  - /erudi/hardware      → System monitoring                 │
    │  - /erudi/health        → Health checks                     │
    │  - /erudi/diagnostics   → Bug-report environment summary    │
    │  - /erudi/startup       → Initialization state              │
    └─────────────────────────────────────────────────────────────┘

Example:
    Create and configure the FastAPI application::

        from fastapi import FastAPI
        from src.core.api import (
            register_routers,
            add_exception_handlers,
            add_middleware,
            lifespan
        )

        app = FastAPI(lifespan=lifespan)
        register_routers(app)
        add_exception_handlers(app)
        add_middleware(app)

        # Run with: uvicorn src.main:app --reload

Note:
    The lifespan pattern ensures proper resource cleanup even if the
    application crashes or is forcefully terminated.
"""

import asyncio
import inspect
import gc
import os
import time

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from starlette.datastructures import MutableHeaders
from contextlib import asynccontextmanager
from src.database.catalog_refresh import (
    arm_catalog_seam,
    request_catalog_refresh_stop,
    start_catalog_refresh,
    stop_catalog_refresh,
)
from src.database.core import init_database
from src.database.migrations import run_migrations
from src.database.seed import backfill_wire_tools_startup, startup_populate_database
from src.launcher.postgres_runtime import start_postgres, stop_postgres
from src.launcher.db_watchdog import start_watchdog, stop_watchdog
from src.ingestion.chunking import shutdown_tokenizer
from src.ingestion.embedder_child import remove_obsolete_e5_snapshot, shutdown_embedder
from src.ingestion.vector_store import close_kb_store, init_kb_store

from src.core.exceptions import (
    AppBaseException,
    app_base_exception_handler,
    database_pool_timeout_handler,
    unhandled_exception_handler,
    validation_error_handler,
)
from src.core import config
from src.core.build_flags import seam_startup_record
from src.core.session_token import (
    SessionTokenMiddleware,
    SessionTokenSetting,
    startup_warning,
    take_session_token,
)
from sqlalchemy.exc import TimeoutError as SQLAlchemyPoolTimeout
from src.core.request_context import new_request_id, request_id_var
from src.engines.base_engine import (
    BaseEngine,
    drain_pending_reset,
    request_load_stop,
    stop_pending_load,
)
from src.engines.cuda_compatibility import cuda_preflight_notice
from src.launcher.events import emit_event
from src.core.logging import loggable_path, logger
from src.agents.checkpoint import open_checkpointer

from src.domains.llms.endpoints import router as llms_router
from src.domains.llms.services import stop_active_downloads
from src.domains.conversations.checkpoint_prunes import (
    cancel_checkpoint_prunes,
    request_checkpoint_prune_cancel,
)
from src.domains.conversations.endpoints import router as conversations_router
from src.domains.conversations.approvals import close_interrupted_at_start
from src.domains.conversations.ephemeral import purge_at_shutdown, sweep_at_start
from src.domains.conversations.turns import interrupt_active_turns, stop_conversation_work
from src.shell.mirrors import drain as drain_shell_mirrors
from src.domains.hardware.endpoints import router as hardware_router
from src.domains.knowledge_base.endpoints import router as knowledge_base_router
from src.domains.startup.endpoints import router as startup_router
from src.domains.user_settings.endpoints import router as user_settings_router
from src.domains.mcp.endpoints import router as mcp_router
from src.domains.mcp.store import hub as mcp_hub
from src.domains.memory.endpoints import router as memory_router
from src.domains.providers.endpoints import router as providers_router
from src.domains.skills.endpoints import router as skills_router
from src.domains.permissions.endpoints import router as permissions_router
from src.domains.secrets.endpoints import router as secrets_router
from src.domains.diagnostics.endpoints import router as diagnostics_router
from src.core.health import router as health_router


def _is_polling_path(path: str) -> bool:
    """True for endpoints the frontend polls — their access log goes to DEBUG."""
    return "/health" in path or path.endswith("/status")


class RequestLoggingMiddleware:
    """Pure ASGI middleware: request-id propagation + one access-log line.

    Deliberately NOT BaseHTTPMiddleware: that wrapper re-buffers streaming
    responses through an internal queue (breaking SSE chunk pacing) and adds
    an extra task per request. Here the per-chunk cost is a single message
    type comparison — response bodies are never inspected or buffered.

    Per request:
    - Reads ``X-Request-ID`` (case-insensitive) or generates ``be-<8 hex>``.
    - Stores the id in ``request_id_var`` so every log line emitted while
      handling the request is tagged with it (see src.core.logging).
    - Echoes the id back as the ``X-Request-ID`` response header.
    - When the response body completes (final ``http.response.body`` chunk),
      logs exactly one line: ``HTTP <METHOD> <path> -> <status> in <ms>ms`` at
      INFO — DEBUG for polling endpoints (paths containing ``/health`` or
      ending in ``/status``) to keep the log readable. Logging at body-complete
      rather than after the ASGI app returns keeps starlette's post-response
      BackgroundTasks out of the reported duration (#204); a slow background
      tail (>1s) is noted separately at DEBUG.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._incoming_request_id(scope) or new_request_id()
        # Each request runs in its own task (own context copy), so no reset
        # is needed and the id stays visible to the outer exception handlers.
        request_id_var.set(request_id)

        method = scope.get("method", "-")
        # The client's text: written on one line and bounded (loggable_path).
        path = loggable_path(scope.get("path", "-"))
        start = time.perf_counter()
        status_code = 500  # overwritten on http.response.start
        # CORS preflights carry no QA signal — keep them out of the INFO stream.
        quiet = _is_polling_path(path) or method == "OPTIONS"
        logged = False
        body_complete_ms = 0.0

        def _log_access() -> None:
            # The access line must land when the response body is done, NOT when
            # the ASGI app returns: starlette runs BackgroundTasks after the body
            # is sent but before returning, so logging after the app call folded
            # minutes of background work (e.g. a model download) into the request
            # duration and delayed the line just as long (#204).
            nonlocal logged, body_complete_ms
            body_complete_ms = (time.perf_counter() - start) * 1000
            log = logger.debug if quiet else logger.info
            log(f"HTTP {method} {path} -> {status_code} in {body_complete_ms:.1f}ms")
            logged = True

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message["headers"] = list(message.get("headers") or [])
                headers = MutableHeaders(scope=message)
                headers.append("X-Request-ID", request_id)
            await send(message)
            # Log once the final body chunk is out. Streaming/SSE responses end
            # with a chunk whose more_body is falsy, so the line lands at
            # end-of-stream -- the real response duration, unchanged behavior.
            if (
                not logged
                and message["type"] == "http.response.body"
                and not message.get("more_body")
            ):
                _log_access()

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            # Access line for the crashed request, at the access line's own
            # level: the defect record -- one ERROR with the traceback -- is
            # written by unhandled_exception_handler (ServerErrorMiddleware,
            # which runs for a crash inside a streaming body too). A second
            # ERROR here would show the same crash twice on the Diagnostics
            # panel. The status is the one already sent when a stream crashed
            # mid-body, 500 when the response never started.
            duration_ms = (time.perf_counter() - start) * 1000
            log = logger.debug if quiet else logger.info
            log(
                f"HTTP {method} {path} -> {status_code} in {duration_ms:.1f}ms (unhandled exception)"
            )
            raise
        if not logged:
            # Defensive: an app that returned without ever sending a body still
            # gets exactly one access line.
            _log_access()
            return
        # Body was already logged. If the app then spent real time on
        # BackgroundTasks (>1s past body-complete), note the long tail at DEBUG
        # so the total is still discoverable without skewing the access line.
        total_ms = (time.perf_counter() - start) * 1000
        if total_ms - body_complete_ms > 1000:
            logger.debug(f"HTTP {method} {path} background work finished in {total_ms:.1f}ms")

    @staticmethod
    def _incoming_request_id(scope) -> str | None:
        """Extract a non-empty X-Request-ID header value, case-insensitively."""
        for name, value in scope.get("headers") or ():
            if name.lower() == b"x-request-id":
                request_id = value.decode("latin-1").strip()
                if request_id:
                    return request_id
        return None


def register_routers(app: FastAPI) -> None:
    """Register all domain routers to the FastAPI application.

    Attaches endpoint routers from each domain module with the /erudi prefix.
    Order of registration does not affect routing behavior due to FastAPI's
    path-matching algorithm.

    Args:
        app: The FastAPI application instance to register routers to.

    Returns:
        None. Modifies the app instance in-place.

    Example:
        ::

            from fastapi import FastAPI
            from src.core.api import register_routers

            app = FastAPI()
            register_routers(app)
            # All domain endpoints now accessible under /erudi/*
    """

    app.include_router(llms_router, prefix="/erudi")
    app.include_router(hardware_router, prefix="/erudi")
    app.include_router(knowledge_base_router, prefix="/erudi")
    app.include_router(conversations_router, prefix="/erudi")
    app.include_router(health_router, prefix="/erudi")
    app.include_router(startup_router, prefix="/erudi")
    app.include_router(user_settings_router, prefix="/erudi")
    app.include_router(permissions_router, prefix="/erudi")
    app.include_router(memory_router, prefix="/erudi")
    app.include_router(providers_router, prefix="/erudi")
    app.include_router(skills_router, prefix="/erudi")
    app.include_router(mcp_router, prefix="/erudi")
    app.include_router(secrets_router, prefix="/erudi")
    app.include_router(diagnostics_router, prefix="/erudi")


def add_exception_handlers(app: FastAPI) -> None:
    """Attach application-level exception handlers to FastAPI.

    Registers custom exception handlers for application-level errors:
    - AppBaseException and its subclasses (ModelNotFoundException,
      InvalidInputException, EngineException, ...)
    - SQLAlchemy's pool ``TimeoutError`` (every pooled connection in use
      for the pool timeout) as a ``DATABASE_BUSY`` 503
    - FastAPI's ``RequestValidationError``, as its usual 422 body without the
      value that was refused
    - plain Exception as a last-resort fallback, returning the same
      structured 500 JSON shape and logging the traceback with the
      request id.

    Args:
        app: The FastAPI application instance to attach handlers to.

    Returns:
        None. Modifies the app instance in-place.

    Example:
        ::

            from fastapi import FastAPI
            from src.core.api import add_exception_handlers

            app = FastAPI()
            add_exception_handlers(app)
            # Exceptions now return structured JSON responses with proper HTTP codes

    Note:
        See src.core.exceptions.app_base_exception_handler for response format.
    """
    app.add_exception_handler(AppBaseException, app_base_exception_handler)
    app.add_exception_handler(SQLAlchemyPoolTimeout, database_pool_timeout_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)


# The only two origins the renderer ever runs under (#89): the webpack dev
# server, and the packaged app's ``file://`` page — which browsers serialize
# to the literal origin string "null" on cross-origin requests. Anything else
# (i.e. any website the user visits while Erudi runs) gets no CORS grant, so
# the browser blocks it from reading the API's answers. Sandboxed iframes of
# any page send "null" too: what keeps them out is the session token
# (src/core/session_token.py), which no page can present, not this list. The
# grant only lets a page that holds the token read the answers.
RENDERER_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "null",
]

# DNS-rebinding guard (#89): an attacker domain resolving to 127.0.0.1 makes
# the browser send a same-origin request that bypasses CORS entirely — but its
# Host header stays the attacker's domain, so pinning Host to local names
# closes the vector.
LOCAL_HOSTS = ["127.0.0.1", "localhost"]


def add_middleware(app: FastAPI, session: SessionTokenSetting | None = None) -> None:
    """Configure the middleware stack: session token, host pinning, CORS, logging.

    The API binds 127.0.0.1 for one user (#89). Every request must carry the
    launch's session token (``X-Erudi-Session``, src/core/session_token.py),
    which is what keeps a web page, or any program not given the token, from
    using it; CORS grants are restricted to the two real renderer origins with
    credentials off, so a page cannot read an answer either, and
    TrustedHostMiddleware rejects non-local Host headers (DNS rebinding).

    Outermost first: request logging (every request gets an id and one access
    line), CORS (a preflight is answered before the token is looked at, and a
    refusal still carries the renderer's grant), host pinning, then the token.

    Args:
        app: The FastAPI application instance to configure.
        session: The token to require. None reads (and removes)
            ``ERUDI_SESSION_TOKEN`` from the environment, as the production
            app does; tests pass their own.

    Returns:
        None. Modifies the app instance in-place.
    """
    setting = session if session is not None else take_session_token()
    app.state.session_token_setting = setting
    # Added first -> innermost.
    app.add_middleware(SessionTokenMiddleware, token=setting.token)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=RENDERER_ORIGINS,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    # Added last -> outermost: every request gets an id and one access line.
    app.add_middleware(RequestLoggingMiddleware)


def lifespan_session_warning(app: FastAPI) -> None:
    """One WARNING at boot when the backend has no session token to check:
    it then refuses every request (src/core/session_token.py)."""
    setting = getattr(app.state, "session_token_setting", None)
    message = startup_warning(setting) if setting is not None else None
    if message is not None:
        logger.warning(message)


def apply_inference_backend_preference() -> None:
    """Replace the auto-detected CUDA engine with CPU when the user asked for it.

    Runs AFTER the migrations and the catalog population, which is the earliest
    point where ``user_settings.inference_backend`` is guaranteed to exist and
    the latest point that still precedes any inference. ``ERUDI_FORCE_CPU``
    wins over the setting: the developer override already returned
    ``CPU_Engine`` from ``get_engine()`` and there is nothing left to swap.

    A no-op unless the selected engine is ``CUDA_Engine`` and the preference is
    ``"cpu"`` -- MLX has no CPU story on Apple Silicon and an already-CPU
    machine has nothing to change.

    A preference that cannot be read never stops the boot: the setting exists
    to REFUSE the GPU, so anything short of an explicit refusal keeps the
    detected engine, with one WARNING naming the reason.
    """
    from src.engines.cpu_engine import CPU_Engine
    from src.engines.cuda_engine import CUDA_Engine
    from src.domains.user_settings.repository import read_inference_backend

    if os.environ.get("ERUDI_FORCE_CPU"):
        return
    if config.LLM_Engine is not CUDA_Engine:
        return
    try:
        preference = read_inference_backend()
    except Exception as exc:
        logger.warning(
            "Could not read the inference backend preference, keeping CUDA_Engine: "
            f"{type(exc).__name__}: {exc}"
        )
        return
    if preference != "cpu":
        return
    logger.info("Inference backend preference is 'cpu': switching CUDA_Engine to CPU_Engine.")
    config.LLM_Engine = CPU_Engine


def apply_idle_unload_preference() -> None:
    """Give the engine that runs the Settings idle unload delay (#619).

    Runs AFTER ``apply_inference_backend_preference``: the delay is a class
    attribute, so it must land on the engine left once CUDA may have been
    swapped for CPU, and before the idle monitor starts. The settings PUT
    applies later changes to the same ``config.LLM_Engine``. The knowledge-base
    embedder is not governed by it: its dedicated child is released after a
    fixed 5 minutes unused (``embedder_child.EMBEDDER_IDLE_SECONDS``).
    """
    from src.domains.user_settings.repository import read_idle_unload_minutes

    config.LLM_Engine.set_idle_unload_minutes(read_idle_unload_minutes())


def emit_engine_notice(app: FastAPI) -> None:
    """Emit an ``engine_notice`` when the selected GPU cannot run our CUDA build.

    Two NVML reads (see ``src/engines/cuda_compatibility.py``); nothing is
    applied, the frontend renders the verdict and the user decides. Silent on
    every engine but CUDA, and silent when the machine checks out.

    The event goes out on the same newline-JSON stdout channel as the launcher's
    own lifecycle events, which ``frontend/src/main.js`` forwards wholesale to
    the renderer. ``app.state.emit_event`` overrides the emitter (tests capture
    it there, exactly as they capture phases through ``app.state.emit_phase``).
    """
    from src.engines.cuda_engine import CUDA_Engine

    if config.LLM_Engine is not CUDA_Engine:
        return
    notice = cuda_preflight_notice()
    if notice is None:
        return
    emit = getattr(app.state, "emit_event", None) or emit_event
    emit(notice)


def _log_seam_startup_check() -> None:
    """Say at boot whether an inference-mock seam is armed (#739, plan §3.2).

    WARNING ``inference mock active: <variables>`` when the smoke-build lock
    is open and a seam variable is set, INFO ``seam variable set but seam
    inactive: <variables>`` when one is set while the lock is closed (a
    release: release.yml's canary requires that line), and nothing when none
    is set (``src.core.build_flags.seam_startup_record``).
    """
    record = seam_startup_record()
    if record is not None:
        level, message = record
        logger.log(level, message)


async def _start_services(app: FastAPI, _phase) -> None:
    """The startup half of :func:`lifespan`, in boot order.

    ``_phase`` reports startup progress to the Electron loader (a no-op when
    run.py did not inject an emitter).
    """
    # Step 0: embedded PostgreSQL cluster — must precede any DB usage. On first
    # run this pays a one-time initdb (the long pole), so surface it explicitly.
    _phase("preparing_database")
    app.state.postgres = start_postgres(config.POSTGRES_DATA_DIR)
    # Step 1: bind the SQLAlchemy engine/session factory to the live cluster.
    init_database(app.state.postgres.sqlalchemy_url)
    config.LLM_Engine = BaseEngine.get_engine()
    # Step 4: migrate the schema to head (forward-only). Alembic is sync, so run
    # it off the event loop. Replaces create_all — which never altered an existing
    # (persisted) database — and auto-adopts pre-Alembic schemas (stamp baseline).
    _phase("running_migrations")
    await run_in_threadpool(run_migrations, app.state.postgres)
    # await delete_all_data()
    # Startup data (vars, cleanup, hardware) + the catalog reconciled from the
    # newest one on this computer, bundled or saved by the last refresh — zero
    # network, all inside startup_populate_database (#131, #163). A newer one is
    # looked for in the background, at the end of this function (#403).
    _phase("loading_catalog")
    arm_catalog_seam()
    await startup_populate_database()
    # The user may have REFUSED the auto-detected GPU. The preference lives
    # in the database, so it can only be read here: `get_engine()` runs
    # before `run_migrations`, where on the first boot after an upgrade the
    # column does not exist yet, and it cannot be moved later because
    # `startup_populate_database` reads `config.LLM_Engine.FORMAT_TAG`.
    # Swapping CUDA for CPU afterwards is safe precisely because both share
    # `FORMAT_TAG = "gguf"`: the catalog just reconciled under CUDA is
    # identical under CPU.
    await run_in_threadpool(apply_inference_backend_preference)
    # The idle unload delay, on that same engine (a class attribute: applied
    # before the swap it would sit on the class that lost).
    await run_in_threadpool(apply_idle_unload_preference)
    # Only now, on the engine that actually won, is the pre-flight meaningful:
    # a user who already chose CPU must not be nagged about their GPU.
    await run_in_threadpool(emit_engine_notice, app)
    # Windows/Linux: the fp32 e5 snapshot an earlier version downloaded for the
    # in-process embedder is dead weight once the bundled GGUF is in place.
    await run_in_threadpool(remove_obsolete_e5_snapshot)
    # Hybrid KB vector store (rag.kb_chunks) — AFTER the schema migration: its
    # cross-schema FKs reference the business tables.
    app.state.kb_store = init_kb_store(app.state.postgres)
    # LangGraph conversation-state checkpointer (AsyncPostgresSaver on the
    # same `erudi` database as the business schema), held open for the whole
    # app lifetime and exposed on app.state.checkpointer.
    checkpointer_cm = open_checkpointer(app.state.postgres.psycopg_url)
    app.state.checkpointer = await checkpointer_cm.__aenter__()
    # The DB watchdog may re-open the checkpointer on a resurrected cluster and
    # swap this CM (#162), so publish it on app.state and let shutdown close the
    # LIVE one rather than this now-possibly-stale local.
    app.state.checkpointer_cm = checkpointer_cm
    # The shell's applies a crash interrupted are finished, and its mirrors
    # left over deleted, before the work folders' orphan sweep below (#541).
    try:
        from src.shell.startup import recover_at_start

        await asyncio.to_thread(recover_at_start)
    except Exception as exc:
        logger.error(f"Startup recovery of the shell's work folders failed: {exc}", exc_info=exc)
    # Ephemeral conversations left over by a crash or a force-quit, and the
    # checkpointer threads whose conversation is gone (#428), before the
    # first request. A failed sweep does not stop the start: the leftovers
    # stay hidden from the history and the next start tries again.
    try:
        await sweep_at_start(app.state.checkpointer)
    except Exception as exc:
        logger.error(f"Startup sweep of ephemeral conversations failed: {exc}", exc_info=exc)
    # The approval cards that waited when Erudi was closed (#902) are closed
    # as interrupted, from ``tool_approvals``, before the first request: the
    # renderer's queue settle must find no paused step. Each conversation is
    # its own try (``close_interrupted_at_start``); this guards the read.
    try:
        await close_interrupted_at_start(app.state.checkpointer)
    except Exception as exc:
        logger.error(f"Closing the approval cards left waiting failed: {exc}", exc_info=exc)
    config.LLM_Engine.start_cleanup_task()
    # The memory brake's idle samples (every engine binds one).
    config.LLM_Engine.start_pressure_task()
    # DB watchdog: detect a dead embedded Postgres, resurrect it, expose db
    # state on /health (#162). Started AFTER init_database bound the live engine
    # (the disconnect hook attaches to it) and the checkpointer is on app.state.
    start_watchdog(app)
    # Post-ready backfill (#298): verify the tool-call wire capability of
    # models downloaded before the supports_tools_wire column existed. Each
    # verification loads a tokenizer (seconds per model), so it runs AFTER the
    # ready handshake in a threadpool — never inside the awaited boot sequence
    # (same non-blocking rationale as the post-ready resync of #109). Until a
    # row is verified it stays NULL and its KB turns route systematic. Nobody
    # awaits the task, so its failure is observed by a done callback: an
    # exception in an un-awaited asyncio.Task is otherwise lost.
    app.state.wire_backfill_task = asyncio.create_task(
        run_in_threadpool(backfill_wire_tools_startup)
    )
    app.state.wire_backfill_task.add_done_callback(_log_background_task_failure)
    # The weekly published model catalog (#403): looked for shortly after the
    # start, then once a day. The boot's own catalog write is over by now.
    start_catalog_refresh(getattr(app.state, "emit_event", None) or emit_event)
    # The MCP servers (#543) connect in the background: no request waits for
    # them, and one that fails says so where it is listed.
    app.state.mcp_start_task = asyncio.create_task(mcp_hub.start(), name="mcp_start")
    app.state.mcp_start_task.add_done_callback(_log_background_task_failure)
    # Boot is over: park every object it built (catalog, ORM metadata, routers) in the
    # permanent generation so the collector never scans them again (fewer, shorter
    # full collections; no effect on resident memory) (#621).
    gc.freeze()


# How long the shutdown's first step waits for the conversation work (#817):
# the turns are interrupted when the shutdown is requested and end like a
# Stop, which closes the thread (``runner.INTERRUPTED_WRITE_TIMEOUT_S``) and
# writes the answer row; a title or a compaction is only waited for. Covers a
# turn whose request uvicorn cancelled past its own graceful timeout, which
# persists in its ``finally`` while the lifespan already runs. Part of the
# shutdown budget shared with Electron (backend/tests/fixtures/shutdown_budget.json).
CONVERSATION_WORK_STOP_SECONDS = 15.0

# How long the shutdown waits for interrupted downloads before it stops the
# database they write to. run.py already interrupted them when the shutdown
# was requested and uvicorn waited for their tasks (a download is a request's
# background task), so this is a second, short chance.
DOWNLOAD_STOP_TIMEOUT_SECONDS = 3.0

# How long the shutdown waits for a model load in progress to stop (a load a
# stopped request left running in the background, or one a request still
# waits for), counted from the moment it was told to stop: the shutdown
# request (``run.request_shutdown``, ``request_load_stop``), so the wait
# overlaps uvicorn's and the conversation drain (``shutdown_budget.json``).
# Its thread sees the stop at its next check (a readiness poll, 0.4 s, or a
# /health request's 2 s timeout; a GGUF read on CUDA), then terminates the
# child it spawned.
LOAD_STOP_TIMEOUT_SECONDS = 5.0


def _log_background_task_failure(task: "asyncio.Task") -> None:
    """Done callback for fire-and-forget tasks: log a death at ERROR.

    Cancellation is the shutdown path and is not a failure.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error(f"Background task {task.get_name()} failed: {exc}", exc_info=exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan with startup and shutdown hooks.

    This async context manager orchestrates the full application lifecycle:
    - Startup: Engine selection, database initialization, cleanup task scheduling
    - Shutdown: Task cancellation, engine cleanup, resource deallocation

    Args:
        app: The FastAPI application instance (passed by FastAPI framework).

    Yields:
        None. Control is yielded to the FastAPI application for request handling.

    Raises:
        Exception: Propagates any exception during startup (database errors,
            engine initialization failures). Application will not start if
            startup fails.

    Example:
        ::

            from fastapi import FastAPI
            from src.core.api import lifespan

            app = FastAPI(lifespan=lifespan)
            # Engine initialized automatically on startup
            # Cleanup runs automatically on shutdown

    Note:
        The cleanup task runs every 30 seconds to free a model idle for longer
        than the Settings idle unload delay (5 minutes by default; never when
        the user picked Never). See BaseEngine.start_cleanup_task() for details.

    Lifecycle Flow:
        1. Start the embedded PostgreSQL cluster (postgres_runtime)
        2. Bind the SQLAlchemy engine/session factory (init_database)
        3. Select engine via platform detection (BaseEngine.get_engine)
        4. Migrate the schema to head (Alembic, forward-only)
        5. Seed database with default models (startup_populate_database)
        6. Apply the persisted inference-backend preference, then the idle
           unload delay to the engine that won, and run the CUDA pre-flight
           (apply_inference_backend_preference / apply_idle_unload_preference
           / emit_engine_notice)
        7. Open the LangGraph checkpointer (app.state.checkpointer), then
           finish the shell's applies a crash interrupted and delete its
           leftover mirrors (recover_at_start), then
           delete the ephemeral conversations a crash left over, the
           threads and the work folders whose conversation is gone
           (sweep_at_start), then close
           the approval cards left waiting at the last quit
           (close_interrupted_at_start)
        8. Start the cleanup background task (30s interval), the memory
           pressure monitor (60s interval), the catalog refresh (its first
           check a few seconds later, then daily) and the connections to the
           MCP servers, in the background
        9. Freeze the GC generations (``gc.freeze()``): boot objects are never
           scanned again
        10. **[YIELD]** → Application handles requests
        11. Shutdown: conversation turns interrupted (each ends like a Stop),
            the checkpoint prune and the catalog refresh cancelled, and every
            piece of conversation work awaited (bounded), the MCP servers
            stopping beside it → active
            downloads interrupted and their tasks awaited (bounded) → a
            catalog being written awaited (bounded from its cancel) → then,
            in reverse order: cleanup task → pressure
            monitor (awaited) → pending prefix-cache reset drained → model
            load in progress stopped (bounded) → engine → the cancelled
            checkpoint prune awaited (bounded from its cancel) → ephemeral
            conversations purged
            (bounded) → the KB embedder stopped, the shell's mirror
            deletions awaited beside it (bounded) → checkpointer → embedded
            PostgreSQL cluster last; finally
            ``app.state.services_stopped`` (a ``threading.Event`` run.py
            injects) is set, so the launcher bounds the process exit from
            there
    """
    # Before yield comes the startup code
    logger.info("==== Starting up... ====")
    _log_seam_startup_check()
    lifespan_session_warning(app)
    # Startup-progress phases for the Electron loader. run.py injects the emitter
    # on app.state (same process/stdout); absent (plain uvicorn in dev/tests) this
    # is a no-op. Phases are informational only — readiness is still the `ready`
    # event / a confirming health check, never a phase.
    _emit_phase = getattr(app.state, "emit_phase", None)

    def _phase(name: str) -> None:
        if _emit_phase is not None:
            _emit_phase(name)

    # A startup failure is logged HERE, with its traceback, before it
    # propagates: uvicorn reports "Application startup failed" through its own
    # logger, which writes to stderr and never to backend.log, so without this
    # record the backend log of a backend that would not start says nothing
    # about why. run.py then turns the dead server thread into a
    # CRASH_BEFORE_READY event for Electron.
    try:
        await _start_services(app, _phase)
    except Exception as exc:
        logger.error(f"Startup failed: {exc}", exc_info=exc)
        raise
    yield
    logger.info("==== Shutting down... ====")
    try:
        await _stop_services(app)
    finally:
        # run.py bounds the process exit from here: whatever thread is still
        # running (a transfer parked in a network read) is not worth waiting for.
        services_stopped = getattr(app.state, "services_stopped", None)
        if services_stopped is not None:
            services_stopped.set()


async def _shutdown_step(name: str, action) -> None:
    """One guarded step of the shutdown: ``action()``, awaited when it
    returns an awaitable (a coroutine, a task); a failure is logged and the
    shutdown goes on."""
    try:
        result = action()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        logger.error(f"Shutdown step {name} failed: {exc}", exc_info=exc)


async def _stop_kb_embedder_and_drain_mirrors() -> None:
    """The KB embedding child is not an engine: it has its own stop, in a
    thread because the terminate joins the child (bounded, up to ~7 s). The
    shell's mirrors still being deleted are waited for beside it (bounded,
    ``SHELL_MIRROR_DRAIN_SECONDS``; the next start deletes what is left),
    to the drain's end: its bound is shorter than the embedder's, so it adds
    nothing to a clean shutdown."""
    mirror_drain = asyncio.create_task(drain_shell_mirrors())
    try:
        await _shutdown_step("stop_kb_embedder", lambda: asyncio.to_thread(shutdown_embedder))
    finally:
        await _shutdown_step("drain_shell_mirrors", lambda: mirror_drain)


async def _stop_services(app: FastAPI) -> None:
    """The shutdown half of :func:`lifespan`.

    Each step is guarded: one that fails is logged (ERROR, with its
    traceback) and the next ones still run, so the embedded PostgreSQL
    cluster is stopped whatever came before it.

    ``app.state.services_stopping`` (a ``threading.Event`` run.py injects) is
    set first: the launcher stops waiting early for a server loop too stuck
    to get here (#817, ``run.wait_for_server``).
    """
    services_stopping = getattr(app.state, "services_stopping", None)
    if services_stopping is not None:
        services_stopping.set()

    step = _shutdown_step

    # The turns are interrupted, then a model load in progress is told to
    # stop (#818), as ``run.request_shutdown`` does (again here, for a
    # shutdown that did not come through it): after the turns, so a turn
    # still waiting for its load leaves on the interrupted path; before the
    # drain below, which a title loading the model would otherwise hold.
    await step("interrupt_active_turns", interrupt_active_turns)
    await step("request_load_stop", request_load_stop)
    # The prune of older checkpoints a turn left running (#815) is cancelled
    # now, without waiting: its batch in flight rolls back while the drain
    # runs, and the wait for it below is counted from here.
    await step("request_checkpoint_prune_cancel", request_checkpoint_prune_cancel)
    # So is the catalog refresh (#403): its transfer is dropped, and a catalog
    # being written is waited for below, before the database stops.
    await step("request_catalog_refresh_stop", request_catalog_refresh_stop)
    # The MCP servers stop beside the conversation work (#543): the turns were
    # just interrupted, and a call one still waits for ends in words. A local
    # server is a process, ended with everything it started (bounded,
    # ``MCP_STOP_SECONDS``, shorter than the drain below: it adds nothing). A
    # start still reading its list is dropped: the database stops too.
    if (starting := getattr(app.state, "mcp_start_task", None)) is not None:
        starting.cancel()
    mcp_stop = asyncio.create_task(mcp_hub.stop(), name="mcp_stop")
    # The conversation work FIRST (#817): a turn interrupted by the shutdown
    # persists its answer, and closes its thread, before the engine, the
    # checkpointer and the database stop under it.
    await step(
        "stop_conversation_work",
        lambda: stop_conversation_work(CONVERSATION_WORK_STOP_SECONDS),
    )
    await step("stop_mcp_servers", lambda: mcp_stop)
    # Then the downloads: a download task writes its progress and its outcome to
    # the database, and its transfer threads would otherwise hold the process
    # until the model is fully transferred (#706). Interrupted, a download
    # leaves its job row running and its partial files for the next start.
    await step(
        "stop_active_downloads", lambda: stop_active_downloads(DOWNLOAD_STOP_TIMEOUT_SECONDS)
    )

    def cancel_wire_backfill() -> None:
        task = getattr(app.state, "wire_backfill_task", None)
        if task is not None and not task.done():
            task.cancel()

    await step("stop_catalog_refresh", stop_catalog_refresh)
    await step("cancel_wire_backfill", cancel_wire_backfill)
    await step("stop_watchdog", stop_watchdog)
    await step("stop_cleanup_task", lambda: config.LLM_Engine.stop_cleanup_task())
    # The monitor's sample in flight finishes first (it is shielded), and a
    # reset a torn-down turn left behind is drained: the child is never
    # stopped under a request still talking to it.
    await step("stop_pressure_task", lambda: config.LLM_Engine.stop_pressure_task())
    await step("drain_pending_reset", drain_pending_reset)
    # A model load in progress is stopped, not waited for: its thread
    # terminates the child it spawned, and never sets a model the cleanup
    # below would miss.
    await step("stop_pending_load", lambda: stop_pending_load(LOAD_STOP_TIMEOUT_SECONDS))
    await step("engine_cleanup", lambda: config.LLM_Engine.cleanup())
    # The cancelled prune has ended (bounded from its cancel request above):
    # its batch rolled back and released the saver's lock before the purge
    # below and the checkpointer close.
    await step("cancel_checkpoint_prunes", cancel_checkpoint_prunes)
    # The ephemeral conversations still open when the app stops (#428), while
    # the checkpointer is still open to delete their threads.
    await step("purge_ephemeral_conversations", lambda: purge_at_shutdown(app.state.checkpointer))
    await _stop_kb_embedder_and_drain_mirrors()
    # The e5 tokenizer's idle reaper (src/ingestion/chunking.py). In a thread
    # because it joins the reaper (bounded, 5 s).
    await step("stop_e5_tokenizer", lambda: asyncio.to_thread(shutdown_tokenizer))
    await step("close_checkpointer", lambda: app.state.checkpointer_cm.__aexit__(None, None, None))
    await step("close_kb_store", close_kb_store)
    # Cluster stops LAST: every DB consumer above must be closed first.
    await step("stop_postgres", lambda: stop_postgres(app.state.postgres))
