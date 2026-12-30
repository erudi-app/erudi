"""Abstract base engine for multi-backend LLM inference.

This module provides the foundation for Erudi's multi-engine architecture,
supporting MLX (Apple Silicon), CUDA (NVIDIA GPUs), and CPU fallback.
The engine abstraction enables consistent model loading, quantization,
and streaming inference across different hardware backends.

Fonctionnalités:
- Automatic engine selection based on platform and hardware
- Singleton pattern with shared model state across requests
- Automatic memory cleanup after idle timeout
- Streaming token generation API
- Engine-format gate (FORMAT_TAG): only pre-built artefacts are ever loaded

Architecture:
    BaseEngine (ABC)
    ├── MLX_Engine (Apple Silicon)
    ├── CUDA_Engine (NVIDIA GPUs)
    └── CPU_Engine (Fallback)

Examples:
    Get appropriate engine for current platform:
        from src.engines.base_engine import BaseEngine
        engine_class = BaseEngine.get_engine()
        model, tokenizer = engine_class.get_model_and_tokenizer(
            llm_id="1",
            llm_local_path="backend/data/models/llama-7b"
        )

    Stream tokens (driven by the agent layer, not the engine):
        the model handle's ``base_url`` is consumed by ``ChatOpenAI`` in
        ``src.agents.model_factory``; the engine only spawns / probes /
        reaps the OpenAI-compatible server.

"""

import asyncio
import contextvars
from dataclasses import dataclass
import functools
import platform
import os
import threading
import time
from datetime import datetime, timedelta
from typing import Any, ClassVar, Optional, Tuple, Union, Type, Dict
from abc import ABC, abstractmethod, ABCMeta
from contextlib import asynccontextmanager
from pathlib import Path

from src.core.exceptions import (
    EngineBusyException,
    EngineException,
    LoadedModelChangedException,
    ModelLoadCancelledException,
)
from src.core.logging import logger
from src.engines.memory_brake import BrakeOutcome


class EngineMeta(ABCMeta):
    """Metaclass for Engine classes with custom repr."""

    def __repr__(cls):
        """Return human-readable engine class name.

        Returns:
            String representation like "LLM Engine: MLX_Engine".

        """
        return f"LLM Engine: {cls.__name__}"


# Exception class names pynvml raises on a machine that simply has no NVIDIA
# driver. Compared by name so the CPU build, which may not ship pynvml at all,
# never has to import it to know them.
_NO_NVIDIA_DRIVER_ERRORS = frozenset({"NVMLError_LibraryNotFound", "NVMLError_DriverNotLoaded"})

# How long ``try_generation_guard`` waits for the generation lock before it
# refuses (``EngineBusyException``): long enough to absorb the sub-second holds
# of the eviction-gauge and memory-pressure ticks, short enough that a refusal
# while an answer streams comes back at once. Its poll interval: the lock has
# no "free and nobody queued" event to wait on.
GENERATION_BUSY_WAIT_S = 2.0
_GENERATION_BUSY_POLL_S = 0.05

# Why an unload left a reload record (``BaseEngine._idle_unload``): the idle
# delay ran out, or the user pressed Unload. The next turn's ``memory_reload``
# event carries it as its ``reason`` (the memory brake's own reloads say
# ``memory``).
UNLOAD_REASON_IDLE = "idle"
UNLOAD_REASON_MANUAL = "manual"


# Who can hold the generation lock (``GenerationHolder.kind``).
HOLDER_CONVERSATION = "conversation"
HOLDER_ARENA = "arena"
HOLDER_TITLE = "title"
HOLDER_COMPACT = "compact"
HOLDER_UNLOAD = "unload"
HOLDER_MAINTENANCE = "maintenance"
# Not a holder of the lock: what ``generation_status`` reports while a model
# load a stopped request left running finishes in the background
# (``run_load_detached``) and nobody holds the lock.
HOLDER_LOAD = "load"


@dataclass(frozen=True)
class GenerationHolder:
    """Label of whoever holds the generation lock, read by
    ``GET /erudi/llms/generation/status``. Unlabelled takers (the monitor
    ticks) are ``maintenance``."""

    kind: str = HOLDER_MAINTENANCE
    conversation_id: Optional[int] = None


class _GenerationLock(asyncio.Lock):
    """The engine's generation lock, with its ``demand``: how many holders
    and waiters it has right now (raised before every acquisition through
    ``BaseEngine._acquire_generation_lock``, lowered when it ends: released,
    or cancelled while queued). ``locked()`` alone cannot say "busy":
    asyncio hands a released lock to the next waiter, which reads as free
    until that waiter runs."""

    def __init__(self) -> None:
        super().__init__()
        self.demand = 0
        # Who holds it now (None while free): set after the acquisition,
        # cleared when the holder leaves, whatever way it leaves.
        self.holder: Optional[GenerationHolder] = None
        # Labelled, non-maintenance acquisitions queued for it: what the
        # status endpoint reports as ``waiting`` (the monitor ticks queue on
        # the lock too and raise ``demand``, but are not work anyone waits on).
        self.waiting = 0


def _log_monitor_death(task: "asyncio.Task") -> None:
    """Done callback of a background monitor (the idle cleanup, the memory
    pressure monitor): a death nobody awaits is logged, under the task's name."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error(f"Background monitor {task.get_name()} died: {exc}", exc_info=exc)


# ---------------------------------------------------------------------------
# Prefix-cache resets: one shielded wait, one drain
# ---------------------------------------------------------------------------
#
# A prefix-cache reset (``MLX_Engine._reset_prefix_cache``: an optional
# barrier request, then ``POST /v1/cache/reset``) is blocking HTTP, so it runs
# in a worker thread. The child's ``clear()`` must never overlap a prefill, so
# the generation lock must not let anyone proceed while that thread runs --
# whatever tears down the task that started it:
#
# * Awaiting the thread directly is not enough: cancelling the awaiting task
#   cancels the executor future and returns while the thread still runs.
#   ``wait_shielded`` therefore loops on ``asyncio.shield`` until the task
#   is really done, and reports whether a cancellation arrived meanwhile.
# * anyio (Starlette's client-disconnect path) re-delivers a cancelled scope's
#   cancellation at EVERY await, so a bare shield loop would spin for the
#   whole wait. An ``anyio.CancelScope(shield=True)`` around the loop stops
#   the re-delivery; the inner ``asyncio.shield`` still absorbs a native
#   ``task.cancel()`` (LangGraph cancels its node tasks that way), which the
#   anyio scope alone does not stop.
# * The reset can run inside a LangGraph node task (compaction). The runner
#   consumes LangGraph from a child task it awaits before leaving the guard
#   (``src.agents.isolated_stream``), so the node finishes inside the guard.
#   As defense in depth for any holder that leaves the guard anyway, the
#   reset task is registered as ``BaseEngine._pending_reset``, and whoever
#   acquires the lock next (a turn, a title, an llms endpoint, an idle tick)
#   drains it before doing anything (``BaseEngine._acquire_generation_lock``),
#   and so does the shutdown, before it stops the child.
#
# The reset's outcome is logged once, by a done callback, and never re-raised
# into a caller: a reset never fails a turn.


def _log_reset_outcome(task: "asyncio.Task") -> None:
    """Done callback of a reset task: a reset that raised is logged once."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error(f"Prefix cache reset task failed: {exc}", exc_info=exc)


async def wait_shielded(task: "asyncio.Task") -> bool:
    """Wait until ``task`` is done, whatever cancellation arrives meanwhile.

    Returns whether a native cancellation of the CURRENT task was absorbed,
    so the caller can re-raise it once the wait is over. The task's own
    outcome is left to the caller (for a reset, ``_log_reset_outcome`` owns
    it). Also used by ``src.agents.isolated_stream`` to wait for the task
    that consumes the agent's LangGraph stream.
    """
    import anyio

    cancelled = False
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                # Ours (the outer wait was cancelled) unless the task itself
                # ended cancelled; either way, keep waiting until it is done.
                if not (task.done() and task.cancelled()):
                    cancelled = True
            except Exception:
                # The task's own failure: the task is done, and the caller
                # reads (or logs) its outcome from it.
                break
    return cancelled


async def run_reset_shielded(fn: Any) -> Any:
    """Run the blocking reset ``fn`` in a worker thread, shielded.

    Registers the thread's task as ``BaseEngine._pending_reset`` for the next
    lock acquirer to drain, waits for it through ``wait_shielded`` (a
    cancellation never returns early), then re-raises a cancellation that
    arrived meanwhile. Returns ``fn``'s result, or ``None`` when it raised
    (logged once by the done callback). Every prefix-cache reset path -- the
    claim of a conversation, the compaction reset and the memory brake's
    samples (``brake_point``: MLX may reset the cache or move the child's
    bound, the CPU engine may restart its child) -- goes through here.
    """
    task = asyncio.get_running_loop().create_task(asyncio.to_thread(fn))
    task.add_done_callback(_log_reset_outcome)
    BaseEngine._pending_reset = task
    cancelled = await wait_shielded(task)
    if BaseEngine._pending_reset is task:
        BaseEngine._pending_reset = None
    if cancelled:
        raise asyncio.CancelledError()
    if task.cancelled() or task.exception() is not None:
        return None
    return task.result()


async def drain_pending_reset() -> None:
    """Wait for an in-flight reset an earlier lock holder left behind.

    Called right after acquiring the generation lock, before the new holder
    does anything, and by the shutdown before it stops the child
    (``src.core.api.lifespan``). The reset task's outcome is never re-raised into this
    unrelated holder; a cancellation of the holder during the wait is
    re-raised once the reset thread has finished.
    """
    task = BaseEngine._pending_reset
    if task is None:
        return
    if task.get_loop() is not asyncio.get_running_loop():
        # Left behind by another (closed) event loop: nothing can still run
        # against this loop's child, and it cannot be awaited from here.
        BaseEngine._pending_reset = None
        return
    cancelled = await wait_shielded(task)
    if BaseEngine._pending_reset is task:
        BaseEngine._pending_reset = None
    if cancelled:
        raise asyncio.CancelledError()


# ---------------------------------------------------------------------------
# Model loads: detached from a stopped request, settled by the next holder
# ---------------------------------------------------------------------------
#
# Loading a model (spawn the child, wait for its /health, the chat-ping) is
# blocking and takes seconds -- tens of seconds for a large model read from a
# cold disk -- so it runs in a worker thread. A request stopped meanwhile (the
# user's Stop, a closed window) must settle at once: its interrupted answer
# written, the generation lock released. So the load is never awaited
# shielded: ``run_load_detached`` runs it as a task registered as
# ``BaseEngine._pending_load`` and returns as soon as its caller is
# cancelled, while the load goes on in the background. The next message most
# likely asks for the same model, and then pays only the rest of the load.
#
# A thread that may still spawn a child must never run beside another holder
# of the lock (two spawns, twice the memory, a race on ``cls._model``), so
# whoever acquires the lock next settles the pending load before doing
# anything (``settle_pending_load``, from ``_acquire_generation_lock``):
#
# * a holder that uses the same model (by id, or by weights folder: a KB
#   assistant and its base) or names none (the maintenance ticks) waits for it;
# * a holder that uses another model stops it, and so do an unload or a
#   delete of the model being loaded, and the shutdown (``stop_pending_load``).
#   The load's thread sees the stop at its next check (the engine's readiness
#   probe polls it), terminates the child it spawned and raises
#   ``ModelLoadCancelledException``, which is not a failure.
#
# Both waits are cancellable: a holder stopped while it waits leaves at once,
# and the load stays registered for the one after it. ``try_generation_guard``
# counts a load in the background as busy, unless it is the unload that stops
# it.

# The stop flag of the load running in this context: set by
# ``run_load_detached`` in the load's task, so its worker thread (which runs
# in a copy of that context) sees it, and nothing else does -- a memory-brake
# respawn, in another thread, is never stopped by it.
_LOAD_STOP: contextvars.ContextVar[Optional[threading.Event]] = contextvars.ContextVar(
    "erudi_load_stop", default=None
)


def load_stop_requested() -> bool:
    """Whether the model load running in this thread was asked to stop."""
    stop = _LOAD_STOP.get()
    return stop is not None and stop.is_set()


def raise_if_load_stopped() -> None:
    """Raise ``ModelLoadCancelledException`` when the model load running in
    this thread was asked to stop; a no-op anywhere else."""
    if load_stop_requested():
        raise ModelLoadCancelledException()


def _same_folder(a: Any, b: Any) -> bool:
    """Whether two weights folders are the same once resolved; False without
    both, and False when the filesystem refuses to resolve a side."""
    if not a or not b:
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (OSError, RuntimeError, ValueError):
        # A symlink loop, a refused lookup or an unparsable path: not the
        # same weights, like ``BaseEngine._artifact_under``.
        return False


@dataclass(frozen=True)
class ModelRef:
    """The model a holder of the generation lock uses: its ``llm.id`` and
    its weights folder (``llm.link``)."""

    llm_id: Any
    link: Any = None

    @classmethod
    def of(cls, llm: Any) -> "ModelRef":
        return cls(getattr(llm, "id", None), getattr(llm, "link", None))

    def same_model(self, other: "ModelRef") -> bool:
        """Same id, or the same weights folder (a KB assistant row and its
        base share one, #755)."""
        if self.llm_id is not None and self.llm_id == other.llm_id:
            return True
        return _same_folder(self.link, other.link)


@dataclass(eq=False)
class _PendingLoad:
    """A model load registered as ``BaseEngine._pending_load``."""

    task: "asyncio.Task"
    model: ModelRef
    # Who started it, for ``generation_status`` once it runs in the background.
    holder: GenerationHolder
    stop: threading.Event
    # Why the request that started it said the model reloads (the
    # ``memory_reload`` reason), or None: the next request for the same model,
    # waiting for this load, says it again.
    reload_reason: Optional[str] = None
    # Its caller was cancelled: nobody reads its outcome, so the done
    # callback says how it ended.
    detached: bool = False
    # ``time.monotonic()`` when it was told to stop, or None: the shutdown's
    # wait for it runs from then (``stop_pending_load``).
    stopped_at: Optional[float] = None


# How long a load that failed in the background is kept for the next request
# for its model (``BaseEngine._failed_load``): long enough for the message
# sent right after a Stop, short enough that a later message loads anew (the
# cause -- memory taken by another app, a driver -- may be gone by then).
FAILED_LOAD_TTL_S = 60.0


@dataclass(frozen=True)
class _FailedLoad:
    """A load that failed in the background, kept for the next request for
    its model (``BaseEngine._failed_load``) for ``FAILED_LOAD_TTL_S``."""

    model: ModelRef
    error: BaseException
    # ``time.monotonic()`` when it failed.
    at: float


def _end_pending_load(pending: _PendingLoad, task: "asyncio.Task") -> None:
    """Done callback of a load task: unregister it, and say how a load that
    finished in the background ended (its caller is gone, nobody else will).

    A stopped load is not a failure: whoever stopped it said so. A load that
    failed is kept as ``BaseEngine._failed_load``: the next request for the
    same model gets that error (and its failure code) without loading again,
    and logs it there; here it is one WARNING without the traceback."""
    if BaseEngine._pending_load is pending:
        BaseEngine._pending_load = None
    if task.cancelled():
        return
    exc = task.exception()
    if not pending.detached or isinstance(exc, ModelLoadCancelledException):
        return
    if exc is None:
        logger.info(f"Model {pending.model.llm_id} loaded in the background")
        return
    BaseEngine._failed_load = _FailedLoad(pending.model, exc, time.monotonic())
    logger.warning(
        f"Background load of model {pending.model.llm_id} failed: "
        f"{type(exc).__name__}: {exc}; the next request for it reports it"
    )


def _take_failed_load(model: ModelRef, *, consume: bool = True) -> Optional[BaseException]:
    """The error of a background load of ``model`` that failed less than
    ``FAILED_LOAD_TTL_S`` ago, taken once (``consume``: the caller reports it
    to the user; a title reads it and leaves it for the turn). A record left
    by another model, or past its time, is dropped: this request loads anew."""
    failed = BaseEngine._failed_load
    if failed is None:
        return None
    if not model.same_model(failed.model) or time.monotonic() - failed.at >= FAILED_LOAD_TTL_S:
        BaseEngine._failed_load = None
        return None
    if consume:
        BaseEngine._failed_load = None
    return failed.error


def _running_pending_load() -> Optional[_PendingLoad]:
    """The registered load while it still runs on this loop, else None (one
    left by a closed loop is forgotten: nothing of it runs against this
    loop's child)."""
    pending = BaseEngine._pending_load
    if pending is None:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    if pending.task.get_loop() is not loop:
        BaseEngine._pending_load = None
        return None
    return None if pending.task.done() else pending


def pending_load_serves(model: ModelRef) -> bool:
    """Whether a model load still runs for ``model`` (by id or weights)."""
    pending = _running_pending_load()
    return pending is not None and model.same_model(pending.model)


def load_in_progress() -> bool:
    """Whether a model load still runs. A maintenance tick skips its sample
    then: it must never hold the lock while it waits for a load, which would
    queue a turn of another model -- the one that stops the load -- behind
    it."""
    return _running_pending_load() is not None


def background_reload_reason(model: ModelRef) -> Optional[str]:
    """The ``memory_reload`` reason a stopped request said for ``model``,
    while its load goes on in the background (None otherwise): the next
    request for that model, which waits for the load, says it too."""
    pending = _running_pending_load()
    if pending is None or not pending.detached or not model.same_model(pending.model):
        return None
    return pending.reload_reason


async def run_load_detached(
    fn: Any,
    model: ModelRef,
    holder: Optional[GenerationHolder] = None,
    *,
    reload_reason: Optional[str] = None,
    report_failure: bool = True,
) -> Any:
    """Run the blocking model load ``fn`` in a worker thread, without making
    its caller's cancellation wait for it.

    The caller holds the generation lock. The load's task is registered as
    ``BaseEngine._pending_load``; returns ``fn``'s result, or raises its
    exception. Cancelled, the caller leaves at once and the load goes on in
    the background, until the next holder of the lock settles it
    (``settle_pending_load``). ``model`` is what it loads, ``holder`` who
    asked for it, ``reload_reason`` the ``memory_reload`` reason the request
    said (``background_reload_reason``). Every load a request starts goes
    through here: a turn's, a title's, a manual compaction's.

    A background load of ``model`` that failed less than
    ``FAILED_LOAD_TTL_S`` ago is not run again: its error is raised here
    (``_end_pending_load``), and taken when ``report_failure`` (the caller
    shows it to the user; a title, which falls back to its default name,
    leaves it for the turn).

    Once the backend is stopping (``request_load_stop``), no load starts:
    ``ModelLoadCancelledException`` at once, which each caller ends on like
    a load the shutdown stopped -- nothing loads into the conversation drain
    or past the hard limit.
    """
    if _shutdown_requested_at is not None:
        raise ModelLoadCancelledException("The model is not loaded: the app is shutting down.")
    failed = _take_failed_load(model, consume=report_failure)
    if failed is not None:
        raise failed
    stop = threading.Event()

    async def _load() -> Any:
        _LOAD_STOP.set(stop)
        return await asyncio.to_thread(fn)

    task = asyncio.get_running_loop().create_task(_load(), name=f"model-load-{model.llm_id}")
    pending = _PendingLoad(task, model, holder or GenerationHolder(), stop, reload_reason)
    task.add_done_callback(functools.partial(_end_pending_load, pending))
    BaseEngine._pending_load = pending
    try:
        await asyncio.wait({task})
    except asyncio.CancelledError:
        pending.detached = True
        if not task.done():
            logger.info(
                f"Model load of {model.llm_id} goes on in the background: its request was stopped"
            )
        raise
    return task.result()


def _stop_load(pending: _PendingLoad, reason: str) -> None:
    if pending.task.done() or pending.stop.is_set():
        return
    pending.stopped_at = time.monotonic()
    pending.stop.set()
    logger.info(f"Stopping the load of model {pending.model.llm_id}: {reason}")


_SHUTDOWN_REASON = "the app is shutting down"

# ``time.monotonic()`` when the backend was asked to stop
# (``request_load_stop``), or None: from then on no load starts
# (``run_load_detached``), and the shutdown's wait for a load runs from
# then at the latest (``stop_pending_load``). Never cleared in a process:
# the tests reset it (``tests/conftest.py``).
_shutdown_requested_at: Optional[float] = None


def request_load_stop() -> None:
    """Tell the model load in progress, if any, to stop because the backend
    is stopping. Safe from a signal handler and from any thread
    (``run.request_shutdown`` calls it right after it interrupted the
    conversation turns, so a turn still waiting for its load leaves on the
    interrupted path first): the stop is set on the load's loop, after the
    turns' interruptions already queued there, and said there. Its thread
    then ends at its next check, so a title loading the model never holds
    the shutdown's conversation drain; the lifespan waits for it later
    (``stop_pending_load``), bounded from this moment. It is remembered:
    a load that would start afterwards (a title, a compaction or an arena
    turn queued on the lock) is refused (``run_load_detached``)."""
    global _shutdown_requested_at
    if _shutdown_requested_at is None:
        _shutdown_requested_at = time.monotonic()
    pending = BaseEngine._pending_load
    if pending is None:
        return
    loop = pending.task.get_loop()
    if loop.is_closed():
        return
    try:
        on_loop = asyncio.get_running_loop() is loop
    except RuntimeError:
        on_loop = False
    if on_loop:
        _stop_load(pending, _SHUTDOWN_REASON)
        return
    try:
        loop.call_soon_threadsafe(_stop_load, pending, _SHUTDOWN_REASON)
    except RuntimeError:
        # The loop closed since the check above: nothing of the load runs.
        pass


async def settle_pending_load(model: Optional[ModelRef] = None, *, stop: bool = False) -> None:
    """Settle a model load an earlier lock holder left running in the
    background, before the new holder does anything.

    Called right after acquiring the generation lock
    (``BaseEngine._acquire_generation_lock``). ``model`` is the model the new
    holder uses. Without ``stop``, a load of another model is stopped, and a
    load of the same model (or any load, for a holder that names none) is
    waited for. With ``stop`` (an unload, a delete), a load of ``model`` (any
    load, without one) is stopped, and any other waited for. Either way the
    load's thread has ended on return. The wait is cancellable: the load
    stays registered for the next holder. Its outcome never reaches this
    unrelated holder.
    """
    pending = _running_pending_load()
    if pending is None:
        return
    same = model is None or model.same_model(pending.model)
    if stop and same:
        _stop_load(pending, "it is being unloaded")
    elif not stop and not same:
        _stop_load(pending, f"model {model.llm_id} is wanted instead")
    await asyncio.wait({pending.task})


async def stop_pending_load(timeout_s: float) -> None:
    """Stop the model load in progress, if any, and wait for its thread at
    most ``timeout_s`` seconds from the moment it was told to stop: the
    shutdown, before it stops the child.

    The wait runs from the latest of two moments: the shutdown request
    (``request_load_stop``) and the load's own stop (by the shutdown, or
    earlier by another model). A load the request already stopped has had
    the time since then: only what is left of ``timeout_s`` is waited for, so
    this wait overlaps uvicorn's and the conversation drain instead of
    adding to them (``tests/fixtures/shutdown_budget.json``); a load stopped
    long before and still running gets its full ``timeout_s`` from the
    request. The thread sees the stop at its next check and terminates the
    child it spawned. A load that outlasts the bound is one WARNING, and the
    shutdown goes on: its thread still terminates the child when it gets
    there, and the child's atexit handler covers the rest.
    """
    pending = _running_pending_load()
    if pending is None:
        return
    _stop_load(pending, _SHUTDOWN_REASON)
    marks = [t for t in (pending.stopped_at, _shutdown_requested_at) if t is not None]
    since = max(marks) if marks else time.monotonic()
    remaining = max(0.0, timeout_s - (time.monotonic() - since))
    done, _ = await asyncio.wait({pending.task}, timeout=remaining)
    if not done:
        logger.warning(
            f"The load of model {pending.model.llm_id} did not stop within "
            f"{timeout_s:g} s of being told to stop; shutting down without waiting for it"
        )


class BaseEngine(ABC, metaclass=EngineMeta):
    """Abstract base class for all LLM inference engines.

    Implements singleton pattern with shared model state, automatic cleanup,
    and platform-aware engine selection. Subclasses must implement backend-
    specific model loading and inference methods.

    Class Attributes:
        _model: Currently loaded model instance (shared across all engines).
        _tokenizer: Currently loaded tokenizer instance.
        _model_id: ID of the currently loaded model.
        _last_used: Timestamp of last model access for cleanup tracking.
        _generation_ended_at: ``time.monotonic()`` when the last generation
            released the lock (immune to a wall-clock jump).
        _cleanup_task: Async task monitoring idle time.
        _max_idle_time: Seconds of idle before automatic memory cleanup, or
            None to never unload an idle model. 300 until the lifespan applies
            the Settings delay (``set_idle_unload_minutes``).
        MODEL_MAPPING: Dictionary mapping model architectures to classes.

    Context windows -- two numbers that must never be confused:

    * ``max_context_tokens()`` is the **declared ceiling**: the window the
      configuration imposes on every spawn (``ERUDI_CTX`` when the user pinned
      one), or ``None`` when nothing is imposed. It exists before any model is
      loaded and never depends on which model is.
    * ``effective_context_tokens()`` is the **allocated window**: what the
      CURRENTLY LOADED child actually runs with, read from the live engine
      handle. It only exists while a child is up, differs per model AND per
      machine/memory state (llama-server's fit can shrink it below the model's
      trained window), and is therefore never stored in the database.

    Consumers that budget or warn against "the window" (compaction thresholds,
    the first-token watchdog, the UI's allocated-window display) must read the
    allocated window; only the sampling resolver's ``max_tokens_cap`` reads the
    declared ceiling, because it describes configuration, not a running child.

    Note:
        Do not instantiate directly. Use get_engine() to obtain the appropriate
        engine class, then call class methods for operations.

    """

    # --- Global shared state (unique across all engines) ---
    _model: Optional[Any] = None
    _tokenizer: Optional[Any] = None
    _model_id: Optional[int] = None
    _last_used: Optional[datetime] = None
    _generation_ended_at: Optional[float] = None

    # Serializes a full generation (model resolution + stream) on the
    # single-model engine. Lazily created and rebound per running loop so each
    # test (own loop) stays isolated; production has one loop -> one lock.
    # A ``_GenerationLock``: its ``demand`` lives on it, so each loop's lock
    # counts its own holders and waiters.
    _generation_lock = None
    _generation_lock_loop = None

    # The in-flight prefix-cache reset (an ``asyncio.Task`` around its worker
    # thread), or None. Class-level on ``BaseEngine`` like the lock it
    # completes: the next lock acquirer drains it before proceeding (see
    # ``run_reset_shielded`` / ``_acquire_generation_lock``).
    _pending_reset: ClassVar[Optional["asyncio.Task"]] = None
    # The model load in progress (``run_load_detached``), or None. Class-level
    # on ``BaseEngine`` like the reset: the next lock acquirer settles it
    # (``settle_pending_load``).
    _pending_load: ClassVar[Optional[_PendingLoad]] = None
    # A load that failed in the background, raised once to the next request
    # for its model (``run_load_detached``), or None.
    _failed_load: ClassVar[Optional[_FailedLoad]] = None

    # --- Lifecycle management ---
    _cleanup_task = None
    # The Settings idle delay in seconds (five minutes by default), None for
    # "Never". Written on the engine class that runs, by the lifespan and by
    # the settings PUT (``set_idle_unload_minutes``).
    _max_idle_time: ClassVar[Optional[int]] = 300
    # What the last idle-delay reap or manual unload unloaded, and why
    # (``{"model_id": ..., "reason": "idle" | "manual"}``), so the next turn
    # for that model can say why it reloads (``take_idle_reload``). Only
    # ``_cleanup_tick`` and ``unload`` write it; every other ``cleanup()``
    # (delete, shutdown, the brake's unload) clears it. A model switch does
    # not call ``cleanup()``: ``take_idle_reload`` drops a record found while
    # a model is loaded, which is what keeps a switch from being read as an
    # unload.
    _idle_unload: ClassVar[Optional[dict]] = None

    # HF library tag identifying THIS engine's runnable format ("mlx" / "gguf").
    # The catalog is built ONLY from repos carrying this tag (searched via
    # filter=FORMAT_TAG), so every catalog entry is runnable by construction —
    # no hand-maintained allowlist. Set per engine family.
    FORMAT_TAG = None

    @classmethod
    def max_context_tokens(cls) -> Optional[int]:
        """The DECLARED CEILING: the configured context window imposed on every
        spawn, or ``None`` when none is configured (the default everywhere).

        llama.cpp engines override this to return ``ERUDI_CTX`` when the user
        pinned one (then passed as ``-c``); MLX never imposes one. This is a
        configuration fact, not a runtime one -- for the window the loaded
        child actually runs with, read ``effective_context_tokens()``. The
        per-model sampling resolver (#388) caps ``max_tokens`` on this value
        when it exists."""
        return None

    @classmethod
    def effective_context_tokens(cls) -> Optional[int]:
        """The ALLOCATED WINDOW: the context window of the CURRENTLY LOADED
        child, in tokens, or ``None`` when no child is up or the window could
        not be read.

        Read from the live engine handle (``_model``): llama.cpp engines stamp
        it from the server's ``/props`` after boot (the CPU engine's ``-c``,
        sized from the RAM budget at spawn and reduced by its memory brake; on
        CUDA, llama-server's own fit, which may shrink it below the model's
        trained window when memory demands); MLX stamps the trained window it passed at spawn as
        the preflight bound, then lowers it to the memory bound once the
        child's base footprint is measured, when memory binds
        (``memory_bound_tokens``). Never persisted anywhere -- the same model
        gets a different window on a different machine or memory state, so the
        only truthful source is the running child."""
        model = cls._model
        if isinstance(model, dict):
            window = model.get("context_tokens")
            if isinstance(window, int) and not isinstance(window, bool) and window > 0:
                return window
        return None

    @classmethod
    def memory_bound_tokens(cls) -> Optional[int]:
        """The window the machine's MEMORY imposed on the loaded child, or
        ``None`` when memory is not what bounds it.

        Set by an engine whose child's window memory limits: MLX, which lowers
        its child's window to the memory ceiling after load, the CPU engine,
        which sizes ``-c`` from the RAM budget at spawn (never for a
        sliding-window model, whose window the budget over-estimates), and
        the CUDA engine, which sizes it from the VRAM budget at spawn; it then
        equals the allocated window. ``None`` means the model's own
        window binds (or the bound could not be applied): no memory notice, no
        memory wording on an overflow and no memory reason on a compaction
        apply."""
        return None

    @classmethod
    def memory_bound_footprint_bytes(cls) -> Optional[int]:
        """What a memory-bound child holds whatever the conversation does
        (the CPU engine's whole allocation at load: KV, compute, weights), the
        number the ``bound`` memory warning quotes when no per-token
        accounting exists; ``None`` here and on MLX, whose footprint grows
        with the conversation (``MemoryBudget.footprint_bytes``)."""
        return None

    @classmethod
    def chat_template_caps(cls, llm_id: Any = None, link: Any = None) -> dict:
        """What the CURRENTLY LOADED child reported about its chat template.

        llama.cpp engines stamp the server's ``chat_template_caps`` map on the
        handle during the one ``/props`` read at spawn -- nine booleans
        evaluated by llama.cpp's own symbolic execution of the template, of
        which ``supports_reasoning_effort`` drives the reasoning-effort lever.
        Engines whose server reports nothing (MLX) return an empty map, and so
        does a child that is down or serving another model.

        ``llm_id`` guards exactly that: capabilities belong to the artifact the
        child was spawned for, so a caller planning a turn for a DIFFERENT
        model gets nothing rather than the loaded model's answers -- unless
        ``link`` says that model's weights ARE the loaded artifact (a KB
        assistant and its base, #755): same artifact, same capabilities.
        """
        if cls._model_id == llm_id and cls.serves_other_weights(link):
            return {}
        if (
            llm_id is not None
            and cls._model_id != llm_id
            and not (link is not None and cls.serves_artifact_under(Path(link)))
        ):
            return {}
        model = cls._model
        if isinstance(model, dict):
            caps = model.get("chat_template_caps")
            if isinstance(caps, dict):
                return caps
        return {}

    # --- Prefix-cache ownership (no-ops; only MLX_Engine implements them) ---
    #
    # The MLX child keeps a prefix cache that must hold ONLY the current
    # conversation; the llama.cpp engines manage theirs elsewhere and write
    # nothing here. All five hooks are synchronous (the first two may do
    # blocking HTTP): the agent layer runs the first two through
    # ``run_reset_shielded``; ``forget_prefix`` only marks the owner, so it
    # is called outside the generation lock.

    @classmethod
    def claim_prefix(cls, owner: str) -> None:
        """Make the loaded child's prefix cache belong to ``owner``
        (``conv:<thread id>`` or ``arena``), resetting it when it held
        something else. No-op here."""
        return None

    @classmethod
    def on_history_rewritten(cls) -> None:
        """The conversation history was rewritten (compaction): the cached
        prefix is garbage. No-op here."""
        return None

    @classmethod
    def forget_prefix(cls, owner: str) -> None:
        """The history of ``owner`` was rewritten without the generation lock
        (a retract): the cached prefix may hold what was removed, and a reset
        now could overlap another holder's request, so the next claim -- under
        the lock -- resets it. Synchronous and non-blocking. No-op here."""
        return None

    @classmethod
    def note_stream_abandoned(cls, handle: Any) -> None:
        """A model stream against ``handle`` (the child it was built for) did
        not end normally. No-op here."""
        return None

    @classmethod
    def note_stream_completed(cls, handle: Any, started_at: float) -> None:
        """A model stream against ``handle``, whose request was sent after
        ``started_at`` (``time.monotonic()``), ended normally. No-op here."""
        return None

    # The MLX child's memory is MEASURED around every conversation and Arena
    # turn (``src.engines.memory_observations``); the llama.cpp engines
    # allocate their KV cache in full at load and measure nothing (the CPU
    # engine's ``begin_memory_window`` only tells its memory brake a turn
    # ran). All three hooks are synchronous (they read process counters, and
    # the last one writes a small file).

    @classmethod
    def begin_memory_window(cls) -> Any:
        """Open a measurement window on the loaded child for one turn; the
        returned token closes it (``end_memory_window``). No-op here."""
        return None

    @classmethod
    def note_call_usage(
        cls,
        handle: Any,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        has_images: bool = False,
    ) -> None:
        """One model call's server-reported usage, pushed by the chat client
        bound to ``handle``. No-op here."""
        return None

    @classmethod
    def note_call_start(cls, handle: Any, estimated_prompt_tokens: int) -> None:
        """A model call bound to ``handle`` is about to be sent, with the
        client's estimate of its size. No-op here."""
        return None

    @classmethod
    def end_memory_window(
        cls, token: Any, *, abandoned: bool = False, compaction_threshold: Optional[int] = None
    ) -> Any:
        """Close the window ``token`` opened and record what the turn used,
        with the compaction threshold of the conversation that ran it
        (``None``: an arena turn). No-op here."""
        return None

    # The memory brake (``src.engines.memory_brake``): MLX gives memory back
    # under pressure (its cache grows with the conversation); the CPU engine,
    # whose llama-server allocates its KV in full at load, respawns its child
    # with a smaller window. CUDA has none. Every hook is a no-op here;
    # ``brake_point`` is synchronous (it may do blocking HTTP, stop or restart
    # the child), so the agent layer runs it through ``run_reset_shielded``.

    @classmethod
    def brake_point(cls, point: str, *, llm_id: Any = None) -> BrakeOutcome:
        """Take the brake's sample at a safe point (``turn_start`` for
        ``llm_id``, ``turn_end``, ``idle``) and act on it. No-op here."""
        return BrakeOutcome()

    @classmethod
    def consume_brake_notice(cls) -> Optional[str]:
        """The brake's pending notice for the user, consumed. None here."""
        return None

    @classmethod
    def gpu_contention_state(cls) -> Optional[Dict[str, Any]]:
        """The last reading of whether another app is taking the graphics
        card from the loaded child (``active``, ``evicted_bytes``,
        ``device_free_bytes``, ``read_at``), cached: never a fresh read. Set
        on Windows by the CUDA engine; None here."""
        return None

    @classmethod
    def brake_reload_pending(cls, llm_id: Any, link: Any = None) -> bool:
        """Whether the next turn for ``llm_id`` reloads a model the brake
        unloaded (or, on the CPU engine, re-prefills a child it respawned).
        ``link`` names the model's weights, so a record left under a sibling
        id on the same artifact (#755) answers too. Never here."""
        return False

    @classmethod
    def start_pressure_task(cls) -> None:
        """Start the idle memory-pressure monitor. No-op here."""
        return None

    @classmethod
    async def stop_pressure_task(cls) -> None:
        """Stop the idle memory-pressure monitor and wait for it. No-op here."""
        return None

    # Stored model links that download fine but FAIL TO RUN on this engine
    # (e.g. a quantized checkpoint the loader can't read). Overridden per engine.
    # is_runnable() uses it to ban such models from the catalog for this hardware.
    KNOWN_BROKEN: frozenset = frozenset()

    @classmethod
    def community_search_kwargs(cls, term: str) -> dict:
        """`HfApi.list_models` kwargs to find models in THIS engine's runnable
        format across ALL of HF (any author), so community fine-tunes surface and
        are runnable by construction. Searches by the format TAG, not by org —
        e.g. ``filter="mlx"`` catches non-mlx-community quants the org never holds.
        An empty ``term`` is the global pass: filter by format only, ranked by
        downloads.

        ``expand`` pulls pipeline_tag + tags (alongside the downloads/likes the
        quality floor needs) in the one call, so the non-chat task filter (#242)
        can gate ASR/embedding/OCR/media-gen repos out of the derived catalog,
        plus ``gated`` so a repo the token-less app cannot download is dropped
        (``model_resolver.is_gated``), and ``createdAt`` so the card can show
        the repo's publication date (#561).
        """
        kwargs = {
            "filter": cls.FORMAT_TAG,
            "expand": ["pipeline_tag", "tags", "downloads", "likes", "gated", "createdAt"],
        }
        if term:
            kwargs["search"] = term
        return kwargs

    @classmethod
    def is_runnable(cls, link: str) -> bool:
        """Whether a catalog model (already engine-format by construction, since it
        came from a filter=FORMAT_TAG search) can actually run. The only exclusion
        is KNOWN_BROKEN — quants that load-crash on this engine. Compared without
        case: Hugging Face resolves repo ids case-insensitively, so a by-link
        download in another case reaches the same quant."""
        return link.casefold() not in {broken.casefold() for broken in cls.KNOWN_BROKEN}

    def __init__(self):
        """Prevent direct instantiation.

        Raises:
            RuntimeError: Always raised as engines use class methods only.

        """
        raise RuntimeError("Use the methods instead of instantiating")

    @classmethod
    def __repr__(cls):
        return f"LLM Engine: {cls.__name__}"

    # ======================= COMMON API CONTRACT =======================
    @classmethod
    @abstractmethod
    def get_model_and_tokenizer(
        cls, llm_id: str, llm_local_path: Union[str, Path], *args
    ) -> Tuple[Any, Any]:
        """Load or retrieve cached model and tokenizer for inference.

        Implements singleton pattern: returns cached model if already loaded
        for the given llm_id, otherwise loads from disk. Thread-safe.

        Args:
            llm_id: Unique identifier for the model (used for caching).
            llm_local_path: Path to the model directory on disk.
            *args: Engine-specific loading arguments (e.g., device, dtype).

        Returns:
            Tuple of (model, tokenizer) ready for inference.

        Raises:
            EngineException: If model loading fails.
            FileNotFoundError: If model path doesn't exist.

        Examples:
            from src.engines.base_engine import BaseEngine
            engine = BaseEngine.get_engine()
            model, tokenizer = engine.get_model_and_tokenizer(
                llm_id="1",
                llm_local_path="backend/data/models/llama-7b"
            )

        """
        pass

    # ======================= TOOL-CALLING CAPABILITY =======================
    @classmethod
    def _load_capability_tokenizer(cls, local_path: Union[str, Path]) -> Any:
        """Load a tokenizer for static tool-calling detection (engine-specific).

        Returns a tokenizer-like object exposing ``apply_chat_template``, or
        raises if the artifact cannot be read. Overridden per engine: MLX loads
        the HuggingFace directory with ``transformers``, llama.cpp reads the
        template from the GGUF header and renders it with ``jinja2``
        (``engines.gguf_chat_template``).
        ``compute_supports_tools`` treats any failure here as "not tool-capable".
        """
        raise NotImplementedError

    @classmethod
    def assert_complete_artifact(cls, local_path: Union[str, Path]) -> None:
        """Raise ``EngineException`` unless the model on disk has everything a
        load needs, as far as its files tell: asked before it replaces another
        model, which is then deleted (``src.domains.llms.update_steps``).
        Loads nothing. The base accepts everything; the engines override it."""

    @classmethod
    def compute_supports_tools(cls, local_path: Union[str, Path]) -> bool:
        """Static tool-calling capability of the model at ``local_path``.

        Computed once at post-download time from the model's chat template by
        differential rendering (see ``engines.tool_capability``): no inference,
        no runtime probe. Any failure (unreadable artifact, missing template)
        returns ``False`` so the model routes through the systematic KB path —
        the capability is never assumed.
        """
        from src.engines.tool_capability import tokenizer_declares_tools

        try:
            tokenizer = cls._load_capability_tokenizer(local_path)
        except Exception:
            # exc_info matters: a missing dependency in the frozen build (the
            # gguf package, #171) is indistinguishable from an unreadable model
            # without the underlying exception in the log.
            logger.warning(
                f"[{cls.__name__}] tool-calling detection: could not load a "
                f"tokenizer for {local_path}; treating as not tool-capable",
                exc_info=True,
            )
            return False
        if tokenizer is None:
            return False
        return tokenizer_declares_tools(tokenizer)

    @classmethod
    def compute_wire_tools(cls, local_path: Union[str, Path]) -> Optional[bool]:
        """Verified tool-call WIRE capability of the model at ``local_path`` (#298).

        ``compute_supports_tools`` says the chat template DECLARES tools; this
        says the engine's local server actually parses the model's tool-call
        output into a structured call the agent executes — a per-model wire
        property (#273 matrix): a template matching no parser streams the call
        as raw text (swallowed answer, #295) or leaks JSON to the user.

        Engine-specific: MLX runs mlx-vlm's own parser inference on the chat
        template; llama.cpp engines trust the ``--jinja`` generic fallback for
        any usable template. The base default is ``None`` (unverified) so an
        engine without an implementation never routes a KB turn agentic.
        """
        return None

    @classmethod
    def model_supports_vision(cls, local_path: Union[str, Path]) -> Optional[bool]:
        """Whether the model at ``local_path`` accepts image input (#133).

        Deterministic, no model load: llama.cpp engines look for an ``mmproj``
        projector, MLX reads ``config.json``. Returns ``None`` when the engine
        cannot decide; the runtime treats ``None`` as not vision-capable (#212):
        images are stripped unless the capability is an explicit ``True``,
        and the user is notified when the current turn carried an image.
        """
        return None

    @classmethod
    def model_reads_one_image(cls, local_path: Union[str, Path]) -> bool:
        """Whether the server reads at most ONE image per request for the
        model at ``local_path`` (a family mlx-vlm lists in its
        ``SINGLE_IMAGE_ONLY_MODELS``: it raises on a second image). Such a
        model is sent the last image of its conversation only. No model
        load. The base default -- llama.cpp reads every image -- is False.
        """
        return False

    @classmethod
    def image_token_rule(cls, local_path: Union[str, Path]):
        """How the model at ``local_path`` counts an image
        (``src.engines.image_tokens.ImageTokenRule``), read from its own
        files, no model load: MLX from the snapshot's processor
        configuration, llama.cpp from the ``mmproj`` projector's header. The
        base default -- and any model these cannot read -- is the unknown
        rule (2,048 tokens per image, an over-estimate)."""
        from src.engines.image_tokens import UNKNOWN_RULE

        return UNKNOWN_RULE

    # ======================= HARDWARE DETECTION & EVALUATION =======================
    @classmethod
    @abstractmethod
    def get_hardware_info(cls) -> Dict[str, Any]:
        """Get comprehensive hardware information for this backend.

        Returns detailed hardware specifications including CPU, GPU/accelerator,
        memory, and platform-specific details. Implementation varies by backend:
        - MLX: Apple Silicon chip model, unified memory, MPS availability
        - CUDA: NVIDIA GPU model, CUDA cores, separate VRAM
        - CPU: Processor model, core count, system RAM

        Returns:
            Dict containing hardware specifications with the following structure:
            {
                "system": {
                    "platform": str,  # "Darwin", "Linux", "Windows"
                    "platform_version": Optional[str],
                    "machine": str,  # "arm64", "x86_64", etc.
                    "processor": str
                },
                "cpu": {
                    "model": str,
                    "architecture": str,
                    "total_cores": int,
                    "logical_cores": int,
                    "is_apple_silicon": bool,  # MLX only
                    "performance_cores": Optional[int],  # MLX only
                    "efficiency_cores": Optional[int],  # MLX only
                },
                "memory": {
                    "total_memory_gb": float,
                    "available_memory_gb": float,
                    "memory_pressure": float,  # 0.0-1.0
                    "memory_type": str,  # "unified" (MLX) or "system" (CPU/CUDA)
                },
                "gpu": {
                    "gpu_name": str,
                    "gpu_cores": Optional[int],  # MLX: GPU cores, CUDA: CUDA cores
                    "memory_bandwidth_gbs": Optional[float],
                    "vram_total_gb": Optional[float],  # CUDA only
                    "vram_available_gb": Optional[float],  # CUDA only
                    "compute_capability": Optional[str],  # CUDA only
                    "cuda_version": Optional[str],  # CUDA only
                    "mps_supported": Optional[bool],  # MLX only
                    "unified_memory": bool,  # True for MLX, False for CUDA/CPU
                },
                "accelerator": {  # MLX only
                    "neural_engine_tops": Optional[float],
                    "architecture": Optional[str],  # "3nm", "5nm", etc.
                },
                "storage": {
                    "total_gb": float,
                    "available_gb": float,
                    "usage_percentage": float
                },
                "backend_type": str,  # "mlx", "cuda", or "cpu"
                "timestamp": float
            }

        Raises:
            EngineException: If hardware detection fails critically.

        Note:
            Implementation should handle errors gracefully and return fallback
            values rather than raising exceptions for non-critical failures.

        Examples:
            >>> engine = BaseEngine.get_engine()
            >>> hw_info = engine.get_hardware_info()
            >>> print(f"GPU: {hw_info['gpu']['gpu_name']}")
            >>> print(f"Total Memory: {hw_info['memory']['total_memory_gb']} GB")

        """
        pass

    @classmethod
    @abstractmethod
    def get_performance_evaluation(cls) -> Dict[str, Any]:
        """Calculate comprehensive performance metrics and scores for this backend.

        Evaluates hardware capabilities and returns performance scores for
        inference workloads. Scoring methodology varies by backend but results
        are normalized to 0-100 scale for cross-platform comparison.

        Scoring Components:
            - **Inference Score**: Optimized for generation speed and latency.
              Weights: GPU/accelerator compute (35-60%), memory bandwidth (20-30%),
              memory capacity (10-30%), CPU (5-10%).

        Returns:
            Dict containing performance metrics and scores:
            {
                # Hardware identification
                "backend_type": str,  # "mlx", "cuda", "cpu"
                "accelerator_name": str,  # GPU/chip model
                "cpu_model": str,

                # Memory metrics
                "total_memory_gb": float,
                "available_memory_gb": float,
                "memory_bandwidth_gbs": Optional[float],

                # Storage metrics
                "disk_total_gb": float,
                "disk_available_gb": float,

                # Compute metrics
                "estimated_tflops": Optional[float],  # GPU compute power
                "compute_units": Optional[int],  # GPU cores or CUDA cores
                "cpu_performance_units": float,

                # Backend-specific metrics
                "neural_engine_tops": Optional[float],  # MLX only
                "cuda_version": Optional[str],  # CUDA only
                "compute_capability": Optional[str],  # CUDA only
                "architecture": Optional[str],  # MLX: "3nm", CUDA: "Ampere"

                # Performance scores (0-100)
                "global_inference_score": float,
                "global_inference_label": str,  # "Very Good", "Good", "Medium", "Poor"
                "gpu_score": float,
                "cpu_score": float,
                "memory_score": float,

                # Technical details
                "unified_memory": bool,
                "accelerator_available": bool,
                "system_platform": str,

                # Performance breakdown for debugging
                "performance_breakdown": {
                    "compute_score": float,
                    "memory_bandwidth_score": float,
                    "memory_capacity_score": float,
                    "cpu_performance_score": float,
                    # Backend-specific breakdown
                }
            }

        Raises:
            EngineException: If evaluation fails critically.

        Note:
            Scores are platform-specific estimates based on hardware specs.
            Returns fallback scores if evaluation fails rather than raising.

        Examples:
            >>> engine = BaseEngine.get_engine()
            >>> eval_result = engine.get_performance_evaluation()
            >>> print(f"Inference: {eval_result['global_inference_score']}/100")

        """
        pass

    @classmethod
    @abstractmethod
    def get_flat_hardware_data(cls) -> Dict[str, Any]:
        """Get hardware data in flat format compatible with HardwareProfile entity.

        Returns hardware specifications as a flat dictionary ready for direct
        insertion into the HardwareProfile database entity. Combines and flattens
        data from get_hardware_info() and get_performance_evaluation().

        Returns:
            Dict with keys matching HardwareProfile columns:
            {
                # Common fields (all backends)
                "backend_type": str,  # "mlx", "cuda", "cpu"
                "cpu_model": str,
                "total_memory_gb": float,
                "available_memory_gb": float,
                "disk_total_gb": float,
                "disk_available_gb": float,
                "global_inference_score": float,
                "global_inference_label": str,
                "cpu_score": float,
                "memory_score": float,
                "gpu_score": float,
                "system_platform": str,
                "architecture": Optional[str],
                "estimated_tflops": Optional[float],
                "memory_bandwidth_gbs": Optional[float],
                "cpu_performance_units": Optional[float],
                "performance_breakdown": dict,

                # MLX-specific fields
                "mlx_chip_model": Optional[str],
                "mlx_gpu_cores": Optional[int],
                "mps_available": Optional[bool],
                "neural_engine_tops": Optional[float],
                "unified_memory": Optional[bool],
                "gpu_name": Optional[str],

                # CUDA-specific fields
                "cuda_cores": Optional[int],
                "cuda_version": Optional[str],
                "compute_capability": Optional[str],
                "vram_total_gb": Optional[float],
                "vram_available_gb": Optional[float],
            }

        Raises:
            EngineException: If hardware data collection fails.

        Note:
            This method provides a single point of access for hardware data
            in the format expected by the database layer, eliminating the need
            for manual flattening in service layers.

        Examples:
            >>> engine = BaseEngine.get_engine()
            >>> data = engine.get_flat_hardware_data()
            >>> profile = HardwareProfile(**data)  # Direct instantiation
            >>> db.add(profile)

        """
        pass

    # ======================= COMMON INFRASTRUCTURE =======================
    @classmethod
    def get_engine(cls) -> Type["BaseEngine"]:
        """Select and return appropriate engine class for current platform.

        Automatically detects OS and hardware to choose the optimal backend:
        - macOS ARM (M1/M2/M3): MLX_Engine
        - macOS Intel: CPU_Engine
        - Linux/Windows with CUDA: CUDA_Engine
        - Linux/Windows without CUDA: CPU_Engine

        Returns:
            The engine class (not an instance) appropriate for this system.

        Raises:
            EngineException: If no suitable engine can be determined.

        Examples:
            from src.engines.base_engine import BaseEngine
            engine_class = BaseEngine.get_engine()
            print(f"Using: {engine_class}")  # e.g., "LLM Engine: MLX_Engine"

        """
        from src.engines.mlx_engine import MLX_Engine
        from src.engines.cpu_engine import CPU_Engine
        from src.engines.cuda_engine import CUDA_Engine

        system = platform.system().lower()  # mac, linux, windows
        machine = platform.machine().lower()  # arm64, x86_64, etc.
        llm_engine = None

        try:
            # Testing override: ERUDI_FORCE_CPU=1 bypasses GPU detection entirely.
            # Use this to validate CPU fallback on a GPU machine without disabling hardware.
            if os.environ.get("ERUDI_FORCE_CPU"):
                logger.info("[ERUDI_FORCE_CPU] Forcing CPU_Engine - GPU detection skipped.")
                return CPU_Engine

            if system == "darwin":  # MacOS
                if "arm" in machine:
                    llm_engine = MLX_Engine
                elif "x86" in machine:
                    llm_engine = CPU_Engine
            elif system in ("linux", "windows"):
                cuda_present = False
                try:
                    import pynvml as nv

                    nv.nvmlInit()
                    cuda_present = nv.nvmlDeviceGetCount() > 0
                except ImportError:
                    # A CPU build ships without pynvml: expected, not a defect.
                    logger.info("pynvml is not installed; using CPU_Engine.")
                except Exception as e:
                    if type(e).__name__ in _NO_NVIDIA_DRIVER_ERRORS:
                        # No NVIDIA driver on this machine: the ordinary way a
                        # CPU-only PC boots, not a fallback worth a warning.
                        logger.info(f"No NVIDIA driver ({e}); using CPU_Engine.")
                    else:
                        # A driver that is present but broken. The user lands
                        # on the processor without being told why unless this
                        # record says so.
                        logger.warning(
                            f"NVIDIA detection failed ({type(e).__name__}: {e}); "
                            f"using CPU_Engine.",
                            exc_info=True,
                        )
                if cuda_present:
                    llm_engine = CUDA_Engine
                else:
                    llm_engine = CPU_Engine
                    logger.info(f"System: {system} and CUDA not available.")
            logger.info(f"Engine chosen: {llm_engine}")
            if llm_engine is None:
                raise RuntimeError(f"no engine matches system={system!r} machine={machine!r}")
            return llm_engine
        except Exception as e:
            raise EngineException(
                message="Error selecting the LLM Engine.",
                trace=f"{type(e).__name__}: {e}",
            )

    @classmethod
    def _should_cleanup(cls) -> bool:
        # `_last_used is None` means the model was never loaded or was just
        # cleaned up (`cleanup()` is the only writer that nulls it;
        # `generation_guard` only ever stamps a fresh timestamp, on release).
        # Returning False here just declines to reap when there is nothing
        # loaded to reap. The mid-generation reap protection is NOT this
        # sentinel: it is the shared generation LOCK, which `_cleanup_tick`
        # acquires too, so cleanup cannot run while a generation holds it.
        # The tick's pre-check reads this without the lock, so another thread
        # may run `cleanup()` at any moment: `_last_used` is read once.
        # A delay of None is the Settings "Never": an idle model stays.
        last_used = cls._last_used
        max_idle = cls._max_idle_time
        if last_used is None or cls._model is None or max_idle is None:
            return False
        return datetime.now() - last_used > timedelta(seconds=max_idle)

    @classmethod
    def set_idle_unload_minutes(cls, minutes: int) -> None:
        """Apply the Settings idle delay to this engine class: ``minutes`` of
        idle before the model is unloaded, 0 for never.

        Called on the engine that actually runs (``config.LLM_Engine``, after
        the lifespan's CUDA-to-CPU swap) at boot and on every settings PUT
        that carries the delay, so a change applies without a relaunch. The
        next idle tick (every ``_cleanup_interval_s``) reads it.
        """
        cls._max_idle_time = minutes * 60 if minutes else None
        delay = f"{minutes} min" if minutes else "never"
        logger.info(f"[{cls.__name__}] Idle unload delay: {delay}")

    @classmethod
    def _should_not_reload_model(cls, llm_id: str) -> bool:
        return llm_id == cls._model_id and cls._model is not None and cls._tokenizer is not None

    @classmethod
    def _return_cached_model_and_tokenizer(cls) -> Tuple[Any, Any]:
        cls._last_used = datetime.now()
        logger.debug(f"Using cached model {cls._model_id}")
        return cls._model, cls._tokenizer

    @classmethod
    def _generation_lock_for_running_loop(cls) -> "_GenerationLock":
        """Return the generation lock bound to the current running loop.

        Recreated if the running loop changed so tests (each with their own
        loop) stay isolated; in production there is exactly one loop, so the
        lock is created once and shared across all engine classes. Its
        demand counter is recreated with it.
        """
        loop = asyncio.get_running_loop()
        if BaseEngine._generation_lock is None or BaseEngine._generation_lock_loop is not loop:
            BaseEngine._generation_lock = _GenerationLock()
            BaseEngine._generation_lock_loop = loop
        return BaseEngine._generation_lock

    @classmethod
    @asynccontextmanager
    async def _acquire_generation_lock(
        cls,
        holder: Optional[GenerationHolder] = None,
        *,
        model: Optional[ModelRef] = None,
        stop_load: bool = False,
        settle_load: bool = True,
    ):
        """THE way to take the generation lock: acquire, then drain.

        Used by ``generation_guard``, ``try_generation_guard`` and the idle
        tick alike. Right after acquiring, an in-flight prefix-cache reset
        left by an earlier holder is drained (``drain_pending_reset``) before
        the new holder gets control -- so no prefill, title, model swap or
        reap can start while an orphan reset thread still talks to the child.
        Then a model load a stopped request left running is settled
        (``settle_pending_load``): waited for when the holder uses the same
        ``model`` or names none, stopped when it uses another, or when
        ``stop_load`` (an unload, a delete) names it. A maintenance tick
        passes ``settle_load=False`` and returns at once when a load runs
        (``load_in_progress``): it never holds the lock while it waits for
        one.

        The lock's demand counter covers the whole acquisition, queued time
        included: raised before the acquire, lowered in a ``finally`` on the
        SAME lock object -- a turn cancelled while queued (a client
        disconnect) never leaves it raised, and a holder of an older loop's
        lock never lowers the current one's. It never goes below zero.
        """
        lock = cls._generation_lock_for_running_loop()
        lock.demand += 1
        counted = holder is not None and holder.kind != HOLDER_MAINTENANCE
        if counted:
            lock.waiting += 1
        try:
            async with lock:
                if counted:
                    lock.waiting = max(0, lock.waiting - 1)
                    counted = False
                lock.holder = holder or GenerationHolder()
                try:
                    await drain_pending_reset()
                    if settle_load:
                        await settle_pending_load(model, stop=stop_load)
                    yield
                finally:
                    lock.holder = None
        finally:
            lock.demand = max(0, lock.demand - 1)
            if counted:
                # Cancelled while queued: it never reached the holder branch.
                lock.waiting = max(0, lock.waiting - 1)

    @classmethod
    def generation_status(cls) -> dict:
        """Who holds the generation lock and how many wait for it.

        Takes nothing and changes nothing: it reads the lock and its loop
        as they are, and answers "not busy" when there is no lock yet or it
        belongs to another loop. ``waiting`` counts the labelled
        acquisitions other than ``maintenance`` (the ticks queue on the lock
        too but are not work anyone waits on). A ``maintenance`` hold lasts
        well under a second: treat it as transient. ``busy`` with a null
        ``holder`` can show for a moment between two holders (the lock is
        handed to the next waiter, which has not run yet).

        A model load a stopped request left running in the background
        (``run_load_detached``) keeps the engine busy: while nobody holds the
        lock, the holder reads ``load``, with the ``conversation_id`` of the
        request that started it (null for one outside a conversation).
        """
        lock = BaseEngine._generation_lock
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if lock is None or BaseEngine._generation_lock_loop is not loop:
            return {"busy": False, "holder": None, "waiting": 0}
        holder = lock.holder
        pending = BaseEngine._pending_load
        loading = (
            pending is not None
            and pending.detached
            and pending.task.get_loop() is loop
            and not pending.task.done()
        )
        if holder is None and loading:
            holder = GenerationHolder(HOLDER_LOAD, pending.holder.conversation_id)
        busy = lock.locked() or lock.demand > 0 or loading
        return {
            "busy": busy,
            "holder": (
                {"kind": holder.kind, "conversation_id": holder.conversation_id} if holder else None
            ),
            "waiting": lock.waiting if busy else 0,
        }

    @classmethod
    @asynccontextmanager
    async def generation_guard(
        cls,
        holder: Optional[GenerationHolder] = None,
        *,
        model: Optional[ModelRef] = None,
        stop_load: bool = False,
    ):
        """Serialize a full generation and suppress idle cleanup for its duration.

        The agent layer wraps model resolution + the entire token stream in this
        guard so that:
          - concurrent requests for different models can't thrash the
            single-model engine subprocess (they serialize on one asyncio lock);
          - the idle-cleanup tick (``_cleanup_tick``) shares this SAME lock, so
            it cannot run — let alone reap the model — while a generation is in
            flight. It waits until the guard exits, by which point the idle
            clock has been refreshed, so no mid-generation teardown is possible.

        This is the engine-level home of the invariant that ``generate_stream``
        used to carry; it lives here (not in the agent layer) to keep subprocess
        lifecycle and concurrency inside the engine encapsulation.

        The lock is taken through ``_acquire_generation_lock``, which first
        drains a prefix-cache reset an earlier holder left running, then
        settles a model load one left running: ``model`` is the model this
        holder uses (a load of it is waited for, a load of another stopped),
        ``stop_load`` stops a load of it instead (a delete).
        """
        lock = cls._generation_lock_for_running_loop()
        # Contention diagnostic: another generation (or the cleanup tick)
        # holds the lock right now — measure how long this request waits.
        wait_start_s = time.perf_counter()
        contended = lock.locked()
        async with cls._acquire_generation_lock(holder, model=model, stop_load=stop_load):
            if contended:
                wait_ms = (time.perf_counter() - wait_start_s) * 1000
                logger.debug(
                    f"[{cls.__name__}] generation_guard waited {wait_ms:.0f}ms "
                    f"for the generation lock (model={cls._model_id})"
                )
            logger.info(f"[{cls.__name__}] generation_guard acquired (model={cls._model_id})")
            held_start_s = time.perf_counter()
            try:
                yield
            finally:
                # Restart the idle clock from the end of the generation.
                cls._last_used = datetime.now()
                cls._generation_ended_at = time.monotonic()
                held_ms = (time.perf_counter() - held_start_s) * 1000
                logger.info(
                    f"[{cls.__name__}] generation_guard released "
                    f"(model={cls._model_id}, held {held_ms:.0f}ms)"
                )

    @classmethod
    @asynccontextmanager
    async def try_generation_guard(
        cls,
        holder: Optional[GenerationHolder] = None,
        *,
        model: Optional[ModelRef] = None,
        stop_load: bool = False,
    ):
        """``generation_guard`` for an action that must not queue behind one.

        The engine is busy while the lock is held OR anyone waits for it
        (the lock's ``demand``): a turn queued behind the holder is handed
        the lock on release and must not be overtaken. A model load running
        in the background (``run_load_detached``) is busy too, except for
        the holder that stops it: ``stop_load`` with a ``model`` it loads
        (the Unload button), and the acquisition then stops it
        (``settle_pending_load``). Busy is waited out
        for at most ``GENERATION_BUSY_WAIT_S`` (the sub-second holds of the
        eviction-gauge and pressure ticks), then refused with
        ``EngineBusyException`` (409). Free, the lock is taken through
        ``_acquire_generation_lock`` -- the acquire does not yield on a free
        lock, so nobody slips in between the check and it --, which drains a
        pending prefix-cache reset first.

        On exit the idle clock restarts (and the generation end is stamped)
        only when a model is still loaded: a holder that unloaded it leaves
        nothing for the idle check to time. A holder refused with
        ``LoadedModelChangedException`` (an unload naming a model that is no
        longer loaded) changed nothing, so it stamps nothing either: the
        loaded model's idle clock and CUDA's contention settle stay as they
        were.
        ``asyncio.Lock`` is not reentrant: nothing inside may call
        ``generation_guard``.
        """
        lock = cls._generation_lock_for_running_loop()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + GENERATION_BUSY_WAIT_S

        def loading() -> bool:
            pending = _running_pending_load()
            if pending is None:
                return False
            return not (stop_load and model is not None and model.same_model(pending.model))

        while lock.locked() or lock.demand > 0 or loading():
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise EngineBusyException()
            await asyncio.sleep(min(_GENERATION_BUSY_POLL_S, remaining))
        async with cls._acquire_generation_lock(holder, model=model, stop_load=stop_load):
            logger.info(f"[{cls.__name__}] try_generation_guard acquired (model={cls._model_id})")
            held_start_s = time.perf_counter()
            refused = False
            try:
                yield
            except LoadedModelChangedException:
                refused = True
                raise
            finally:
                if cls._model is not None and not refused:
                    cls._last_used = datetime.now()
                    cls._generation_ended_at = time.monotonic()
                held_ms = (time.perf_counter() - held_start_s) * 1000
                logger.info(
                    f"[{cls.__name__}] try_generation_guard released "
                    f"(model={cls._model_id}, held {held_ms:.0f}ms)"
                )

    @staticmethod
    def _artifact_under(model_path: Any, link: Any) -> bool:
        """Whether ``model_path`` (a resolved artifact) lies at or under
        ``link``; False without both, and False when the filesystem refuses
        to resolve a side. Both sides are resolved; the comparison is by
        path component, so ``/m/38`` does not claim ``/m/384``."""
        if not model_path or not link:
            return False
        try:
            return Path(model_path).resolve().is_relative_to(Path(link).resolve())
        except (OSError, RuntimeError, ValueError):
            # Path.resolve walks the filesystem: a symlink loop (OSError
            # ELOOP or RuntimeError, platform-dependent), a refused lookup
            # or an unparsable path (ValueError) must read as "not this
            # artifact" -- callers run outside the generation lock (the
            # /context gauge through loaded_child_serves) and a raise there
            # would turn a read-only probe into a 500.
            return False

    @classmethod
    def serves_artifact_under(cls, link: Path) -> bool:
        """True when the loaded model runs on weights at or under ``link``.

        False by default: an engine that does not load from a folder on disk
        holds nothing a delete could pull out from under it. The child-server
        engines override it.
        """
        return False

    @classmethod
    def serves_other_weights(cls, link: Any) -> bool:
        """True when the loaded child runs on weights that are not under
        ``link``: an id it is keyed to then no longer names it (a re-bind or a
        model update points an assistant at another base and keeps its id).

        False whenever that cannot be told, so a healthy child is never
        reloaded for a path: nothing loaded, no ``link``, or a side that is
        not on the disk any more (a folder renamed under the child). The
        folders are compared as the file system sees them (device and inode),
        so a symlink or another case of the same path is the same folder."""
        handle = cls._model
        model_path = handle.get("model_path") if isinstance(handle, dict) else None
        if not model_path or not link:
            return False
        try:
            folder = os.stat(link)
            path = Path(model_path)
            holders = {path, *path.parents, *path.resolve().parents}
            return not any(os.path.samestat(os.stat(p), folder) for p in holders)
        except (OSError, RuntimeError, ValueError):
            return False

    @classmethod
    def loaded_child_serves(cls, llm_id: Any, link: Any = None) -> bool:
        """Whether the loaded, live child serves ``llm_id``: by its id here
        (``loaded_child_for`` on the engines that have one; nothing
        otherwise). The child-server engines also answer True for a sibling
        id whose ``link`` holds the child's weights (#755) -- the read-only
        counterpart of ``adopt_loaded_model`` for callers outside the
        generation lock (the context gauge), which must not re-key."""
        probe = getattr(cls, "loaded_child_for", None)
        return callable(probe) and bool(probe(llm_id))

    @classmethod
    def adopt_loaded_model(cls, llm_id: Any, link: Any) -> bool:
        """Re-key the loaded model to ``llm_id`` when it already serves the
        weights under ``link``; True when it did.

        Two ``llm`` rows can share one weights folder (a base model and its
        KB assistant, #755); the engine keys the loaded model by id alone.
        The runner calls this at the start of every turn (under the
        generation lock) and ``unload`` before its identity check, so every
        id-keyed probe treats "the child serves this llm's weights" as "this
        llm is loaded". False by default: an engine that does not load from
        a folder on disk has no path identity to re-key on. The child-server
        engines override it.
        """
        return False

    @classmethod
    def cleanup(cls) -> None:
        """Free model and tokenizer from memory, reset state.

        Releases GPU/CPU memory occupied by the model and tokenizer,
        resets all cached state. Called automatically after idle timeout
        or manually when switching models.

        Note:
            Thread-safe. Can be called explicitly or by cleanup monitor.
            Calls garbage collector to ensure memory is freed.

        """
        cls._idle_unload = None
        if cls._model or cls._tokenizer:
            import gc

            logger.info(f"Cleaning up model {cls._model_id}")
            cls._model = cls._tokenizer = cls._model_id = cls._last_used = None
            gc.collect()

    @classmethod
    async def _cleanup_tick(cls):
        """One idle-check pass: reap the model iff it has been idle too long.

        Takes the lock only when there is something to reap. It is the SAME
        asyncio lock as ``generation_guard``, taken through the same draining
        helper (so a reap can never run during a generation, nor reap a child
        an orphan prefix-cache reset still talks to), and the idle check is
        repeated under it. Runs the blocking ``cleanup()`` — which kills the
        child subprocess — off the event loop via ``asyncio.to_thread``.
        """
        # Cheap check first: with a 30 s tick, an idle check must not queue
        # behind a running generation every 30 s. The re-check under the lock
        # is what guarantees no reap happens during a generation.
        # A model load in progress is not idle, and the tick must never hold
        # the lock while it waits for one (``load_in_progress``).
        if not cls._should_cleanup() or load_in_progress():
            return
        async with cls._acquire_generation_lock(settle_load=False):
            if cls._should_cleanup() and not load_in_progress():
                await cls._unload_and_record(UNLOAD_REASON_IDLE)

    @classmethod
    async def _unload_and_record(cls, reason: str) -> None:
        """Unload the model and leave the reload record with ``reason``.

        The caller holds the generation lock. ``cleanup()`` (which kills the
        child) runs off the event loop, shielded like a prefix-cache reset
        (``wait_shielded``): a cancelled caller (a request cancelled by the
        shutdown or a disconnect) keeps the lock until the thread is done,
        so no turn can spawn a child the thread would then reset. The record
        is written after it, since ``cleanup()`` clears it, and only when
        the cleanup went through; a cancellation is raised after that, a
        failed cleanup's exception too.
        """
        unloaded_id = cls._model_id
        # The handle's artifact path, read before cleanup() clears it: the
        # record must answer a sibling row on the same weights too (#755).
        handle = cls._model
        unloaded_path = handle.get("model_path") if isinstance(handle, dict) else None
        task = asyncio.get_running_loop().create_task(asyncio.to_thread(cls.cleanup))
        cancelled = await wait_shielded(task)
        failure = None if task.cancelled() else task.exception()
        if not task.cancelled() and failure is None:
            cls._idle_unload = {
                "model_id": unloaded_id,
                "model_path": str(unloaded_path) if unloaded_path else None,
                "reason": reason,
            }
        if cancelled:
            raise asyncio.CancelledError()
        if failure is not None:
            raise failure

    @classmethod
    async def unload(cls, llm_id: Any, link: Any = None) -> Optional[Any]:
        """Unload ``llm_id`` now (the header's Unload button, #619).

        Taken through ``try_generation_guard``: while an answer, a reload, a
        brake sample or the idle check holds the engine it is refused with
        ``EngineBusyException`` (409) and nothing is interrupted. ``link``
        names the model's weights: a loaded model keyed to a sibling id on
        the same artifact (a KB assistant and its base, #755) is re-keyed
        first (``adopt_loaded_model``), so the button works under either
        name. When another model is loaded than the one the button named (a
        model switch and a turn since it read it), it is refused with
        ``LoadedModelChangedException`` (409) and nothing is unloaded.
        Otherwise the model goes exactly as on an idle reap (same
        ``cleanup()``, so on llama.cpp the per-artifact window memory
        survives and the next load keeps a recent brake reduction), and the
        record says ``manual`` so the next turn of that model says the user
        unloaded it. A load of this model that a stopped request left running
        in the background (``run_load_detached``) is stopped, not waited for:
        nothing is loaded after it, so it returns None; a background load of
        another model is busy (409).

        Returns:
            The unloaded model's id, or None when nothing was loaded (a no-op
            that leaves any earlier record alone).
        """
        model = ModelRef(llm_id, link)
        # A load of this model in the background, which the acquisition below
        # stops. Stopped before it stopped the loaded child, it leaves the
        # previous model loaded: that is not "another model loaded" for the
        # button, which named the one being loaded.
        stopping = pending_load_serves(model)
        async with cls.try_generation_guard(
            GenerationHolder(HOLDER_UNLOAD), model=model, stop_load=True
        ):
            # A load that failed in the background is the user's to retry
            # once they unloaded: the next message loads anew.
            BaseEngine._failed_load = None
            if cls._model is None:
                return None
            cls.adopt_loaded_model(llm_id, link)
            if cls._model_id != llm_id:
                if stopping:
                    return None
                raise LoadedModelChangedException()
            unloaded_id = cls._model_id
            await cls._unload_and_record(UNLOAD_REASON_MANUAL)
        logger.info(f"Unloaded model {unloaded_id} on request")
        return unloaded_id

    @classmethod
    def take_idle_reload(
        cls, llm_id: Any, link: Any = None, *, consume: bool = True
    ) -> Optional[str]:
        """Why this turn reloads ``llm_id``, when an idle reap or a manual
        unload unloaded it: ``"idle"`` or ``"manual"``, else None.

        Returned once (the record is consumed) when the unload took
        ``llm_id`` and nothing is loaded; ``consume=False`` reads it and
        leaves it (the runner reads it before the load and takes it once the
        model is resolved, so a turn stopped during the load leaves it to the
        next). A record found while a model is
        loaded is stale (the title request of a new conversation reloaded it
        first) and is dropped. Identity is ``llm.id``, or -- like the
        brake's record (#755) -- the unloaded artifact lying under ``link``:
        a KB assistant reloads the weights the unload took from its base,
        and says so too.
        """
        record = cls._idle_unload
        if not isinstance(record, dict):
            return None
        if cls._model is not None:
            cls._idle_unload = None
            return None
        if record.get("model_id") != llm_id and not cls._artifact_under(
            record.get("model_path"), link
        ):
            return None
        if consume:
            cls._idle_unload = None
        return record.get("reason")

    # Seconds between idle-cleanup ticks: a model idle past the delay is
    # released within one tick of it (300-330 s at the default five minutes;
    # the monitor sleeps after each tick, and a reap can queue behind a
    # generation or a pressure tick). A class attribute so tests can run the
    # monitor loop at speed.
    _cleanup_interval_s: ClassVar[float] = 30.0

    @classmethod
    async def _cleanup_monitor(cls):
        """Background task monitoring idle time and triggering cleanup.

        Runs every ``_cleanup_interval_s`` seconds, checks if the model has
        been idle longer than ``_max_idle_time``, and calls ``cleanup()`` if
        the threshold is exceeded. A tick that raises is logged at ERROR with
        its traceback and the loop goes on: the task is awaited by nobody, so
        an exception that escaped it would end idle cleanup for the life of
        the process without a single record.

        Note:
            Internal method. Do not call directly. Use start_cleanup_task().

        """
        while True:
            await asyncio.sleep(cls._cleanup_interval_s)
            try:
                await cls._cleanup_tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    f"Idle cleanup tick failed; the model stays loaded: {exc}", exc_info=True
                )

    @classmethod
    def start_cleanup_task(cls):
        """Start the automatic cleanup monitoring task.

        Creates an async task that periodically checks for idle models
        and frees memory. Should be called once during application startup.

        Note:
            Idempotent - calling multiple times has no effect if task already running.

        Examples:
            from src.engines.base_engine import BaseEngine
            engine = BaseEngine.get_engine()
            engine.start_cleanup_task()

        """
        if cls._cleanup_task is None:
            cls._cleanup_task = asyncio.create_task(cls._cleanup_monitor(), name="idle-cleanup")
            cls._cleanup_task.add_done_callback(_log_monitor_death)
            logger.info("Started cleanup monitor")

    @classmethod
    def stop_cleanup_task(cls):
        """Stop the automatic cleanup monitoring task.

        Cancels the cleanup monitor task. Should be called during application
        shutdown to gracefully stop background tasks.

        Note:
            Idempotent - calling when no task is running has no effect.

        Examples:
            from src.engines.base_engine import BaseEngine
            engine = BaseEngine.get_engine()
            engine.stop_cleanup_task()

        """
        if cls._cleanup_task is not None:
            cls._cleanup_task.cancel()
            cls._cleanup_task = None
            logger.info("Stopped cleanup monitor")
