"""A model load its request no longer waits for (#818).

A Stop while the model loads must settle at once: the load runs as a task
(``run_load_detached``) whose caller leaves as soon as it is cancelled, and
the load finishes in the background, registered as
``BaseEngine._pending_load``. Whoever takes the generation lock next settles
it first: the same model waits for it, another model stops it, an unload of
it stops it, the shutdown stops it. A stopped load is not a failure.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI

from src.core import api, config
from src.engines import base_engine as base_engine_module
from src.core.exceptions import (
    EngineBusyException,
    EngineException,
    ModelLoadCancelledException,
)
from src.engines.base_engine import (
    HOLDER_CONVERSATION,
    BaseEngine,
    GenerationHolder,
    ModelRef,
    load_stop_requested,
    request_load_stop,
    run_load_detached,
    stop_pending_load,
)

pytestmark = pytest.mark.unit


class _Engine(BaseEngine):
    """BaseEngine's classmethods in isolation (never instantiated)."""


class _Load:
    """A blocking load: polls its stop flag like the readiness probe does,
    and ends when released (``loaded``) or stopped (raises)."""

    def __init__(self, fail: Exception | None = None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.saw_stop = False
        self.fail = fail

    def __call__(self):
        self.started.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if load_stop_requested():
                self.saw_stop = True
                raise ModelLoadCancelledException()
            if self.release.wait(0.01):
                if self.fail is not None:
                    raise self.fail
                return "loaded"
        raise AssertionError("the load was never released nor stopped")


@pytest.fixture(autouse=True)
def _clean():
    BaseEngine._pending_load = None
    BaseEngine._pending_reset = None
    BaseEngine._failed_load = None
    yield
    BaseEngine._pending_load = None
    BaseEngine._failed_load = None
    _Engine._model = _Engine._tokenizer = _Engine._model_id = _Engine._last_used = None
    _Engine._idle_unload = None


@pytest.fixture
def _short_busy_wait(monkeypatch):
    import src.engines.base_engine as base_engine

    monkeypatch.setattr(base_engine, "GENERATION_BUSY_WAIT_S", 0.2)


async def _detach(load: _Load, model: ModelRef, holder=None) -> None:
    """Start ``load`` under the guard the way a turn does, then stop the
    turn once the load runs: the load goes on in the background."""

    async def turn():
        async with _Engine.generation_guard(holder, model=model):
            await run_load_detached(load, model, holder)

    task = asyncio.create_task(turn())
    assert await asyncio.to_thread(load.started.wait, 5)
    started = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert time.perf_counter() - started < 0.5
    assert BaseEngine._pending_load is not None


async def _settled() -> None:
    pending = BaseEngine._pending_load
    if pending is not None:
        await asyncio.wait({pending.task}, timeout=5)


MODEL_1 = ModelRef(1, "/models/one")
MODEL_2 = ModelRef(2, "/models/two")


async def test_a_cancelled_caller_leaves_at_once_and_the_load_goes_on():
    load = _Load()
    await _detach(load, MODEL_1)
    pending = BaseEngine._pending_load
    assert not pending.task.done()
    load.release.set()
    await _settled()
    assert pending.task.result() == "loaded"
    assert BaseEngine._pending_load is None
    assert not load.saw_stop


async def test_an_uncancelled_caller_gets_the_result_and_nothing_stays_registered():
    load = _Load()
    load.release.set()
    async with _Engine.generation_guard(model=MODEL_1):
        assert await run_load_detached(load, MODEL_1) == "loaded"
    await asyncio.sleep(0)
    assert BaseEngine._pending_load is None


async def test_an_uncancelled_caller_gets_the_failure():
    load = _Load(fail=RuntimeError("spawn failed"))
    load.release.set()
    async with _Engine.generation_guard(model=MODEL_1):
        with pytest.raises(RuntimeError, match="spawn failed"):
            await run_load_detached(load, MODEL_1)


async def test_the_next_holder_of_the_same_model_waits_for_the_load():
    load = _Load()
    await _detach(load, MODEL_1)
    entered = asyncio.Event()

    async def next_turn():
        async with _Engine.generation_guard(model=MODEL_1):
            entered.set()

    task = asyncio.create_task(next_turn())
    await asyncio.sleep(0.2)
    assert not entered.is_set()
    load.release.set()
    await asyncio.wait_for(task, 5)
    assert not load.saw_stop


async def test_a_sibling_on_the_same_weights_counts_as_the_same_model():
    load = _Load()
    await _detach(load, MODEL_1)
    entered = asyncio.Event()

    async def assistant_turn():
        async with _Engine.generation_guard(model=ModelRef(3, "/models/one")):
            entered.set()

    task = asyncio.create_task(assistant_turn())
    await asyncio.sleep(0.2)
    assert not entered.is_set()
    load.release.set()
    await asyncio.wait_for(task, 5)
    assert not load.saw_stop


async def test_a_holder_of_another_model_stops_the_load(caplog):
    load = _Load()
    await _detach(load, MODEL_1)
    with caplog.at_level(logging.INFO):
        async with asyncio.timeout(2):
            async with _Engine.generation_guard(model=MODEL_2):
                assert load.saw_stop
                assert BaseEngine._pending_load is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("Stopping the load of model 1" in r.getMessage() for r in caplog.records)


async def test_the_idle_tick_never_waits_for_a_load_and_reaps_nothing():
    """A maintenance tick holding the lock while it waits for the load would
    queue a turn of another model behind it, which then could not stop the
    load: a tick skips a load in progress, at once."""
    _Engine._model = object()
    _Engine._model_id = "old"
    load = _Load()
    await _detach(load, MODEL_1)
    # Idle past the delay (the stopped turn's guard restarted the clock).
    _Engine._last_used = datetime.now() - timedelta(hours=1)

    async with asyncio.timeout(0.5):
        await _Engine._cleanup_tick()

    assert _Engine._model_id == "old"
    assert not load.saw_stop
    load.release.set()
    await _settled()


async def test_a_tick_queued_behind_a_stopped_turn_lets_another_model_stop_the_load():
    """The reviewer's case: the tick queued on the lock during the turn gets
    it once the turn is stopped mid-load. It must leave at once, so a turn
    of another model queued behind it stops the load instead of waiting."""
    _Engine._model = object()
    _Engine._model_id = "old"
    _Engine._last_used = datetime.now() - timedelta(hours=1)
    load = _Load()
    model = MODEL_1

    async def turn():
        async with _Engine.generation_guard(model=model):
            await run_load_detached(load, model)

    stopped = asyncio.create_task(turn())
    assert await asyncio.to_thread(load.started.wait, 5)
    tick = asyncio.create_task(_Engine._cleanup_tick())
    other = asyncio.create_task(_other_model_turn())
    await asyncio.sleep(0.05)
    stopped.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopped

    async with asyncio.timeout(2):
        await tick
        await other
    assert load.saw_stop


async def _other_model_turn() -> None:
    async with _Engine.generation_guard(model=MODEL_2):
        pass


async def test_the_pressure_tick_never_waits_for_a_load(monkeypatch):
    from src.engines.base_chat_server_engine import BaseChatServerEngine

    sampled: list = []

    class _Chat(BaseChatServerEngine):
        pass

    monkeypatch.setattr(_Chat, "_proc_is_alive", classmethod(lambda cls, proc: True))
    monkeypatch.setattr(
        _Chat, "brake_point", classmethod(lambda cls, point, **_k: sampled.append(point))
    )
    _Chat._model = {"proc": object()}
    load = _Load()
    await _detach(load, MODEL_1)
    try:
        async with asyncio.timeout(0.5):
            await _Chat._pressure_tick()
        assert sampled == []
    finally:
        _Chat._model = None
        load.release.set()
        await _settled()


async def test_the_contention_tick_never_waits_for_a_load(monkeypatch):
    from src.engines.cuda_engine import CUDA_Engine

    sampled: list = []
    monkeypatch.setattr(
        CUDA_Engine, "gpu_contention_state", classmethod(lambda cls: {"active": True})
    )
    monkeypatch.setattr(
        CUDA_Engine, "_sample_gpu_contention", classmethod(lambda cls: sampled.append(1))
    )
    load = _Load()
    await _detach(load, MODEL_1)
    async with asyncio.timeout(0.5):
        await CUDA_Engine._contention_tick()
    assert sampled == []
    load.release.set()
    await _settled()


async def test_a_labelled_maintenance_holder_still_waits_for_the_load():
    """The re-key before an assistant delete must see the child the load
    brings up: it waits (cancellably), unlike the ticks."""
    load = _Load()
    await _detach(load, MODEL_1)
    entered = asyncio.Event()

    async def rekey():
        async with _Engine.generation_guard(GenerationHolder()):
            entered.set()

    task = asyncio.create_task(rekey())
    await asyncio.sleep(0.2)
    assert not entered.is_set()
    load.release.set()
    await asyncio.wait_for(task, 5)
    assert not load.saw_stop


async def test_a_holder_stopped_while_it_waits_leaves_at_once_and_the_load_stays():
    load = _Load()
    await _detach(load, MODEL_1)

    async def next_turn():
        async with _Engine.generation_guard(model=MODEL_1):
            pass

    task = asyncio.create_task(next_turn())
    await asyncio.sleep(0.1)
    started = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert time.perf_counter() - started < 0.5
    assert BaseEngine._pending_load is not None
    assert not BaseEngine._generation_lock.locked()
    load.release.set()
    await _settled()


async def test_try_guard_is_busy_while_a_load_runs_in_the_background(_short_busy_wait):
    load = _Load()
    await _detach(load, MODEL_1)
    with pytest.raises(EngineBusyException):
        async with _Engine.try_generation_guard(model=MODEL_1):
            pass
    assert not load.saw_stop
    load.release.set()
    await _settled()


async def test_unload_stops_the_background_load_of_its_model():
    load = _Load()
    await _detach(load, MODEL_1)
    async with asyncio.timeout(2):
        assert await _Engine.unload(1, "/models/one") is None
    assert load.saw_stop
    assert BaseEngine._pending_load is None


async def test_unload_of_another_model_is_refused_while_a_load_runs(_short_busy_wait):
    load = _Load()
    await _detach(load, MODEL_1)
    with pytest.raises(EngineBusyException):
        await _Engine.unload(2, "/models/two")
    assert not load.saw_stop
    load.release.set()
    await _settled()


async def test_the_status_reports_a_background_load_as_busy():
    load = _Load()
    await _detach(load, MODEL_1, GenerationHolder(HOLDER_CONVERSATION, 7))
    assert _Engine.generation_status() == {
        "busy": True,
        "holder": {"kind": "load", "conversation_id": 7},
        "waiting": 0,
    }
    load.release.set()
    await _settled()
    assert _Engine.generation_status() == {"busy": False, "holder": None, "waiting": 0}


async def test_a_background_load_that_fails_is_one_warning_kept_for_its_model(caplog):
    """The failure is the next request's error (logged there, once, as an
    ERROR): in the background it is one WARNING without a traceback."""
    load = _Load(fail=RuntimeError("child crashed"))
    await _detach(load, MODEL_1)
    with caplog.at_level(logging.INFO):
        load.release.set()
        await _settled()
        await asyncio.sleep(0)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Background load of model 1 failed" in warnings[0].getMessage()
    assert warnings[0].exc_info is None


async def test_a_background_failure_reaches_the_next_holder_of_its_model_once():
    """The next message on that model gets the load's own error, its CUDA
    remedy code included, without loading again; the one after loads."""
    failure = EngineException("llama-server crashed", engine_code="CUDA_OUT_OF_MEMORY")
    load = _Load(fail=failure)
    await _detach(load, MODEL_1)
    load.release.set()
    await _settled()
    await asyncio.sleep(0)
    calls: list = []

    def again():
        calls.append("load")
        return "loaded"

    async with _Engine.generation_guard(model=MODEL_1):
        with pytest.raises(EngineException) as caught:
            await run_load_detached(again, MODEL_1)
    assert caught.value is failure
    assert caught.value.engine_code == "CUDA_OUT_OF_MEMORY"
    assert calls == []

    async with _Engine.generation_guard(model=MODEL_1):
        assert await run_load_detached(again, MODEL_1) == "loaded"
    assert calls == ["load"]


async def test_a_background_failure_waited_for_by_the_same_model_reaches_it():
    failure = EngineException("llama-server crashed")
    load = _Load(fail=failure)
    await _detach(load, MODEL_1)

    async def next_turn():
        async with _Engine.generation_guard(model=MODEL_1):
            return await run_load_detached(lambda: "loaded", MODEL_1)

    task = asyncio.create_task(next_turn())
    await asyncio.sleep(0.1)
    load.release.set()
    with pytest.raises(EngineException) as caught:
        await asyncio.wait_for(task, 5)
    assert caught.value is failure


async def test_a_background_failure_is_dropped_for_another_model():
    load = _Load(fail=EngineException("llama-server crashed"))
    await _detach(load, MODEL_1)
    load.release.set()
    await _settled()
    await asyncio.sleep(0)

    async with _Engine.generation_guard(model=MODEL_2):
        assert await run_load_detached(lambda: "two", MODEL_2) == "two"
    async with _Engine.generation_guard(model=MODEL_1):
        assert await run_load_detached(lambda: "one", MODEL_1) == "one"


async def test_a_stopped_load_is_never_kept_as_a_failure():
    load = _Load()
    await _detach(load, MODEL_1)
    async with _Engine.generation_guard(model=MODEL_2):
        pass
    assert load.saw_stop
    async with _Engine.generation_guard(model=MODEL_1):
        assert await run_load_detached(lambda: "one", MODEL_1) == "one"


async def test_unload_that_stops_a_load_before_the_swap_is_not_another_model_loaded():
    """The stop lands before the loaded child was stopped: the previous
    model stays loaded, and the Unload of the stopped one is not a 409."""
    _Engine._model = object()
    _Engine._model_id = 9
    load = _Load()
    await _detach(load, MODEL_1)
    async with asyncio.timeout(2):
        assert await _Engine.unload(1, "/models/one") is None
    assert load.saw_stop
    assert _Engine._model_id == 9


async def test_a_background_load_that_ends_well_says_so(caplog):
    load = _Load()
    await _detach(load, MODEL_1)
    with caplog.at_level(logging.INFO):
        load.release.set()
        await _settled()
        await asyncio.sleep(0)
    assert any("Model 1 loaded in the background" in r.getMessage() for r in caplog.records)


async def test_the_shutdown_stops_the_load_and_waits_for_its_thread(caplog):
    load = _Load()
    await _detach(load, MODEL_1)
    pending = BaseEngine._pending_load
    with caplog.at_level(logging.INFO):
        async with asyncio.timeout(2):
            await stop_pending_load(5)
    assert load.saw_stop
    assert pending.task.done()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_a_shutdown_request_from_another_thread_stops_the_load(caplog):
    """``run.request_shutdown`` asks from a signal handler or a watcher
    thread: the stop is set on the load's loop, and said there."""
    load = _Load()
    await _detach(load, MODEL_1)
    with caplog.at_level(logging.INFO):
        await asyncio.to_thread(request_load_stop)
        await _settled()
    assert load.saw_stop
    assert any(
        "Stopping the load of model 1: the app is shutting down" in r.getMessage()
        for r in caplog.records
    )


async def test_the_shutdown_wait_counts_from_the_stop_request(caplog):
    """The stop is requested at the shutdown request, long before the
    lifespan's step: its bound runs from then, so it overlaps the
    conversation drain instead of adding to it (the shutdown budget)."""
    stuck = threading.Event()

    def deaf_load():
        stuck.wait(5)

    async def turn():
        async with _Engine.generation_guard(model=MODEL_1):
            await run_load_detached(deaf_load, MODEL_1)

    task = asyncio.create_task(turn())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    request_load_stop()
    await asyncio.sleep(0.3)
    started = time.perf_counter()
    with caplog.at_level(logging.WARNING):
        await stop_pending_load(0.3)
    # A wait counted from this call would take the whole 0.3 s.
    assert time.perf_counter() - started < 0.25
    assert any("did not stop within" in r.getMessage() for r in caplog.records)
    stuck.set()
    await _settled()


async def test_no_load_starts_once_the_shutdown_was_requested():
    """A title, a compaction or an arena turn queued on the lock can start a
    load after the request: it is refused at once, so nothing loads into the
    drain or past the hard limit."""
    await asyncio.to_thread(request_load_stop)
    assert BaseEngine._pending_load is None
    calls: list = []

    async with asyncio.timeout(1):
        async with _Engine.generation_guard(model=MODEL_1):
            with pytest.raises(ModelLoadCancelledException):
                await run_load_detached(lambda: calls.append(1), MODEL_1)
    assert calls == []
    assert BaseEngine._pending_load is None


async def test_the_shutdown_wait_counts_from_the_latest_stop(caplog):
    """A load stopped long before (by another model) and still running when
    the app stops gets its full wait from the shutdown request, not none."""
    stuck = threading.Event()

    def deaf_load():
        stuck.wait(5)

    async def turn():
        async with _Engine.generation_guard(model=MODEL_1):
            await run_load_detached(deaf_load, MODEL_1)

    task = asyncio.create_task(turn())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    pending = BaseEngine._pending_load
    other = asyncio.create_task(_other_model_turn())
    await asyncio.sleep(0.05)
    other.cancel()
    with pytest.raises(asyncio.CancelledError):
        await other
    assert pending.stop.is_set()
    pending.stopped_at = time.monotonic() - 60
    request_load_stop()
    started = time.perf_counter()
    with caplog.at_level(logging.WARNING):
        await stop_pending_load(0.3)
    assert time.perf_counter() - started >= 0.25
    (warning,) = [r for r in caplog.records if "did not stop within" in r.getMessage()]
    assert "within 0.3 s" in warning.getMessage()
    stuck.set()
    await _settled()


async def test_a_background_failure_expires(monkeypatch):
    monkeypatch.setattr(base_engine_module, "FAILED_LOAD_TTL_S", 0.05)
    load = _Load(fail=EngineException("llama-server crashed"))
    await _detach(load, MODEL_1)
    load.release.set()
    await _settled()
    await asyncio.sleep(0.1)

    async with _Engine.generation_guard(model=MODEL_1):
        assert await run_load_detached(lambda: "one", MODEL_1) == "one"


async def test_unload_forgets_a_background_failure():
    load = _Load(fail=EngineException("llama-server crashed"))
    await _detach(load, MODEL_1)
    load.release.set()
    await _settled()
    await asyncio.sleep(0)

    assert await _Engine.unload(1, "/models/one") is None

    async with _Engine.generation_guard(model=MODEL_1):
        assert await run_load_detached(lambda: "one", MODEL_1) == "one"


async def test_a_title_never_consumes_a_background_failure():
    """The title gets the failure (and falls back to its default) but leaves
    it for the turn, which shows it to the user."""
    failure = EngineException("llama-server crashed", engine_code="CUDA_OUT_OF_MEMORY")
    load = _Load(fail=failure)
    await _detach(load, MODEL_1)
    load.release.set()
    await _settled()
    await asyncio.sleep(0)
    calls: list = []

    async with _Engine.generation_guard(model=MODEL_1):
        with pytest.raises(EngineException) as by_title:
            await run_load_detached(lambda: calls.append(1), MODEL_1, report_failure=False)
    async with _Engine.generation_guard(model=MODEL_1):
        with pytest.raises(EngineException) as by_turn:
            await run_load_detached(lambda: calls.append(1), MODEL_1)

    assert by_title.value is failure and by_turn.value is failure
    assert calls == []


async def test_a_shutdown_request_without_a_load_does_nothing_to_running_work():
    await asyncio.to_thread(request_load_stop)
    request_load_stop()
    assert BaseEngine._pending_load is None


async def test_the_shutdown_wait_is_bounded(caplog):
    stuck = threading.Event()

    def deaf_load():
        stuck.wait(5)

    async def turn():
        async with _Engine.generation_guard(model=MODEL_1):
            await run_load_detached(deaf_load, MODEL_1)

    task = asyncio.create_task(turn())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with caplog.at_level(logging.WARNING):
        await stop_pending_load(0.1)
    assert any("did not stop within" in r.getMessage() for r in caplog.records)
    stuck.set()
    await _settled()


async def test_a_load_left_by_a_closed_loop_is_forgotten():
    def other_loop():
        async def register():
            load = _Load()
            load.release.set()
            await run_load_detached(load, MODEL_1)
            # Registered again, as if still running when its loop closed.
            BaseEngine._pending_load = SimpleNamespace(
                task=asyncio.get_running_loop().create_future(), model=MODEL_1
            )

        asyncio.run(register())

    await asyncio.to_thread(other_loop)
    async with asyncio.timeout(1):
        async with _Engine.generation_guard(model=MODEL_2):
            pass
    assert BaseEngine._pending_load is None


async def test_the_lifespan_stops_a_background_load_before_the_engine_cleanup(monkeypatch):
    order: list = []
    load = _Load()

    class _LifespanEngine:
        @staticmethod
        def start_cleanup_task():
            pass

        @staticmethod
        def start_pressure_task():
            pass

        @staticmethod
        def set_idle_unload_minutes(minutes):
            pass

        @staticmethod
        def stop_cleanup_task():
            pass

        @staticmethod
        async def stop_pressure_task():
            pass

        @staticmethod
        def cleanup():
            order.append(("cleanup", load.saw_stop))

    class _Checkpointer:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *exc):
            return False

    async def _nothing(*_a, **_k):
        return {}

    handle = SimpleNamespace(sqlalchemy_url="x", psycopg_url="y")
    monkeypatch.setattr(api, "start_postgres", lambda *_: handle)
    monkeypatch.setattr(api, "stop_postgres", lambda *_: None)
    monkeypatch.setattr(api, "init_database", lambda *_: None)
    monkeypatch.setattr(api, "run_migrations", lambda *_: None)
    monkeypatch.setattr(api, "init_kb_store", lambda *_: None)
    monkeypatch.setattr(api, "close_kb_store", lambda *_a, **_k: None)
    monkeypatch.setattr(api, "open_checkpointer", lambda *_: _Checkpointer())
    monkeypatch.setattr(api, "sweep_at_start", _nothing)
    monkeypatch.setattr(api, "purge_at_shutdown", _nothing)
    monkeypatch.setattr(api, "startup_populate_database", _nothing)
    monkeypatch.setattr(api, "BaseEngine", SimpleNamespace(get_engine=lambda: _LifespanEngine))
    monkeypatch.setattr(config, "LLM_Engine", None, raising=False)

    async with api.lifespan(FastAPI()):
        # A turn stopped mid-load just before the app is asked to stop.
        await _detach(load, MODEL_1)

    assert order == [("cleanup", True)]
    assert BaseEngine._pending_load is None
