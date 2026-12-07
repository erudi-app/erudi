"""A real mlx_vlm.server load left running in the background (#818).

The same contract as ``test_detached_load.py``, against the real MLX engine
and the small fixture model: a turn stopped while the child loads leaves at
once; the next holder of the same model waits for that load and reuses the
child (one spawn); a holder of another model stops it, and the child it had
spawned is gone, with no error and no failure code.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import threading
import time

import pytest

from src.engines.base_engine import BaseEngine, ModelRef, run_load_detached
from src.engines.mlx_engine import MLX_Engine
from tests._helpers import is_mlx_platform

pytestmark = pytest.mark.mlx_only


@pytest.fixture(autouse=True)
def _real_mlx_engine():
    if not is_mlx_platform():
        pytest.skip("the MLX engine only runs on Apple Silicon")
    BaseEngine._pending_load = None
    yield
    BaseEngine._pending_load = None
    MLX_Engine.cleanup()


@pytest.fixture
def spawns(monkeypatch):
    """Every child the engine spawns, and an event set at the first spawn."""
    seen: list = []
    spawned = threading.Event()
    original = MLX_Engine._spawn_child.__func__

    def spy(cls, **kwargs):
        handle = original(cls, **kwargs)
        seen.append(handle["proc"])
        spawned.set()
        return handle

    monkeypatch.setattr(MLX_Engine, "_spawn_child", classmethod(spy))
    return seen, spawned


async def _detach_a_real_load(model: ModelRef, spawned: threading.Event) -> None:
    """A turn that starts the real load, stopped right after the spawn."""
    load = functools.partial(MLX_Engine.get_model_and_tokenizer, model.llm_id, model.link)

    async def turn():
        async with MLX_Engine.generation_guard(model=model):
            await run_load_detached(load, model)

    task = asyncio.create_task(turn())
    assert await asyncio.to_thread(spawned.wait, 30)
    started = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert time.perf_counter() - started < 0.5
    assert BaseEngine._pending_load is not None, "the load ended before the stop"


async def test_the_next_turn_of_the_same_model_reuses_the_background_load(
    mlx_test_model_path, spawns
):
    seen, spawned = spawns
    model = ModelRef("qwen-test", str(mlx_test_model_path))
    await _detach_a_real_load(model, spawned)

    async with asyncio.timeout(120):
        async with MLX_Engine.generation_guard(model=model):
            handle, _ = await asyncio.to_thread(
                MLX_Engine.get_model_and_tokenizer, model.llm_id, model.link
            )

    assert len(seen) == 1
    assert handle["proc"] is seen[0]
    assert handle["proc"].is_alive()


async def test_another_model_stops_the_background_load_and_its_child(
    mlx_test_model_path, spawns, caplog
):
    seen, spawned = spawns
    model = ModelRef("qwen-test", str(mlx_test_model_path))
    await _detach_a_real_load(model, spawned)

    with caplog.at_level(logging.INFO, logger="erudi"):
        started = time.perf_counter()
        async with asyncio.timeout(15):
            async with MLX_Engine.generation_guard(model=ModelRef("other", "/models/other")):
                stopped_in = time.perf_counter() - started

    assert stopped_in < 7
    assert len(seen) == 1
    assert not seen[0].is_alive()
    assert MLX_Engine._model is None
    assert MLX_Engine._model_id is None
    problems = [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and r.name.startswith("erudi")
    ]
    assert problems == []
