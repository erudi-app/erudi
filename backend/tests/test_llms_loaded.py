"""The loaded model and its manual unload (#619).

``GET /erudi/llms/loaded`` names the model whose inference child is up (the
child's liveness is checked, not just the cached id) or answers null.
``POST /erudi/llms/loaded/unload`` with ``{"llm_id"}`` unloads that model
under ``try_generation_guard``: 204 (also when nothing is loaded), 409 while
the engine is busy or when another model is loaded now. Both routes
are declared before every ``/{llm_id}`` route, which would otherwise read
``loaded`` as an id.
"""

import asyncio
from datetime import datetime
from typing import Any, ClassVar

import pytest
from fastapi.routing import APIRoute

from src.core import config
from src.engines import base_engine
from src.engines.base_engine import BaseEngine

pytestmark = pytest.mark.unit

LOADED = "/erudi/llms/loaded"
UNLOAD = "/erudi/llms/loaded/unload"


class _Engine(BaseEngine):
    """The engine singleton, its child faked by ``alive`` and the weights it
    serves by ``weights`` (``adopt_loaded_model`` mirrors the child-server
    engines: a live child on the same weights is re-keyed, #755)."""

    alive: ClassVar[bool] = True
    cleanups: ClassVar[int] = 0
    weights: ClassVar[Any] = None

    @classmethod
    def loaded_child_for(cls, llm_id: Any) -> bool:
        return cls._model_id == llm_id and cls._model is not None and cls.alive

    @classmethod
    def adopt_loaded_model(cls, llm_id: Any, link: Any) -> bool:
        if (
            cls._model is None
            or not cls.alive
            or cls._model_id == llm_id
            or link is None
            or cls.weights is None
            or str(link) != str(cls.weights)
        ):
            return False
        cls._model_id = llm_id
        return True

    @classmethod
    def cleanup(cls) -> None:
        cls.cleanups += 1
        super().cleanup()


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    _Engine.alive = True
    _Engine.cleanups = 0
    _Engine.weights = None
    _Engine._model = None
    _Engine._tokenizer = None
    _Engine._model_id = None
    _Engine._last_used = None
    _Engine._idle_unload = None
    yield _Engine
    _Engine._model = None
    _Engine._tokenizer = None
    _Engine._model_id = None
    _Engine._last_used = None
    _Engine._idle_unload = None


def _load(llm_id):
    _Engine._model = {"proc": object()}
    _Engine._tokenizer = {"type": "remote"}
    _Engine._model_id = llm_id
    _Engine._last_used = datetime.now()


def test_the_routes_are_declared_before_every_id_route(client):
    paths = [r.path for r in client.app.routes if isinstance(r, APIRoute)]
    first_id_route = min(
        i
        for i, path in enumerate(paths)
        if path.startswith("/erudi/llms/{") and path != "/erudi/llms/{"
    )
    assert paths.index(LOADED) < first_id_route
    assert paths.index(UNLOAD) < first_id_route


def test_nothing_loaded_is_null(client):
    response = client.get(LOADED)
    assert response.status_code == 200, response.text
    assert response.json() is None


def test_the_loaded_model_is_named(client, mock_llm):
    _load(mock_llm.id)
    response = client.get(LOADED)
    assert response.status_code == 200, response.text
    assert response.json() == {"llm_id": mock_llm.id, "name": "Test Base Model"}


def test_a_dead_child_is_not_a_loaded_model(client, mock_llm):
    _load(mock_llm.id)
    _Engine.alive = False
    assert client.get(LOADED).json() is None


def test_a_loaded_model_without_its_row_is_not_named(client):
    # Deleting a model unloads it first; a child left for an id the database
    # no longer knows has nothing to name.
    _load(987_654)
    assert client.get(LOADED).json() is None


def test_unload_frees_the_model_and_records_a_manual_reload(client, mock_llm):
    _load(mock_llm.id)
    response = client.post(UNLOAD, json={"llm_id": mock_llm.id})
    assert response.status_code == 204, response.text
    assert response.content == b""
    assert _Engine._model is None
    assert _Engine.cleanups == 1
    assert _Engine._idle_unload == {
        "model_id": mock_llm.id,
        "model_path": None,
        "reason": "manual",
    }
    assert client.get(LOADED).json() is None


def test_unload_with_nothing_loaded_is_a_204_no_op(client):
    response = client.post(UNLOAD, json={"llm_id": 3})
    assert response.status_code == 204, response.text
    assert _Engine.cleanups == 0
    assert _Engine._idle_unload is None


def _sibling_row(session, link, name="Nimbus"):
    """A second ``llm`` row on ``link`` -- a KB assistant copies its base's
    weights folder (#755)."""
    from src.entities.Llm import Llm

    row = Llm(
        name=name,
        description="KB assistant on the base's weights",
        local=1,
        link=link,
        type="test",
        is_attached_to_kb=True,
        param_size=7.0,
        quantized=True,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def test_unload_accepts_a_sibling_id_on_the_same_weights(client, mock_llm, test_db_session):
    # The child was loaded under the base's id; the conversation's model is
    # the assistant, whose link copies the base's: its Unload must work.
    assistant = _sibling_row(test_db_session, mock_llm.link)
    _load(mock_llm.id)
    _Engine.weights = mock_llm.link
    response = client.post(UNLOAD, json={"llm_id": assistant.id})
    assert response.status_code == 204, response.text
    assert _Engine._model is None
    assert _Engine.cleanups == 1
    assert _Engine._idle_unload == {
        "model_id": assistant.id,
        "model_path": None,
        "reason": "manual",
    }


def test_unload_of_another_model_on_other_weights_stays_a_409(client, mock_llm, test_db_session):
    other = _sibling_row(test_db_session, "other/model/path", name="Other")
    _load(mock_llm.id)
    _Engine.weights = mock_llm.link
    response = client.post(UNLOAD, json={"llm_id": other.id})
    assert response.status_code == 409, response.text
    assert response.json()["error"]["type"] == "LOADED_MODEL_CHANGED"
    assert _Engine._model is not None
    assert _Engine._model_id == mock_llm.id
    assert _Engine.cleanups == 0


def test_unload_of_a_model_that_is_no_longer_loaded_is_a_409(client, mock_llm):
    # The button still names the model it read; another one was loaded since.
    _load(mock_llm.id)
    response = client.post(UNLOAD, json={"llm_id": mock_llm.id + 1})
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["type"] == "LOADED_MODEL_CHANGED"
    assert error["message"] == "Another model is loaded now."
    assert _Engine._model is not None
    assert _Engine._model_id == mock_llm.id
    assert _Engine.cleanups == 0


@pytest.mark.parametrize("body", [None, {}, {"llm_id": "3"}, {"llm_id": True}, {"llm_id": 3.5}])
def test_unload_names_the_model_it_unloads(client, mock_llm, body):
    _load(mock_llm.id)
    response = client.post(UNLOAD, json=body)
    assert response.status_code == 422, response.text
    assert _Engine._model is not None


def test_unload_while_the_engine_is_busy_is_a_409(client, mock_llm, monkeypatch):
    monkeypatch.setattr(base_engine, "GENERATION_BUSY_WAIT_S", 0.05)
    _load(mock_llm.id)

    # The TestClient runs the app on its own event loop: the lock the turn
    # holds is that loop's, taken through an endpoint-free coroutine that
    # parks inside generation_guard until the unload has been refused.
    release = None

    async def _hold():
        nonlocal release
        release = asyncio.Event()
        async with _Engine.generation_guard():
            await release.wait()

    portal = client.portal
    portal.start_task_soon(_hold)
    portal.call(asyncio.sleep, 0.05)

    response = client.post(UNLOAD, json={"llm_id": mock_llm.id})

    portal.call(release.set)
    portal.call(asyncio.sleep, 0.05)
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["type"] == "ENGINE_BUSY"
    assert error["message"] == "The model is busy; try again in a moment."
    assert _Engine._model is not None
    assert _Engine.cleanups == 0


STATUS = "/erudi/llms/generation/status"


def test_generation_status_route_is_declared_before_every_id_route(client):
    paths = [r.path for r in client.app.routes if isinstance(r, APIRoute)]
    first_id_route = min(
        i
        for i, path in enumerate(paths)
        if path.startswith("/erudi/llms/{") and path != "/erudi/llms/{"
    )
    assert paths.index(STATUS) < first_id_route


def test_generation_status_when_idle(client):
    response = client.get(STATUS)
    assert response.status_code == 200
    assert response.json() == {"busy": False, "holder": None, "waiting": 0}


def test_generation_status_names_the_holder(client):
    from src.engines.base_engine import GenerationHolder

    release = None

    async def _hold():
        nonlocal release
        release = asyncio.Event()
        async with _Engine.generation_guard(GenerationHolder("conversation", 42)):
            await release.wait()

    portal = client.portal
    portal.start_task_soon(_hold)
    portal.call(asyncio.sleep, 0.05)
    response = client.get(STATUS)
    portal.call(release.set)
    portal.call(asyncio.sleep, 0.05)

    assert response.json() == {
        "busy": True,
        "holder": {"kind": "conversation", "conversation_id": 42},
        "waiting": 0,
    }
    assert client.get(STATUS).json()["busy"] is False


def test_generation_status_names_a_load_left_running_in_the_background(client):
    """A turn stopped while its model loads leaves the load running (#818):
    the engine stays busy, and the holder reads ``load``."""
    import threading

    from src.engines.base_engine import GenerationHolder, ModelRef, run_load_detached

    release = threading.Event()
    started = threading.Event()

    def load():
        started.set()
        release.wait(5)

    async def _turn():
        async with _Engine.generation_guard(GenerationHolder("conversation", 42)):
            await run_load_detached(load, ModelRef(57), GenerationHolder("conversation", 42))

    portal = client.portal
    turn = portal.start_task_soon(_turn)
    assert started.wait(5)
    turn.cancel()
    portal.call(asyncio.sleep, 0.05)
    try:
        response = client.get(STATUS)
    finally:
        release.set()
    portal.call(asyncio.sleep, 0.1)

    assert response.json() == {
        "busy": True,
        "holder": {"kind": "load", "conversation_id": 42},
        "waiting": 0,
    }
    assert client.get(STATUS).json()["busy"] is False


def test_a_delete_stops_a_background_load_of_the_model(client, test_db_session, monkeypatch):
    """A model deleted while a stopped turn's load of it still runs (#818):
    the load is stopped before the weights go, never waited for."""
    import shutil
    import threading
    import time

    from src.engines.base_engine import ModelRef, load_stop_requested, run_load_detached
    from src.entities.Llm import Llm

    llm = Llm(name="Loading", local=1, type="qwen", link="/models/9", param_size=4.0)
    test_db_session.add(llm)
    test_db_session.commit()
    model = ModelRef(llm.id, llm.link)
    started = threading.Event()
    stopped = threading.Event()
    removed: list = []
    monkeypatch.setattr("os.path.exists", lambda _path: True)
    monkeypatch.setattr(shutil, "rmtree", lambda path, **_k: removed.append(stopped.is_set()))

    def load():
        started.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if load_stop_requested():
                stopped.set()
                return None
            time.sleep(0.01)

    async def _turn():
        async with _Engine.generation_guard(model=model):
            await run_load_detached(load, model)

    portal = client.portal
    turn = portal.start_task_soon(_turn)
    assert started.wait(5)
    turn.cancel()
    portal.call(asyncio.sleep, 0.05)

    response = client.delete(f"/erudi/llms/{llm.id}")

    assert response.status_code == 200, response.text
    assert stopped.is_set()
    assert removed and all(removed)


def test_a_delete_never_unloads_the_model_a_background_load_brings_up(
    client, test_db_session, monkeypatch
):
    """X is still keyed while Y loads in the background (the id changes at
    the end of the load): the delete of X waits for Y's load, then finds Y
    loaded and leaves it alone."""
    import shutil
    import threading

    from src.engines.base_engine import ModelRef, run_load_detached
    from src.entities.Llm import Llm

    gone = Llm(name="X", local=1, type="qwen", link="/models/x", param_size=4.0)
    test_db_session.add(gone)
    test_db_session.commit()
    _Engine._model = object()
    _Engine._model_id = gone.id
    y = ModelRef(gone.id + 1000, "/models/y")
    started = threading.Event()
    monkeypatch.setattr("os.path.exists", lambda _path: True)
    monkeypatch.setattr(shutil, "rmtree", lambda path, **_k: None)

    def load():
        started.set()
        threading.Event().wait(0.3)
        _Engine._model = object()
        _Engine._model_id = y.llm_id

    async def _turn():
        async with _Engine.generation_guard(model=y):
            await run_load_detached(load, y)

    portal = client.portal
    turn = portal.start_task_soon(_turn)
    assert started.wait(5)
    turn.cancel()
    portal.call(asyncio.sleep, 0.05)

    response = client.delete(f"/erudi/llms/{gone.id}")

    assert response.status_code == 200, response.text
    assert _Engine._model_id == y.llm_id
    assert _Engine.cleanups == 0
