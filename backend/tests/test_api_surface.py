"""Every route, parameter and schema property of the API is classified.

``backend/tests/quality/api_surface.json`` holds the backend's HTTP surface in
three flat sections, each entry classified ``"base"`` or with the capability it
belongs to (``coverage.json``):

- ``routes``: ``"<METHOD> <path>"`` for every route the app serves, read from
  ``app.routes`` (so a route left out of the OpenAPI schema counts too);
- ``parameters``: ``"<METHOD> <path> <in>:<name>"`` for every path, query,
  header and cookie parameter;
- ``properties``: ``"<Schema>.<property>"`` for every property of every
  request and response model of the OpenAPI schema.

Red when the app has an entry the file does not classify (a new route,
parameter or property: run the generator, then classify what it leaves
``null``), when the file lists one the app no longer has, and when a
classification names a capability ``coverage.json`` does not plan. Properties
of an untyped response (a plain ``dict`` with no ``response_model``) are not in
the OpenAPI schema and escape this test. How to update: ``docs/dev/contracts.md``.

Also a guard: the capability registry is internal, never served (no route
named ``capabilities``, nothing in the Diagnostics models).
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI, Query
from pydantic import BaseModel

from src.core.capabilities import BASE

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(relative: str):
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


snapshots = _load("scripts/dev/contract_snapshots.py")

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def app_surface():
    from src.main import app

    return snapshots.api_surface_keys(app)


def _stored() -> dict:
    return json.loads(snapshots.API_SURFACE_FILE.read_text(encoding="utf-8"))


def _planned() -> set[str]:
    coverage = json.loads(snapshots.COVERAGE_FILE.read_text(encoding="utf-8"))
    return set(coverage["capabilities"])


# ------------------------------------------------------------- the real app


def test_api_surface_is_classified(app_surface):
    problems = snapshots.api_surface_problems(app_surface, _stored(), _planned())
    assert problems == [], "\n".join(problems)


def test_api_surface_file_is_in_generator_order(app_surface):
    stored = _stored()
    assert stored == snapshots.merge_api_surface(app_surface, stored), (
        f"api_surface.json is not in the generator's order. "
        f"Run `{snapshots.command('api-surface')}`."
    )


def test_no_route_serves_the_capabilities(app_surface):
    # Decision: the registry is internal; nothing serves it, Diagnostics included.
    routes = [key for key in app_surface["routes"] if "capabilities" in key.split("/")]
    assert routes == []
    diagnostics = [
        key
        for key in app_surface["properties"]
        if key.startswith("Diagnostics") and key.split(".", 1)[1] == "capabilities"
    ]
    assert diagnostics == []


# ------------------------------------------------ the guard on a synthetic app


def _tiny_app(*, extra_route=False, extra_property=False, extra_parameter=False) -> FastAPI:
    app = FastAPI()

    class Ask(BaseModel):
        text: str

    if extra_property:

        class Reply(BaseModel):
            id: int
            mid_turn: bool

    else:

        class Reply(BaseModel):
            id: int

    if extra_parameter:

        @app.post("/erudi/ask", response_model=Reply)
        def ask(body: Ask, limit: int = Query(1)):
            return Reply(id=1)

    else:

        @app.post("/erudi/ask", response_model=Reply)
        def ask(body: Ask):
            return Reply(id=1)

    if extra_route:

        @app.delete("/erudi/ask/{ask_id}")
        def forget(ask_id: int):
            return {"deleted": True}

    return app


def _classified(app: FastAPI) -> dict:
    keys = snapshots.api_surface_keys(app)
    stored = snapshots.merge_api_surface(keys, {})
    return {section: dict.fromkeys(entries, BASE) for section, entries in stored.items()}


def test_tiny_app_surface_is_read():
    keys = snapshots.api_surface_keys(_tiny_app(extra_parameter=True))
    assert "POST /erudi/ask" in keys["routes"]
    assert "POST /erudi/ask query:limit" in keys["parameters"]
    assert {"Ask.text", "Reply.id"} <= keys["properties"]


def test_unclassified_route_is_reported():
    stored = _classified(_tiny_app())
    keys = snapshots.api_surface_keys(_tiny_app(extra_route=True))
    problems = snapshots.api_surface_problems(keys, stored, set())
    assert any(
        "DELETE /erudi/ask/{ask_id}" in p and "unclassified" in p for p in problems
    ), problems


def test_unclassified_response_property_is_reported():
    stored = _classified(_tiny_app())
    keys = snapshots.api_surface_keys(_tiny_app(extra_property=True))
    problems = snapshots.api_surface_problems(keys, stored, set())
    assert any("Reply.mid_turn" in p and "unclassified" in p for p in problems), problems


def test_unclassified_parameter_is_reported():
    stored = _classified(_tiny_app())
    keys = snapshots.api_surface_keys(_tiny_app(extra_parameter=True))
    problems = snapshots.api_surface_problems(keys, stored, set())
    assert any("query:limit" in p and "unclassified" in p for p in problems), problems


def test_null_classification_is_reported():
    app = _tiny_app()
    stored = _classified(app)
    stored["properties"]["Ask.text"] = None
    problems = snapshots.api_surface_problems(snapshots.api_surface_keys(app), stored, set())
    assert any("Ask.text" in p and "unclassified" in p for p in problems), problems


def test_stale_entry_is_reported():
    stored = _classified(_tiny_app(extra_route=True))
    problems = snapshots.api_surface_problems(
        snapshots.api_surface_keys(_tiny_app()), stored, set()
    )
    assert any("DELETE /erudi/ask/{ask_id}" in p and "no longer" in p for p in problems), problems


def test_classification_must_name_a_planned_capability():
    app = _tiny_app()
    stored = _classified(app)
    stored["routes"]["POST /erudi/ask"] = "edit_message"
    keys = snapshots.api_surface_keys(app)
    problems = snapshots.api_surface_problems(keys, stored, set())
    assert any("edit_message" in p for p in problems), problems
    assert snapshots.api_surface_problems(keys, stored, {"edit_message"}) == []


def test_generator_keeps_classifications_and_leaves_new_entries_null():
    stored = _classified(_tiny_app())
    stored["routes"]["POST /erudi/ask"] = "edit_message"
    merged = snapshots.merge_api_surface(
        snapshots.api_surface_keys(_tiny_app(extra_route=True, extra_property=True)), stored
    )
    assert merged["routes"]["POST /erudi/ask"] == "edit_message"
    assert merged["routes"]["DELETE /erudi/ask/{ask_id}"] is None
    assert merged["properties"]["Reply.mid_turn"] is None
    # What the app no longer has leaves the file.
    gone = snapshots.merge_api_surface(snapshots.api_surface_keys(_tiny_app()), merged)
    assert "DELETE /erudi/ask/{ask_id}" not in gone["routes"]
