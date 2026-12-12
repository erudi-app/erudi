"""Every route, parameter and schema property of the API is classified.

``backend/tests/quality/api_surface.json`` holds the backend's HTTP surface in
three flat sections, each entry classified ``"base"`` or with the capability it
belongs to (``coverage.json``):

- ``routes``: ``"<METHOD> <path>"`` for every route the app serves, read from
  ``app.routes`` (so a route left out of the OpenAPI schema counts too);
- ``parameters``: ``"<METHOD> <path> <in>:<name>"`` for every path, query,
  header and cookie parameter;
- ``properties``: ``"<Schema>.<property>"`` for every property of every
  request and response model of the OpenAPI schema (names only: a property's
  type or its ``Literal`` values are not fingerprinted);
- ``untyped_responses``: ``"<METHOD> <path>"`` for every operation whose 2xx
  response names no model (``$ref``): a plain ``dict``, a stream. Their
  properties are not in the OpenAPI schema, so the list is frozen instead: a
  new untyped route, or a typed one losing its ``response_model``, is a new
  entry.

Red when the app has an entry the file does not classify (run the generator,
then classify what it leaves ``null``), when the file lists one the app no
longer has, when a classification names a capability ``coverage.json`` does
not plan, and when the file is not laid out as the generator writes it. How to
update: ``docs/dev/contracts.md``.

Also guards: the capability registry is internal (no route named
``capabilities``, no module of ``backend/src`` imports it).
"""

import ast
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


def test_api_surface_file_is_what_the_generator_writes(app_surface):
    # The text, not the parsed dict: key order and layout count.
    committed = snapshots.API_SURFACE_FILE.read_text(encoding="utf-8")
    assert committed == snapshots.json_text(snapshots.merge_api_surface(app_surface, _stored())), (
        f"api_surface.json is not laid out as the generator writes it. "
        f"Run `{snapshots.command('api-surface')}`."
    )


def test_no_route_serves_the_capabilities(app_surface):
    # Decision: the registry is internal; no route serves it.
    assert [key for key in app_surface["routes"] if "capabilities" in key.split("/")] == []


def _imports_capabilities(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == "src.core.capabilities" for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "src.core.capabilities":
                return True
            if node.module == "src.core" and any(a.name == "capabilities" for a in node.names):
                return True
    return False


def test_no_backend_module_reads_the_capability_registry():
    # Nothing in the app reads it, so nothing can serve or show it (Diagnostics
    # included): the test suite is its only reader.
    src = REPO_ROOT / "backend" / "src"
    readers = [
        path.relative_to(src).as_posix()
        for path in sorted(src.rglob("*.py"))
        if _imports_capabilities(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert readers == []


def test_a_module_reading_the_registry_is_detected():
    for source in (
        "from src.core.capabilities import APP_CAPABILITIES\n",
        "from src.core import capabilities\n",
        "def f():\n    import src.core.capabilities\n",
    ):
        assert _imports_capabilities(ast.parse(source)), source
    assert not _imports_capabilities(ast.parse("from src.core import config\n"))


def test_untyped_responses_are_listed(app_surface):
    # Today's untyped routes are frozen in the file: a new one, or a typed
    # route losing its response_model (and its properties), turns red.
    untyped = app_surface["untyped_responses"]
    assert "POST /erudi/conversations/{conversation_id}/query" in untyped
    assert "GET /erudi/diagnostics/" not in untyped


# ------------------------------------------------ the guard on a synthetic app


def _tiny_app(
    *, extra_route=False, extra_property=False, extra_parameter=False, untyped=False
) -> FastAPI:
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

    if untyped:

        @app.post("/erudi/ask")
        def ask(body: Ask):
            return {"id": 1}

    elif extra_parameter:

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


def test_tiny_app_untyped_responses_are_read():
    assert snapshots.api_surface_keys(_tiny_app())["untyped_responses"] == set()
    keys = snapshots.api_surface_keys(_tiny_app(extra_route=True))
    assert keys["untyped_responses"] == {"DELETE /erudi/ask/{ask_id}"}


def test_a_route_losing_its_response_model_is_reported():
    # Its properties would leave the file silently; the untyped entry does not.
    stored = _classified(_tiny_app())
    keys = snapshots.api_surface_keys(_tiny_app(untyped=True))
    problems = snapshots.api_surface_problems(keys, stored, set())
    assert any(
        p.startswith("untyped_responses: 'POST /erudi/ask'") and "unclassified" in p
        for p in problems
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
