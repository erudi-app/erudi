"""The chat capabilities: ``coverage.json`` against the code and the generated page.

``backend/tests/quality/coverage.json`` is the one machine source of the
capability plan: each capability, its release, its state (``planned`` or
``active``), the pull request that activates it and the end-to-end scenarios
(``CH-*``) that prove it. Three things are held against it here:

- the file itself: well formed, and no capability ``active`` without a scenario;
- ``APP_CAPABILITIES`` (``src/core/capabilities.py``), in both directions: a
  capability the code declares is ``active`` in the plan, and an ``active``
  capability of the plan is declared by the code;
- ``docs/dev/chat-capabilities.md``, generated from the file: regenerated here
  and compared.

How to update each one: ``docs/dev/contracts.md``.
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.core.capabilities import APP_CAPABILITIES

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


def _coverage() -> dict:
    return json.loads(snapshots.COVERAGE_FILE.read_text(encoding="utf-8"))


def _entry(**overrides) -> dict:
    entry = {
        "description": "Edit a message.",
        "release": "1.5.0",
        "status": "planned",
        "activated_by": ["PR-5"],
        "scenarios": ["CH-E1"],
    }
    entry.update(overrides)
    return entry


# ---------------------------------------------------------------- the file


def test_coverage_json_is_well_formed():
    assert snapshots.coverage_problems(_coverage()) == []


def test_active_capability_without_scenario_is_reported():
    coverage = {"capabilities": {"edit_message": _entry(status="active", scenarios=[])}}
    problems = snapshots.coverage_problems(coverage)
    assert any("edit_message" in p and "no scenario" in p for p in problems), problems


def test_planned_capability_may_wait_for_its_scenarios():
    coverage = {"capabilities": {"edit_message": _entry(scenarios=[])}}
    assert snapshots.coverage_problems(coverage) == []


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"status": "shipped"}, "status"),
        ({"scenarios": ["E1"]}, "scenario"),
        ({"activated_by": []}, "activated_by"),
        ({"release": ""}, "release"),
        ({"surprise": 1}, "unknown key"),
    ],
)
def test_malformed_entry_is_reported(overrides, expected):
    coverage = {"capabilities": {"edit_message": _entry(**overrides)}}
    problems = snapshots.coverage_problems(coverage)
    assert any(expected in p for p in problems), problems


def test_base_is_not_a_capability_name():
    # "base" classifies what no capability owns (api_surface.json, EVENT_CAPABILITIES).
    coverage = {"capabilities": {"base": _entry()}}
    assert any("base" in p for p in snapshots.coverage_problems(coverage))


# ---------------------------------------------------- the code, both ways


def test_app_capabilities_match_coverage():
    assert snapshots.app_capabilities_problems(_coverage(), APP_CAPABILITIES) == []


def test_capability_declared_by_the_code_but_not_active_is_reported():
    coverage = {"capabilities": {"edit_message": _entry()}}
    problems = snapshots.app_capabilities_problems(coverage, frozenset({"edit_message"}))
    assert any("edit_message" in p and "not active" in p for p in problems), problems


def test_capability_declared_by_the_code_but_absent_from_coverage_is_reported():
    problems = snapshots.app_capabilities_problems({"capabilities": {}}, frozenset({"ghost"}))
    assert any("ghost" in p for p in problems), problems


def test_active_capability_not_declared_by_the_code_is_reported():
    coverage = {"capabilities": {"edit_message": _entry(status="active")}}
    problems = snapshots.app_capabilities_problems(coverage, frozenset())
    assert any("edit_message" in p and "APP_CAPABILITIES" in p for p in problems), problems


# ------------------------------------------------------- the generated page


def test_chat_capabilities_doc_is_generated_from_coverage():
    committed = snapshots.CAPABILITIES_DOC.read_text(encoding="utf-8")
    assert committed == snapshots.render_capabilities_doc(_coverage()), (
        f"{snapshots.CAPABILITIES_DOC.name} differs from coverage.json. "
        f"Run `{snapshots.command('capabilities-doc')}`."
    )


def test_divergent_doc_is_detected():
    coverage = _coverage()
    changed = copy.deepcopy(coverage)
    name = next(iter(changed["capabilities"]))
    changed["capabilities"][name]["scenarios"].append("CH-Z9")
    assert snapshots.render_capabilities_doc(changed) != snapshots.render_capabilities_doc(coverage)


def test_doc_names_every_capability_and_scenario():
    coverage = _coverage()
    doc = snapshots.render_capabilities_doc(coverage)
    for name, entry in coverage["capabilities"].items():
        assert f"`{name}`" in doc
        for scenario in entry["scenarios"]:
            assert scenario in doc
