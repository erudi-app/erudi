"""The positive controls of the capacity checks (Κ), offline.

A capacity check that cannot pass proves nothing when it fails: every Κ check
(and R3 and O6, Κ below 1.7B or without tools) is held here to a turn on which
it passes, the turn of a model that has the capacity, and to one on which it
fails. The turns are in `fixtures/capacity_controls.json`, each with its
origin:

- `recorded`: the NDJSON lines a real backend streamed for an N1 scenario on a
  real model (`model`, `leg`, `scenario`, `step`, `sample`), as the engine
  read them;
- `constructed`: the backend's own event shapes, written by hand where no
  model that has the capacity (or that fails it) ran when the file was made;
  `why` says so.

docs/dev/quality-gates.md ("Positive controls") says how to add one.
"""

import json
from pathlib import Path

import pytest

from tests.quality.engine import (
    CHECKS,
    FAIL,
    KAPPA,
    PASS,
    CheckContext,
    ModelInfo,
    Turn,
    load_scenarios,
    run_check,
)
from tests.quality.n1.plan import SCENARIOS_DIR

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "capacity_controls.json"
# The model the controls are judged for: R3 and O6 are capacities (Κ) below
# 1.7B or without tools, so the context is a small model without tools.
SMALL = ModelInfo(id="control", params_b=0.5)


def _fixtures():
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    assert data["schema"] == 1
    return data["fixtures"]


def _params(fixture) -> tuple[dict, str | None]:
    """The check's parameters and language as its scenario step declares them
    (`params_from`): a fixture is judged exactly as N1 judges the step."""
    source = fixture["params_from"]
    (scenario,) = [s for s in load_scenarios(SCENARIOS_DIR) if s.id == source["scenario"]]
    (step,) = [st for st in scenario.steps if st.label == source["step"]]
    (spec,) = [c for c in step.checks if c.id == fixture["check"]]
    return dict(spec.params), spec.params.get("lang") or step.lang


def _judge(fixture):
    params, lang = _params(fixture)
    return run_check(
        fixture["check"], _turn(fixture), params, CheckContext(model=SMALL, step_lang=lang)
    )


def _turn(fixture) -> Turn:
    lines = [(0.5 * (i + 1), line) for i, line in enumerate(fixture["lines"])]
    return Turn.from_lines(fixture["request"], lines, facts=fixture.get("facts") or {})


def _capacities() -> set[str]:
    return {cid for cid, d in CHECKS.items() if d.cls == KAPPA or d.kappa_below_b is not None}


@pytest.mark.unit
@pytest.mark.parametrize(
    "fixture",
    _fixtures(),
    ids=[
        f"{f['check']}-{f['expect']}-{f['origin']['kind']}-{i}" for i, f in enumerate(_fixtures())
    ],
)
def test_each_control_gives_its_verdict(fixture):
    assert "params" not in fixture, "the parameters come from the scenario step"
    outcome = _judge(fixture)
    assert outcome.status == fixture["expect"], outcome.detail


@pytest.mark.unit
def test_a_recorded_pass_carries_the_control_its_scenario_names():
    """B4 and C3 are judged after their positive control: the recorded pass
    holds the control's own turn, from the same sample, and it passed."""
    for fixture in _fixtures():
        if fixture["check"] in ("B4", "C3") and fixture["origin"]["kind"] == "recorded":
            control = fixture["control"]
            assert _judge(control).status == PASS, control["check"]


@pytest.mark.unit
def test_every_capacity_check_has_a_passing_and_a_failing_turn():
    """The positive control (the check can pass) and its negative."""
    kinds = {}
    for fixture in _fixtures():
        kinds.setdefault(fixture["check"], set()).add(fixture["expect"])
    missing = {cid: {PASS, FAIL} - kinds.get(cid, set()) for cid in _capacities()}
    assert {cid: m for cid, m in missing.items() if m} == {}


@pytest.mark.unit
def test_every_fixture_says_where_it_comes_from():
    for fixture in _fixtures():
        origin = fixture["origin"]
        assert fixture["check"] in _capacities(), fixture["check"]
        assert fixture["expect"] in (PASS, FAIL)
        if origin["kind"] == "recorded":
            assert {"model", "leg", "scenario", "step", "sample", "date"} <= set(origin)
        else:
            assert origin["kind"] == "constructed" and origin["why"].strip()


@pytest.mark.unit
def test_recorded_turns_hold_the_controls_a_small_model_reached():
    """What qwen2.5-0.5b-mlx showed on this Mac: real passes for R6, R7, O2,
    O5b, B4, C3, R5 and C4b, and real failures of O8 (an invented penalty) and C4b
    (a refused summary)."""
    recorded = {(f["check"], f["expect"]) for f in _fixtures() if f["origin"]["kind"] == "recorded"}
    assert {
        ("R6", PASS),
        ("R7", PASS),
        ("O2", PASS),
        ("O5b", PASS),
        ("B4", PASS),
        ("C3", PASS),
        ("O8", FAIL),
        ("R5", PASS),
        ("C4b", PASS),
        ("C4b", FAIL),
    } <= recorded


# The capacities whose only passing turn is constructed: no model that has the
# capacity ran when the file was made. Calibration records a real pass for each
# from the first `run` of its candidate models before it arms any of them (P8).
CONSTRUCTED_POSITIVES = {"O1", "O3", "O4", "O9", "V3", "R3", "O6", "O8"}


@pytest.mark.unit
def test_the_constructed_positives_are_the_listed_ones():
    recorded = {
        f["check"] for f in _fixtures() if f["origin"]["kind"] == "recorded" and f["expect"] == PASS
    }
    positives = {f["check"] for f in _fixtures() if f["expect"] == PASS}
    assert positives - recorded == CONSTRUCTED_POSITIVES
