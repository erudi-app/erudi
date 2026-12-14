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
    run_check,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "capacity_controls.json"
# The model the controls are judged for: R3 and O6 are capacities (Κ) below
# 1.7B or without tools, so the context is a small model without tools.
SMALL = ModelInfo(id="control", params_b=0.5)


def _fixtures():
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    assert data["schema"] == 1
    return data["fixtures"]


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
    outcome = run_check(
        fixture["check"],
        _turn(fixture),
        fixture["params"],
        CheckContext(model=SMALL, step_lang=fixture["params"].get("lang")),
    )
    assert outcome.status == fixture["expect"], outcome.detail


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
    O5b, B4 and C3, and a real failure of O8 (an invented penalty)."""
    recorded = {(f["check"], f["expect"]) for f in _fixtures() if f["origin"]["kind"] == "recorded"}
    assert {
        ("R6", PASS),
        ("R7", PASS),
        ("O2", PASS),
        ("O5b", PASS),
        ("B4", PASS),
        ("C3", PASS),
        ("O8", FAIL),
    } <= recorded
