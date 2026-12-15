"""The N1 plan of a leg: every model of the leg (`models.json`), under every
profile it declares, against every scenario (`scenarios/*.json`), each cell
either `run` or `not_measured` with the reason the scenario does not apply
(another leg, a capability the model lacks, another model, another profile).
Nothing is silently left out: a cell the leg cannot run is listed with why.

    python -m tests.quality.n1.plan --leg ubuntu-cpu             # the table
    python -m tests.quality.n1.plan --leg ubuntu-cpu --models    # keys to provision
    python -m tests.quality.n1.plan --leg ubuntu-cpu --profiles  # profiles to start
    python -m tests.quality.n1.plan --leg ubuntu-cpu --json

The N1 quality tests (`n1/test_n1.py`) play the plan's `run` cells, one test
per (model, scenario file), against the session's backend. Standard library
only, like the engine: it runs beside a frozen backend too.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..engine import ModelInfo, RunContext, Scenario, load_scenarios, skip_reason
from ..engine.actions import LOCK_POLL_LIMIT_S, STOP_LOCK_LIMIT_S, STOP_ROW_LIMIT_S
from ..engine.checks import DURATION_CAP_S, DURATION_FIRST_LOAD_S
from ..engine.scenario import LEGS
from ..session.api import (
    EMBEDDING_LIMIT_S,
    INGEST_LIMIT_S,
    SENTINEL_READY_S,
    SENTINEL_REQUEST_S,
    SENTINEL_STOP_S,
    TITLE_TIMEOUT_S,
    UNLOAD_LIMIT_S,
)
from ..session.provision import ModelSpec, load_model_specs

QUALITY = Path(__file__).resolve().parents[1]
MODELS_FILE = QUALITY / "models.json"
SCENARIOS_DIR = QUALITY / "scenarios"
CALIBRATION_FILE = QUALITY / "calibration.json"
RUN, NOT_MEASURED = "run", "not_measured"

# The longest each step may take before its own bound ends it. A turn is
# bounded by twice S5's ceiling (600 s for the turn that loads the model,
# 300 s otherwise) and the lock wait; a turn whose stream falls silent longer
# than its read timeout aborts the whole run at once (SessionAborted). A stop
# adds its wait for a load, an ingestion its embedding model and its job, the
# sentinel its server. One N1 test plays one scenario on one model: its pytest
# timeout is the sum, a hang guard above the durations S5 judges, never a
# judge itself (pytest.ini's 600 s would cut a scenario short).
FIRST_TURN_BOUND_S = 2 * DURATION_FIRST_LOAD_S + LOCK_POLL_LIMIT_S
TURN_BOUND_S = 2 * DURATION_CAP_S + LOCK_POLL_LIMIT_S
COLD_START_BOUND_S = UNLOAD_LIMIT_S
TEST_MARGIN_S = 120.0
# No N1 test may run longer than this: the longest scenario's budget, with
# room; a scenario beyond it is split (test_n1_files.py holds it).
MAX_TEST_BUDGET_S = 75 * 60
_TURNS = ("ask", "regenerate", "queue", "assistant_ask", "unload_ask")


def _step_bound(step, loads: bool) -> float:
    turn = FIRST_TURN_BOUND_S if loads else TURN_BOUND_S
    if step.do == "unload_ask":
        return UNLOAD_LIMIT_S + FIRST_TURN_BOUND_S  # it loads the model again
    if step.do in _TURNS:
        return turn
    if step.do == "stop":
        return TURN_BOUND_S + STOP_LOCK_LIMIT_S + STOP_ROW_LIMIT_S
    if step.do == "title":
        return TITLE_TIMEOUT_S + LOCK_POLL_LIMIT_S
    if step.do == "ingest":
        return EMBEDDING_LIMIT_S + INGEST_LIMIT_S + 60.0
    if step.do == "sentinel":
        runs = step.args.get("runs", 3)
        return SENTINEL_READY_S + runs * SENTINEL_REQUEST_S + SENTINEL_STOP_S
    return 60.0  # retract, diagnose: one request or two


def time_budget(scenarios: Iterable[Scenario]) -> int:
    """The pytest timeout of a test playing these scenarios (seconds). The
    first turn of a scenario's first sample loads the model (a cold start)."""
    total = TEST_MARGIN_S
    for scenario in scenarios:
        total += COLD_START_BOUND_S
        for sample in range(scenario.samples):
            loading = sample == 0
            for step in scenario.steps:
                total += _step_bound(step, loading and step.do in _TURNS)
                if step.do in _TURNS:
                    loading = False
    return int(total)


@dataclass(frozen=True)
class Case:
    """One N1 test: a model and a scenario. `runs`: the plan runs it under the
    profile; else `reason` says why it is `not_measured`."""

    model: str
    scenario: str | None
    source: str | None
    runs: bool
    reason: str | None
    timeout_s: int | None
    scenarios: tuple[Scenario, ...] = ()


@dataclass(frozen=True)
class PlannedModel:
    key: str
    info: ModelInfo
    profiles: tuple[str, ...]


@dataclass(frozen=True)
class Cell:
    leg: str
    model: str
    profile: str
    scenario: str
    source: str
    status: str  # run | not_measured
    reason: str | None


def load_models(path: Path = MODELS_FILE) -> dict[str, ModelSpec]:
    return load_model_specs(json.loads(Path(path).read_text(encoding="utf-8")))


def leg_models(specs: dict[str, ModelSpec], leg: str) -> list[ModelSpec]:
    """The leg's models, in the file's order."""
    return [spec for spec in specs.values() if leg in spec.legs]


def static_models(specs: dict[str, ModelSpec], leg: str) -> list[PlannedModel]:
    """The leg's models as the matrix declares them (a session may grant fewer
    capabilities: `SessionState.model_info`)."""
    return [
        PlannedModel(spec.key, ModelInfo(spec.key, spec.params_b, spec.capabilities), spec.profiles)
        for spec in leg_models(specs, leg)
    ]


def build_plan(leg: str, models: Iterable[PlannedModel], scenarios: list[Scenario]) -> list[Cell]:
    cells = []
    for model in models:
        for profile in model.profiles:
            run = RunContext(leg=leg, model=model.info, profile=profile)
            for scenario in scenarios:
                reason = skip_reason(scenario, run)
                cells.append(
                    Cell(
                        leg,
                        model.key,
                        profile,
                        scenario.id,
                        scenario.source,
                        RUN if reason is None else NOT_MEASURED,
                        reason,
                    )
                )
    return cells


def n1_cases(
    leg: str, models: list[PlannedModel], scenarios: list[Scenario], profile: str
) -> list[Case]:
    """The N1 tests of a session under `profile`: one per (model, scenario)."""
    cells = build_plan(leg, models, scenarios)
    by_id = {s.id: s for s in scenarios}
    cases = []
    for model in models:
        if profile not in model.profiles:
            why = f"not_measured: {model.key} does not run under the profile {profile}"
            cases.append(Case(model.key, None, None, False, why, None))
            continue
        for cell in cells:
            if cell.model != model.key or cell.profile != profile:
                continue
            if cell.status == RUN:
                played = (by_id[cell.scenario],)
                budget = time_budget(played)
                cases.append(
                    Case(model.key, cell.scenario, cell.source, True, None, budget, played)
                )
            else:
                why = f"not_measured: {cell.reason}"
                cases.append(Case(model.key, cell.scenario, cell.source, False, why, None))
    return cases


def leg_profiles(specs: dict[str, ModelSpec], leg: str) -> list[str]:
    """The profiles the leg starts, `default` first."""
    profiles: list[str] = []
    for spec in leg_models(specs, leg):
        for profile in spec.profiles:
            if profile not in profiles:
                profiles.append(profile)
    return sorted(profiles, key=lambda p: (p != "default", profiles.index(p)))


def ledger_problems(
    ledger: Any, specs: dict[str, ModelSpec], scenarios: list[Scenario]
) -> list[str]:
    """Why the calibration ledger does not fit the plan: every triplet names a
    cell the plan runs, a step of that scenario and a check of that step."""
    if not isinstance(ledger, dict) or ledger.get("schema") != 1:
        return ['a ledger is {"schema": 1, "triplets": [...]}']
    triplets = ledger.get("triplets")
    if not isinstance(triplets, list):
        return ["triplets must be a list"]
    by_id = {s.id: s for s in scenarios}
    problems = []
    for triplet in triplets:
        leg, model = triplet.get("leg"), triplet.get("model")
        scenario = by_id.get(triplet.get("scenario"))
        if leg not in LEGS:
            problems.append(f"{triplet}: leg {leg} is not a leg")
            continue
        planned = {m.key: m for m in static_models(specs, leg)}
        if model not in planned:
            problems.append(f"{triplet}: model {model} does not run on {leg}")
            continue
        if scenario is None:
            problems.append(f"{triplet}: scenario {triplet.get('scenario')} does not exist")
            continue
        steps = {step.label: step for step in scenario.steps}
        step = steps.get(triplet.get("step"))
        if step is None:
            problems.append(f"{triplet}: step {triplet.get('step')} is not in {scenario.id}")
            continue
        if triplet.get("check") not in {spec.id for spec in step.checks}:
            problems.append(f"{triplet}: check {triplet.get('check')} is not in step {step.label}")
            continue
        cells = build_plan(leg, [planned[model]], [scenario])
        if not any(cell.status == RUN for cell in cells):
            problems.append(f"{triplet}: the plan does not run {scenario.id} for {model}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.quality.n1.plan")
    parser.add_argument("--leg", required=True, choices=sorted(LEGS))
    parser.add_argument("--models-file", default=str(MODELS_FILE))
    shown = parser.add_mutually_exclusive_group()
    shown.add_argument("--models", action="store_true", help="the model keys, for `provision`")
    shown.add_argument("--profiles", action="store_true", help="the profiles the leg starts")
    shown.add_argument("--json", action="store_true", help="the whole plan, as JSON")
    args = parser.parse_args(argv)
    specs = load_models(Path(args.models_file))
    if args.models:
        print(" ".join(spec.key for spec in leg_models(specs, args.leg)))
        return 0
    if args.profiles:
        print(" ".join(leg_profiles(specs, args.leg)))
        return 0
    cells = build_plan(args.leg, static_models(specs, args.leg), load_scenarios(SCENARIOS_DIR))
    if args.json:
        print(json.dumps({"leg": args.leg, "cells": [asdict(c) for c in cells]}, indent=2))
        return 0
    for cell in cells:
        why = "" if cell.reason is None else f"  ({cell.reason})"
        print(f"{cell.model:<18} {cell.profile:<14} {cell.scenario:<36} {cell.status}{why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
