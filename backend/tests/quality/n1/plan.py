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

from ..engine import (
    ALERT,
    CHECKS,
    KAPPA,
    ModelInfo,
    RunContext,
    Scenario,
    load_scenarios,
    skip_reason,
)
from ..engine.actions import LOCK_POLL_LIMIT_S, STOP_LOCK_LIMIT_S, STOP_ROW_LIMIT_S
from ..engine.checks import DURATION_CAP_S, DURATION_FIRST_LOAD_S
from ..engine.scenario import LEGS
from ..session.api import (
    COMPACT_TIMEOUT_S,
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
# The capability plan: a scenario that needs an app capability runs once it is
# `active` there (the code that has it is the code under test).
COVERAGE_FILE = QUALITY / "coverage.json"
# The initial capacity gates (plan #739, 6.15): candidates, never armed here.
CANDIDATES_FILE = QUALITY / "gate_candidates.json"
# The sentinels' golden outputs, per leg and model (G1, an alert).
GOLDEN_FILE = QUALITY / "golden.json"
MAX_CAPACITY_GATES_PER_LEG = 8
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
# room; a scenario beyond it is split (test_n1_files.py holds it). A capacity
# scenario plays three samples of two turns, and one on a knowledge base may
# build it first: the longest, `n1.kb.web`, comes to 110 minutes.
MAX_TEST_BUDGET_S = 120 * 60
_TURNS = ("ask", "regenerate", "queue", "assistant_ask", "unload_ask", "ask_image", "edit")
# A knowledge base a scenario's setup names is built by its first conversation
# (once per run, one N1 test): the embedding model, then the ingestion job.
KB_SETUP_BOUND_S = EMBEDDING_LIMIT_S + INGEST_LIMIT_S + 60.0


def _step_bound(step, loads: bool) -> float:
    turn = FIRST_TURN_BOUND_S if loads else TURN_BOUND_S
    if step.do in ("unload_ask", "switch_ask"):
        # Both load a model: this one again, or the other one.
        return UNLOAD_LIMIT_S + FIRST_TURN_BOUND_S
    if step.do in _TURNS:
        return turn
    if step.do == "compact":
        return COMPACT_TIMEOUT_S + LOCK_POLL_LIMIT_S + 60.0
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
    first turn of a scenario's first sample loads the model (a cold start);
    a knowledge base its setup names may be built first."""
    total = TEST_MARGIN_S
    for scenario in scenarios:
        total += COLD_START_BOUND_S
        if "kb" in scenario.setup:
            total += KB_SETUP_BOUND_S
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
    scenarios: tuple[str, ...] | None = None  # the id prefixes it plays (None: all)


def app_capabilities(
    path: Path = COVERAGE_FILE, *, include_planned: bool = False
) -> frozenset[str]:
    """The app capabilities the code under test has: the `active` entries of
    `coverage.json` (with `include_planned`, the planned ones too)."""
    plan = json.loads(Path(path).read_text(encoding="utf-8")).get("capabilities") or {}
    return frozenset(
        name for name, entry in plan.items() if include_planned or entry.get("status") == "active"
    )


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
        PlannedModel(
            spec.key,
            ModelInfo(spec.key, spec.params_b, spec.capabilities),
            spec.profiles_on(leg),
            spec.scenarios,
        )
        for spec in leg_models(specs, leg)
    ]


def build_plan(
    leg: str,
    models: Iterable[PlannedModel],
    scenarios: list[Scenario],
    app: frozenset[str] | None = None,
) -> list[Cell]:
    """`app`: the app capabilities (default: the active ones of `coverage.json`)."""
    app = app_capabilities() if app is None else app
    cells = []
    for model in models:
        for profile in model.profiles:
            run = RunContext(leg=leg, model=model.info, profile=profile, app_capabilities=app)
            for scenario in scenarios:
                reason = skip_reason(scenario, run)
                if reason is None and model.scenarios is not None:
                    if not scenario.id.startswith(model.scenarios):
                        reason = f"{model.key} plays only {list(model.scenarios)}"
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
        for profile in spec.profiles_on(leg):
            if profile not in profiles:
                profiles.append(profile)
    return sorted(profiles, key=lambda p: (p != "default", profiles.index(p)))


def ledger_problems(
    ledger: Any,
    specs: dict[str, ModelSpec],
    scenarios: list[Scenario],
    app: frozenset[str] | None = None,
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
        if triplet.get("gate") is True and CHECKS[triplet["check"]].cls == ALERT:
            problems.append(f"{triplet}: {triplet['check']} is an alert, never a gate")
            continue
        cells = build_plan(leg, [planned[model]], [scenario], app)
        if not any(cell.status == RUN for cell in cells):
            problems.append(f"{triplet}: the plan does not run {scenario.id} for {model}")
    return problems


def load_goldens(
    leg: str, model: str, path: Path = GOLDEN_FILE
) -> dict[tuple[str, str], tuple[str, ...]]:
    """The golden outputs recorded for a leg and a model, by (scenario, step):
    `{"schema": 1, "goldens": [{"leg", "model", "scenario", "step",
    "sha256": [...]}]}` (G1). An absent file holds none."""
    if not Path(path).is_file():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        (entry["scenario"], entry["step"]): tuple(entry["sha256"])
        for entry in data.get("goldens") or []
        if entry.get("leg") == leg and entry.get("model") == model
    }


def load_candidates(path: Path = CANDIDATES_FILE) -> list[dict[str, str]]:
    """The initial capacity gate candidates (`gate_candidates.json`)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data.get("candidates") or [])


def candidate_problems(
    candidates: Any, specs: dict[str, ModelSpec], scenarios: list[Scenario]
) -> list[str]:
    """Why the gate candidates do not fit the plan: each names a cell the plan
    runs and a capacity check (Κ) of its step, and no leg has more than
    MAX_CAPACITY_GATES_PER_LEG of them. They are not armed: calibration arms a
    candidate by writing it into the ledger (P8)."""
    if not isinstance(candidates, list):
        return ["candidates must be a list"]
    # A candidate may wait for a capability still planned (B4: edit_message).
    future = app_capabilities(include_planned=True)
    problems = ledger_problems({"schema": 1, "triplets": candidates}, specs, scenarios, future)
    per_leg: dict[str, int] = {}
    for candidate in candidates:
        if "gate" in candidate:
            problems.append(f"{candidate}: a candidate is never armed here (the ledger arms it)")
        check = CHECKS.get(candidate.get("check"))
        if check is not None and check.cls != KAPPA:
            problems.append(f"{candidate}: {candidate['check']} is not a capacity check")
        per_leg[candidate.get("leg")] = per_leg.get(candidate.get("leg"), 0) + 1
    for leg, count in sorted(per_leg.items(), key=lambda item: str(item[0])):
        if count > MAX_CAPACITY_GATES_PER_LEG:
            problems.append(f"{leg}: {count} candidates, at most {MAX_CAPACITY_GATES_PER_LEG}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.quality.n1.plan")
    parser.add_argument("--leg", required=True, choices=sorted(LEGS))
    parser.add_argument("--models-file", default=str(MODELS_FILE))
    shown = parser.add_mutually_exclusive_group()
    shown.add_argument("--models", action="store_true", help="the model keys, for `provision`")
    shown.add_argument("--profiles", action="store_true", help="the profiles the leg starts")
    shown.add_argument(
        "--candidates", action="store_true", help="the leg's capacity gate candidates"
    )
    shown.add_argument("--json", action="store_true", help="the whole plan, as JSON")
    args = parser.parse_args(argv)
    specs = load_models(Path(args.models_file))
    if args.models:
        print(" ".join(spec.key for spec in leg_models(specs, args.leg)))
        return 0
    if args.profiles:
        print(" ".join(leg_profiles(specs, args.leg)))
        return 0
    candidates = [c for c in load_candidates() if c.get("leg") == args.leg]
    if args.candidates:
        for c in candidates:
            print(f"{c['model']:<18} {c['scenario']:<26} {c['step']:<10} {c['check']}  (not armed)")
        return 0
    cells = build_plan(args.leg, static_models(specs, args.leg), load_scenarios(SCENARIOS_DIR))
    if args.json:
        table = {"leg": args.leg, "cells": [asdict(c) for c in cells], "candidates": candidates}
        print(json.dumps(table, indent=2))
        return 0
    for cell in cells:
        why = "" if cell.reason is None else f"  ({cell.reason})"
        print(f"{cell.model:<18} {cell.profile:<14} {cell.scenario:<36} {cell.status}{why}")
    print(f"capacity gate candidates ({len(candidates)}, not armed):")
    for c in candidates:
        print(f"  {c['model']:<18} {c['scenario']:<26} {c['step']:<10} {c['check']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
