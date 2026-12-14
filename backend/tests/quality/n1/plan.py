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
from ..engine.scenario import LEGS
from ..session.api import (
    EMBEDDING_LIMIT_S,
    INGEST_LIMIT_S,
    SENTINEL_READY_S,
    SENTINEL_REQUEST_S,
    SENTINEL_STOP_S,
    STREAM_TIMEOUT_S,
    TITLE_TIMEOUT_S,
    UNLOAD_LIMIT_S,
)
from ..session.provision import ModelSpec, load_model_specs

QUALITY = Path(__file__).resolve().parents[1]
MODELS_FILE = QUALITY / "models.json"
SCENARIOS_DIR = QUALITY / "scenarios"
CALIBRATION_FILE = QUALITY / "calibration.json"
RUN, NOT_MEASURED = "run", "not_measured"

# The longest each step may take before its own bound ends it: a turn's
# stream read timeout and the lock wait, a stop's wait for a load, an
# ingestion's (the embedding model's download and the job), the sentinel's
# server. One N1 test plays a whole file (every sample of every scenario):
# its pytest timeout is the sum, a hang guard far above the durations S5
# judges, never a judge itself (pytest.ini's 600 s would cut a file short).
TURN_BOUND_S = STREAM_TIMEOUT_S + LOCK_POLL_LIMIT_S
COLD_START_BOUND_S = UNLOAD_LIMIT_S
TEST_MARGIN_S = 120.0


def _step_bound(step) -> float:
    if step.do in ("ask", "regenerate", "queue", "assistant_ask"):
        return TURN_BOUND_S
    if step.do == "unload_ask":
        return UNLOAD_LIMIT_S + TURN_BOUND_S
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
    """The pytest timeout of a test playing these scenarios (seconds)."""
    total = TEST_MARGIN_S
    for scenario in scenarios:
        per_sample = sum(_step_bound(step) for step in scenario.steps)
        total += COLD_START_BOUND_S + scenario.samples * per_sample
    return int(total)


@dataclass(frozen=True)
class Case:
    """One N1 test: a model and a scenario file. `runs`: the plan runs at least
    one of its scenarios (`scenarios`, in file order) under the profile; else
    `reason` says why every one is `not_measured`."""

    model: str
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


def runnable_files(cells: Iterable[Cell]) -> dict[tuple[str, str], list[str]]:
    """(model, profile) -> the scenario files with at least one cell to run."""
    files: dict[tuple[str, str], set[str]] = {}
    for cell in cells:
        files.setdefault((cell.model, cell.profile), set())
        if cell.status == RUN:
            files[(cell.model, cell.profile)].add(cell.source)
    return {key: sorted(sources) for key, sources in files.items()}


def n1_cases(
    leg: str, models: list[PlannedModel], scenarios: list[Scenario], profile: str
) -> list[Case]:
    """The N1 tests of a session under `profile`: one per (model, scenario file)."""
    cells = build_plan(leg, models, scenarios)
    runnable = runnable_files(cells)
    by_id = {s.id: s for s in scenarios}
    cases = []
    for model in models:
        if profile not in model.profiles:
            why = f"not_measured: {model.key} does not run under the profile {profile}"
            cases.append(Case(model.key, None, False, why, None))
            continue
        mine = [c for c in cells if c.model == model.key and c.profile == profile]
        for source in sorted({c.source for c in mine}):
            in_file = [c for c in mine if c.source == source]
            if source in runnable.get((model.key, profile), []):
                played = tuple(by_id[c.scenario] for c in in_file if c.status == RUN)
                cases.append(Case(model.key, source, True, None, time_budget(played), played))
                continue
            reasons = "; ".join(f"{c.scenario}: {c.reason}" for c in in_file)
            cases.append(Case(model.key, source, False, f"not_measured: {reasons}", None))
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
