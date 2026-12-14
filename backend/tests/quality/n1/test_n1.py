"""The N1 scenarios on the session's models: one test per (model, scenario
file) the plan runs under the session's current profile; a pair the plan does
not run is listed as skipped with the reason of every scenario in it
(`not_measured`), never left out.

    cd backend
    ERUDI_QUALITY_SESSION=<folder> python -m pytest tests/quality/n1 \\
        --confcutdir=tests/quality -m quality

Each test records its run in the session (`run_model`: the start, then the
result). It fails only when the run itself breaks; the verdicts are judged by
`python -m tests.quality.session status`, against the calibration ledger.
"""

import json
import os
from pathlib import Path

import pytest

from tests.quality.engine import load_scenarios
from tests.quality.n1.plan import (
    MODELS_FILE,
    RUN,
    SCENARIOS_DIR,
    PlannedModel,
    build_plan,
    load_models,
)
from tests.quality.session.state import SessionState, run_model

pytestmark = pytest.mark.quality


def _cases():
    folder = os.environ.get("ERUDI_QUALITY_SESSION")
    if not folder:
        return [pytest.param(None, None, id="no-session")]
    state = SessionState.load(Path(folder))
    run = state.current_run()
    profile = run["profile"] if run else "default"
    declared = load_models(MODELS_FILE) if MODELS_FILE.is_file() else {}
    planned = []
    for key in sorted(state.data["models"]):
        profiles = declared[key].profiles if key in declared else (profile,)
        planned.append(PlannedModel(key, state.model_info(key), profiles))
    cells = build_plan(state.leg, planned, load_scenarios(SCENARIOS_DIR))
    cases = []
    for model in planned:
        if profile not in model.profiles:
            reason = f"not_measured: {model.key} does not run under the profile {profile}"
            cases.append(
                pytest.param(
                    model.key, None, id=f"{model.key}", marks=pytest.mark.skip(reason=reason)
                )
            )
            continue
        mine = [c for c in cells if c.model == model.key and c.profile == profile]
        for source in sorted({c.source for c in mine}):
            in_file = [c for c in mine if c.source == source]
            case_id = f"{model.key}-{Path(source).stem}"
            if any(c.status == RUN for c in in_file):
                cases.append(pytest.param(model.key, source, id=case_id))
                continue
            reasons = "; ".join(f"{c.scenario}: {c.reason}" for c in in_file)
            marks = pytest.mark.skip(reason=f"not_measured: {reasons}")
            cases.append(pytest.param(model.key, source, id=case_id, marks=marks))
    return cases


@pytest.mark.parametrize("model,source", _cases())
def test_n1(quality_session, model, source):
    scenarios = [s for s in load_scenarios(SCENARIOS_DIR) if s.source == source]
    result = run_model(quality_session, model, scenarios)
    failing = [
        f"{entry['id']}:{v['step']}:{v['check']} {v['detail']}"
        for entry in result["scenarios"]
        for v in entry.get("verdicts", [])
        if v["status"] == "fail"
    ]
    print(json.dumps({"model": model, "file": source, "summary": result["summary"]}))
    for line in failing:
        print(f"  fail: {line}")
