"""The N1 scenarios on the session's models: one test per (model, scenario)
the plan runs under the session's current profile; a pair the plan does not
run is listed as skipped with its reason (`not_measured`), never left out.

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
    SCENARIOS_DIR,
    PlannedModel,
    app_capabilities,
    load_goldens,
    load_models,
    n1_cases,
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
    declared = load_models(MODELS_FILE)
    planned = [
        PlannedModel(
            key,
            state.model_info(key),
            declared[key].profiles_on(state.leg),
            declared[key].scenarios,
        )
        for key in sorted(state.data["models"])
    ]
    params = []
    for case in n1_cases(state.leg, planned, load_scenarios(SCENARIOS_DIR), profile):
        case_id = case.model if case.scenario is None else f"{case.model}-{case.scenario}"
        if case.runs:
            # Each test plays one scenario: its own timeout, the sum of its
            # steps' bounds (plan.time_budget), not pytest.ini's 600 s.
            marks = pytest.mark.timeout(case.timeout_s)
        else:
            marks = pytest.mark.skip(reason=case.reason)
        params.append(pytest.param(case.model, case.scenario, id=case_id, marks=marks))
    return params


@pytest.mark.parametrize("model,scenario", _cases())
def test_n1(quality_session, model, scenario):
    scenarios = [s for s in load_scenarios(SCENARIOS_DIR) if s.id == scenario]
    goldens = load_goldens(quality_session.leg, model)
    result = run_model(
        quality_session, model, scenarios, goldens=goldens, app_capabilities=app_capabilities()
    )
    failing = [
        f"{entry['id']}:{v['step']}:{v['check']} {v['detail']}"
        for entry in result["scenarios"]
        for v in entry.get("verdicts", [])
        if v["status"] == "fail"
    ]
    print(json.dumps({"model": model, "scenario": scenario, "summary": result["summary"]}))
    for line in failing:
        print(f"  fail: {line}")
