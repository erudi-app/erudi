"""Where the workflows take a macOS runner, and what the required checks report on.

GitHub's hosted macOS runners are scarce, and a job that gets none is cancelled
and turns its run red, `continue-on-error` or not. No pull request, merge queue
entry nor push to `main` takes one. Every job of every workflow that can take a
macOS runner (a literal `runs-on`, a matrix, a call of a reusable workflow) is
listed here with the events that start its workflow and its `if`, compared
exactly: a new such job, a new trigger or a widened condition fails until it is
written down. What an `if` reads from an earlier job's outputs (the legs of
quality.yml) is held where that job is (test_mlx_integration_ci.py,
test_n1_ci.py).
"""

import importlib.util
import re
import sys
from itertools import product
from pathlib import Path

import pytest
import yaml

from tests.test_ci_merge_queue_legs import REQUIRED_CHECKS, _runs

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _workflows() -> dict:
    paths = [*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]
    return {path.name: _load(path.name) for path in sorted(paths)}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(
        f"erudi_macos_{name}", ROOT / "scripts" / "ci" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


FILTERS = ("branches", "branches-ignore", "tags", "tags-ignore", "paths", "paths-ignore")


def _events(workflow: dict) -> dict:
    """The events that start a workflow, each with what narrows it."""
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1: `on` is True
    if isinstance(triggers, str):
        triggers = [triggers]
    if isinstance(triggers, list):
        triggers = dict.fromkeys(triggers)
    events = {}
    for event, settings in triggers.items():
        if event == "schedule":
            events[event] = None
            continue
        kept = (*FILTERS, "types", "workflows")
        events[event] = {k: v for k, v in (settings or {}).items() if k in kept} or None
    return events


def _dynamic_runners() -> dict:
    """The matrices a run computes: the expression, and every runner its script
    can name."""
    return {
        ("quality.yml", "n1"): (
            "${{ fromJSON(needs.paths.outputs.n1_legs) }}",
            [leg["os"] for leg in _script("n1_leg").LEGS.values()],
        ),
        ("cache-warmer.yml", "warm"): (
            "${{ fromJSON(needs.plan.outputs.legs) }}",
            [target["os"] for target in _script("actions_cache").TARGETS],
        ),
    }


def _runners(name: str, job_id: str, job: dict) -> list[str]:
    """Every runner label a job can ask for. A shape this cannot read fails."""
    runs_on = job["runs-on"]
    if isinstance(runs_on, str) and "${{" not in runs_on:
        return [runs_on]
    if isinstance(runs_on, list):
        assert not any("${{" in label for label in runs_on), (name, job_id, runs_on)
        return runs_on
    match = re.fullmatch(r"\$\{\{ matrix\.(\w+) \}\}", str(runs_on))
    assert match, f"{name}/{job_id}: an unreadable runs-on {runs_on!r}"
    key, matrix = match.group(1), job["strategy"]["matrix"]
    include = matrix.get("include", [])
    if isinstance(include, str):
        expression, runners = _dynamic_runners()[name, job_id]
        assert include == expression and key == "os", (name, job_id, include)
        return runners
    runners = [leg[key] for leg in include if key in leg] + list(matrix.get(key, []))
    assert runners and all("${{" not in str(r) for r in runners), (name, job_id, matrix)
    return runners


def _macos_jobs(workflows: dict) -> set:
    def takes_macos(name: str, job_id: str, job: dict) -> bool:
        if "uses" in job:
            called = job["uses"].removeprefix("./.github/workflows/")
            assert called in workflows, f"{name}/{job_id}: an unreadable call {job['uses']!r}"
            return any(takes_macos(called, k, v) for k, v in workflows[called]["jobs"].items())
        return any("macos" in str(label).lower() for label in _runners(name, job_id, job))

    return {
        (name, job_id)
        for name, workflow in workflows.items()
        for job_id, job in workflow["jobs"].items()
        if takes_macos(name, job_id, job)
    }


PULL_REQUEST_TYPES = {"types": ["opened", "synchronize", "reopened", "ready_for_review"]}
TAGS = {"tags": ["v*"]}
BACKEND_CI = {
    "push": TAGS,
    "pull_request": None,
    "merge_group": None,
    "workflow_dispatch": None,
}
SMOKE = {"pull_request": PULL_REQUEST_TYPES, "merge_group": None, "workflow_dispatch": None}
QUALITY = {
    "pull_request": PULL_REQUEST_TYPES,
    "push": TAGS,
    "workflow_dispatch": None,
    "workflow_call": None,
}
DISPATCH = {"workflow_dispatch": None}
RELEASE_RUN = {"workflow_run": {"workflows": ["Release", "Release CUDA"], "types": ["completed"]}}


def _stage(stage: str) -> str:
    return (
        "${{ !cancelled() && needs.gate.result == 'success' && "
        f"needs.gate.outputs.stage == '{stage}' }}}}"
    )


# (workflow, job): (the events that start the workflow, the job's `if`)
MACOS_JOBS = {
    # Release tags and dispatches.
    ("backend-ci.yml", "backend-ci-macos"): (
        BACKEND_CI,
        "github.ref_type == 'tag' || github.event_name == 'workflow_dispatch'",
    ),
    ("app-build-smoke.yml", "app-smoke-macos"): (SMOKE, "github.event_name == 'workflow_dispatch'"),
    ("quality.yml", "mlx-integration"): (QUALITY, "needs.paths.outputs.mlx == 'true'"),
    ("quality.yml", "n1"): (
        QUALITY,
        "${{ !cancelled() && needs.paths.result == 'success' && "
        "needs.paths.outputs.n1_legs != '[]' }}",
    ),
    # The release and its stages.
    ("release.yml", "build"): ({"push": TAGS}, None),
    ("e2e-mac.yml", "e2e-mac"): (
        {"workflow_call": None, "workflow_dispatch": None},
        "needs.check.outputs.run == 'true'",
    ),
    ("release-quality.yml", "quality-n1"): (RELEASE_RUN, _stage("n1")),
    # The cudabundle stage plays no macOS leg (n1_leg.STAGES): it calls a
    # workflow that has macOS jobs.
    ("release-quality.yml", "quality-cudabundle"): (RELEASE_RUN, _stage("cudabundle")),
    ("release-quality.yml", "e2e-mac"): (RELEASE_RUN, _stage("n1")),
    ("release-quality-rehearsal.yml", "quality-n1"): (DISPATCH, None),
    ("release-quality-rehearsal.yml", "quality-cudabundle"): (DISPATCH, None),
    ("release-quality-rehearsal.yml", "e2e-mac"): (DISPATCH, None),
}
# The one exception, on a schedule: the weekly catalogue refresh generates the
# MLX snapshot on macOS. Its macOS leg goes with the next catalogue change, which
# generates both formats on Linux.
EXCEPTIONS = {
    ("catalog-snapshot.yml", "generate"): ({"workflow_dispatch": None, "schedule": None}, None),
}


def test_every_job_that_can_take_a_macos_runner_is_listed():
    workflows = _workflows()
    found = {
        (name, job_id): (_events(workflows[name]), workflows[name]["jobs"][job_id].get("if"))
        for name, job_id in _macos_jobs(workflows)
    }
    assert found == {**MACOS_JOBS, **EXCEPTIONS}


# The required checks of `main` (branch protection).
CHECKS = sorted({*REQUIRED_CHECKS, "frontend-ci"})


def _check_names(job_id: str, job: dict) -> list[str]:
    matrix = job.get("strategy", {}).get("matrix", {})
    if any(isinstance(value, str) for value in matrix.values()):
        return []  # a computed matrix: no required check has one
    legs = matrix.get("include") or [
        dict(zip(matrix, values)) for values in product(*matrix.values())
    ]
    if isinstance(legs, str):
        return []
    name = job.get("name", job_id)
    names = []
    for leg in legs or [{}]:
        if "name" not in job and leg:
            names.append(f"{name} ({', '.join(str(value) for value in leg.values())})")
        else:
            names.append(
                re.sub(r"\$\{\{\s*matrix\.(\w+)\s*\}\}", lambda m: str(leg.get(m.group(1))), name)
            )
    return names


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("event", ["pull_request", "merge_group"])
def test_each_required_check_of_main_reports(check, event):
    # A required check that never reports blocks every pull request: one job
    # carries each name, on a workflow no filter narrows, that nothing skips.
    carriers = [
        (name, workflow, job)
        for name, workflow in _workflows().items()
        for job_id, job in workflow["jobs"].items()
        if "uses" not in job and check in _check_names(job_id, job)
    ]
    reporting = [c for c in carriers if event in _events(c[1]) and _runs(c[2], event)]
    assert len(reporting) == 1, (check, event, [name for name, _, _ in carriers])
    name, workflow, job = reporting[0]
    assert not set(_events(workflow)[event] or {}) & set(FILTERS), name
    assert "needs" not in job, name


MAC_LOCK_CHECK = (
    "python scripts/ci/check_backend_lock.py resolution "
    "backend/requirements/entrypoints/prod/mac-silicon-prod.txt"
)


@pytest.mark.parametrize("document", ["AGENTS.md", "CONTRIBUTING.md"])
def test_the_maintainers_local_run_resolves_the_macos_lock(document):
    # No run before a release tag resolves it on macOS.
    assert MAC_LOCK_CHECK in (ROOT / document).read_text(encoding="utf-8")


def test_the_release_checklist_builds_main_on_macos_before_the_tag():
    text = (ROOT / "docs" / "dev" / "release-qa-checklist.md").read_text(encoding="utf-8")
    section = text.split("## Before tagging", 1)[1].split("\n## ", 1)[0]
    for command in (
        "gh workflow run app-build-smoke.yml --ref main",
        "gh workflow run quality.yml --ref main -f purpose=run",
    ):
        assert command in section


def test_backend_ci_cancels_a_superseded_pull_request_run_and_no_other():
    # A tag's group carries the commit: a tag deleted and pushed again starts
    # its run beside the old commit's, never behind it.
    assert _load("backend-ci.yml")["concurrency"] == {
        "group": "backend-ci-${{ github.workflow }}-${{ github.ref }}-"
        "${{ github.ref_type == 'tag' && github.sha || '' }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
