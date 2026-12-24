"""The re-run of the jobs GitHub never gave a runner.

`scripts/ci/retry_unscheduled.py` decides, from a run's jobs and the
annotations of the ones that did not succeed, whether to re-run it; the
workflow `retry-unscheduled-jobs.yml` calls it after the workflows that have
macOS jobs. A real failure, a concurrency cancel and a run at the attempt cap
are never re-run.
"""

import importlib.util
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "retry-unscheduled-jobs.yml"

_spec = importlib.util.spec_from_file_location(
    "retry_unscheduled", ROOT / "scripts" / "ci" / "retry_unscheduled.py"
)
retry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(retry)

NOT_ACQUIRED = ["The job was not acquired by Runner of type hosted even after multiple attempts"]


def job(job_id, conclusion="success", runner_name="GitHub Actions 1"):
    return {
        "id": job_id,
        "name": f"job {job_id}",
        "conclusion": conclusion,
        "runner_name": runner_name,
    }


def unscheduled(job_id):
    return job(job_id, "cancelled", "")


CASES = {
    "all unscheduled": (
        [unscheduled(1), unscheduled(2)],
        {1: NOT_ACQUIRED, 2: NOT_ACQUIRED},
        1,
        True,
    ),
    "unscheduled beside green and skipped": (
        [unscheduled(1), job(2), job(3, "skipped", None)],
        {1: NOT_ACQUIRED},
        1,
        True,
    ),
    "runner_name missing": (
        [job(1, "cancelled", None)],
        {1: NOT_ACQUIRED},
        3,
        True,
    ),
    # A job that needs an unscheduled one fails without it (a release quality
    # stage's annotation): it is re-run with it, and the reason names it.
    "an unscheduled job and a failure of the run": (
        [unscheduled(1), job(2, "failure")],
        {1: NOT_ACQUIRED},
        1,
        True,
    ),
    "a real failure alone": ([job(2, "failure")], {}, 1, False),
    "a failure that carries the annotation and no runner": (
        [job(1, "failure", "")],
        {1: NOT_ACQUIRED},
        1,
        False,
    ),
    "cancelled without the annotation": (
        [unscheduled(1)],
        {1: ["Canceling since a higher priority waiting request exists"]},
        1,
        False,
    ),
    "cancelled without any annotation": ([unscheduled(1)], {}, 1, False),
    "cancelled after it got a runner": (
        [job(1, "cancelled", "GitHub Actions 7")],
        {1: NOT_ACQUIRED},
        1,
        False,
    ),
    "one unscheduled, one cancelled by concurrency": (
        [unscheduled(1), unscheduled(2)],
        {1: NOT_ACQUIRED, 2: []},
        1,
        True,
    ),
    "cancelled by concurrency alone": ([unscheduled(2)], {2: []}, 1, False),
    "attempt at the cap": ([unscheduled(1)], {1: NOT_ACQUIRED}, retry.MAX_ATTEMPTS, False),
    "last attempt under the cap": (
        [unscheduled(1)],
        {1: NOT_ACQUIRED},
        retry.MAX_ATTEMPTS - 1,
        True,
    ),
    "all green": ([job(1), job(2, "skipped", None)], {}, 1, False),
    "no job": ([], {}, 1, False),
    "timed out": ([job(1, "timed_out")], {1: NOT_ACQUIRED}, 1, False),
}


@pytest.mark.parametrize("name", CASES)
def test_decide(name):
    jobs, annotations, attempt, expected = CASES[name]
    decision, reason = retry.decide(jobs, annotations, attempt)
    assert decision is expected, reason
    assert reason


def test_the_reason_names_what_is_re_run_beside_the_unscheduled_jobs():
    jobs = [unscheduled(1), job(2, "failure")]
    _, reason = retry.decide(jobs, {1: NOT_ACQUIRED}, 1)
    assert "re-run with them" in reason and "(failure)" in reason


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_workflow_triggers_on_the_workflows_with_macos_jobs():
    workflow = _workflow()
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    trigger = workflow.get("on", workflow.get(True))
    assert set(trigger) == {"workflow_run"}
    assert trigger["workflow_run"]["types"] == ["completed"]
    named = set(trigger["workflow_run"]["workflows"])
    assert named == {
        "Backend CI",
        "App Build Smoke",
        "Quality",
        "Release",
        "Release quality",
        "E2E mac",
    }
    # Each name is the `name:` of a workflow of this repository.
    names = {
        yaml.safe_load(path.read_text(encoding="utf-8")).get("name")
        for path in WORKFLOW.parent.glob("*.yml")
    }
    assert named <= names


def test_workflow_runs_on_failure_or_cancel_of_this_repository_only():
    condition = _workflow()["jobs"]["retry"]["if"]
    assert "github.event.workflow_run.conclusion == 'failure'" in condition
    assert "github.event.workflow_run.conclusion == 'cancelled'" in condition
    assert "github.event.workflow_run.repository.id == github.repository_id" in condition


def test_workflow_permissions_are_least_privilege():
    workflow = _workflow()
    assert workflow["permissions"] == {}
    assert workflow["jobs"]["retry"]["permissions"] == {
        "actions": "write",
        "checks": "read",
        "contents": "read",
    }


def test_workflow_checks_out_main_and_passes_inputs_through_env():
    job_ = _workflow()["jobs"]["retry"]
    checkout = job_["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    assert "head" not in checkout["with"]["ref"]
    assert checkout["with"]["persist-credentials"] is False
    assert job_["env"]["RUN_ID"] == "${{ github.event.workflow_run.id }}"
    assert job_["env"]["RUN_ATTEMPT"] == "${{ github.event.workflow_run.run_attempt }}"
    for step in job_["steps"]:
        assert "${{" not in step.get("run", "")
