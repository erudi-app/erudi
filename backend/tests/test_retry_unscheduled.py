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


def dependent(job_id, conclusion="failure"):
    """A job that needs an unscheduled one (a release quality stage's annotation)."""
    found = job(job_id, conclusion)
    found["name"] = f"annotate (n1) {job_id}"
    return found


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
    "an unscheduled job and an annotate failure": (
        [unscheduled(1), dependent(2)],
        {1: NOT_ACQUIRED},
        1,
        True,
    ),
    "an unscheduled job and a cancelled annotate": (
        [unscheduled(1), dependent(2, "cancelled")],
        {1: NOT_ACQUIRED, 2: []},
        1,
        True,
    ),
    # Any other failure is the run's own: a re-run would repeat it.
    "an unscheduled job and a real failure": (
        [unscheduled(1), job(2, "failure")],
        {1: NOT_ACQUIRED},
        1,
        False,
    ),
    "a real failure and an annotate failure": (
        [unscheduled(1), job(2, "failure"), dependent(3)],
        {1: NOT_ACQUIRED},
        1,
        False,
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
    # A cancel by a concurrency group or by a person is intent, not capacity.
    "one unscheduled, one cancelled by concurrency": (
        [unscheduled(1), unscheduled(2)],
        {1: NOT_ACQUIRED, 2: []},
        1,
        False,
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
    jobs = [unscheduled(1), dependent(2)]
    decision, reason = retry.decide(jobs, {1: NOT_ACQUIRED}, 1)
    assert decision and "re-run with them" in reason and "(failure)" in reason


def test_the_reason_names_the_real_failure_that_stops_the_re_run():
    jobs = [unscheduled(1), job(2, "failure")]
    decision, reason = retry.decide(jobs, {1: NOT_ACQUIRED}, 1)
    assert not decision and "job 2" in reason and "failure" in reason


# ----------------------------------------------------------------- main


class FakeApi:
    """The calls `main` makes, answered from a table."""

    def __init__(self, run, jobs, pull_head=None, rerun_error=None):
        self._run = run
        self._jobs = jobs
        self._pull_head = pull_head
        self._rerun_error = rerun_error
        self.reran = []

    def run(self, run_id):
        return self._run

    def attempt_jobs(self, run_id, attempt):
        return self._jobs

    def job_annotations(self, job_id):
        return [{"message": NOT_ACQUIRED[0]}]

    def pull_head_sha(self, number):
        return self._pull_head

    def rerun_failed_jobs(self, run_id):
        if self._rerun_error:
            raise self._rerun_error
        self.reran.append(run_id)


def _run(**over):
    base = {
        "status": "completed",
        "run_attempt": 1,
        "event": "push",
        "head_sha": "aaa",
        "pull_requests": [],
    }
    base.update(over)
    return base


def _main(api, capsys, monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = retry.main(["--repo", "o/r", "--run-id", "7", "--attempt", "1"], api=api)
    return code, summary.read_text(encoding="utf-8")


def test_main_re_runs_an_unscheduled_run(capsys, monkeypatch, tmp_path):
    api = FakeApi(_run(), [unscheduled(1)])
    code, summary = _main(api, capsys, monkeypatch, tmp_path)
    assert code == 0 and api.reran == [7]
    assert summary.count("\n") == 1 and "re-run" in summary


def test_main_leaves_a_run_someone_re_ran(capsys, monkeypatch, tmp_path):
    for run in (_run(run_attempt=2), _run(status="in_progress")):
        api = FakeApi(run, [unscheduled(1)])
        code, summary = _main(api, capsys, monkeypatch, tmp_path)
        assert code == 0 and api.reran == []
        assert "not re-run" in summary


def test_main_leaves_a_pull_request_whose_head_moved(capsys, monkeypatch, tmp_path):
    run = _run(event="pull_request", pull_requests=[{"number": 5}])
    api = FakeApi(run, [unscheduled(1)], pull_head="bbb")
    code, summary = _main(api, capsys, monkeypatch, tmp_path)
    assert code == 0 and api.reran == [] and "not re-run" in summary
    api = FakeApi(run, [unscheduled(1)], pull_head="aaa")
    code, _ = _main(api, capsys, monkeypatch, tmp_path)
    assert code == 0 and api.reran == [7]


def test_main_leaves_a_pull_request_run_with_no_pull_request(capsys, monkeypatch, tmp_path):
    api = FakeApi(_run(event="pull_request"), [unscheduled(1)])
    code, summary = _main(api, capsys, monkeypatch, tmp_path)
    assert code == 0 and api.reran == [] and "not re-run" in summary


@pytest.mark.parametrize("status", [403, 409])
def test_main_reports_a_refused_re_run_without_failing(status, capsys, monkeypatch, tmp_path):
    error = retry.release_api.ApiError(f"POST: HTTP {status} refused", infra=False, status=status)
    api = FakeApi(_run(), [unscheduled(1)], rerun_error=error)
    code, summary = _main(api, capsys, monkeypatch, tmp_path)
    assert code == 0 and "not re-run" in summary and str(status) in summary


def test_main_still_fails_on_another_api_error(capsys, monkeypatch, tmp_path):
    error = retry.release_api.ApiError("POST: HTTP 500 boom", infra=True, status=500)
    api = FakeApi(_run(), [unscheduled(1)], rerun_error=error)
    code, _ = _main(api, capsys, monkeypatch, tmp_path)
    assert code == 1


def retry_api():
    spec = importlib.util.spec_from_file_location(
        "release_api_t", ROOT / "scripts" / "ci" / "release_api.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_job_annotations_are_read_on_every_page():
    api = retry_api().ReleaseApi("o/r", token="t")
    pages = [[{"message": str(i)} for i in range(100)], [{"message": "last"}]]
    calls = []

    def fake(method, path, body=None):
        calls.append(path)
        return pages[len(calls) - 1]

    api._json = fake
    found = api.job_annotations(9)
    assert len(found) == 101 and len(calls) == 2


def test_the_header_and_docs_keep_the_release_by_hand():
    header = WORKFLOW.read_text(encoding="utf-8").split("\nname:")[0]
    assert "never re-runs a real failure or a mix" not in header
    assert "by hand" in header
    for doc in ("AGENTS.md", "CONTRIBUTING.md"):
        assert "by hand" in (ROOT / doc).read_text(encoding="utf-8")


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
        "Release quality",
        "Release quality rehearsal",
        "E2E mac",
    }
    # A re-run by GITHUB_TOKEN may not raise the workflow_run that chains
    # "Release quality" after "Release": the release's mac leg is re-run by hand.
    assert "Release" not in named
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
    # No fork's run (a fork can add a workflow named like ours), no queue entry.
    assert (
        "github.event.workflow_run.head_repository.id == github.event.workflow_run.repository.id"
        in condition
    )
    assert "github.event.workflow_run.event != 'merge_group'" in condition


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
