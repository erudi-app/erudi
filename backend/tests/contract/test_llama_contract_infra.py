"""The real-server contract's INFRA skip is annotated and bounded in time.

On backend-ci's ubuntu leg the minimal real-server contract
(``test_real_llama_contract.py``) needs the llama.cpp submodule. When it
cannot be fetched (an infrastructure failure, never a test failure) the
contract step is skipped and ``scripts/ci/llama_contract_infra.py`` runs
instead: it annotates the skip, then asks the Actions API for the last run in
which the contract step passed, and fails the job when that run is older than
seven days (or when there is none). A cache miss is never a skip: the job
compiles llama-server.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "llama_contract_infra.py"
BACKEND_CI = REPO_ROOT / ".github" / "workflows" / "backend-ci.yml"


@pytest.fixture(scope="module")
def infra():
    spec = importlib.util.spec_from_file_location("erudi_llama_contract_infra", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def _run(run_id: int, days_ago: float) -> dict:
    created = NOW - timedelta(days=days_ago)
    return {
        "id": run_id,
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "html_url": f"https://github.com/o/r/actions/runs/{run_id}",
    }


def _jobs(infra, conclusion: str | None, job: str | None = None) -> list:
    steps = [{"name": "Tests", "conclusion": "success"}]
    if conclusion is not None:
        steps.append({"name": infra.STEP_NAME, "conclusion": conclusion})
    return [{"name": job or infra.JOB_NAME, "steps": steps}]


def test_the_last_green_contract_run_is_found(infra):
    runs = [_run(3, 0.5), _run(2, 2), _run(1, 9)]
    jobs = {3: _jobs(infra, "skipped"), 2: _jobs(infra, "success"), 1: _jobs(infra, "success")}
    found = infra.last_green(runs, jobs.__getitem__)
    assert found is not None
    when, url = found
    assert url.endswith("/runs/2") and (NOW - when).days == 2


def test_a_skipped_or_failed_contract_step_is_not_green(infra):
    runs = [_run(2, 1), _run(1, 3)]
    jobs = {2: _jobs(infra, "skipped"), 1: _jobs(infra, "failure")}
    assert infra.last_green(runs, jobs.__getitem__) is None


def test_another_job_of_the_run_does_not_count(infra):
    runs = [_run(1, 1)]
    jobs = {1: _jobs(infra, "success", job="backend-ci (windows-latest)")}
    assert infra.last_green(runs, jobs.__getitem__) is None


def test_a_recent_green_run_bounds_the_skip(infra):
    ok, message = infra.verdict((NOW - timedelta(days=6), "url"), NOW, max_age_days=7)
    assert ok and "6 day" in message


def test_beyond_seven_days_the_skip_fails(infra):
    ok, message = infra.verdict((NOW - timedelta(days=8), "url"), NOW, max_age_days=7)
    assert not ok and "8 day" in message
    ok, message = infra.verdict(None, NOW, max_age_days=7)
    assert not ok and "no run" in message


def test_the_annotation_names_the_skip_and_its_cause(infra, capsys, monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    runs = [_run(5, 1)]
    code = infra.report(
        "the llama.cpp submodule could not be fetched",
        runs=runs,
        jobs_of=lambda _id: _jobs(infra, "success"),
        now=NOW,
        max_age_days=7,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "::warning title=INFRA" in out and "could not be fetched" in out
    assert "INFRA" in summary.read_text(encoding="utf-8")


def test_an_expired_bound_is_an_error(infra, capsys):
    code = infra.report(
        "the llama.cpp submodule could not be fetched",
        runs=[_run(5, 10)],
        jobs_of=lambda _id: _jobs(infra, "success"),
        now=NOW,
        max_age_days=7,
    )
    assert code == 1
    assert "::error" in capsys.readouterr().out


def test_backend_ci_carries_the_names_the_bound_looks_for(infra):
    """The bound finds the contract step by its job and step names: renaming
    either in the workflow without the script would never find a green run."""
    text = BACKEND_CI.read_text(encoding="utf-8")
    assert f"name: {infra.STEP_NAME}\n" in text
    assert "name: backend-ci (${{ matrix.os }})" in text and infra.JOB_NAME == (
        "backend-ci (ubuntu-latest)"
    )
    assert "actions: read" in text
