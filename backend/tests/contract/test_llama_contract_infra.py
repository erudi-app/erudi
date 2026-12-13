"""The real-server contract on backend-ci: its INFRA skip, its bound, its cache.

On backend-ci's ubuntu leg the minimal real-server contract
(``test_real_llama_contract.py``) needs the llama.cpp submodule.

- A submodule that cannot be fetched is an infrastructure failure only when
  the change leaves the submodule's pin as its base has it; a change that
  moves the pin to a commit nobody can fetch is a failure
  (``scripts/ci/llama_contract_infra.py classify``).
- An INFRA skip is annotated, and fails the job once no run has passed the
  contract step for seven days (``bound``): the guard fails closed.
- The compiled server is restored from the Actions cache everywhere, written
  on pushes to ``main`` only, with its sha256 beside it; a restored binary
  that does not match its digest fails the job (``digest``).
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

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


def _run(run_id: int, ago: timedelta, conclusion: str = "success") -> dict:
    return {
        "id": run_id,
        "created_at": (NOW - ago).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "html_url": f"https://github.com/o/r/actions/runs/{run_id}",
        "conclusion": conclusion,
    }


def _jobs(infra, conclusion: str | None, job: str | None = None) -> list:
    steps = [{"name": "Tests", "conclusion": "success"}]
    if conclusion is not None:
        steps.append({"name": infra.STEP_NAME, "conclusion": conclusion})
    return [{"name": job or infra.JOB_NAME, "steps": steps}]


# ------------------------------------------------------------ classification


def test_an_unchanged_pin_that_cannot_be_fetched_is_infra(infra):
    kind, message = infra.classify(head_pin="abc", base_pin="abc")
    assert kind == "infra" and "could not be fetched" in message


def test_a_moved_pin_that_cannot_be_fetched_is_a_failure(infra):
    kind, message = infra.classify(head_pin="def", base_pin="abc")
    assert kind == "failure" and "abc" in message and "def" in message


def test_an_unknown_base_pin_is_a_failure(infra):
    kind, message = infra.classify(head_pin="def", base_pin="")
    assert kind == "failure" and "base" in message


def test_classify_exits_on_a_failure(infra, capsys):
    assert infra.main(["classify", "--head", "def", "--base", "abc"]) == 1
    assert "::error" in capsys.readouterr().out
    assert infra.main(["classify", "--head", "abc", "--base", "abc"]) == 0
    assert capsys.readouterr().out.startswith("infra=")


# ------------------------------------------------------------------ the bound


def test_the_last_green_contract_run_is_found(infra):
    runs = [_run(3, timedelta(hours=12)), _run(2, timedelta(days=2)), _run(1, timedelta(days=9))]
    jobs = {3: _jobs(infra, "skipped"), 2: _jobs(infra, "success"), 1: _jobs(infra, "success")}
    found = infra.last_green(iter(runs), jobs.__getitem__)
    assert found is not None
    when, url = found
    assert url.endswith("/runs/2") and NOW - when == timedelta(days=2)


def test_cancelled_runs_are_skipped_without_reading_their_jobs(infra):
    runs = [_run(2, timedelta(hours=1), conclusion="cancelled"), _run(1, timedelta(days=1))]
    seen = []

    def jobs_of(run_id):
        seen.append(run_id)
        return _jobs(infra, "success")

    found = infra.last_green(iter(runs), jobs_of)
    assert found is not None and found[1].endswith("/runs/1") and seen == [1]


def test_a_skipped_or_failed_contract_step_is_not_green(infra):
    runs = [_run(2, timedelta(days=1)), _run(1, timedelta(days=3))]
    jobs = {2: _jobs(infra, "skipped"), 1: _jobs(infra, "failure")}
    assert infra.last_green(iter(runs), jobs.__getitem__) is None


def test_another_job_of_the_run_does_not_count(infra):
    runs = [_run(1, timedelta(days=1))]
    jobs = {1: _jobs(infra, "success", job="backend-ci (windows-latest)")}
    assert infra.last_green(iter(runs), jobs.__getitem__) is None


def test_the_runs_are_read_page_by_page_until_the_bound(infra):
    pages = {
        1: [_run(i, timedelta(hours=i)) for i in range(100)],
        2: [_run(200, timedelta(days=1))],
    }
    asked = []

    def page(number):
        asked.append(number)
        return pages.get(number, [])

    runs = list(infra.paginated(page, per_page=100))
    assert len(runs) == 101 and asked == [1, 2]


def test_the_bound_compares_exact_durations(infra):
    within = (NOW - timedelta(days=7, hours=-1), "url")
    beyond = (NOW - timedelta(days=7, hours=1), "url")
    assert infra.verdict(within, NOW, "the submodule could not be fetched", max_age_days=7)[0]
    ok, message = infra.verdict(beyond, NOW, "the submodule could not be fetched", 7)
    assert not ok and "the submodule could not be fetched" in message


def test_without_any_green_run_the_skip_fails_and_says_why(infra):
    ok, message = infra.verdict(None, NOW, "the submodule could not be fetched", 7)
    assert not ok
    assert "the submodule could not be fetched" in message and "7 days" in message


def test_the_annotation_names_the_skip_and_its_cause(infra, capsys, monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = infra.report(
        "the llama.cpp submodule could not be fetched",
        runs=iter([_run(5, timedelta(days=1))]),
        jobs_of=lambda _id: _jobs(infra, "success"),
        now=NOW,
        max_age_days=7,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "::warning title=INFRA" in out and "could not be fetched" in out
    assert "INFRA" in summary.read_text(encoding="utf-8")


def test_an_expired_bound_fails_the_job(infra, capsys):
    code = infra.report(
        "the llama.cpp submodule could not be fetched",
        runs=iter([_run(5, timedelta(days=10))]),
        jobs_of=lambda _id: _jobs(infra, "success"),
        now=NOW,
        max_age_days=7,
    )
    assert code == 1
    assert "::error" in capsys.readouterr().out


# -------------------------------------------------------------------- digest


def test_a_written_digest_verifies(infra, tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"\x7fELF server")
    assert infra.main(["digest", "write", str(binary)]) == 0
    assert infra.main(["digest", "verify", str(binary)]) == 0


def test_a_binary_that_does_not_match_its_digest_fails(infra, tmp_path, capsys):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"\x7fELF server")
    infra.main(["digest", "write", str(binary)])
    binary.write_bytes(b"\x7fELF other")
    assert infra.main(["digest", "verify", str(binary)]) == 1
    assert "::error" in capsys.readouterr().out


def test_a_binary_without_its_digest_fails(infra, tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"\x7fELF server")
    assert infra.main(["digest", "verify", str(binary)]) == 1


# ------------------------------------------------------------------ workflow


@pytest.fixture(scope="module")
def job():
    workflow = yaml.safe_load(BACKEND_CI.read_text(encoding="utf-8"))
    return workflow["jobs"]["backend-ci"]


def _steps(job) -> dict:
    return {step.get("name"): step for step in job["steps"]}


def test_backend_ci_carries_the_names_the_bound_looks_for(infra, job):
    """The bound finds the contract step by its job and step names: renaming
    either in the workflow without the script would never find a green run."""
    assert infra.STEP_NAME in _steps(job)
    assert job["name"] == "backend-ci (${{ matrix.os }})"
    assert infra.JOB_NAME == "backend-ci (ubuntu-latest)"
    assert job["permissions"]["actions"] == "read"


def test_the_server_cache_is_written_on_main_pushes_only(job):
    uses = [step for step in job["steps"] if "llama-server" in str(step.get("with", {}))]
    assert {step["uses"].split("@")[0] for step in uses} == {
        "actions/cache/restore",
        "actions/cache/save",
    }
    (save,) = [step for step in uses if step["uses"].startswith("actions/cache/save")]
    assert "github.event_name == 'push'" in save["if"]
    assert "github.ref == 'refs/heads/main'" in save["if"]
    for step in uses:
        assert "llama-server.sha256" in step["with"]["path"]


def test_a_restored_server_is_verified_against_its_digest(job):
    verify = [step for step in job["steps"] if "digest verify" in step.get("run", "")]
    assert len(verify) == 1
    assert "cache-hit == 'true'" in verify[0]["if"]


def test_the_contract_steps_and_the_job_are_bounded_in_time(job):
    assert isinstance(job.get("timeout-minutes"), int)
    contract_steps = [
        step
        for step in job["steps"]
        if "llama" in (step.get("name") or "").lower() or "contract" in (step.get("name") or "")
    ]
    assert len(contract_steps) >= 6
    for step in contract_steps:
        assert isinstance(step.get("timeout-minutes"), int), step["name"]
