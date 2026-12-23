"""The real-server contract on backend-ci: when it runs, and its cache.

On backend-ci's ubuntu leg the minimal real-server contract
(``test_real_llama_contract.py``) needs the llama.cpp submodule and a compiled
``llama-server``. It runs only when the change touches one of its inputs
(``INPUT_PATHS``), and always on a release tag; a base commit that cannot be
read means the inputs may have changed, so it runs
(``scripts/ci/llama_contract_infra.py inputs-changed``). When it runs, a
failure is a failure.

- The compiled server is restored from the Actions cache on every run of
  backend-ci and never written there: ``cache-warmer.yml`` compiles it on
  ``main`` and saves it with its sha256 beside it; a restored binary that does
  not match its digest fails the job (``digest``).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "llama_contract_infra.py"
BACKEND_CI = REPO_ROOT / ".github" / "workflows" / "backend-ci.yml"
BASE = "a" * 40


@pytest.fixture(scope="module")
def infra():
    spec = importlib.util.spec_from_file_location("erudi_llama_contract_infra", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeGit:
    """``git`` answering from a table: ``(returncode, stdout)`` per subcommand."""

    def __init__(self, *, have_base=True, fetch=True, diff=(0, "")):
        self.answers = {
            "cat-file": (0 if have_base else 1, ""),
            "fetch": (0 if fetch else 1, ""),
            "diff": diff,
        }
        self.calls: list[list[str]] = []

    def __call__(self, args):
        self.calls.append(list(args))
        return self.answers[args[0]]


# ----------------------------------------------------------- the input paths


INPUTS = [
    "backend/forks/llama-cpp",
    "backend/tests/fixtures/wire_contract.json",
    "backend/tests/contract/test_real_llama_contract.py",
    "backend/tests/contract/_real_llama.py",
    "scripts/dev/backend/build-llamacpp-cpu-linux.sh",
    "scripts/ci/llama_contract_infra.py",
    "backend/tests/contract/_wire.py",
    "backend/tests/_inference_mock.py",
    "tools/inference-mock/mock_server.py",
    "scripts/dev/wire_contract.py",
    ".github/workflows/backend-ci.yml",
    ".github/workflows/cache-warmer.yml",
]


def test_each_input_path_makes_the_contract_run(infra):
    for path in INPUTS:
        assert infra.touches_inputs([path]), path
        assert infra.touches_inputs(["README.md", path]), path


def test_an_unrelated_path_does_not(infra):
    for path in (
        "README.md",
        "backend/src/engines/base_engine.py",
        "backend/tests/contract/test_wire_contract.py",
        "backend/tests/fixtures/db_schema.json",
        "backend/forks/llama-cpp-other",
        "scripts/dev/backend/build-llamacpp-cpu-macos-silicon.sh",
    ):
        assert not infra.touches_inputs([path]), path


def test_a_path_under_the_submodule_counts(infra):
    assert infra.touches_inputs(["backend/forks/llama-cpp/src/llama.cpp"])


def test_every_input_path_exists_in_the_repository(infra):
    for path in infra.INPUT_PATHS:
        assert (REPO_ROOT / path).exists(), path


# ------------------------------------------------------------------ the base


def test_changed_paths_are_read_from_the_base(infra):
    git = FakeGit(diff=(0, "README.md\nbackend/forks/llama-cpp\n"))
    assert infra.changed_paths(BASE, git) == ["README.md", "backend/forks/llama-cpp"]
    (diff,) = [call for call in git.calls if call[0] == "diff"]
    assert "--ignore-submodules=none" in diff and "--no-renames" in diff
    assert diff[-2:] == [BASE, "HEAD"]


def test_a_failed_git_call_prints_its_stderr(infra, capsys):
    code, _ = infra._git(["rev-parse", "--verify", "no-such-ref-for-the-test"])
    assert code != 0
    assert "git rev-parse failed" in capsys.readouterr().err


def test_a_base_that_is_not_local_is_fetched(infra):
    git = FakeGit(have_base=False, fetch=True, diff=(0, "README.md\n"))
    assert infra.changed_paths(BASE, git) == ["README.md"]
    assert ["fetch", "--quiet", "--depth", "1", "origin", BASE] in git.calls


def test_a_base_that_cannot_be_fetched_is_unknown(infra):
    assert infra.changed_paths(BASE, FakeGit(have_base=False, fetch=False)) is None


def test_a_diff_that_fails_is_unknown(infra):
    assert infra.changed_paths(BASE, FakeGit(diff=(128, ""))) is None


@pytest.mark.parametrize("base", ["", "0" * 40])
def test_a_missing_or_all_zero_base_is_unknown(infra, base):
    git = FakeGit()
    assert infra.changed_paths(base, git) is None
    assert git.calls == []


# ------------------------------------------------------------------ decision


def test_an_unrelated_change_does_not_run_the_contract(infra):
    run, reason = infra.decide(BASE, tag=False, git=FakeGit(diff=(0, "README.md\n")))
    assert not run and "not needed" in reason


def test_a_moved_pin_runs_the_contract(infra):
    run, _ = infra.decide(BASE, tag=False, git=FakeGit(diff=(0, "backend/forks/llama-cpp\n")))
    assert run


def test_an_unfetchable_base_runs_the_contract(infra):
    run, reason = infra.decide(BASE, tag=False, git=FakeGit(have_base=False, fetch=False))
    assert run and "base" in reason


def test_a_tag_runs_the_contract_without_reading_the_base(infra):
    git = FakeGit()
    run, reason = infra.decide(BASE, tag=True, git=git)
    assert run and "tag" in reason and git.calls == []


def test_inputs_changed_prints_the_output_and_notes_a_skip(infra, monkeypatch, tmp_path, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(infra, "_git", FakeGit(diff=(0, "README.md\n")))
    assert infra.main(["inputs-changed", "--base", BASE]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "run=false"
    assert "not needed" in summary.read_text(encoding="utf-8")


def test_inputs_changed_writes_no_note_when_it_runs(infra, monkeypatch, tmp_path, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(infra, "_git", FakeGit(diff=(0, "backend/forks/llama-cpp\n")))
    assert infra.main(["inputs-changed", "--base", BASE]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "run=true"
    assert not summary.exists()


def test_the_tag_flag_runs_the_contract(infra, capsys):
    assert infra.main(["inputs-changed", "--tag"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "run=true"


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
def workflow():
    return yaml.safe_load(BACKEND_CI.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def job(workflow):
    return workflow["jobs"]["backend-ci"]


def _steps(job) -> dict:
    return {step.get("name"): step for step in job["steps"]}


def _contract_steps(job) -> list:
    """The steps of the real-server contract: everything after its decision."""
    steps = job["steps"]
    start = next(i for i, step in enumerate(steps) if step.get("id") == "llama-inputs")
    return steps[start + 1 :]


GATE = "steps.llama-inputs.outputs.run != 'false'"


def test_the_decision_step_reads_the_base_and_the_ref_type(job):
    (decide,) = [step for step in job["steps"] if step.get("id") == "llama-inputs"]
    assert "runner.os == 'Linux'" in decide["if"]
    assert "inputs-changed" in decide["run"] and "--base" in decide["run"]
    base = decide["env"]["BASE_SHA"]
    assert "github.event.pull_request.base.sha" in base
    assert "github.event.merge_group.base_sha" in base
    # A push to main runs no Linux leg (the queue tested that tree).
    assert "github.event.before" not in base
    assert "github.ref_type" in str(decide["env"])


def test_the_decision_step_cannot_mask_a_script_failure(job):
    (decide,) = [step for step in job["steps"] if step.get("id") == "llama-inputs"]
    assert "|" not in decide["run"].replace("||", "")
    assert "RUNNER_TEMP" in decide["run"]


def test_every_contract_step_is_gated_on_the_decision(job):
    """A decision that wrote no output runs the contract: only an explicit
    ``false`` skips it."""
    steps = _contract_steps(job)
    assert len(steps) >= 5
    for step in steps:
        assert GATE in step["if"], step["name"]
        assert "llama-inputs.outputs.run == 'true'" not in step["if"], step["name"]


def test_a_failed_fetch_fails_the_job_after_three_attempts(job):
    fetch = _steps(job)["Fetch the llama.cpp submodule (real-server contract)"]
    assert "for attempt in 1 2 3" in fetch["run"]
    assert "exit 1" in fetch["run"]
    assert "infra" not in fetch["run"].lower()


def test_the_job_asks_for_no_actions_scope(job):
    assert job["permissions"] == {"contents": "read"}


def test_backend_ci_runs_on_release_tags(workflow):
    triggers = workflow.get("on") or workflow[True]
    assert triggers["push"]["tags"] == ["v*"]
    assert triggers["push"]["branches"] == ["main"]


def test_backend_ci_restores_the_server_cache_and_never_writes_it(job):
    uses = [step for step in job["steps"] if "llama-server" in str(step.get("with", {}))]
    assert {step["uses"].split("@")[0] for step in uses} == {"actions/cache/restore"}
    (restore,) = uses
    assert "llama-server.sha256" in restore["with"]["path"]
    assert "digest write" not in "\n".join(step.get("run", "") for step in job["steps"])


def test_the_warmer_saves_the_server_with_its_digest():
    warmer = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "cache-warmer.yml").read_text(encoding="utf-8")
    )
    steps = warmer["jobs"]["warm"]["steps"]
    (save,) = [
        step
        for step in steps
        if step.get("uses", "").startswith("actions/cache/save")
        and "llama-server" in step["with"]["path"]
    ]
    assert "llama-server.sha256" in save["with"]["path"]
    runs = "\n".join(step.get("run", "") for step in steps)
    assert "llama_contract_infra.py digest write" in runs


def test_a_restored_server_is_verified_against_its_digest(job):
    verify = [step for step in job["steps"] if "digest verify" in step.get("run", "")]
    assert len(verify) == 1
    assert "cache-hit == 'true'" in verify[0]["if"]


def test_the_contract_steps_and_the_job_are_bounded_in_time(job):
    assert isinstance(job.get("timeout-minutes"), int)
    for step in _contract_steps(job):
        assert isinstance(step.get("timeout-minutes"), int), step["name"]
