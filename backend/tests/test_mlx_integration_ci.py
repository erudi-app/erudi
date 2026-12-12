"""The `mlx-integration` job of `.github/workflows/quality.yml`.

Three pieces keep the job honest:

- ``scripts/ci/check_mlx_junit.py``, the anti-skip guard: the MLX fixture
  *skips* when it cannot run (not an Apple Silicon host, model download
  failed), so a green pytest step can prove nothing. The guard reads the
  junit report and fails unless the suite really ran: at least one test
  passed, none failed, and every skip is one of the opt-in skips it lists.
- ``scripts/ci/mlx_surface.py``, the paths the job runs for on a pull request.
- The workflow itself: no nightly trigger, never in the merge queue, its own
  permissions per job, the guard on the report pytest writes.
"""

import importlib.util
import re
from pathlib import Path

import pytest
import yaml  # langchain-core's dependency, in every lock (and meta/dev.txt)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
JUNIT = Path(__file__).resolve().parent / "fixtures" / "junit"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "quality.yml"


def _load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load("scripts/ci/check_mlx_junit.py")
surface = _load("scripts/ci/mlx_surface.py")


# ---------------- the anti-skip guard, on junit fixtures ----------------


def test_a_run_that_loaded_the_model_passes(capsys):
    assert guard.main([str(JUNIT / "mlx_green.xml")]) == 0
    out = capsys.readouterr().out
    assert "3 passed" in out and "3 skipped" in out


def test_a_non_mlx_host_where_every_test_skipped_fails(capsys):
    assert guard.main([str(JUNIT / "mlx_non_mlx_host.xml")]) == 1
    out = capsys.readouterr().out
    assert "no test passed" in out
    assert "MLX_Engine not selected on this platform" in out
    # A module-level skip keeps its reason in the element text, not the message.
    assert "tests.test_embedder_child_real: mlx_vlm embedding child requires Apple Silicon" in out


def test_a_model_download_that_skipped_the_model_tests_fails(capsys):
    # Some mlx_only tests need no model and still pass: "not all skipped" is
    # not enough, the fixture's own skip must fail the run.
    assert guard.main([str(JUNIT / "mlx_model_unavailable.xml")]) == 1
    out = capsys.readouterr().out
    assert "unexpected skip" in out
    assert "test_switch_to_other_weights_terminates_the_old_child" in out
    assert "Cannot fetch MLX test model" in out


def test_a_failure_or_an_error_fails(capsys):
    assert guard.main([str(JUNIT / "mlx_with_failure.xml")]) == 1
    out = capsys.readouterr().out
    assert "test_switch_to_other_weights_terminates_the_old_child" in out
    assert "test_a_stopped_load_terminates_its_child" in out


def test_a_report_with_no_test_fails(capsys):
    assert guard.main([str(JUNIT / "mlx_nothing_collected.xml")]) == 1
    assert "no test collected" in capsys.readouterr().out


def test_a_missing_or_unreadable_report_is_a_usage_error(tmp_path):
    assert guard.main([str(tmp_path / "absent.xml")]) == 2
    broken = tmp_path / "broken.xml"
    broken.write_text("<testsuites><testsuite>", encoding="utf-8")
    assert guard.main([str(broken)]) == 2


def test_the_verdict_goes_to_the_step_summary(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert guard.main([str(JUNIT / "mlx_model_unavailable.xml")]) == 1
    text = summary.read_text(encoding="utf-8")
    assert "Cannot fetch MLX test model" in text
    assert "FAIL" in text


def test_every_allowed_skip_is_a_reason_the_tests_still_give():
    """An allowed skip whose message no test emits any more is dead weight;
    worse, a reworded opt-in skip would fail the job. Both show up here."""
    sources = "\n".join(
        path.read_text(encoding="utf-8") for path in (REPO_ROOT / "backend" / "tests").glob("*.py")
    )
    assert guard.ALLOWED_SKIPS
    for prefix in guard.ALLOWED_SKIPS:
        assert prefix in sources, prefix


def test_no_allowed_skip_lets_the_fixture_skip_through():
    for reason in (
        "MLX_Engine not selected on this platform — MLX fixture skipped",
        "huggingface_hub not available: No module named 'huggingface_hub'",
        "Cannot fetch MLX test model 'x' (offline?): boom",
        "mlx-vlm is macOS/Apple-Silicon only",
        "the MLX engine only runs on Apple Silicon",
    ):
        assert not guard.skip_is_allowed(reason), reason


# ---------------- the MLX surface (pull request path filter) ----------------


@pytest.mark.parametrize(
    "path",
    [
        "backend/src/engines/mlx_engine.py",
        "backend/src/engines/_mlx_vlm_server_runner.py",
        "backend/src/engines/mlx_child_log.py",
        "backend/src/engines/base_chat_server_engine.py",
        "backend/requirements/lock/mac-silicon-prod.txt",
        "backend/requirements/meta/mac-silicon-specs.txt",
        "backend/tests/conftest.py",
        "backend/tests/test_mlx_engine_server.py",
        ".github/workflows/quality.yml",
        "scripts/ci/check_mlx_junit.py",
    ],
)
def test_the_mlx_surface_holds(path):
    assert surface.touches_mlx([path])


@pytest.mark.parametrize(
    "path",
    [
        "backend/src/engines/cuda_engine.py",
        "backend/src/engines/cuda_memory.py",
        "backend/requirements/lock/win-cuda-prod.txt",
        "backend/tests/test_engines.py",
        "frontend/src/App.jsx",
        "docs/usage.md",
    ],
)
def test_paths_off_the_mlx_surface_do_not_run_the_job(path):
    assert not surface.touches_mlx([path])


def test_no_changed_file_means_no_run():
    assert not surface.touches_mlx([])


def test_every_mlx_only_test_file_is_on_the_surface():
    """A new mlx_only test file must trigger the job that runs it."""
    tests = REPO_ROOT / "backend" / "tests"
    marked = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in tests.rglob("*.py")
        if "pytest.mark.mlx_only" in path.read_text(encoding="utf-8")
    ]
    assert marked
    for path in marked:
        assert surface.touches_mlx([path]), path


def test_every_literal_surface_path_exists():
    for pattern in surface.MLX_SURFACE:
        if not any(ch in pattern for ch in "*?["):
            assert (REPO_ROOT / pattern).exists(), pattern


def test_the_surface_script_reads_changed_paths_on_stdin(capsys, monkeypatch):
    import io

    monkeypatch.setattr(
        "sys.stdin", io.StringIO("docs/usage.md\nbackend/src/engines/mlx_engine.py\n")
    )
    assert surface.main([]) == 0
    assert capsys.readouterr().out.strip() == "mlx=true"
    monkeypatch.setattr("sys.stdin", io.StringIO("docs/usage.md\n"))
    assert surface.main([]) == 0
    assert capsys.readouterr().out.strip() == "mlx=false"


# ---------------- the workflow ----------------


def _workflow():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML reads the bare `on:` key as the boolean True.
    return data, data.get("on", data.get(True))


def test_quality_runs_no_nightly_job_and_stays_out_of_the_merge_queue():
    _, triggers = _workflow()
    assert "schedule" not in triggers
    assert "merge_group" not in triggers
    assert "pull_request_target" not in triggers
    assert set(triggers) == {"pull_request", "push", "workflow_dispatch"}
    assert triggers["push"] == {"tags": ["v*"]}


def test_dispatch_takes_a_purpose_and_a_frozen_source():
    _, triggers = _workflow()
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["purpose"]["type"] == "choice"
    assert inputs["purpose"]["options"] == ["run", "calibrate"]
    assert inputs["purpose"]["default"] == "run"
    assert inputs["frozen_from"]["type"] == "string"
    assert inputs["frozen_from"]["default"] == ""


def test_every_job_declares_its_own_read_only_permissions():
    data, _ = _workflow()
    assert data["permissions"] == {}
    for name, job in data["jobs"].items():
        assert job["permissions"] == {"contents": "read"}, name


def test_dispatch_inputs_reach_shell_only_through_env():
    # An input expanded inside `run:` is pasted into the script before the
    # shell parses it; through `env:` it stays data.
    data, _ = _workflow()
    for job in data["jobs"].values():
        for step in job["steps"]:
            assert "inputs." not in step.get("run", ""), step.get("name")


def test_mlx_integration_runs_the_marked_suite_and_guards_its_report():
    data, _ = _workflow()
    job = data["jobs"]["mlx-integration"]
    assert job["runs-on"] == "macos-15"
    assert job["needs"] == "paths"
    assert "needs.paths.outputs.mlx" in job["if"]
    runs = [step.get("run", "") for step in job["steps"]]
    (tests,) = [i for i, run in enumerate(runs) if re.search(r"-m mlx_only\b", run)]
    report = re.search(r"--junitxml[= ](\S+)", runs[tests]).group(1)
    (check,) = [i for i, run in enumerate(runs) if "check_mlx_junit.py" in run]
    assert check > tests
    assert Path(report).name in runs[check]


def test_the_workflow_fetches_the_model_the_fixture_loads():
    from tests.conftest import MLX_TEST_MODEL_REPO

    data, _ = _workflow()
    assert data["jobs"]["mlx-integration"]["env"]["MLX_TEST_MODEL_REPO"] == MLX_TEST_MODEL_REPO


def test_the_pull_request_filter_comes_from_the_surface_script():
    data, _ = _workflow()
    runs = "\n".join(step.get("run", "") for step in data["jobs"]["paths"]["steps"])
    assert "scripts/ci/mlx_surface.py" in runs
