"""The `mlx-integration` job of `.github/workflows/quality.yml`.

Three pieces keep the job honest:

- ``scripts/ci/check_mlx_junit.py``, the anti-skip guard: the MLX fixture
  *skips* when it cannot run (not an Apple Silicon host, model download
  failed), so a green pytest step can prove nothing. The guard reads the
  junit report and fails unless the suite really ran: the sentinel test
  passed, none failed, and every skip is one of the opt-in skips it lists.
- ``scripts/ci/mlx_surface.py``, the paths the job runs for on a pull request.
- The workflow itself: no nightly trigger, never in the merge queue, nothing
  on a draft, its own permissions per job, no cache written, the guard on the
  report pytest writes.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml  # langchain-core's dependency, in every lock (and meta/dev.txt)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND = REPO_ROOT / "backend"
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


def _check(fixture):
    # The fixtures name the test modules of this repository: resolve them here.
    return guard.main([str(JUNIT / fixture), "--rootdir", str(BACKEND)])


def test_a_run_that_loaded_the_model_passes(capsys):
    assert _check("mlx_green.xml") == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "3 passed" in out and "3 skipped" in out


def test_a_non_mlx_host_where_every_test_skipped_fails(capsys):
    assert _check("mlx_non_mlx_host.xml") == 1
    out = capsys.readouterr().out
    assert "no test passed" in out
    assert "MLX_Engine not selected on this platform" in out
    # A module-level skip keeps its reason in the element text, not the message.
    assert "tests.test_embedder_child_real: mlx_vlm embedding child requires Apple Silicon" in out


def test_a_model_download_that_skipped_the_model_tests_fails(capsys):
    # Some mlx_only tests need no model and still pass: "not all skipped" is
    # not enough, the fixture's own skip must fail the run.
    assert _check("mlx_model_unavailable.xml") == 1
    out = capsys.readouterr().out
    assert "unexpected skip" in out
    assert "test_switch_to_other_weights_terminates_the_old_child" in out
    assert "Cannot fetch MLX test model" in out


def test_a_failure_or_an_error_fails(capsys):
    assert _check("mlx_with_failure.xml") == 1
    out = capsys.readouterr().out
    assert "test_switch_to_other_weights_terminates_the_old_child" in out
    assert "test_a_stopped_load_terminates_its_child" in out


def test_a_run_without_the_sentinel_fails(capsys):
    # Tests passed, none skipped, but the one that proves a real child served
    # a real model is absent: a narrowed selection proves less than the job says.
    assert _check("mlx_without_sentinel.xml") == 1
    out = capsys.readouterr().out
    assert "sentinel" in out
    assert guard.SENTINEL in out


def test_xfails_foreign_collection_skips_and_quoted_reasons_are_no_false_red(capsys):
    """An xfail is counted on its own; a module-level skip of a module that is
    not mlx_only (collected, then deselected by -m) is ignored; a reason that
    holds an apostrophe is still read (pytest then quotes it with ")."""
    assert _check("mlx_tolerated_skips.xml") == 0
    out = capsys.readouterr().out
    assert "1 xfailed" in out
    assert "tests.test_engines" in out and "ignored" in out
    assert "it's" in out


def test_a_collection_skip_of_an_unknown_module_counts_as_mlx(tmp_path, capsys):
    # A module the guard cannot find on disk is not assumed foreign.
    assert guard.main([str(JUNIT / "mlx_tolerated_skips.xml"), "--rootdir", str(tmp_path)]) == 1
    assert "unexpected skip: tests.test_engines" in capsys.readouterr().out


def test_the_sentinel_is_a_test_that_exists():
    module, _, test = guard.SENTINEL.partition("::")
    classname, _, name = module.rpartition(".")
    source = (BACKEND / (classname.replace(".", "/") + ".py")).read_text(encoding="utf-8")
    assert f"class {name}" in source and f"def {test}(" in source


def test_a_report_with_no_test_fails(capsys):
    assert _check("mlx_nothing_collected.xml") == 1
    assert "no test collected" in capsys.readouterr().out


def test_a_missing_or_unreadable_report_is_a_usage_error(tmp_path):
    assert guard.main([str(tmp_path / "absent.xml")]) == 2
    broken = tmp_path / "broken.xml"
    broken.write_text("<testsuites><testsuite>", encoding="utf-8")
    assert guard.main([str(broken)]) == 2
    assert guard.main([]) == 2


def test_the_verdict_goes_to_the_step_summary(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert _check("mlx_model_unavailable.xml") == 1
    text = summary.read_text(encoding="utf-8")
    assert "Cannot fetch MLX test model" in text
    assert "FAIL" in text


def test_every_allowed_skip_is_a_reason_the_tests_still_give():
    """An allowed skip whose message no test emits any more is dead weight;
    worse, a reworded opt-in skip would fail the job. Both show up here."""
    sources = "\n".join(
        path.read_text(encoding="utf-8") for path in (BACKEND / "tests").glob("*.py")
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
        "backend/src/engines/integrity.py",
        "backend/src/engines/working_window.py",
        "backend/src/agents/model_factory.py",
        "backend/src/ingestion/mlx_embedder.py",
        "backend/src/ingestion/embedder_child.py",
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
        # The agent layer changes too often for the macOS runners; the tag and
        # the dispatch run the suite through it.
        "backend/src/agents/runner.py",
        "backend/src/agents/chat_model.py",
        # Skipped in CI every time (no e5 snapshot): there is no run to trigger.
        "backend/tests/test_embedder_child_real.py",
        "frontend/src/App.jsx",
        "docs/usage.md",
    ],
)
def test_paths_off_the_mlx_surface_do_not_run_the_job(path):
    assert not surface.touches_mlx([path])


def test_no_changed_file_means_no_run():
    assert not surface.touches_mlx([])


def test_every_mlx_only_test_file_is_on_the_surface():
    """A new mlx_only test file must trigger the job that runs it, unless it
    is listed as one CI never runs."""
    marked = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in (BACKEND / "tests").rglob("*.py")
        if "pytest.mark.mlx_only" in path.read_text(encoding="utf-8")
    ]
    assert marked
    for path in marked:
        assert surface.touches_mlx([path]) or path in surface.NOT_RUN_IN_CI, path


def test_a_file_ci_never_runs_skips_whole_for_an_allowed_reason():
    for path in surface.NOT_RUN_IN_CI:
        source = (REPO_ROOT / path).read_text(encoding="utf-8")
        assert "allow_module_level=True" in source, path
        assert any(prefix in source for prefix in guard.ALLOWED_SKIPS), path


def test_every_literal_surface_path_exists():
    for pattern in surface.MLX_SURFACE + surface.NOT_RUN_IN_CI:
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


def _steps(job):
    data, _ = _workflow()
    return data["jobs"][job]["steps"]


def test_quality_runs_no_nightly_job_and_stays_out_of_the_merge_queue():
    _, triggers = _workflow()
    assert "schedule" not in triggers
    assert "merge_group" not in triggers
    assert "pull_request_target" not in triggers
    # workflow_call: the release stages (tests/test_n1_ci.py).
    assert set(triggers) == {"pull_request", "push", "workflow_dispatch", "workflow_call"}
    assert triggers["push"] == {"tags": ["v*"]}


def test_draft_pull_requests_run_nothing():
    data, triggers = _workflow()
    assert triggers["pull_request"]["types"] == [
        "opened",
        "synchronize",
        "reopened",
        "ready_for_review",
    ]
    # mlx-integration needs paths: skipping paths skips everything.
    assert "!github.event.pull_request.draft" in data["jobs"]["paths"]["if"]


def test_a_new_push_cancels_only_the_pull_requests_own_stale_run():
    data, _ = _workflow()
    assert data["concurrency"] == {
        # A release stage's name keeps two stages of one release run apart.
        "group": "quality-${{ github.event.pull_request.number || github.run_id }}"
        "${{ inputs.stage && format('-{0}', inputs.stage) || '' }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
    job = data["jobs"]["mlx-integration"]["concurrency"]
    assert "'quality-macos'" in job["group"]
    assert job["cancel-in-progress"] is False


def test_dispatch_takes_a_purpose_and_a_frozen_source():
    _, triggers = _workflow()
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["purpose"]["type"] == "choice"
    assert inputs["purpose"]["options"] == ["run", "calibrate"]
    assert inputs["purpose"]["default"] == "run"
    assert inputs["frozen_from"]["type"] == "string"
    assert inputs["frozen_from"]["default"] == ""
    # Read with frozen_from only: which release stage the dispatch replays.
    assert inputs["stage"]["type"] == "choice"
    assert inputs["stage"]["options"] == ["n1", "cudabundle"]
    assert inputs["stage"]["default"] == "n1"


def test_every_job_declares_its_own_read_only_permissions():
    data, _ = _workflow()
    assert data["permissions"] == {}
    for name, job in data["jobs"].items():
        # The calibration fold reads earlier runs' artifacts through the API.
        expected = {"contents": "read", "actions": "read"} if name == "calibration" else None
        assert job["permissions"] == (expected or {"contents": "read"}), name
        assert set(job["permissions"].values()) == {"read"}, name


def test_no_expression_is_expanded_inside_a_script():
    # An expression expanded inside `run:` is pasted into the script before
    # the shell parses it; through `env:` it stays data.
    data, _ = _workflow()
    for job in data["jobs"].values():
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step.get("name")


def _dispatch_check(tmp_path, **env):
    (step,) = [s for s in _steps("paths") if s.get("name") == "Check the dispatch inputs"]
    return subprocess.run(
        ["bash", "-c", step["run"]],
        env={**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), **env},
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the step under bash"
)
def test_the_dispatch_inputs_fail_closed(tmp_path):
    for purpose in ("run", "calibrate"):
        # A dispatch always carries a stage (its default): read with a frozen
        # source only.
        assert (
            _dispatch_check(tmp_path, PURPOSE=purpose, STAGE="n1", FROZEN_FROM="").returncode == 0
        )
    # A frozen dispatch replays a stage on a published release's backend.
    for stage in ("n1", "cudabundle"):
        frozen = _dispatch_check(tmp_path, PURPOSE="run", STAGE=stage, FROZEN_FROM="release:v1.4.2")
        assert frozen.returncode == 0, frozen.stdout
    bad = _dispatch_check(tmp_path, PURPOSE="run", STAGE="n1", FROZEN_FROM="v1.4.2")
    assert bad.returncode != 0 and "frozen_from must be" in bad.stdout
    # The whole value is matched, never one of its lines.
    for value in ("release:v1.4.2\nrelease:v1.4.3", "release:v1.4.2\n", "x\nrelease:v1.4.2"):
        bad = _dispatch_check(tmp_path, PURPOSE="run", STAGE="n1", FROZEN_FROM=value)
        assert bad.returncode != 0 and "frozen_from must be" in bad.stdout, repr(value)
    assert _dispatch_check(tmp_path, PURPOSE="nightly", STAGE="n1", FROZEN_FROM="").returncode != 0


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the step under bash"
)
def test_a_release_stage_is_checked_then_runs(tmp_path):
    # A release stage (a call: no purpose) on the draft's frozen backend.
    for stage in ("n1", "cudabundle"):
        good = _dispatch_check(tmp_path, STAGE=stage, FROZEN_FROM="release:v1.5.0", PURPOSE="")
        assert good.returncode == 0, good.stdout
    # A stage without its frozen source never runs on the sources instead.
    sourceless = _dispatch_check(tmp_path, STAGE="n1", FROZEN_FROM="", PURPOSE="")
    assert sourceless.returncode != 0 and "frozen_from" in sourceless.stdout
    bad_stage = _dispatch_check(tmp_path, STAGE="nightly", FROZEN_FROM="release:v1.5.0")
    assert bad_stage.returncode != 0 and "stage must be" in bad_stage.stdout
    for frozen in ("v1.5.0", "release:main", "release:v1.5.0; rm -rf /", ""):
        bad = _dispatch_check(tmp_path, STAGE="cudabundle", FROZEN_FROM=frozen)
        assert bad.returncode != 0 and "frozen_from must be" in bad.stdout, frozen


def test_the_input_check_runs_whenever_a_frozen_backend_is_asked_for():
    # Either input alone is enough to run the refusal: a call that named only
    # one of them must not slip past to the legs.
    (step,) = [s for s in _steps("paths") if s.get("name") == "Check the dispatch inputs"]
    assert step["if"] == (
        "github.event_name == 'workflow_dispatch' || inputs.frozen_from != ''"
        " || inputs.stage != ''"
    )
    assert step["env"]["STAGE"] == "${{ inputs.stage }}"


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the step under bash"
)
def test_a_frozen_source_without_a_stage_off_a_dispatch_is_refused(tmp_path):
    result = _dispatch_check(tmp_path, STAGE="", FROZEN_FROM="release:v1.5.0", PURPOSE="")
    assert result.returncode != 0


def test_a_frozen_run_never_runs_the_source_suite():
    # The tag push runs mlx-integration on its own; a release stage or a
    # frozen dispatch tests the frozen backend alone.
    (step,) = [s for s in _steps("paths") if s.get("name") == "Decide which jobs run"]
    assert step["env"]["FROZEN_FROM"] == "${{ inputs.frozen_from }}"
    assert 'if [ -n "$FROZEN_FROM" ]; then' in step["run"]
    frozen_branch = step["run"].split('if [ -n "$FROZEN_FROM" ]; then', 1)[1].split("elif", 1)[0]
    assert 'echo "mlx=false"' in frozen_branch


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


def test_the_workflow_fetches_the_model_and_revision_the_fixture_loads():
    from tests.conftest import MLX_TEST_MODEL_REPO, MLX_TEST_MODEL_REVISION

    data, _ = _workflow()
    job = data["jobs"]["mlx-integration"]
    assert job["env"]["MLX_TEST_MODEL_REPO"] == MLX_TEST_MODEL_REPO
    assert job["env"]["MLX_TEST_MODEL_REVISION"] == MLX_TEST_MODEL_REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", MLX_TEST_MODEL_REVISION)
    (fetch,) = [s for s in job["steps"] if s.get("name") == "Fetch the MLX test model"]
    assert "MLX_TEST_MODEL_REVISION" in fetch["run"]


def test_the_suite_runs_offline_on_the_fetched_model():
    (suite,) = [s for s in _steps("mlx-integration") if "-m mlx_only" in s.get("run", "")]
    assert suite["env"]["HF_HUB_OFFLINE"] == "1"


def test_the_job_never_writes_a_cache_entry():
    steps = _steps("mlx-integration")
    uses = [s.get("uses", "") for s in steps]
    assert not any(u.startswith(("actions/cache@", "actions/cache/save@")) for u in uses)
    for step in steps:
        assert "cache" not in step.get("with", {}), step.get("name")
    (restore,) = [s for s in steps if s.get("uses", "").startswith("actions/cache/restore@")]
    # backend-ci's macos-15 entry, as actions/setup-python keys it.
    assert restore["with"]["key"].startswith("setup-python-macOS-arm64-python-")
    assert restore["with"]["key"].endswith("-pip-${{ hashFiles('backend/requirements/**') }}")


def test_the_tool_call_step_keeps_its_evidence():
    steps = _steps("mlx-integration")
    (tool,) = [s for s in steps if s.get("continue-on-error")]
    assert "tests/test_mlx_engine_server.py::TestToolCallReal" in tool["run"]
    (suite,) = [s for s in steps if "-m mlx_only" in s.get("run", "")]
    assert "--deselect tests/test_mlx_engine_server.py::TestToolCallReal" in suite["run"]
    artifacts = tool["env"]["ERUDI_TEST_ARTIFACTS_DIR"]
    (upload,) = [s for s in steps if s.get("uses", "").startswith("actions/upload-artifact@")]
    assert f"steps.{tool['id']}.outcome == 'failure'" in upload["if"]
    assert "failure()" in upload["if"]
    assert f"backend/{artifacts}" in upload["with"]["path"]


def test_the_pull_request_filter_comes_from_the_surface_script():
    runs = "\n".join(step.get("run", "") for step in _steps("paths"))
    assert "scripts/ci/mlx_surface.py" in runs
