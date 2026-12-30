"""The macOS end-to-end job of a release: `.github/workflows/e2e-mac.yml` and
`scripts/ci/e2e_mac.py`.

- the job runs a tag's suite only when the tag's `frontend/e2e/groups.json`
  names macOS among its platforms; a tag that predates the suite (v1.4.2) or
  its macOS run is skipped by name, never counted as passed;
- it rebuilds the app from the tag's commit as a test build, runs every group
  on the MLX engine, and leaves a status bound to the tag, the commit and the
  run, which the release annotation holds it to (test_release_workflows.py);
- its timeouts come from the groups' budgets.

Nothing here reaches GitHub: the workflow is read as data, the script runs on
files.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "e2e-mac.yml"
GROUPS_FILE = REPO_ROOT / "frontend" / "e2e" / "groups.json"
TAG = "v1.5.0"
COMMIT = "c0ffee" + "0" * 34


def _load(relative):
    name = Path(relative).stem
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


e2e_mac = _load("scripts/ci/e2e_mac.py")
suite = e2e_mac.suite
rq = _load("scripts/ci/release_quality.py")
status_module = rq.status_module


def _workflow():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return data, data.get("on", data.get(True))


def _step(steps, name):
    (step,) = [s for s in steps if s.get("name") == name]
    return step


# ======================= whether the tag's suite runs on macOS =======================


def _ready(tmp_path, monkeypatch, capsys, manifest):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    argv = ["ready", "--tag", TAG, "--commit", COMMIT, "--manifest", str(manifest)]
    code = e2e_mac.main(argv)
    out = capsys.readouterr().out
    outputs = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    text = summary.read_text(encoding="utf-8") if summary.exists() else ""
    return code, outputs, text


def _manifest(tmp_path, **data):
    path = tmp_path / "tag-groups.json"
    groups = {"a": {"description": "d", "specs": ["boot.spec.js"], "budget_seconds": 120}}
    path.write_text(json.dumps({"groups": groups, **data}), encoding="utf-8")
    return path


def test_a_tag_whose_suite_names_macos_runs(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path, platforms=["Linux", "Windows", "macOS"])
    code, outputs, summary = _ready(tmp_path, monkeypatch, capsys, manifest)
    assert code == 0
    assert outputs == {"run": "true", "commit": COMMIT}
    assert "runs on macOS" in summary


def test_this_repositorys_suite_runs_on_macos(tmp_path, monkeypatch, capsys):
    code, outputs, _ = _ready(tmp_path, monkeypatch, capsys, GROUPS_FILE)
    assert code == 0 and outputs["run"] == "true"


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (None, "predates the end-to-end suite"),  # v1.4.2: no frontend/e2e at all
        ({}, "names no platforms"),  # a suite from before the macOS job
        ({"platforms": ["Linux", "Windows"]}, "names Linux, Windows"),
    ],
)
def test_a_tag_whose_suite_does_not_run_on_macos_is_skipped_by_name(
    tmp_path, monkeypatch, capsys, data, why
):
    manifest = tmp_path / "absent.json" if data is None else _manifest(tmp_path, **data)
    code, outputs, summary = _ready(tmp_path, monkeypatch, capsys, manifest)
    assert code == 0
    assert outputs["run"] == "false"
    assert summary.startswith("e2e-mac: skipped.") and why in summary
    assert "passed" not in summary


def test_an_unreadable_manifest_at_the_tag_is_a_defect(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "tag-groups.json"
    manifest.write_text("{ not json", encoding="utf-8")
    code, outputs, summary = _ready(tmp_path, monkeypatch, capsys, manifest)
    assert code == 1 and "run" not in outputs
    assert "not run" in summary
    bad = _manifest(tmp_path, platforms=["macOS", "macOS"])
    code, _, _ = _ready(tmp_path, monkeypatch, capsys, bad)
    assert code == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--tag", "1.5.0", "--commit", COMMIT],
        ["--tag", "v1.5.0\nv1.5.1", "--commit", COMMIT],
        ["--tag", TAG, "--commit", "c0ffee"],
        ["--tag", TAG, "--commit", COMMIT.upper()],
    ],
)
def test_the_commands_refuse_a_bad_tag_or_commit(tmp_path, argv):
    assert e2e_mac.main(["ready", *argv, "--manifest", str(GROUPS_FILE)]) == 2
    status = ["status", "--root", str(tmp_path), "--run-id", "1", "--run-attempt", "1"]
    status += ["--manifest", str(GROUPS_FILE)]
    assert e2e_mac.main([*status, *argv, "--out", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()


# ======================= the status the run leaves =======================


def _passed():
    return {
        "launched": True,
        "cdp_seconds": 1.0,
        "health_seconds": 2.0,
        "command": ["node"],
        "command_exit": 0,
        "command_timed_out": False,
        "command_seconds": 3.0,
        "shutdown_clean": True,
        "errors": [],
    }


def _result(root: Path, *groups):
    root.mkdir(parents=True, exist_ok=True)
    (root / suite.RESULT_FILE).write_text(json.dumps({"groups": list(groups)}), encoding="utf-8")


def _status(tmp_path, build="success", suite_outcome="success", attempt=1, expect=None):
    """The status command on the runner's result, the tag's manifest holding the
    groups of `expect` (the result's own without it)."""
    out = tmp_path / "out"
    if expect is None:
        try:
            result = json.loads((tmp_path / "root" / suite.RESULT_FILE).read_text("utf-8"))
            expect = [g["name"] for g in result["groups"]]
        except (OSError, ValueError):
            expect = []
    manifest = tmp_path / "tag-manifest.json"
    group = {"description": "d", "specs": ["boot.spec.js"], "budget_seconds": 120}
    manifest.write_text(
        json.dumps({"platforms": ["macOS"], "groups": {n: group for n in expect or ["a"]}})
    )
    argv = ["status", "--root", str(tmp_path / "root"), "--tag", TAG, "--commit", COMMIT]
    argv += ["--run-id", "4242", "--run-attempt", str(attempt), "--out", str(out)]
    argv += ["--build-outcome", build, "--suite-outcome", suite_outcome]
    argv += ["--manifest", str(manifest)]
    assert e2e_mac.main(argv) == 0
    status = json.loads((out / "e2e-mac-status.json").read_text(encoding="utf-8"))
    binding = json.loads((out / "e2e-mac-binding.json").read_text(encoding="utf-8"))
    return out, status, binding


def test_a_result_that_misses_a_group_of_the_manifest_is_red(tmp_path):
    # A partial run (--group) passes its groups; it is not the suite.
    _result(tmp_path / "root", {"name": "fresh-install", "exit": 0, "result": _passed()})
    _, status, _ = _status(tmp_path, expect=["fresh-install", "gestures"])
    assert status["status"] == "GATE_RED"
    assert status["reasons"] == ["group gestures: not in the result"]


def test_no_workflow_runs_some_groups_only():
    github = GROUPS_FILE.parents[2] / ".github"
    files = [p for p in github.rglob("*.y*ml") if "run_e2e_suite" in p.read_text("utf-8")]
    assert {p.name for p in files} >= {"e2e-mac.yml", "app-build-smoke.yml"}
    for path in files:
        assert not re.search(r"--group(?![s\w-])", path.read_text("utf-8")), path.name


def test_every_group_passed_is_a_pass_bound_to_the_tag_its_commit_and_the_run(tmp_path):
    _result(
        tmp_path / "root",
        {"name": "fresh-install", "exit": 0, "result": _passed()},
        {"name": "gestures", "exit": 0, "result": _passed()},
    )
    out, status, binding = _status(tmp_path)
    assert status["status"] == "PASS" and status["reasons"] == []
    assert [g["name"] for g in status["groups"]] == ["fresh-install", "gestures"]
    assert binding == {
        "schema": 1,
        "leg": "e2e-mac",
        "tag": TAG,
        "commit": COMMIT,
        "run_id": "4242",
        "run_attempt": 1,
    }
    # Every reader takes it as written (status.py), and the release
    # annotation holds it to its binding.
    path = out / "e2e-mac-status.json"
    assert status_module.read_status(path, leg="e2e-mac") == status
    statuses, substituted = rq.judge(
        "e2e-mac", out, tag=TAG, run_id="4242", run_attempt=1, commit=COMMIT
    )
    assert substituted == {} and rq.stage_verdict(statuses) == "PASS"


def test_a_failed_group_is_red_and_says_what_happened(tmp_path):
    failed = {**_passed(), "command_exit": 1}
    timed_out = {**_passed(), "command_exit": None, "command_timed_out": True}
    _result(
        tmp_path / "root",
        {"name": "fresh-install", "exit": 0, "result": _passed()},
        {"name": "conversations", "exit": 1, "result": failed},
        {"name": "errors", "exit": 1, "result": timed_out},
    )
    _, status, _ = _status(tmp_path, suite_outcome="failure")
    assert status["status"] == "GATE_RED"
    assert status["reasons"] == [
        "group conversations: failed (exit 1)",
        "group errors: timed out after 3.0 s",
    ]


def test_no_result_is_red_saying_whether_the_build_or_the_suite_stopped(tmp_path):
    _, status, _ = _status(tmp_path, build="skipped", suite_outcome="skipped")
    assert status["status"] == "GATE_RED"
    assert "the test build of the tag did not complete" in status["reasons"][0]
    _, status, _ = _status(tmp_path, build="success", suite_outcome="cancelled")
    assert status["status"] == "GATE_RED"
    assert "ended before it wrote its result (cancelled" in status["reasons"][0]


def test_a_suite_step_that_failed_after_every_group_passed_is_red(tmp_path):
    _result(tmp_path / "root", {"name": "fresh-install", "exit": 0, "result": _passed()})
    _, status, _ = _status(tmp_path, suite_outcome="failure")
    assert status["status"] == "GATE_RED"


# ======================= the workflow =======================


def test_it_is_called_by_the_release_runs_and_dispatched_to_replay_a_tag():
    data, triggers = _workflow()
    assert set(triggers) == {"workflow_call", "workflow_dispatch"}
    for trigger in ("workflow_call", "workflow_dispatch"):
        assert triggers[trigger]["inputs"] == {
            "tag": {
                "description": triggers[trigger]["inputs"]["tag"]["description"],
                "type": "string",
                "required": True,
            }
        }
    assert triggers["workflow_call"]["outputs"]["ran"]["value"] == "${{ jobs.check.outputs.run }}"
    assert data["run-name"] == "E2E mac ${{ inputs.tag }}"
    assert data["permissions"] == {}


def test_the_check_reads_the_tags_manifest_and_names_its_commit():
    data, _ = _workflow()
    check = data["jobs"]["check"]
    assert check["outputs"] == {
        "run": "${{ steps.ready.outputs.run }}",
        "commit": "${{ steps.ready.outputs.commit }}",
    }
    run = _step(check["steps"], "Find the suite at the tag")["run"]
    assert 'git fetch --no-tags --depth 1 origin "refs/tags/$TAG"' in run
    assert "FETCH_HEAD:frontend/e2e/groups.json" in run
    assert "scripts/ci/e2e_mac.py ready" in run and '>> "$GITHUB_OUTPUT"' in run


def test_the_mac_job_builds_the_tags_commit_and_judges_it_with_this_refs_tooling():
    data, _ = _workflow()
    job = data["jobs"]["e2e-mac"]
    assert job["needs"] == "check" and job["if"] == "needs.check.outputs.run == 'true'"
    assert job["runs-on"] == "macos-15"
    steps = job["steps"]
    tag = _step(steps, "Checkout the tag's commit")
    assert tag["with"]["ref"] == "${{ needs.check.outputs.commit }}"
    tooling = _step(steps, "Checkout the release tooling")
    assert tooling["with"]["path"] == "release-tooling" and "ref" not in tooling["with"]
    deps = _step(steps, "Install backend dependencies")
    assert "entrypoints/prod/mac-silicon-prod.txt" in deps["run"]
    status = _step(steps, "Write the status")
    assert status["if"] == "always()"
    assert "release-tooling/scripts/ci/e2e_mac.py status" in status["run"]
    assert "release-tooling/scripts/ci/release_quality.py render --stage e2e-mac" in status["run"]
    for option in ('--commit "$COMMIT"', '--run-id "$GITHUB_RUN_ID"', "--run-attempt"):
        assert option in status["run"], option
    hand_on = _step(steps, "Hand the status on")
    assert hand_on["if"] == "always()" and hand_on["with"]["name"] == "e2e-mac-status"


def test_the_status_reads_the_build_outcome_of_its_last_step():
    # The build's last step before the suite is the app signature's check:
    # its outcome is success only when every build step before it succeeded
    # (skipped when one failed), so the status says the build did not
    # complete whichever step failed.
    data, _ = _workflow()
    steps = data["jobs"]["e2e-mac"]["steps"]
    names = [s.get("name") for s in steps]
    suite_at = names.index("End-to-end suite")
    last_build = steps[suite_at - 1]
    assert last_build["id"] == "signature"
    for step in steps[names.index("Install backend dependencies") : suite_at]:
        assert "if" not in step and "continue-on-error" not in step, step["name"]
    env = _step(steps, "Write the status")["env"]
    assert env["BUILD_OUTCOME"] == "${{ steps.signature.outcome }}"
    assert env["SUITE_OUTCOME"] == "${{ steps.e2e.outcome }}"
    # The groups the result must hold are the tag's own (the workspace's
    # checkout, not the release tooling's).
    assert "--manifest frontend/e2e/groups.json" in _step(steps, "Write the status")["run"]


def test_the_suite_step_runs_every_group_on_the_test_app_and_gates():
    data, _ = _workflow()
    steps = data["jobs"]["e2e-mac"]["steps"]
    step = _step(steps, "End-to-end suite")
    assert "continue-on-error" not in step and "if" not in step
    lines = step["run"].strip().splitlines()
    assert lines[0] == "export ERUDI_E2E_STEP_STARTED=$(date +%s)"
    assert "scripts/ci/run_e2e_suite.py run" in step["run"] and "--gate" in step["run"]
    assert "--xvfb" not in step["run"]
    names = [s.get("name") for s in steps]
    assert names.index("Check the macOS app signature") < names.index(step["name"])
    note = _step(steps, "Report an end-to-end failure")
    assert "--gate --artifact e2e-mac-failure" in note["run"]


# The build's estimate (the backend's lock, its freeze and the app's
# packaging), to revisit from the first tag runs, and the margin the job keeps
# past the suite step: a build slower than its estimate must not let the
# job's timeout cut a group mid-run, before the status is written.
BUILD_ESTIMATE_MINUTES = 30
END_MARGIN_MINUTES = 10


def test_the_timeouts_come_from_the_groups_budgets():
    # The suite step's timeout is the runner's own bound for the groups
    # (run_e2e_suite.py step_timeout_minutes), as on the full-app smoke; the
    # job's covers the build's estimate, that step and an end margin.
    data, _ = _workflow()
    job = data["jobs"]["e2e-mac"]
    minutes = _step(job["steps"], "End-to-end suite")["timeout-minutes"]
    assert minutes == suite.step_timeout_minutes(suite.load_groups(GROUPS_FILE), "macOS")
    assert job["timeout-minutes"] >= BUILD_ESTIMATE_MINUTES + minutes + END_MARGIN_MINUTES
    # A suite drifting toward an hour on macOS is a budget or a factor to
    # revisit from the job summaries, never a bigger timeout.
    assert minutes < 60


def test_one_run_per_tag_at_a_time():
    data, _ = _workflow()
    assert data["jobs"]["e2e-mac"]["concurrency"] == {
        "group": "e2e-mac-${{ inputs.tag }}",
        "cancel-in-progress": False,
    }
