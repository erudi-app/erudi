"""scripts/ci/run_e2e_suite.py: one packaged app per group of end-to-end specs.

The groups manifest (frontend/e2e/groups.json) is held to the spec files on
disk; the runner is driven against the fake app of test_launch_packaged_app.py
with a stand-in for `playwright test`; the workflow step that calls it is held
to its advisory shape and to a timeout that covers its worst case.
"""

import importlib.util
import json
import pathlib
import sys

import pytest
import yaml

from tests.test_launch_packaged_app import _FAKE_APP

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "run_e2e_suite", _ROOT / "scripts" / "ci" / "run_e2e_suite.py"
)
suite = importlib.util.module_from_spec(_SPEC)
sys.modules["run_e2e_suite"] = suite
_SPEC.loader.exec_module(suite)

pytestmark = pytest.mark.unit

E2E_DIR = _ROOT / "frontend" / "e2e"
GROUPS_FILE = E2E_DIR / "groups.json"


def _manifest(tmp_path, groups):
    path = tmp_path / "groups.json"
    path.write_text(json.dumps({"groups": groups}))
    return path


def _specs(tmp_path, *names):
    e2e = tmp_path / "e2e"
    for name in names:
        (e2e / name).parent.mkdir(parents=True, exist_ok=True)
        (e2e / name).write_text("// spec\n")
    return e2e


def _group(*specs, description="d"):
    return {"description": description, "specs": list(specs)}


# ── The manifest ─────────────────────────────────────────────────────────────


def test_every_spec_of_the_repository_is_in_exactly_one_group():
    groups = suite.load_groups(GROUPS_FILE)
    assert suite.group_problems(groups, E2E_DIR) == []


def test_boot_spec_runs_alone_on_a_fresh_install():
    groups = suite.load_groups(GROUPS_FILE)
    assert groups["fresh-install"]["specs"] == ["boot.spec.js"]


def test_a_spec_in_no_group_is_reported(tmp_path):
    e2e = _specs(tmp_path, "boot.spec.js", "arena.spec.js")
    groups = suite.load_groups(_manifest(tmp_path, {"fresh-install": _group("boot.spec.js")}))
    problems = suite.group_problems(groups, e2e)
    assert any("arena.spec.js" in p and "no group" in p for p in problems), problems


def test_a_spec_in_two_groups_is_reported(tmp_path):
    e2e = _specs(tmp_path, "boot.spec.js")
    groups = suite.load_groups(
        _manifest(tmp_path, {"a": _group("boot.spec.js"), "b": _group("boot.spec.js")})
    )
    problems = suite.group_problems(groups, e2e)
    assert any("boot.spec.js" in p and "two groups" in p for p in problems), problems


def test_a_listed_spec_that_does_not_exist_is_reported(tmp_path):
    e2e = _specs(tmp_path, "boot.spec.js")
    groups = suite.load_groups(_manifest(tmp_path, {"a": _group("boot.spec.js", "ghost.spec.js")}))
    assert any("ghost.spec.js" in p for p in suite.group_problems(groups, e2e))


def test_nested_specs_are_named_by_their_path_under_e2e(tmp_path):
    e2e = _specs(tmp_path, "chat/queue.spec.js")
    groups = suite.load_groups(_manifest(tmp_path, {"chat": _group("chat/queue.spec.js")}))
    assert suite.group_problems(groups, e2e) == []


@pytest.mark.parametrize(
    "groups, expected",
    [
        ({}, "no group"),
        ({"Fresh Install": _group("boot.spec.js")}, "name"),
        ({"a": {"specs": ["boot.spec.js"]}}, "description"),
        ({"a": _group()}, "no spec"),
        ({"a": {**_group("boot.spec.js"), "extra": 1}}, "unknown key"),
    ],
)
def test_a_malformed_manifest_is_refused(tmp_path, groups, expected):
    with pytest.raises(ValueError, match=expected):
        suite.load_groups(_manifest(tmp_path, groups))


# ── The run ──────────────────────────────────────────────────────────────────

# Stands in for `playwright test`: records its group and data root, and fails
# for the group named in FAIL_GROUP.
_SUITE = """
import json, os, pathlib, sys
group = os.environ["ERUDI_E2E_GROUP"]
root = os.environ["ERUDI_E2E_DATA_ROOT"]
with open(sys.argv[1], "a") as handle:
    handle.write(json.dumps({"group": group, "root": root,
                             "files": sorted(os.listdir(root))}) + "\\n")
sys.exit(1 if group == os.environ.get("FAIL_GROUP") else 0)
"""


def _run(tmp_path, monkeypatch, groups, fail_group=None):
    monkeypatch.setenv("FAKE_MODE", "close")
    if fail_group:
        monkeypatch.setenv("FAIL_GROUP", fail_group)
    monkeypatch.setattr(suite.launch, "PLATFORM", "linux")
    app = tmp_path / "fake_app.py"
    app.write_text(_FAKE_APP)
    command = tmp_path / "suite.py"
    command.write_text(_SUITE)
    seen = tmp_path / "seen.ndjson"
    e2e = _specs(tmp_path, *[s for g in groups.values() for s in g["specs"]])
    summary = tmp_path / "summary.md"
    root = tmp_path / "e2e-root"
    code = suite.main(
        [
            "run",
            sys.executable,
            "--root",
            str(root),
            "--groups",
            str(_manifest(tmp_path, groups)),
            "--e2e-dir",
            str(e2e),
            "--summary-file",
            str(summary),
            # Forwarded to the launcher: the fake app is a script.
            "--arg",
            str(app),
            "--cdp-timeout",
            "180",
            "--health-timeout",
            "180",
            "--",
            sys.executable,
            str(command),
            str(seen),
        ]
    )
    runs = [json.loads(line) for line in seen.read_text().splitlines()] if seen.exists() else []
    return code, root, runs, summary.read_text(encoding="utf-8")


def test_each_group_gets_its_own_app_on_a_fresh_data_root(tmp_path, monkeypatch):
    groups = {"fresh-install": _group("boot.spec.js"), "chat": _group("chat.spec.js")}
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups)
    assert code == 0, summary
    assert [r["group"] for r in runs] == ["fresh-install", "chat"]
    roots = [pathlib.Path(r["root"]) for r in runs]
    assert roots == [(root / "fresh-install").resolve(), (root / "chat").resolve()]
    # Each group's root holds what its own app wrote, before its suite ran.
    assert all("app-env.json" in r["files"] for r in runs)
    result = json.loads((root / "e2e-result.json").read_text())
    assert [g["name"] for g in result["groups"]] == ["fresh-install", "chat"]
    assert all(g["exit"] == 0 for g in result["groups"])
    # One section per group, then the run's own line.
    assert summary.index("### End-to-end: fresh-install") < summary.index("### End-to-end: chat")
    assert "End-to-end suite: 2 groups, all passed" in summary


def test_a_failing_group_fails_the_run_and_the_next_group_still_runs(tmp_path, monkeypatch):
    groups = {"fresh-install": _group("boot.spec.js"), "chat": _group("chat.spec.js")}
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups, fail_group="fresh-install")
    assert code == 1
    assert [r["group"] for r in runs] == ["fresh-install", "chat"]
    result = json.loads((root / "e2e-result.json").read_text())
    assert [g["exit"] for g in result["groups"]] == [1, 0]
    assert "End-to-end suite: 2 groups, failed: fresh-install" in summary


def test_the_run_refuses_a_manifest_that_misses_a_spec(tmp_path):
    groups = {"fresh-install": _group("boot.spec.js")}
    e2e = _specs(tmp_path, "boot.spec.js", "arena.spec.js")  # arena: in no group
    code = suite.main(
        [
            "run",
            sys.executable,
            "--root",
            str(tmp_path / "root"),
            "--groups",
            str(_manifest(tmp_path, groups)),
            "--e2e-dir",
            str(e2e),
            "--summary-file",
            str(tmp_path / "summary.md"),
        ]
    )
    assert code == 1
    assert not (tmp_path / "root").exists()  # nothing was launched
    assert "arena.spec.js" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_the_default_command_runs_playwright_with_the_suite_config():
    command = suite.default_command()
    assert command[0] == "node"
    assert command[1:] == [
        "node_modules/@playwright/test/cli.js",
        "test",
        "--config",
        "e2e/playwright.config.js",
    ]


# ── The annotation ───────────────────────────────────────────────────────────


def _result(**overrides):
    result = {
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
    result.update(overrides)
    return result


@pytest.mark.parametrize(
    "overrides, expected",
    [
        (
            {"health_seconds": None, "command_exit": None, "errors": ["backend health: HTTP 503"]},
            "did not run: the app did not come up (backend health: HTTP 503)",
        ),
        (
            {"launched": False, "command_exit": None, "errors": ["data root x is not empty"]},
            "did not run: the app did not come up (data root x is not empty)",
        ),
        ({"command_exit": None, "command_timed_out": True}, "timed out after 3.0 s"),
        ({"command_exit": 1}, "failed (exit 1)"),
        (
            {"shutdown_clean": False, "errors": ["postmaster.pid left behind"]},
            "passed, but the app did not close cleanly (postmaster.pid left behind)",
        ),
    ],
)
def test_the_annotation_says_what_happened(overrides, expected):
    assert suite.describe(_result(**overrides)) == expected


def test_annotate_writes_one_warning_per_failed_group(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    (root / "e2e-result.json").write_text(
        json.dumps(
            {
                "groups": [
                    {"name": "fresh-install", "exit": 1, "result": _result(command_exit=1)},
                    {"name": "chat", "exit": 0, "result": _result()},
                ]
            }
        )
    )
    assert suite.main(["annotate", "--root", str(root), "--os", "Linux"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out == [
        "::warning title=End-to-end suite (advisory)::Linux, group fresh-install: failed (exit 1)."
        " The job summary lists the tests; the e2e-failure-Linux artifact holds the logs,"
        " the mock journal and the traces."
    ]


def test_annotate_without_a_result_says_the_step_ended_before_writing_one(tmp_path, capsys):
    assert suite.main(["annotate", "--root", str(tmp_path / "none"), "--os", "Windows"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("::warning title=End-to-end suite (advisory)::Windows:")
    assert "ended before it wrote its result" in out


# ── The workflow ─────────────────────────────────────────────────────────────


def _workflow():
    return yaml.safe_load(
        (_ROOT / ".github/workflows/app-build-smoke.yml").read_text(encoding="utf-8")
    )


def _steps():
    return next(iter(_workflow()["jobs"].values()))["steps"]


def _step(step_id):
    (step,) = [s for s in _steps() if s.get("id") == step_id]
    return step


def test_the_workflow_reads_the_repository_only():
    assert _workflow()["permissions"] == {"contents": "read"}


def test_the_e2e_step_is_advisory_on_windows_and_linux_and_before_the_update():
    steps = _steps()
    names = [s.get("name") for s in steps]
    step = _step("e2e")
    assert step["continue-on-error"] is True
    assert step["if"] == "runner.os != 'macOS'"
    run = step["run"]
    assert "scripts/ci/run_e2e_suite.py run" in run
    assert 'test -x "$APP"' in run
    here = names.index(step["name"])
    assert names.index(_step("launch-app")["name"]) < here < names.index("Update over v1.1.2")


def test_the_e2e_step_timeout_covers_the_worst_case_of_every_group():
    # Each group is a launch (DevTools, then the backend's health), the suite
    # (--command-timeout) and a close (every graceful stage, then the kill):
    # the step never cuts the launcher short of its own report.
    groups = suite.load_groups(GROUPS_FILE)
    worst = suite.worst_case_seconds(len(groups))
    timeout = _step("e2e")["timeout-minutes"]
    assert worst <= timeout * 60, worst
    # And no more than the next whole minute: a step the run cannot fill
    # would hide a hang for nothing.
    assert timeout == -(-worst // 60), (timeout, worst)


def test_no_step_runs_the_e2e_suite_on_macos():
    # No macOS end-to-end run on a pull request nor in the merge queue (plan
    # #739 §3.6).
    for step in _steps():
        text = f"{step.get('run', '')} {step.get('with', '')}"
        # The annotation step only reads a result: it follows the e2e step's outcome.
        if "playwright" in text or "--e2e" in text or "run_e2e_suite.py run" in text:
            assert "runner.os != 'macOS'" in str(step.get("if", "")), step.get("name")


def _after_e2e_failure(step):
    return str(step.get("if", "")) == "always() && steps.e2e.outcome == 'failure'"


def test_e2e_failure_uploads_its_logs_journal_and_traces_for_seven_days():
    (upload,) = [
        s
        for s in _steps()
        if str(s.get("uses", "")).startswith("actions/upload-artifact") and _after_e2e_failure(s)
    ]
    assert upload["continue-on-error"] is True
    assert upload["with"]["retention-days"] == 7
    path = upload["with"]["path"]
    assert "erudi-e2e-root/" in path  # every group's logs, mock journal and results
    assert "frontend/e2e/test-results/" in path


def test_e2e_failure_is_annotated_without_failing_the_job():
    (note,) = [s for s in _steps() if "run_e2e_suite.py annotate" in str(s.get("run", ""))]
    # `outcome`, not `conclusion`: continue-on-error turns the failed step's
    # conclusion into success, its outcome stays failure.
    assert _after_e2e_failure(note)
    assert note["continue-on-error"] is True
    assert _step("e2e")["continue-on-error"] is True


def test_the_smoke_gate_packages_the_app_with_the_smoke_marker():
    (build,) = [s for s in _steps() if s.get("name") == "Build packaged app (unsigned, no publish)"]
    assert "-c.extraMetadata.erudiSmokeBuild=true" in build["run"]
