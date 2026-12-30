"""scripts/ci/run_e2e_suite.py: one packaged app per group of end-to-end specs.

The groups manifest (frontend/e2e/groups.json) is held to the spec files on
disk; the runner is driven against the fake app of test_launch_packaged_app.py
with a stand-in for `playwright test`; the workflow step that calls it is held
to its shape (gating on Windows, advisory on Linux) and to a timeout that
covers its worst case.
"""

import importlib.util
import json
import math
import pathlib
import re
import sys
import time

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


def _manifest(tmp_path, groups, platforms=("Linux", "Windows", "macOS")):
    path = tmp_path / "groups.json"
    path.write_text(json.dumps({"platforms": list(platforms), "groups": groups}))
    return path


def _specs(tmp_path, *names):
    e2e = tmp_path / "e2e"
    for name in names:
        (e2e / name).parent.mkdir(parents=True, exist_ok=True)
        (e2e / name).write_text("// spec\n")
    return e2e


def _group(*specs, description="d", budget=120, launches=None):
    group = {"description": description, "specs": list(specs), "budget_seconds": budget}
    if launches is not None:
        group["launches"] = launches
    return group


# ── The manifest ─────────────────────────────────────────────────────────────


def test_every_spec_of_the_repository_is_in_exactly_one_group():
    groups = suite.load_groups(GROUPS_FILE)
    assert suite.group_problems(groups, E2E_DIR) == []


def test_boot_spec_runs_alone_on_a_fresh_install():
    groups = suite.load_groups(GROUPS_FILE)
    assert groups["fresh-install"]["specs"] == ["boot.spec.js"]


# The spec that leaves the app with an answer being written, for the quit that
# follows its group's first launch.
_QUITS_MID_ANSWER = "shutdown.spec.js"


def _specs_after(groups: dict, spec: str) -> list:
    """The specs of `spec`'s group that run after it: Playwright runs the files
    of a group (one worker) in the order of their paths, not the manifest's."""
    return [
        other
        for group in groups.values()
        if spec in group["specs"]
        for other in sorted(group["specs"])
        if other > spec
    ]


def test_the_spec_that_quits_mid_answer_runs_last_in_its_group():
    groups = json.loads(GROUPS_FILE.read_text(encoding="utf-8"))["groups"]
    assert any(_QUITS_MID_ANSWER in g["specs"] for g in groups.values())
    assert _specs_after(groups, _QUITS_MID_ANSWER) == []


def test_a_spec_sorting_after_the_quitting_one_is_reported():
    groups = {"a": _group("zoom.spec.js", "shutdown.spec.js", "boot.spec.js")}
    assert _specs_after(groups, "shutdown.spec.js") == ["zoom.spec.js"]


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
        ({"a": {"specs": ["boot.spec.js"], "budget_seconds": 120}}, "description"),
        ({"a": {"description": "d", "specs": ["boot.spec.js"]}}, "budget_seconds"),
        ({"a": _group("boot.spec.js", budget=0)}, "budget_seconds"),
        ({"a": _group("boot.spec.js", budget=90.5)}, "budget_seconds"),
        ({"a": _group("boot.spec.js", budget=True)}, "budget_seconds"),
        ({"a": _group()}, "no spec"),
        ({"a": {**_group("boot.spec.js"), "extra": 1}}, "unknown key"),
        ({"a": _group("boot.spec.js", launches=0)}, "launches"),
        ({"a": _group("boot.spec.js", launches=True)}, "launches"),
        ({"a": _group("boot.spec.js", launches="2")}, "launches"),
        ({"a": _group("boot.spec.js", launches=1.5)}, "launches"),
    ],
)
def test_a_malformed_manifest_is_refused(tmp_path, groups, expected):
    with pytest.raises(ValueError, match=expected):
        suite.load_groups(_manifest(tmp_path, groups))


@pytest.mark.parametrize(
    ("platforms", "expected"),
    [
        (None, "platforms"),
        ([], "platforms"),
        (["Linux", "Linux"], "platforms"),
        (["linux"], "platforms"),
        (["Linux", "BeOS"], "platforms"),
        ("macOS", "platforms"),
        ([{"os": "macOS"}], "platforms"),
    ],
)
def test_a_manifest_names_the_runner_oses_the_suite_runs_on(tmp_path, platforms, expected):
    path = tmp_path / "groups.json"
    data = {"groups": {"a": _group("boot.spec.js")}}
    if platforms is not None:
        data["platforms"] = platforms
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=expected):
        suite.load_groups(path)


def test_a_manifest_refuses_an_unknown_top_level_key(tmp_path):
    path = _manifest(tmp_path, {"a": _group("boot.spec.js")})
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "extra": 1}))
    with pytest.raises(ValueError, match="unknown key"):
        suite.load_groups(path)


def test_the_suite_runs_on_the_three_runner_oses():
    # The macOS end-to-end job (e2e-mac.yml) runs only a tag whose manifest
    # names macOS: the Windows and Linux legs of app-build-smoke.yml and the
    # macOS job, nothing else.
    assert suite.load_platforms(GROUPS_FILE) == ("Linux", "Windows", "macOS")


def test_the_run_refuses_an_os_the_manifest_does_not_name(tmp_path, monkeypatch):
    groups = {"fresh-install": _group("boot.spec.js")}
    e2e = _specs(tmp_path, "boot.spec.js")
    monkeypatch.setattr(suite.launch, "PLATFORM", "darwin")
    summary = tmp_path / "summary.md"
    code = suite.main(
        [
            "run",
            sys.executable,
            "--root",
            str(tmp_path / "root"),
            "--groups",
            str(_manifest(tmp_path, groups, platforms=("Linux", "Windows"))),
            "--e2e-dir",
            str(e2e),
            "--summary-file",
            str(summary),
        ]
    )
    assert code == 1
    assert "does not run on macOS" in summary.read_text(encoding="utf-8")
    assert not (tmp_path / "root").exists()


# ── The run ──────────────────────────────────────────────────────────────────

# Stands in for `playwright test`: records its group, its launch, its data
# root and the global timeout the runner set, leaves a file of its launch in
# the data root, fails for the group named in FAIL_GROUP (or the
# `<group>:<launch>` named in FAIL_AT) and outlives any budget for the group
# named in SLOW_GROUP.
_SUITE = """
import json, os, pathlib, sys, time
group = os.environ["ERUDI_E2E_GROUP"]
launch = os.environ.get("ERUDI_E2E_LAUNCH")
root = os.environ["ERUDI_E2E_DATA_ROOT"]
with open(sys.argv[1], "a") as handle:
    handle.write(json.dumps({"group": group, "root": root, "launch": launch,
                             "launches": os.environ.get("ERUDI_E2E_LAUNCHES"),
                             "files": sorted(os.listdir(root)),
                             "global_timeout_ms": os.environ.get("ERUDI_E2E_GLOBAL_TIMEOUT_MS")})
                 + "\\n")
pathlib.Path(root, f"suite-launch-{launch}").write_text("ran")
if group == os.environ.get("SLOW_GROUP"):
    time.sleep(120)
failing = group == os.environ.get("FAIL_GROUP") or f"{group}:{launch}" == os.environ.get("FAIL_AT")
sys.exit(1 if failing else 0)
"""


def _run(
    tmp_path,
    monkeypatch,
    groups,
    fail_group=None,
    slow_group=None,
    fail_at=None,
    extra=(),
    platform="linux",
):
    # The fake app closes on a page close (Windows, Linux) or SIGTERM (macOS).
    monkeypatch.setenv("FAKE_MODE", "sigterm" if platform == "darwin" else "close")
    if fail_group:
        monkeypatch.setenv("FAIL_GROUP", fail_group)
    if fail_at:
        monkeypatch.setenv("FAIL_AT", fail_at)
    if slow_group:
        monkeypatch.setenv("SLOW_GROUP", slow_group)
    monkeypatch.setattr(suite.launch, "PLATFORM", platform)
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
            *extra,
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


def test_each_group_runs_within_its_own_budget(tmp_path, monkeypatch):
    # The suite's global timeout ends before the budget, so Playwright stops
    # and reports before the launcher has to stop it.
    groups = {
        "fresh-install": _group("boot.spec.js", budget=120),
        "chat": _group("chat.spec.js", budget=300),
    }
    code, _, runs, summary = _run(tmp_path, monkeypatch, groups)
    assert code == 0, summary
    timeouts = {r["group"]: int(r["global_timeout_ms"]) for r in runs}
    assert timeouts == {
        "fresh-install": (120 - suite.PLAYWRIGHT_REPORT_SECONDS) * 1000,
        "chat": (300 - suite.PLAYWRIGHT_REPORT_SECONDS) * 1000,
    }


def test_a_group_past_its_budget_is_stopped_reported_and_the_next_group_runs(tmp_path, monkeypatch):
    groups = {"slow": _group("slow.spec.js", budget=3), "chat": _group("chat.spec.js")}
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups, slow_group="slow")
    assert code == 1
    assert [r["group"] for r in runs] == ["slow", "chat"]
    result = json.loads((root / "e2e-result.json").read_text())
    slow, chat = result["groups"]
    assert slow["exit"] == 1 and chat["exit"] == 0
    # Stopped at its budget, then the app closed the normal way.
    assert slow["result"]["command_timed_out"] is True
    assert slow["result"]["command_seconds"] < 60
    assert slow["result"]["shutdown_clean"] is True
    assert suite.describe(slow["result"]).startswith("timed out after")


def test_a_group_that_could_outlast_the_step_is_not_started(tmp_path, monkeypatch):
    # The runner never starts a group that could still be running when the
    # step's timeout fires (an app cut there would stay up for the update
    # check): here the first group used the whole step up.
    groups = {"fresh-install": _group("boot.spec.js"), "chat": _group("chat.spec.js")}
    start = 1000.0
    spent = start + suite.run_seconds(groups)
    # The run's start and the first group's check, then the whole step spent.
    ticks = iter([start, start])
    monkeypatch.setattr(suite, "_clock", lambda: next(ticks, spent))
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups)
    assert code == 1
    assert [r["group"] for r in runs] == ["fresh-install"]
    result = json.loads((root / "e2e-result.json").read_text())
    skipped = result["groups"][1]
    assert skipped["name"] == "chat" and skipped["exit"] == 1
    assert skipped["result"]["skipped"] is True
    assert suite.describe(skipped["result"]).startswith("not run: the step's time ran out")
    assert "failed: chat" in summary


def test_a_group_of_two_launches_runs_twice_on_one_data_root(tmp_path, monkeypatch):
    # A relaunch group: its specs run on a first launch, the app quits, then
    # they run again on a second launch of the app on the same data root.
    groups = {
        "relaunch": _group("persistence.spec.js", launches=2),
        "chat": _group("chat.spec.js"),
    }
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups)
    assert code == 0, summary
    assert [(r["group"], r["launch"], r["launches"]) for r in runs] == [
        ("relaunch", "1", "2"),
        ("relaunch", "2", "2"),
        ("chat", "1", "1"),
    ]
    assert runs[0]["root"] == runs[1]["root"] == str((root / "relaunch").resolve())
    # The second launch finds what the first one left.
    assert "suite-launch-1" not in runs[0]["files"]
    assert "suite-launch-1" in runs[1]["files"]
    result = json.loads((root / "e2e-result.json").read_text())
    relaunch = result["groups"][0]
    assert relaunch["name"] == "relaunch" and relaunch["exit"] == 0
    assert [r["launch"] for r in relaunch["launches"]] == [1, 2]
    assert all(r["shutdown_clean"] for r in relaunch["launches"])
    assert summary.index("### End-to-end: relaunch (launch 1 of 2)") < summary.index(
        "### End-to-end: relaunch (launch 2 of 2)"
    )
    assert "End-to-end suite: 2 groups, all passed" in summary


def test_the_second_launch_does_not_run_when_the_first_failed(tmp_path, monkeypatch):
    groups = {"relaunch": _group("persistence.spec.js", launches=2)}
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups, fail_at="relaunch:1")
    assert code == 1
    assert [r["launch"] for r in runs] == ["1"]
    (outcome,) = json.loads((root / "e2e-result.json").read_text())["groups"]
    assert outcome["exit"] == 1
    assert suite.describe(outcome["result"]) == "launch 1 of 2: failed (exit 1)"
    assert "Launch 2 of 2 not run: launch 1 failed." in summary


def test_a_failed_second_launch_is_named(tmp_path, monkeypatch):
    groups = {"relaunch": _group("persistence.spec.js", launches=2)}
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups, fail_at="relaunch:2")
    assert code == 1
    assert [r["launch"] for r in runs] == ["1", "2"]
    (outcome,) = json.loads((root / "e2e-result.json").read_text())["groups"]
    assert suite.describe(outcome["result"]) == "launch 2 of 2: failed (exit 1)"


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


def test_only_the_named_groups_run_in_the_manifest_order(tmp_path, monkeypatch):
    groups = {
        "fresh-install": _group("boot.spec.js"),
        "chat": _group("chat.spec.js"),
        "kb": _group("kb.spec.js"),
    }
    code, root, runs, summary = _run(
        tmp_path, monkeypatch, groups, extra=("--group", "kb", "--group", "fresh-install")
    )
    assert code == 0
    # Its last line says the run was partial.
    assert summary.rstrip().endswith("2 groups, all passed (partial: 2 of 3; not run: chat)")
    outcomes = json.loads((root / suite.RESULT_FILE).read_text(encoding="utf-8"))["groups"]
    assert [o["name"] for o in outcomes] == ["fresh-install", "kb"]
    assert len(runs) == 2


def test_an_unknown_group_name_launches_nothing(tmp_path, capsys):
    groups = {"fresh-install": _group("boot.spec.js")}
    e2e = _specs(tmp_path, "boot.spec.js")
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
            "--group",
            "shell",
        ]
    )
    assert code == 1
    assert not (tmp_path / "root").exists()
    out = capsys.readouterr().out
    assert "shell" in out and "fresh-install" in out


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
        (
            {
                "launched": False,
                "command_exit": None,
                "skipped": True,
                "errors": ["400 s left, the group may need 900 s"],
            },
            "not run: the step's time ran out (400 s left, the group may need 900 s)",
        ),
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


def test_a_gating_run_is_annotated_as_one_and_names_its_artifact(tmp_path, capsys):
    # The macOS job of a release gates (its status goes on the draft): its
    # annotations say so, and name the artifact that job uploads.
    root = tmp_path / "root"
    root.mkdir()
    (root / "e2e-result.json").write_text(
        json.dumps({"groups": [{"name": "errors", "exit": 1, "result": _result(command_exit=1)}]})
    )
    argv = ["annotate", "--root", str(root), "--os", "macOS", "--gate"]
    assert suite.main([*argv, "--artifact", "e2e-mac-failure"]) == 0
    (line,) = capsys.readouterr().out.strip().splitlines()
    assert line.startswith("::error title=End-to-end suite::macOS, group errors: failed (exit 1).")
    assert "the e2e-mac-failure artifact" in line


def test_a_gating_run_drops_the_advisory_word_from_every_launch_summary(tmp_path, monkeypatch):
    groups = {"fresh-install": _group("boot.spec.js")}
    code, _, _, summary = _run(tmp_path, monkeypatch, groups, extra=["--gate"])
    assert code == 0, summary
    assert re.search(r"^### End-to-end: fresh-install \((Linux|macOS|Windows)\)$", summary, re.M)
    assert "advisory" not in summary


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


def test_the_e2e_step_runs_on_windows_and_linux_before_the_update():
    steps = _steps()
    names = [s.get("name") for s in steps]
    step = _step("e2e")
    assert step["if"] == "runner.os != 'macOS'"
    run = step["run"]
    assert "scripts/ci/run_e2e_suite.py run" in run
    assert 'test -x "$APP"' in run
    here = names.index(step["name"])
    assert names.index(_step("launch-app")["name"]) < here < names.index("Update over v1.1.2")


def test_the_e2e_step_timeout_is_the_sum_of_the_group_budgets_and_their_overhead():
    # The step's timeout is computed from groups.json: every group's budget
    # and its launch and close allowance, one worst-case launch and close kept
    # in hand, and the step's own setup. Rounded up to the minute and no more:
    # a step the run cannot fill would hide a hang for nothing.
    groups = suite.load_groups(GROUPS_FILE)
    expected = sum(
        suite.launches_of(g) * (g["budget_seconds"] + suite.GROUP_OVERHEAD_SECONDS)
        for g in groups.values()
    )
    expected += suite.launch_bound_seconds() + suite.close_bound_seconds()
    expected -= suite.GROUP_OVERHEAD_SECONDS
    assert suite.run_seconds(groups) == expected
    minutes = _step("e2e")["timeout-minutes"]
    assert minutes == suite.step_timeout_minutes(groups)
    assert minutes == -(-(suite.STEP_SETUP_SECONDS + expected) // 60)


def test_the_budgets_hold_as_measured_on_windows_and_linux():
    # The budgets were measured on the hosted Windows and Linux runners: no
    # factor there, so the full-app smoke's step keeps its timeout.
    groups = suite.load_groups(GROUPS_FILE)
    for os_name in ("Linux", "Windows"):
        assert suite.budget_factor(os_name) == 1
        assert suite.step_timeout_minutes(groups, os_name) == suite.step_timeout_minutes(groups)
        for group in groups.values():
            assert suite.group_budget_seconds(group, os_name) == group["budget_seconds"]


def test_macos_scales_every_budget_by_its_factor_and_the_step_with_them():
    # The hosted macOS runner (3 vCPU, the frozen MLX child) is slower than
    # the runners the budgets were measured on: an estimate, to recalibrate
    # from the first tag's job summary (frontend/e2e/README.md, "Budgets").
    factor = suite.budget_factor("macOS")
    assert factor == 1.5
    groups = suite.load_groups(GROUPS_FILE)
    scaled = {
        name: {**group, "budget_seconds": suite.group_budget_seconds(group, "macOS")}
        for name, group in groups.items()
    }
    for name, group in groups.items():
        assert scaled[name]["budget_seconds"] == math.ceil(group["budget_seconds"] * factor)
    assert suite.run_seconds(groups, "macOS") == suite.run_seconds(scaled)
    assert suite.step_timeout_minutes(groups, "macOS") == suite.step_timeout_minutes(scaled)
    assert suite.step_timeout_minutes(groups, "macOS") > suite.step_timeout_minutes(groups)
    for name, group in groups.items():
        assert suite.group_worst_seconds(group, "macOS") == suite.group_worst_seconds(scaled[name])


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a hard kill on Windows")
def test_a_run_on_macos_gives_each_launch_its_scaled_budget(tmp_path, monkeypatch):
    groups = {"fresh-install": _group("boot.spec.js", budget=120)}
    code, _, runs, summary = _run(tmp_path, monkeypatch, groups, platform="darwin")
    assert code == 0, summary
    budget = suite.group_budget_seconds(groups["fresh-install"], "macOS")
    assert budget == 180
    assert runs[0]["global_timeout_ms"] == str(suite.global_timeout_ms(budget))


def test_a_group_of_two_launches_counts_both_in_its_worst_case():
    one = _group("a.spec.js", budget=120)
    two = _group("a.spec.js", budget=120, launches=2)
    assert suite.group_worst_seconds(two) == 2 * suite.group_worst_seconds(one)
    spare = suite.launch_bound_seconds() + suite.close_bound_seconds()
    spare -= suite.GROUP_OVERHEAD_SECONDS
    # Alone, the group's second launch has no group after it to carry its
    # worst case: the reserve grows by one more launch and close.
    assert suite.run_seconds({"a": two}) - suite.run_seconds({"a": one}) == (
        120 + suite.GROUP_OVERHEAD_SECONDS + spare
    )
    # Before a group whose allowance carries it, the reserve stays one spare.
    big = _group("b.spec.js", budget=600)
    assert suite.run_seconds({"a": two, "b": big}) == (
        2 * (120 + suite.GROUP_OVERHEAD_SECONDS) + 600 + suite.GROUP_OVERHEAD_SECONDS + spare
    )


def test_a_group_close_counts_every_wait_the_launcher_can_make():
    # Each bound the launcher waits on after a group's suite, read from the
    # launcher itself: the suite's kill, the page-close requests (the list and
    # two pages), every graceful stage and the app's kill, the backend's port
    # release and its two probes, the Hugging Face mock's stop and its kill,
    # Xvfb's stop.
    launch = suite.launch
    assert suite.close_bound_seconds() == (
        launch.KILL_WAIT_SECONDS
        + 3 * launch.CDP_REQUEST_SECONDS
        + 2 * launch.default_grace()
        + launch.KILL_WAIT_SECONDS
        + launch.BACKEND_GONE_WAIT_SECONDS
        + 2 * launch.BACKEND_PROBE_SECONDS
        + launch.HF_MOCK_STOP_SECONDS
        + launch.KILL_WAIT_SECONDS
        + launch.XVFB_STOP_SECONDS
    )


def test_the_run_measures_its_time_from_the_step_start(tmp_path, monkeypatch):
    # Given the step's start (the workflow exports it first thing), the run's
    # deadline is the step's timeout from then: what the step spent before the
    # run (Xvfb's install) is counted, and a group that no longer fits in what
    # is left is not started.
    groups = {"fresh-install": _group("boot.spec.js")}
    step_seconds = suite.step_timeout_minutes(groups) * 60
    started = time.time() - step_seconds + suite.group_worst_seconds(groups["fresh-install"]) - 60
    monkeypatch.setenv("ERUDI_E2E_STEP_STARTED", f"{started:.0f}")
    code, root, runs, summary = _run(tmp_path, monkeypatch, groups)
    assert code == 1
    assert runs == []
    result = json.loads((root / "e2e-result.json").read_text())
    assert result["groups"][0]["result"]["skipped"] is True
    assert "Not run, the step's time ran out" in summary


def test_the_run_without_a_step_start_counts_from_its_own_start(tmp_path, monkeypatch):
    monkeypatch.delenv("ERUDI_E2E_STEP_STARTED", raising=False)
    groups = {"fresh-install": _group("boot.spec.js")}
    code, _, runs, summary = _run(tmp_path, monkeypatch, groups)
    assert code == 0, summary
    assert [r["group"] for r in runs] == ["fresh-install"]


def test_the_e2e_step_exports_its_start_before_anything_else():
    first = _step("e2e")["run"].strip().splitlines()[0]
    assert first == "export ERUDI_E2E_STEP_STARTED=$(date +%s)"


def test_the_e2e_step_stays_well_under_an_hour():
    # Budgets are measured, not theoretical worst cases: a step drifting
    # toward an hour on every pull request means a budget to revisit (or
    # groups to move elsewhere), not a bigger timeout.
    assert suite.step_timeout_minutes(suite.load_groups(GROUPS_FILE)) <= 45


def test_every_group_budget_follows_the_rule():
    # frontend/e2e/README.md, "Budgets": twice the slowest measured run,
    # rounded up to the half minute, at least two minutes.
    for name, group in suite.load_groups(GROUPS_FILE).items():
        budget = group["budget_seconds"]
        assert budget >= 120 and budget % 30 == 0, (name, budget)


def test_each_launch_is_bounded_tighter_than_the_launcher_defaults():
    # The launch allowance the runner counts on is what it passes on.
    assert suite.launch_options(300) == [
        "--command-timeout",
        "300",
        "--cdp-timeout",
        str(suite.LAUNCH_CDP_TIMEOUT_SECONDS),
        "--health-timeout",
        str(suite.LAUNCH_HEALTH_TIMEOUT_SECONDS),
        "--health-poll-timeout",
        str(suite.LAUNCH_HEALTH_POLL_TIMEOUT_SECONDS),
    ]
    assert suite.LAUNCH_CDP_TIMEOUT_SECONDS < suite.launch.DEFAULT_CDP_TIMEOUT_SECONDS
    assert suite.LAUNCH_HEALTH_TIMEOUT_SECONDS < suite.launch.DEFAULT_HEALTH_TIMEOUT_SECONDS
    assert (
        suite.LAUNCH_HEALTH_POLL_TIMEOUT_SECONDS < suite.launch.DEFAULT_HEALTH_POLL_TIMEOUT_SECONDS
    )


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


def test_the_suite_gates_the_windows_leg_and_advises_on_linux():
    # A blank packaged window passed six merges unseen while the suite was
    # advisory everywhere: on Windows, the required leg, it now fails the job.
    e2e = _step("e2e")
    assert e2e["continue-on-error"] == "${{ runner.os == 'Linux' }}"
    assert "advisory" not in e2e["name"]
    assert 'GATE="--gate"' in e2e["run"] and "$GATE" in e2e["run"]
    (note,) = [s for s in _steps() if "run_e2e_suite.py annotate" in str(s.get("run", ""))]
    # `outcome`, not `conclusion`: continue-on-error turns the failed Linux
    # step's conclusion into success, its outcome stays failure.
    assert _after_e2e_failure(note)
    assert note["continue-on-error"] is True
    assert "$GATE" in note["run"]


def test_the_smoke_gate_packages_the_app_with_the_smoke_marker():
    (build,) = [s for s in _steps() if s.get("name") == "Build packaged app (unsigned, no publish)"]
    assert "-c.extraMetadata.erudiSmokeBuild=true" in build["run"]
