#!/usr/bin/env python3
"""Run the end-to-end suite against the packaged app, one app per group of specs.

`frontend/e2e/groups.json` sorts the spec files into groups; every spec file
under `frontend/e2e/` belongs to exactly one. It also names the runner OSes
the suite runs on (`platforms`: `Linux`, `Windows`, `macOS`); `run` refuses
any other, and the macOS job of a release (e2e-mac.yml) runs only a tag
whose manifest names macOS. Each group gets an app of its own,
started on a fresh data root (`<root>/<group>`) by `launch_packaged_app.py
--e2e`, which runs Playwright on that group's specs (named in
`ERUDI_E2E_GROUP`, read by `e2e/playwright.config.js`) and closes the app. A
group whose specs need a first launch (`boot.spec.js`) never shares its app
with specs that leave models or conversations behind. A group with
`"launches": 2` is launched twice on its data root: once the first launch
passed and its app closed, the app starts again on the same root
(`--relaunch`) and the specs run a second time, told which launch they run in
(`ERUDI_E2E_LAUNCH` of `ERUDI_E2E_LAUNCHES`); its budget is per launch.

`run` checks the manifest against the files first and launches nothing when
they disagree. `--group` (repeatable) runs the named groups alone, in the
manifest's order; a name the manifest does not hold launches nothing. Every
group runs, whatever the outcome of the previous ones;
each writes its own section of the job summary as it goes, and the run ends
with one line for all of them and `<root>/e2e-result.json` (each group's
launcher result). Exit 0 when every group passed, 1 otherwise.

Time is bounded per group and for the whole run (frontend/e2e/README.md,
"Budgets"). Each group's specs get the group's `budget_seconds` from the
manifest, times the runner OS's factor (`BUDGET_FACTORS`: 1 on Windows and
Linux, where the budgets are measured; an estimate on macOS): Playwright's global timeout ends `PLAYWRIGHT_REPORT_SECONDS` before
it, and the launcher stops the suite at it (`--command-timeout`), then closes
the app the normal way; the group is reported as timed out. Each launch gets
bounds tighter than the launcher's defaults (`launch_options`). The workflow
step's timeout is `step_timeout_minutes`: every budget, plus
`GROUP_OVERHEAD_SECONDS` per group for its launch and close, plus one
worst-case launch and close kept in hand, plus the step's own setup. The run
counts that timeout from the step's start (`--step-started`, which the
workflow exports before anything else; from the run's own start without it)
and never starts a group whose worst case (its launch bounds, its budget,
every wait of its close) no longer fits in what is left: that group is
reported as not run, so the step's timeout never cuts a launcher and leaves
an app running.

`annotate` reads that file and prints one GitHub `::warning` per failed group
(`::error` with `--gate`),
saying what happened (did not run, timed out, failed, closed badly), or that
the step ended before it wrote its result.

`--gate` marks a run that gates rather than advises (the Windows leg of the
full-app smoke, and the macOS job of a release, e2e-mac.yml): its launch summaries do not say advisory, and
`annotate --gate` prints `::error` lines naming the failure artifact the job
uploads (`--artifact`; `e2e-failure-<OS>`, the full-app smoke's, by default).

Usage:
    python scripts/ci/run_e2e_suite.py run <app-executable> --root <dir> [--xvfb] [--gate]
        [--group NAME]... [--groups F] [--e2e-dir D] [--summary-file F] [launcher options]
        [-- <command> ...]
    python scripts/ci/run_e2e_suite.py annotate --root <dir> --os <name> [--gate]
        [--artifact NAME]

Launcher options it does not know (`--arg`, the timeouts) go to every launch;
the command after `--` replaces the Playwright run (the tests use it).

Stdlib only.
"""

import argparse
import json
import math
import os
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import launch_packaged_app as launch  # noqa: E402  (the launcher beside this script)

FRONTEND = launch.REPO_ROOT / "frontend"
E2E_DIR = FRONTEND / "e2e"
GROUPS_FILE = E2E_DIR / "groups.json"
RESULT_FILE = "e2e-result.json"
GROUP_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
GROUP_KEYS = {"description", "specs", "budget_seconds", "launches"}
MANIFEST_KEYS = {"platforms", "groups"}
# The runner OSes, by the names GitHub gives them (RUNNER_OS).
PLATFORMS = ("Linux", "Windows", "macOS")
ANNOTATION_TITLE = "End-to-end suite (advisory)"
GATE_ANNOTATION_TITLE = "End-to-end suite"

# The launch bounds each group gets, tighter than the launcher's defaults
# (which a lone launch on a cold runner keeps): the hosted runners answer
# DevTools within 3 s and the backend's health within 10 s.
LAUNCH_CDP_TIMEOUT_SECONDS = 60
LAUNCH_HEALTH_TIMEOUT_SECONDS = 120
LAUNCH_HEALTH_POLL_TIMEOUT_SECONDS = 30
# A group's launch and close as the step counts them: measured at 25 s at
# most on the hosted runners (the launch facts and the close facts of the job
# summaries).
GROUP_OVERHEAD_SECONDS = 120
# How much longer than its budget a group may take on each runner OS. The
# budgets are measured on the hosted Windows and Linux runners (factor 1);
# the hosted macOS runner (3 vCPU, the frozen MLX child) is slower: 1.5 is an
# estimate, to recalibrate from the first tag's job summary of the macOS job
# (frontend/e2e/README.md, "Budgets").
BUDGET_FACTORS = {"Linux": 1.0, "Windows": 1.0, "macOS": 1.5}
# Playwright's global timeout ends this long before the group's budget, so
# Playwright stops and reports before the launcher has to stop it.
PLAYWRIGHT_REPORT_SECONDS = 30
# What the workflow step does before the run: Xvfb's install on Linux.
STEP_SETUP_SECONDS = 120
# The run's clock and the wall clock the step's start is read against (the
# tests replace them).
_clock = time.monotonic
_wall = time.time


def default_command() -> list:
    """Playwright on the suite's config, run from `frontend/`. `node` and the
    CLI's path rather than `npx`: no `.cmd` shim to resolve on Windows."""
    return [
        "node",
        "node_modules/@playwright/test/cli.js",
        "test",
        "--config",
        "e2e/playwright.config.js",
    ]


def _manifest(path) -> dict:
    """The manifest, checked whole; ValueError when it is malformed."""
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: an object is required")
    unknown = set(data) - MANIFEST_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown key {sorted(unknown)[0]!r}")
    platforms = data.get("platforms")
    if (
        not isinstance(platforms, list)
        or not platforms
        or not all(isinstance(name, str) for name in platforms)
        or len(set(platforms)) != len(platforms)
        or not set(platforms) <= set(PLATFORMS)
    ):
        raise ValueError(
            f"{path}: platforms must list the runner OSes the suite runs on,"
            f" each once, among {', '.join(PLATFORMS)}"
        )
    _check_groups(path, data.get("groups"))
    return data


def load_platforms(path) -> tuple:
    """The runner OSes the manifest names, in its order."""
    return tuple(_manifest(path)["platforms"])


def runner_os(platform: str) -> str:
    """The runner OS name of a `sys.platform` value."""
    return {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}.get(platform, platform)


def load_groups(path) -> dict:
    """`{name: {"description", "specs"}}`, in the manifest's order; ValueError
    on a malformed manifest."""
    return _manifest(path)["groups"]


def _check_groups(path, groups) -> None:
    if not isinstance(groups, dict) or not groups:
        raise ValueError(f"{path}: no group (a 'groups' object is required)")
    for name, entry in groups.items():
        where = f"{path}: group {name!r}"
        if not GROUP_NAME.match(name):
            raise ValueError(f"{where}: the name must be lowercase words joined by '-'")
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: an object is required")
        unknown = set(entry) - GROUP_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown key {sorted(unknown)[0]!r}")
        if not isinstance(entry.get("description"), str) or not entry["description"].strip():
            raise ValueError(f"{where}: a description is required")
        specs = entry.get("specs")
        if not isinstance(specs, list) or not specs:
            raise ValueError(f"{where}: no spec")
        budget = entry.get("budget_seconds")
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise ValueError(f"{where}: budget_seconds must be a whole number of seconds")
        launches = entry.get("launches", 1)
        if not isinstance(launches, int) or isinstance(launches, bool) or launches < 1:
            raise ValueError(f"{where}: launches must be a whole number, 1 or more")


def launches_of(group: dict) -> int:
    """How many times the group's app is launched on its data root: 1, or 2
    for a group that checks what a quit and a relaunch keep."""
    return group.get("launches", 1)


def group_problems(groups: dict, e2e_dir) -> list:
    """What disagrees between the manifest and the spec files under `e2e_dir`
    (paths relative to it, with `/`)."""
    e2e_dir = pathlib.Path(e2e_dir)
    on_disk = {
        p.relative_to(e2e_dir).as_posix()
        for p in e2e_dir.rglob("*.spec.js")
        if "node_modules" not in p.parts and "test-results" not in p.parts
    }
    owners: dict = {}
    for name, entry in groups.items():
        for spec in entry["specs"]:
            owners.setdefault(spec, []).append(name)
    problems = []
    for spec in sorted(on_disk - set(owners)):
        problems.append(f"{spec} is in no group of groups.json")
    for spec, names in sorted(owners.items()):
        if len(names) > 1:
            problems.append(f"{spec} is in two groups or more: {', '.join(names)}")
        if spec not in on_disk:
            problems.append(f"{spec} is listed in group {names[0]} but no such spec exists")
    return problems


def launch_options(budget_seconds: int) -> list:
    """The launcher options of a group: its suite stopped at its budget, and
    the launch bounds `launch_bound_seconds` counts."""
    return [
        "--command-timeout",
        str(budget_seconds),
        "--cdp-timeout",
        str(LAUNCH_CDP_TIMEOUT_SECONDS),
        "--health-timeout",
        str(LAUNCH_HEALTH_TIMEOUT_SECONDS),
        "--health-poll-timeout",
        str(LAUNCH_HEALTH_POLL_TIMEOUT_SECONDS),
    ]


def launch_bound_seconds() -> float:
    """The longest a group's launch can take under `launch_options`: the
    Hugging Face mock's start, Xvfb, the DevTools wait, the backend's port and
    its health."""
    return (
        launch.HF_MOCK_START_SECONDS
        + launch.XVFB_START_SECONDS
        + LAUNCH_CDP_TIMEOUT_SECONDS
        + LAUNCH_HEALTH_TIMEOUT_SECONDS
        + LAUNCH_HEALTH_POLL_TIMEOUT_SECONDS
    )


def close_bound_seconds() -> float:
    """The longest a group's end can take: the suite's kill at its budget,
    the page-close requests (the page list and two pages), every graceful
    close stage (two on Windows and Linux, each waiting Electron's grace), the
    app's kill, the port release and its two last probes, the Hugging Face
    mock's stop and its kill, Xvfb's stop."""
    return (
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


def budget_factor(os_name=None) -> float:
    """The budget factor of a runner OS (1 for the OSes the budgets were
    measured on, and without one)."""
    return BUDGET_FACTORS.get(os_name, 1.0) if os_name else 1.0


def group_budget_seconds(group: dict, os_name=None) -> int:
    """A group's budget on a runner OS: its `budget_seconds` times the OS's
    factor, rounded up to the second."""
    return math.ceil(group["budget_seconds"] * budget_factor(os_name))


def group_worst_seconds(group: dict, os_name=None) -> float:
    """The longest one group can take: for each of its launches, the launch,
    the budget, the close."""
    return launches_of(group) * (
        launch_bound_seconds() + group_budget_seconds(group, os_name) + close_bound_seconds()
    )


def run_seconds(groups: dict, os_name=None) -> float:
    """The run's own bound: every group's budget and overhead (for each of its
    launches), plus a reserve: at least one worst-case launch and close beyond
    a group's overhead, and as much more as a group of several launches needs
    when the groups after it cannot carry its other launches' worst case. So
    every group still has its worst case left when the ones before it kept
    to their budgets."""
    allowances = [
        launches_of(group) * (group_budget_seconds(group, os_name) + GROUP_OVERHEAD_SECONDS)
        for group in groups.values()
    ]
    spare = launch_bound_seconds() + close_bound_seconds() - GROUP_OVERHEAD_SECONDS
    reserve = spare
    for at, group in enumerate(groups.values()):
        reserve = max(reserve, launches_of(group) * spare - sum(allowances[at + 1 :]))
    return sum(allowances) + reserve


def step_timeout_minutes(groups: dict, os_name=None) -> int:
    """The workflow step's `timeout-minutes` on a runner OS: the run's bound
    and the step's setup, rounded up to the minute (test_run_e2e_suite.py and
    test_e2e_mac.py hold the workflows to it)."""
    return -(-int(STEP_SETUP_SECONDS + run_seconds(groups, os_name)) // 60)


def step_deadline(groups: dict, step_started, os_name=None) -> float:
    """When the step's timeout fires, on `_clock`: `step_timeout_minutes`
    from the step's start (`--step-started`, the epoch the workflow exports
    first thing, so its setup counts), or from now without it."""
    step = step_timeout_minutes(groups, os_name) * 60
    spent = 0.0 if step_started is None else max(0.0, _wall() - step_started)
    return _clock() + step - spent


def global_timeout_ms(budget_seconds: int) -> int:
    """Playwright's global timeout for a group: its budget less the time
    Playwright needs to report (half the budget at least)."""
    return int(max(budget_seconds - PLAYWRIGHT_REPORT_SECONDS, budget_seconds / 2) * 1000)


def describe(result: dict) -> str:
    """What happened to one group, in a few words; for a group of several
    launches, of the launch that decided its outcome."""
    what = _describe_launch(result)
    if result.get("launches", 1) > 1:
        return f"launch {result['launch']} of {result['launches']}: {what}"
    return what


def _describe_launch(result: dict) -> str:
    errors = result.get("errors") or []
    why = f" ({errors[0]})" if errors else ""
    if result.get("skipped"):
        return f"not run: the step's time ran out{why}"
    came_up = (
        result.get("launched")
        and result.get("cdp_seconds") is not None
        and result.get("health_seconds") is not None
    )
    if not came_up:
        return f"did not run: the app did not come up{why}"
    if result.get("command_timed_out"):
        return f"timed out after {result.get('command_seconds')} s"
    code = result.get("command_exit")
    if code is None:
        return f"did not run{why}"
    if code != 0:
        return f"failed (exit {code})"
    if not result.get("shutdown_clean"):
        return f"passed, but the app did not close cleanly{why}"
    return "passed"


def _append(path, text) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def _run_launch(args, launcher_options, command, root, name, group, number, count, budget) -> tuple:
    """One launch of a group's app, its specs run while it is up: (exit code,
    the launcher's result). A second launch starts on the data root the first
    one left (`--relaunch`); the specs read which launch they run in from
    `ERUDI_E2E_LAUNCH` and `ERUDI_E2E_LAUNCHES`."""
    relaunch = number > 1
    title = f"End-to-end: {name}" + (f" (launch {number} of {count})" if count > 1 else "")
    result_file = root / (
        f"{name}.launch-{number}.result.json" if relaunch else f"{name}.result.json"
    )
    os.environ["ERUDI_E2E_GROUP"] = name
    os.environ["ERUDI_E2E_LAUNCH"] = str(number)
    os.environ["ERUDI_E2E_LAUNCHES"] = str(count)
    os.environ["ERUDI_E2E_GLOBAL_TIMEOUT_MS"] = str(global_timeout_ms(budget))
    try:
        code = launch.main(
            [
                args.exe,
                *(["--xvfb"] if args.xvfb else []),
                "--e2e",
                *(["--relaunch"] if relaunch else []),
                *(["--gate"] if args.gate else []),
                "--data-root",
                str(root / name),
                "--result-file",
                str(result_file),
                "--summary-title",
                title,
                "--command-cwd",
                str(args.command_cwd),
                *(["--summary-file", args.summary_file] if args.summary_file else []),
                *launch_options(budget),
                # The caller's options come last and win (the tests).
                *launcher_options,
                "--",
                *command,
            ]
        )
    finally:
        for variable in (
            "ERUDI_E2E_GROUP",
            "ERUDI_E2E_LAUNCH",
            "ERUDI_E2E_LAUNCHES",
            "ERUDI_E2E_GLOBAL_TIMEOUT_MS",
        ):
            os.environ.pop(variable, None)
    try:
        result = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = {"errors": ["the launcher wrote no result"]}
    result.update(launch=number, launches=count)
    return code, result


def run(args, launcher_options, command) -> int:
    groups = load_groups(args.groups)
    here = runner_os(launch.PLATFORM)
    if here not in load_platforms(args.groups):
        text = (
            f"### End-to-end suite: the suite does not run on {here}\n\n"
            f"groups.json names {', '.join(load_platforms(args.groups))}.\n"
        )
        print(text, flush=True)
        _append(args.summary_file, text)
        return 1
    problems = group_problems(groups, args.e2e_dir)
    if problems:
        text = "### End-to-end suite: groups.json does not match the specs\n\n" + "".join(
            f"- {p}\n" for p in problems
        )
        print(text, flush=True)
        _append(args.summary_file, text)
        return 1
    not_run = []
    if args.group:
        unknown = [name for name in args.group if name not in groups]
        if unknown:
            text = (
                f"### End-to-end suite: no group {', '.join(unknown)}\n\n"
                f"groups.json holds {', '.join(groups)}.\n"
            )
            print(text, flush=True)
            _append(args.summary_file, text)
            return 1
        not_run = [name for name in groups if name not in args.group]
        groups = {name: group for name, group in groups.items() if name in args.group}
    root = pathlib.Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    outcomes = []
    deadline = step_deadline(groups, args.step_started, here)
    for name, group in groups.items():
        left = deadline - _clock()
        worst = group_worst_seconds(group, here)
        budget = group_budget_seconds(group, here)
        if left < worst:
            reason = f"{left:.0f} s left, the group may need {worst:.0f} s"
            launch.log(f"group {name} not run: {reason}")
            result = {"skipped": True, "launched": False, "errors": [reason]}
            text = f"\n### End-to-end: {name}\n\nNot run, the step's time ran out: {reason}.\n"
            _append(args.summary_file, text)
            outcomes.append({"name": name, "exit": 1, "result": result})
            continue
        launch.log(f"group {name}: {', '.join(group['specs'])} (budget {budget} s)")
        count = launches_of(group)
        results = []
        code = 0
        for number in range(1, count + 1):
            code, result = _run_launch(
                args, launcher_options, command, root, name, group, number, count, budget
            )
            results.append(result)
            if code != 0:
                if number < count:
                    text = f"\nLaunch {number + 1} of {count} not run: launch {number} failed.\n"
                    launch.log(f"group {name}: {text.strip()}")
                    _append(args.summary_file, text)
                break
        outcome = {"name": name, "exit": code, "result": results[-1]}
        if count > 1:
            outcome["launches"] = results
        outcomes.append(outcome)
    (root / RESULT_FILE).write_text(json.dumps({"groups": outcomes}, indent=2), encoding="utf-8")
    failed = [o["name"] for o in outcomes if o["exit"] != 0]
    partial = ""
    if not_run:
        partial = (
            f" (partial: {len(outcomes)} of {len(outcomes) + len(not_run)};"
            f" not run: {', '.join(not_run)})"
        )
    line = f"\n### End-to-end suite: {len(outcomes)} groups, " + (
        f"failed: {', '.join(failed)}{partial}\n" if failed else f"all passed{partial}\n"
    )
    print(line, flush=True)
    _append(args.summary_file, line)
    return 1 if failed else 0


def annotate(args) -> int:
    level, title = ("error", GATE_ANNOTATION_TITLE) if args.gate else ("warning", ANNOTATION_TITLE)
    artifact = args.artifact or f"e2e-failure-{args.os}"
    try:
        outcomes = json.loads((pathlib.Path(args.root) / RESULT_FILE).read_text(encoding="utf-8"))[
            "groups"
        ]
    except (OSError, ValueError, KeyError):
        print(
            f"::{level} title={title}::{args.os}: the end-to-end step ended before it"
            " wrote its result (a timeout, or a failure before the first launch). See the step"
            " log.",
            flush=True,
        )
        return 0
    for outcome in outcomes:
        if outcome["exit"] == 0:
            continue
        print(
            f"::{level} title={title}::{args.os}, group {outcome['name']}:"
            f" {describe(outcome['result'])}. The job summary lists the tests; the"
            f" {artifact} artifact holds the logs, the mock journal and the traces.",
            flush=True,
        )
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = None
    if "--" in argv:
        at = argv.index("--")
        argv, command = argv[:at], argv[at + 1 :]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("exe", help="the packaged app's executable")
    run_parser.add_argument("--root", required=True, help="parent of the groups' data roots")
    run_parser.add_argument("--xvfb", action="store_true")
    run_parser.add_argument("--gate", action="store_true", help="a gating run (not advisory)")
    run_parser.add_argument("--group", action="append", help="run this group alone (repeatable)")
    run_parser.add_argument("--groups", default=str(GROUPS_FILE))
    run_parser.add_argument("--e2e-dir", default=str(E2E_DIR))
    run_parser.add_argument("--command-cwd", default=str(FRONTEND))
    run_parser.add_argument("--summary-file", default=os.environ.get("GITHUB_STEP_SUMMARY"))
    run_parser.add_argument(
        "--step-started",
        type=float,
        default=os.environ.get("ERUDI_E2E_STEP_STARTED"),
        help="the workflow step's start, in seconds since the epoch (ERUDI_E2E_STEP_STARTED)",
    )
    annotate_parser = sub.add_parser("annotate")
    annotate_parser.add_argument("--root", required=True)
    annotate_parser.add_argument("--os", default=os.environ.get("RUNNER_OS", "?"))
    annotate_parser.add_argument("--gate", action="store_true", help="a gating run's errors")
    annotate_parser.add_argument("--artifact", help="the failure artifact the job uploads")
    args, unknown = parser.parse_known_args(argv)
    if args.action == "annotate":
        if unknown:
            parser.error(f"unrecognized arguments: {' '.join(unknown)}")
        return annotate(args)
    return run(args, unknown, command or default_command())


if __name__ == "__main__":
    launch.interrupt_on_signals()
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        launch.log("interrupted")
        sys.exit(130)
