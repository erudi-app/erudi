"""Which legs of backend-ci and app-build-smoke run on which event.

Of the required checks of `main`, three come from these workflows: the
Linux and Windows legs of backend-ci and the Windows leg of app-build-smoke
(the fourth, frontend-ci, is out of this file's scope). The macOS legs are
advisory and never run in the merge queue (GitHub's hosted macOS runners are
scarce); they still run on pull requests, and backend-ci's on pushes to main
and release tags. A push to main runs backend-ci's macOS leg alone: the merge
queue already ran the Linux and Windows legs on that tree, and the caches the
pull requests restore are written by cache-warmer.yml (test_ci_cache_budget.py). Each macOS leg is a job of its own whose steps alias the
gate job's (YAML anchors: the same objects once loaded), so the checks keep their names byte for byte: a
renamed required check never reports, and the queue waits on it forever.

The job-level `if` expressions are evaluated here for each event, so what is
checked is the set of check names GitHub creates, not the text of the YAML.

backend-ci runs the backend suite in three steps (the process-tree tests, the
postmaster tests, the rest) with the same options, each test file in exactly
one of them.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"

REQUIRED_CHECKS = {
    "backend-ci (ubuntu-latest)",
    "backend-ci (windows-latest)",
    "app-smoke (windows-latest, win-cpu-prod.txt, backend-cpu.spec, dist:win)",
}
BACKEND_MACOS = "backend-ci (macos-15)"
SMOKE_MACOS = "app-smoke (macos-15, mac-silicon-prod.txt, backend-mac-silicon.spec, dist:mac)"
SMOKE_LINUX = "app-smoke (ubuntu-latest, linux-cpu-prod.txt, backend-cpu.spec, dist:linux)"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    return workflow.get("on", workflow.get(True))


_TOKEN = re.compile(r"\s*(\(|\)|&&|\|\||==|!=|'[^']*'|[A-Za-z_][A-Za-z0-9_.-]*)")


def _runs(job: dict, event: str, draft: bool = False, ref_type: str = "branch") -> bool:
    """Evaluate the job's `if` the way GitHub does, for the expressions used here."""
    expression = job.get("if")
    if expression is None:
        return True
    expression = expression.strip()
    if expression.startswith("${{"):
        expression = expression.removeprefix("${{").removesuffix("}}")
    context = {
        "github.event_name": repr(event),
        "github.event.pull_request.draft": repr(draft) if event == "pull_request" else "None",
        "github.ref_type": repr(ref_type),
        "true": "True",
        "false": "False",
    }
    operators = {"&&": " and ", "||": " or ", "==": " == ", "!=": " != ", "(": "(", ")": ")"}
    python, position = [], 0
    expression = expression.strip()
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        assert match, f"unparsed `if` at {expression[position:]!r}"
        token = match.group(1)
        position = match.end()
        if token in operators:
            python.append(operators[token])
        elif token.startswith("'"):
            python.append(repr(token[1:-1]))
        else:
            assert token in context, f"unknown context {token!r} in a job `if`"
            python.append(context[token])
    return bool(eval("".join(python), {"__builtins__": {}}, {}))


def _check_names(
    workflow: dict, event: str, draft: bool = False, ref_type: str = "branch"
) -> set[str]:
    names = set()
    for job in workflow["jobs"].values():
        if not _runs(job, event, draft, ref_type):
            continue
        for leg in job["strategy"]["matrix"]["include"]:
            names.add(
                re.sub(r"\$\{\{\s*matrix\.(\w+)\s*\}\}", lambda m: leg[m.group(1)], job["name"])
            )
    return names


def test_backend_ci_keeps_macos_out_of_the_merge_queue_only():
    workflow = _load("backend-ci.yml")
    assert set(_triggers(workflow)) == {"push", "pull_request", "merge_group"}
    assert _triggers(workflow)["push"] == {"branches": ["main"], "tags": ["v*"]}
    gates = {"backend-ci (ubuntu-latest)", "backend-ci (windows-latest)"}
    assert _check_names(workflow, "merge_group") == gates
    for draft in (False, True):
        assert _check_names(workflow, "pull_request", draft) == gates | {BACKEND_MACOS}
    # A release tag runs every leg (the systematic real-server contract run).
    assert _check_names(workflow, "push", ref_type="tag") == gates | {BACKEND_MACOS}


def test_a_push_to_main_runs_backend_cis_macos_leg_alone():
    # The queue tested the merged tree on Linux and Windows; the macOS leg is
    # the only automated macOS signal a merged commit gets.
    assert _check_names(_load("backend-ci.yml"), "push") == {BACKEND_MACOS}


def test_app_smoke_keeps_macos_out_of_the_merge_queue_only():
    workflow = _load("app-build-smoke.yml")
    assert set(_triggers(workflow)) == {"pull_request", "merge_group", "workflow_dispatch"}
    (windows,) = [name for name in REQUIRED_CHECKS if name.startswith("app-smoke")]
    queue = {windows, SMOKE_LINUX}
    assert _check_names(workflow, "merge_group") == queue
    assert _check_names(workflow, "pull_request", draft=False) == queue | {SMOKE_MACOS}
    assert _check_names(workflow, "workflow_dispatch") == queue | {SMOKE_MACOS}
    assert _check_names(workflow, "pull_request", draft=True) == set()


def test_every_required_check_reports_in_the_merge_queue_and_on_a_ready_pull_request():
    for event in ("merge_group", "pull_request"):
        names = _check_names(_load("backend-ci.yml"), event) | _check_names(
            _load("app-build-smoke.yml"), event
        )
        assert REQUIRED_CHECKS <= names, event
    # Nothing a required leg waits on can skip it or fail before it starts.
    for name in ("backend-ci.yml", "app-build-smoke.yml"):
        for job in _load(name)["jobs"].values():
            assert "needs" not in job, name


@pytest.mark.parametrize(
    ("name", "shared"),
    [
        ("backend-ci.yml", ("steps", "env", "defaults", "permissions", "timeout-minutes")),
        ("app-build-smoke.yml", ("steps", "env", "defaults", "runs-on")),
    ],
)
def test_the_macos_job_runs_the_gate_jobs_steps(name, shared):
    gate, macos = _load(name)["jobs"].values()
    assert gate["name"] == macos["name"]
    for key in shared:
        # An alias loads as the very object of its anchor: a copy would drift.
        assert gate[key] is macos[key], (name, key)
    legs = [leg["os"] for leg in gate["strategy"]["matrix"]["include"]]
    assert legs and not any(os.startswith("macos") for os in legs)
    assert [leg["os"] for leg in macos["strategy"]["matrix"]["include"]] == ["macos-15"]
    # Every leg declares the same matrix keys, so a step aliased into the
    # macOS job reads only keys the gate job declares too.
    keys = {
        tuple(sorted(leg)) for job in (gate, macos) for leg in job["strategy"]["matrix"]["include"]
    }
    assert len(keys) == 1, keys


TEST_STEPS = ("Tests (process trees)", "Tests (postmaster kills)", "Tests (the rest)")
BACKEND = Path(__file__).resolve().parents[1]


def _test_steps(gate: dict) -> list[dict]:
    steps = [step for step in gate["steps"] if step.get("name", "").startswith("Tests")]
    assert [step["name"] for step in steps] == list(TEST_STEPS)
    return steps


def test_backend_ci_reports_the_slowest_tests_of_every_leg_fail_fast():
    workflow = _load("backend-ci.yml")
    gate = workflow["jobs"]["backend-ci"]
    for step in _test_steps(gate):
        run = step["run"]
        assert "${{ matrix.fail_fast }} -q --durations=25" in run, step["name"]
        assert '-m "not mlx_only and not quality"' in run, step["name"]
        # Each runs only when the ones before it passed, as -x stops one run.
        assert "if" not in step and "continue-on-error" not in step, step["name"]
    for job in workflow["jobs"].values():
        for leg in job["strategy"]["matrix"]["include"]:
            assert leg["fail_fast"] == "-x", leg["os"]


def _expand(words: str) -> list[str]:
    """The files bash expands those words to, from backend/ (a word that
    matches nothing would reach pytest as a missing file)."""
    files = []
    for word in words.split():
        matches = sorted(path.relative_to(BACKEND).as_posix() for path in BACKEND.glob(word))
        assert matches, f"{word} matches no file"
        files += matches
    return files


def test_backend_ci_runs_every_test_file_in_exactly_one_tests_step():
    """The process-tree tests and the postmaster tests run in steps of their
    own, so a lost runner shows which group was running; the third step
    ignores every file of the other two, so each test runs exactly once."""
    gate = _load("backend-ci.yml")["jobs"]["backend-ci"]
    trees, postmaster = (
        _expand(gate["env"]["PROCESS_TREE_TESTS"]),
        _expand(gate["env"]["POSTMASTER_TESTS"]),
    )
    assert len(set(trees)) == len(trees) and len(set(postmaster)) == len(postmaster)
    assert not set(trees) & set(postmaster)
    for path in trees + postmaster:
        assert re.fullmatch(r"tests/(?!e2e/)([\w/]+/)?test_\w+\.py", path), path
    sessions = {
        p.relative_to(BACKEND).as_posix() for p in BACKEND.glob("tests/quality/test_session_*.py")
    }
    assert sessions <= set(trees) and "tests/test_launch_packaged_app.py" in trees
    assert {"tests/test_db_watchdog.py", "tests/test_postgres_runtime.py"} == set(postmaster)

    first, second, rest = (step["run"] for step in _test_steps(gate))
    assert "-m pytest $PROCESS_TREE_TESTS ${{ matrix.fail_fast }}" in first
    assert "-m pytest $POSTMASTER_TESTS ${{ matrix.fail_fast }}" in second
    loop = 'for path in $PROCESS_TREE_TESTS $POSTMASTER_TESTS; do ignored+=("--ignore=$path"); done'
    assert loop in rest
    assert "-m pytest tests/ ${{ matrix.fail_fast }}" in rest
    assert '--ignore=tests/e2e "${ignored[@]}"' in rest


@pytest.mark.integration
@pytest.mark.parametrize("group", ["PROCESS_TREE_TESTS", "POSTMASTER_TESTS"])
def test_each_tests_step_of_its_own_selects_at_least_one_test(group):
    """A step whose files select no test under the CI marker expression
    fails (pytest exits 5): the group would be stale, not empty."""
    gate = _load("backend-ci.yml")["jobs"]["backend-ci"]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
        + ["-m", "not mlx_only and not quality", *_expand(gate["env"][group])],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    # `N tests collected`, or `N/M tests collected (K deselected)`.
    selected = re.search(r"^(\d+)(?:/\d+)? tests? collected", done.stdout, re.MULTILINE)
    assert selected and int(selected.group(1)) > 0, done.stdout[-500:]
