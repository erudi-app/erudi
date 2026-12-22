"""Keep ``tests/platform_dependent.txt`` in step with the suite.

backend-ci's macos-15 leg runs only the modules that list names on a pull
request and in the merge queue, and the full suite on a push to main, on a
``v*`` tag and on ``workflow_dispatch`` (``tests/_platform_selection.py``).
The list is only as good as its coverage: a module whose code reads, forces or
depends on the platform and is left out would go untested on a Mac until the
merge. So every module ``platform_signals`` flags must be listed,
and a module listed without being flagged must say why.
"""

import re
from pathlib import Path

import pytest
import yaml

from tests._platform_selection import LIST_FILE, TESTS_DIR, listed_modules, platform_signals

REPO = TESTS_DIR.parents[1]
BACKEND_CI = REPO / ".github" / "workflows" / "backend-ci.yml"


def _test_modules() -> list[Path]:
    return sorted(
        path
        for path in TESTS_DIR.rglob("test_*.py")
        if path.relative_to(TESTS_DIR).parts[0] != "e2e"
    )


@pytest.mark.unit
def test_every_platform_dependent_module_is_listed():
    listed = listed_modules()
    missing = {}
    for path in _test_modules():
        module = path.relative_to(TESTS_DIR).as_posix()
        signals = platform_signals(path)
        if signals and module not in listed:
            missing[module] = sorted(signals)
    assert not missing, (
        "these modules depend on the platform but backend-ci's macOS leg does not run them; "
        f"add them to {LIST_FILE.name}:\n"
        + "\n".join(f"  {module}: {', '.join(signals)}" for module, signals in missing.items())
    )


@pytest.mark.unit
def test_every_listed_module_exists_and_is_justified():
    for module, reason in listed_modules().items():
        path = TESTS_DIR / module
        assert path.is_file(), f"{LIST_FILE.name} names {module}, which does not exist"
        if not platform_signals(path):
            assert reason, (
                f"{module} shows no platform signal: say after a '#' on its line why "
                "the macOS leg runs it, or remove it"
            )


@pytest.mark.unit
def test_the_list_is_sorted_without_duplicates():
    entries = [
        line.partition("#")[0].strip()
        for line in LIST_FILE.read_text(encoding="utf-8").splitlines()
        if line.partition("#")[0].strip()
    ]
    assert entries == sorted(set(entries))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ('"""Runs on darwin and win32, sys.platform aside."""\n# os.name\nx = 1\n', False),
        ('def test_x():\n    """sys.platform"""\n    assert "mlx" != "gguf"\n', False),
        ("import sys\nskip = sys.platform == 'win32'\n", True),
        ("def test_x(monkeypatch):\n    monkeypatch.setattr(sys, 'platform', 'x')\n", True),
        ("import subprocess\n", True),
        ("from src.launcher.runtime_paths import get_data_dir\n", True),
        ("PATCH = 'src.engines.mlx_engine.MLX_Engine.unload'\n", True),
        ("argv = [sys.executable, '-c', 'pass']\n", True),
        ("spec_from_file_location('check', ROOT / 'check_build_flags.py')\n", True),
        ("spec_from_file_location('x', ROOT / 'no_such_script.py')\n", False),
        ("monkeypatch.setattr(config, 'LLM_Engine', Fake)\n", False),
        ("engine = config.LLM_Engine\n", True),
        ("engine = BaseEngine.get_engine()\n", True),
        ("from src.engines.base_engine import BaseEngine\n", True),
    ],
)
def test_the_scan_reads_code_not_prose(tmp_path, source, flagged):
    module = tmp_path / "test_sample.py"
    module.write_text(source, encoding="utf-8")
    assert bool(platform_signals(module)) is flagged


_TOKEN = re.compile(r"\s*(?:(\|\||&&|==|!=|!|\(|\)|,)|'([^']*)'|([A-Za-z_][\w.-]*))")


def _evaluate(expression: str, context: dict):
    """A GitHub Actions expression (``${{ ... }}``), for the subset the
    workflow uses: ``||`` and ``&&`` returning an operand, ``!``, ``==``,
    ``!=``, parentheses, string literals, ``true``/``false``, context names
    and ``format()``. Anything else fails the test."""
    body = expression.strip()
    assert body.startswith("${{") and body.endswith("}}"), expression
    body = body[3:-2]
    tokens, position = [], 0
    while body[position:].strip():
        match = _TOKEN.match(body, position)
        assert match, f"unsupported syntax at {body[position:]!r}"
        operator, literal, name = match.groups()
        tokens.append(
            ("op", operator)
            if operator
            else ("str", literal)
            if literal is not None
            else ("name", name)
        )
        position = match.end()
    tokens.append(("end", None))
    index = 0

    def peek():
        return tokens[index]

    def take(expected=None):
        nonlocal index
        token = tokens[index]
        assert expected is None or token == ("op", expected), (token, expected)
        index += 1
        return token

    def disjunction():
        value = conjunction()
        while peek() == ("op", "||"):
            take()
            right = conjunction()
            value = value or right
        return value

    def conjunction():
        value = comparison()
        while peek() == ("op", "&&"):
            take()
            right = comparison()
            value = value and right
        return value

    def comparison():
        value = unary()
        while peek() in (("op", "=="), ("op", "!=")):
            _, operator = take()
            right = unary()
            value = (value == right) if operator == "==" else (value != right)
        return value

    def unary():
        if peek() == ("op", "!"):
            take()
            return not unary()
        return primary()

    def primary():
        kind, value = take()
        if (kind, value) == ("op", "("):
            inner = disjunction()
            take(")")
            return inner
        if kind == "str":
            return value
        assert kind == "name", (kind, value)
        if value in ("true", "false"):
            return value == "true"
        if value == "format":
            take("(")
            arguments = [disjunction()]
            while peek() == ("op", ","):
                take()
                arguments.append(disjunction())
            take(")")
            template, *rest = arguments
            return template.format(*rest)
        assert value in context, f"unknown context value {value}"
        return context[value]

    result = disjunction()
    assert peek() == ("end", None), tokens[index:]
    return result


# (event, ref, ref_type): every way the workflow starts.
_EVENTS = {
    "pull_request": ("refs/pull/1/merge", "branch"),
    "merge_group": ("refs/heads/gh-readonly-queue/main/pr-1-abc", "branch"),
    "push main": ("refs/heads/main", "branch"),
    "push tag": ("refs/tags/v1.5.0", "tag"),
    "workflow_dispatch": ("refs/heads/main", "branch"),
}


def _context(event: str, leg: dict | None = None, run_id: str = "1") -> dict:
    ref, ref_type = _EVENTS[event]
    context = {
        "github.event_name": event.split()[0],
        "github.ref": ref,
        "github.ref_type": ref_type,
        "github.workflow": "Backend CI",
        "github.run_id": run_id,
    }
    for key, value in (leg or {}).items():
        context[f"matrix.{key}"] = value
    return context


def _interpolate(text: str, context: dict) -> str:
    """A workflow string with ``${{ ... }}`` parts, each evaluated."""
    return re.sub(r"\$\{\{.*?\}\}", lambda m: str(_evaluate(m.group(0), context)), text)


def _workflow() -> dict:
    return yaml.safe_load(BACKEND_CI.read_text(encoding="utf-8"))


def _tests_step(job: dict) -> dict:
    (step,) = [step for step in job["steps"] if step.get("name") == "Tests"]
    return step


@pytest.mark.unit
@pytest.mark.parametrize("event", sorted(_EVENTS))
@pytest.mark.parametrize("os_name", ["ubuntu-latest", "windows-latest", "macos-15"])
def test_only_the_macos_leg_narrows_and_only_on_pull_requests_and_in_the_queue(event, os_name):
    workflow = _workflow()
    triggers = workflow.get("on") or workflow[True]
    assert {"pull_request", "merge_group", "workflow_dispatch"} <= set(triggers)
    assert triggers["push"] == {"branches": ["main"], "tags": ["v*"]}
    job = workflow["jobs"]["backend-ci"]
    (leg,) = [leg for leg in job["strategy"]["matrix"]["include"] if leg["os"] == os_name]
    step = _tests_step(job)
    selection = _evaluate(step["env"]["PLATFORM_SELECTION"], _context(event, leg))
    narrowed = os_name == "macos-15" and event in ("pull_request", "merge_group")
    assert selection == ("--platform-dependent-only" if narrowed else "")
    assert re.search(r"pytest tests/ .*\$PLATFORM_SELECTION", step["run"])


@pytest.mark.unit
def test_a_dispatch_has_a_concurrency_group_of_its_own():
    group = _workflow()["concurrency"]["group"]
    push = _interpolate(group, _context("push main"))
    dispatches = {_interpolate(group, _context("workflow_dispatch", run_id=r)) for r in ("7", "8")}
    assert len(dispatches) == 2 and push not in dispatches
    assert _interpolate(group, _context("pull_request")) != push
