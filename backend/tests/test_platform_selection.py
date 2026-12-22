"""Keep ``tests/platform_dependent.txt`` in step with the suite.

backend-ci's macos-15 leg runs only the modules that list names on a pull
request, in the merge queue and on a push to main, and the full suite on a
``v*`` tag and on ``workflow_dispatch`` (``tests/_platform_selection.py``).
The list is only as good as its coverage: a module whose code reads, forces or
depends on the platform and is left out would go untested on a Mac until the
next release tag. So every module ``platform_signals`` flags must be listed,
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
    ],
)
def test_the_scan_reads_code_not_prose(tmp_path, source, flagged):
    module = tmp_path / "test_sample.py"
    module.write_text(source, encoding="utf-8")
    assert bool(platform_signals(module)) is flagged


def _tests_step(job: dict) -> dict:
    (step,) = [step for step in job["steps"] if step.get("name") == "Tests"]
    return step


@pytest.mark.unit
def test_only_the_macos_leg_narrows_and_only_outside_tags_and_dispatch():
    workflow = yaml.safe_load(BACKEND_CI.read_text(encoding="utf-8"))
    triggers = workflow.get("on") or workflow[True]
    assert "workflow_dispatch" in triggers
    assert triggers["push"]["tags"] == ["v*"]
    job = workflow["jobs"]["backend-ci"]
    narrowing = {
        leg["os"]: leg["platform_dependent_only"] for leg in job["strategy"]["matrix"]["include"]
    }
    assert narrowing == {"ubuntu-latest": False, "windows-latest": False, "macos-15": True}
    step = _tests_step(job)
    selection = step["env"]["PLATFORM_SELECTION"]
    assert "matrix.platform_dependent_only" in selection
    assert "github.ref_type != 'tag'" in selection
    assert "github.event_name != 'workflow_dispatch'" in selection
    assert "--platform-dependent-only" in selection
    assert re.search(r"pytest tests/ .*\$PLATFORM_SELECTION", step["run"])
