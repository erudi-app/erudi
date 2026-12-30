"""The `quality` marker: declared, and kept out of the normal CI pass.

A test marked `quality` needs a real backend and a real model; backend-ci has
neither, so it deselects the marker on every leg, and every page that documents
the CI command says the same. The engine's own unit tests (this folder) are not
marked and stay in the normal pass.
"""

import configparser
import re
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[2]
REPO = BACKEND.parent
CI_SELECTION = '-m "not mlx_only and not quality"'


@pytest.mark.unit
def test_pytest_ini_declares_the_quality_marker():
    config = configparser.ConfigParser()
    config.read(BACKEND / "pytest.ini", encoding="utf-8")
    names = [line.split(":")[0].strip() for line in config["pytest"]["markers"].splitlines()]
    assert "quality" in names


def _pytest_commands(text):
    """The lines that run pytest on the suite, a workflow's comments left out."""
    return [
        line
        for line in text.splitlines()
        if re.search(r"\bpytest tests/", line) and not line.lstrip().startswith("#")
    ]


@pytest.mark.unit
def test_backend_ci_deselects_quality_on_every_leg():
    workflow = (REPO / ".github/workflows/backend-ci.yml").read_text(encoding="utf-8")
    commands = _pytest_commands(workflow)
    assert commands, "backend-ci runs pytest"
    for command in commands:
        assert CI_SELECTION in command, command


@pytest.mark.unit
@pytest.mark.parametrize(
    "doc", ["AGENTS.md", "CONTRIBUTING.md", "docs/usage.md", "docs/dev/quality-gates.md"]
)
def test_documented_ci_commands_match_the_workflow(doc):
    text = (REPO / doc).read_text(encoding="utf-8")
    ci_lines = [line for line in _pytest_commands(text) if "--ignore=tests/e2e" in line]
    assert ci_lines, f"{doc} documents the CI command"
    for line in ci_lines:
        assert CI_SELECTION in line, line
