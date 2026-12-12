"""The rule "tests, mocks and contracts move with the code" is written down where
contributors meet it: a section of ``CONTRIBUTING.md`` and a checkbox of the
pull-request template, which points to that section by its title."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRIBUTING = REPO_ROOT / "CONTRIBUTING.md"
PR_TEMPLATE = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
SECTION_TITLE = "Tests, mocks and contracts move with the code"

pytestmark = pytest.mark.unit


def _section(markdown: str, heading: str) -> str:
    """The body under ``heading`` (a full heading line), up to the next heading
    of the same or a higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = markdown.splitlines()
    start = lines.index(heading) + 1
    end = next(
        (i for i in range(start, len(lines)) if re.match(rf"#{{1,{level}}} ", lines[i])),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _headings(markdown: str) -> list[str]:
    return [line for line in markdown.splitlines() if re.match(r"#{1,6} ", line)]


def test_contributing_has_the_section_after_documentation():
    headings = _headings(CONTRIBUTING.read_text(encoding="utf-8"))
    titles = [h.lstrip("#").strip() for h in headings]
    assert "Documentation" in titles
    matches = [i for i, title in enumerate(titles) if title.startswith(SECTION_TITLE)]
    assert len(matches) == 1, f"one '{SECTION_TITLE}' section expected, found {len(matches)}"
    assert matches[0] == titles.index("Documentation") + 1
    assert headings[matches[0]].startswith("### ")


def test_contributing_section_is_not_empty():
    markdown = CONTRIBUTING.read_text(encoding="utf-8")
    heading = next(h for h in _headings(markdown) if SECTION_TITLE in h)
    assert _section(markdown, heading).strip()


def test_pr_template_asks_for_it_under_how_i_verified_it():
    template = PR_TEMPLATE.read_text(encoding="utf-8")
    body = _section(template, "## How I verified it")
    checkbox = re.search(
        r"^- \[ \] E2E tests, inference mocks and interface contracts.*?(?=^- |\Z)",
        body,
        re.M | re.S,
    )
    assert checkbox, "the checkbox is missing from 'How I verified it'"
    text = " ".join(checkbox.group(0).split())
    assert f'CONTRIBUTING.md "{SECTION_TITLE}"' in text
    assert "(API, DB, subprocesses)" in text
    assert "or this change touches none of them" in text
