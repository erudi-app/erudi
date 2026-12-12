"""Fail the MLX integration job unless its junit report proves the suite ran.

Usage: python scripts/ci/check_mlx_junit.py <junit.xml>

The `mlx_only` tests skip instead of failing when they cannot run: the
`mlx_test_model_path` fixture skips off Apple Silicon and when the model
download fails, and several files skip at import off Apple Silicon. A pytest
step that skipped everything is green and proves nothing, and one where the
download failed still passes the few tests that need no model. So the report
must show:

- at least one test collected and at least one passed;
- no failure and no error;
- no skip other than the opt-in ones listed in ``ALLOWED_SKIPS``.

Exit 0 when the report proves the run, 1 when it does not, 2 when the report
is missing or unreadable. The verdict is printed, and appended to
``$GITHUB_STEP_SUMMARY`` when that is set. Standard library only.
"""

from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Skips the CI host is expected to take, by the start of their reason. Each
# one is a test that is opt-in or needs data CI does not provide; anything
# else (the fixture's own skips above all) fails the job.
ALLOWED_SKIPS = (
    # Opt-in regression on a thinking model (ERUDI_TEST_THINKING=1).
    "Thinking-model integration tests are opt-in.",
    # Opt-in Gemma EOS regression (ERUDI_TEST_GEMMA=1).
    "Set ERUDI_TEST_GEMMA=1 to enable",
    # The real e5 embedder child needs the e5 snapshot, which tests never
    # download (test_embedder_child_real.py).
    "e5 snapshot not cached in data/models_cache",
)

# pytest writes a module-level skip as message="collection skipped" and the
# reason inside the element text: "('<file>', <line>, 'Skipped: <reason>')".
_COLLECTION_SKIP = re.compile(r"Skipped: (.*)'\)\s*$", re.DOTALL)


def skip_is_allowed(reason: str) -> bool:
    return reason.startswith(ALLOWED_SKIPS)


def _skip_reason(skipped: ET.Element) -> str:
    message = skipped.get("message") or ""
    if message == "collection skipped":
        found = _COLLECTION_SKIP.search(skipped.text or "")
        if found:
            return found.group(1)
    return message or (skipped.text or "").strip()


def _test_id(case: ET.Element) -> str:
    classname = case.get("classname") or ""
    name = case.get("name") or "?"
    return f"{classname}::{name}" if classname else name


def _verdict(report: ET.Element) -> tuple[list[str], dict[str, int], list[str]]:
    """The problems found, the counts, and the skips with their reasons."""
    counts = {"collected": 0, "passed": 0, "failed": 0, "skipped": 0}
    problems: list[str] = []
    skips: list[str] = []
    for case in report.iter("testcase"):
        counts["collected"] += 1
        broken = case.find("failure")
        if broken is None:
            broken = case.find("error")
        skipped = case.find("skipped")
        if broken is not None:
            counts["failed"] += 1
            problems.append(f"failed: {_test_id(case)}: {broken.get('message') or ''}")
        elif skipped is not None:
            counts["skipped"] += 1
            reason = _skip_reason(skipped)
            skips.append(f"{_test_id(case)}: {reason}")
            if not skip_is_allowed(reason):
                problems.append(f"unexpected skip: {_test_id(case)}: {reason}")
        else:
            counts["passed"] += 1
    if counts["collected"] == 0:
        problems.insert(0, "no test collected: the report proves nothing")
    elif counts["passed"] == 0:
        problems.insert(0, "no test passed: every mlx_only test was skipped")
    return problems, counts, skips


def _write_summary(lines: list[str]) -> None:
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as summary:
            summary.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_mlx_junit.py <junit.xml>")
        return 2
    path = Path(args[0])
    try:
        report = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        print(f"FAIL: cannot read the junit report {path}: {exc}")
        return 2

    problems, counts, skips = _verdict(report)
    status = "FAIL" if problems else "PASS"
    tally = (
        f"{counts['collected']} collected, {counts['passed']} passed, "
        f"{counts['failed']} failed or errored, {counts['skipped']} skipped"
    )
    lines = [f"### MLX integration: {status}", "", tally]
    if problems:
        lines += [""] + [f"- {problem}" for problem in problems]
    if skips:
        lines += ["", "Skips:", ""] + [f"- {skip}" for skip in skips]
    print("\n".join(lines))
    _write_summary(lines)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
