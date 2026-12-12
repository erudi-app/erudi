"""Fail the MLX integration job unless its junit report proves the suite ran.

Usage: python scripts/ci/check_mlx_junit.py <junit.xml> [--rootdir <dir>]

The `mlx_only` tests skip instead of failing when they cannot run: the
`mlx_test_model_path` fixture skips off Apple Silicon and when the model is
missing, and several files skip at import off Apple Silicon. A pytest step
that skipped everything is green and proves nothing, and one where the model
was missing still passes the few tests that need no model. So the report
must show:

- the sentinel test passed (``SENTINEL``: a real child spawned on the real
  model and kept across a switch to the same weights);
- no failure and no error;
- no skip other than the opt-in ones listed in ``ALLOWED_SKIPS``.

Not counted against the run: an xfail (counted on its own line), and a
module-level skip of a module that holds no `mlx_only` test. pytest skips a
module at collection, before ``-m mlx_only`` deselects its tests, so such a
module shows up in the report although it has nothing to do with the suite.
The module is looked up under ``--rootdir`` (default: the report's folder,
which is where pytest ran); a module that cannot be found counts as an
`mlx_only` one.

Exit 0 when the report proves the run, 1 when it does not, 2 when the report
is missing or unreadable. The verdict is printed, and appended to
``$GITHUB_STEP_SUMMARY`` when that is set. Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# The test whose pass proves the suite ran for real.
SENTINEL = (
    "tests.test_mlx_engine_server.TestSubprocessReal"
    "::test_switch_to_an_id_on_the_same_weights_keeps_the_child"
)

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

_MLX_MARK = "pytest.mark.mlx_only"


def skip_is_allowed(reason: str) -> bool:
    return reason.startswith(ALLOWED_SKIPS)


def _collection_skip_reason(skipped: ET.Element) -> str | None:
    """The reason of a module-level skip, or None for any other skip.

    pytest writes it as message="collection skipped" with the reason in the
    element text, the repr of ``(file, line, "Skipped: <reason>")``; the repr
    picks its quotes from the reason, so it is parsed, never pattern-matched.
    """
    if skipped.get("message") != "collection skipped":
        return None
    try:
        _, _, text = ast.literal_eval((skipped.text or "").strip())
    except (ValueError, SyntaxError, TypeError):
        return (skipped.text or "").strip()
    text = str(text)
    return text.removeprefix("Skipped: ")


def _holds_mlx_tests(module: str, rootdir: Path) -> bool:
    """Whether the test module ``module`` (dotted) carries the mlx_only mark;
    True when its file cannot be read."""
    try:
        source = (rootdir / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8")
    except OSError:
        return True
    return _MLX_MARK in source


def _test_id(case: ET.Element) -> str:
    classname = case.get("classname") or ""
    name = case.get("name") or "?"
    return f"{classname}::{name}" if classname else name


def _verdict(report: ET.Element, rootdir: Path) -> tuple[list[str], dict[str, int], list[str]]:
    """The problems found, the counts, and the notes (skips with their reasons)."""
    counts = {"collected": 0, "passed": 0, "failed": 0, "skipped": 0, "xfailed": 0}
    problems: list[str] = []
    notes: list[str] = []
    passed: set[str] = set()
    for case in report.iter("testcase"):
        counts["collected"] += 1
        test = _test_id(case)
        broken = case.find("failure")
        if broken is None:
            broken = case.find("error")
        skipped = case.find("skipped")
        if broken is not None:
            counts["failed"] += 1
            problems.append(f"failed: {test}: {broken.get('message') or ''}")
        elif skipped is not None and skipped.get("type") == "pytest.xfail":
            counts["xfailed"] += 1
            notes.append(f"xfail: {test}: {skipped.get('message') or ''}")
        elif skipped is not None:
            module_reason = _collection_skip_reason(skipped)
            if module_reason is not None and not _holds_mlx_tests(test, rootdir):
                notes.append(f"ignored (no mlx_only test in it): {test}: {module_reason}")
                continue
            counts["skipped"] += 1
            reason = module_reason if module_reason is not None else skipped.get("message") or ""
            notes.append(f"skip: {test}: {reason}")
            if not skip_is_allowed(reason):
                problems.append(f"unexpected skip: {test}: {reason}")
        else:
            counts["passed"] += 1
            passed.add(test)
    if counts["collected"] == 0:
        problems.insert(0, "no test collected: the report proves nothing")
    elif counts["passed"] == 0:
        problems.insert(0, "no test passed: every mlx_only test was skipped")
    if counts["collected"] and SENTINEL not in passed:
        problems.append(f"the sentinel test did not pass: {SENTINEL}")
    return problems, counts, notes


def _write_summary(lines: list[str]) -> None:
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as summary:
            summary.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="check_mlx_junit.py", exit_on_error=False)
    parser.add_argument("report")
    parser.add_argument("--rootdir", default=None)
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except (argparse.ArgumentError, SystemExit):
        print("usage: check_mlx_junit.py <junit.xml> [--rootdir <dir>]")
        return 2
    path = Path(args.report)
    rootdir = Path(args.rootdir) if args.rootdir else path.parent
    try:
        report = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        print(f"FAIL: cannot read the junit report {path}: {exc}")
        return 2

    problems, counts, notes = _verdict(report, rootdir)
    status = "FAIL" if problems else "PASS"
    tally = (
        f"{counts['collected']} collected, {counts['passed']} passed, "
        f"{counts['failed']} failed or errored, {counts['skipped']} skipped, "
        f"{counts['xfailed']} xfailed"
    )
    lines = [f"### MLX integration: {status}", "", tally]
    if problems:
        lines += [""] + [f"- {problem}" for problem in problems]
    if notes:
        lines += ["", "Skips:", ""] + [f"- {note}" for note in notes]
    print("\n".join(lines))
    _write_summary(lines)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
