#!/usr/bin/env python3
"""The macOS end-to-end job of a release (`.github/workflows/e2e-mac.yml`):
whether a tag's suite runs on macOS, and the status its run leaves.

    python scripts/ci/e2e_mac.py ready --tag vX.Y.Z --commit <sha> --manifest <file>
    python scripts/ci/e2e_mac.py status --root <e2e root> --manifest <file> --tag vX.Y.Z \\
        --commit <sha> --run-id <id> --run-attempt <n> --out <dir> \\
        [--build-outcome <o>] [--suite-outcome <o>]

**ready** reads the tag's `frontend/e2e/groups.json` (`--manifest`, a copy the
job took from the tag's tree; absent when the tag has none) and prints
`run=true|false` and `commit=<sha>` for `$GITHUB_OUTPUT`. The suite runs when
the manifest names macOS among its `platforms` (scripts/ci/run_e2e_suite.py).
A tag that predates the suite (no manifest, v1.4.2 among them) or whose suite
does not run on macOS yet (a manifest without `platforms`: every tag before
the macOS job) is skipped, by name: the line saying why goes to the job
summary, and nothing counts it as passed. Exit 0, 1 when the manifest is there
but cannot be read (a defect of the tag), 2 on a usage error.

**status** turns the run into the job's status, `e2e-mac-status.json`, the
shape every reader of a release stage takes
(`backend/tests/quality/session/status.py`, `read_status`): PASS when the
runner's result (`<root>/e2e-result.json`) holds every group of the tag's
`groups.json` (`--manifest`), each passed, GATE_RED otherwise, with one reason
per group that is missing or did not pass (what happened to it,
scripts/ci/run_e2e_suite.py `describe`), or why there is no result (the test
build failed, or the suite ended before it wrote one). Beside it,
`e2e-mac-binding.json` says what it judged: the tag, the commit the test app
was built from, this run and attempt. The release annotation
(`release_quality.py annotate --stage e2e-mac`) holds the status to it.
Exit 0 once both are written.

Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEG = "e2e-mac"
STATUS_FILE = f"{LEG}-status.json"
BINDING_FILE = f"{LEG}-binding.json"
MACOS = "macOS"
TAG_RE = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
SCHEMA = 1
DONE, RED, USAGE = 0, 1, 2


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


suite = _load("run_e2e_suite", HERE / "run_e2e_suite.py")


def _summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


# ---------------------------------------------------------------- ready


def readiness(manifest: Path, tag: str) -> tuple[bool, str]:
    """(whether the tag's suite runs on macOS, the line that says so).
    ValueError when the manifest is there but cannot be read."""
    if not manifest.is_file():
        return False, (
            f"e2e-mac: skipped. {tag} predates the end-to-end suite"
            " (no frontend/e2e/groups.json in its tree)."
        )
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"frontend/e2e/groups.json of {tag} cannot be read: {exc}") from exc
    if not isinstance(data, dict) or "platforms" not in data:
        return False, (
            f"e2e-mac: skipped. The end-to-end suite of {tag} does not run on macOS"
            " (its frontend/e2e/groups.json names no platforms)."
        )
    platforms = suite.load_platforms(manifest)
    if MACOS not in platforms:
        return False, (
            f"e2e-mac: skipped. The end-to-end suite of {tag} does not run on macOS"
            f" (its frontend/e2e/groups.json names {', '.join(platforms)})."
        )
    return True, f"e2e-mac: {tag}'s end-to-end suite runs on macOS; the job runs it."


def cmd_ready(args) -> int:
    if not TAG_RE.fullmatch(args.tag or "") or not COMMIT_RE.fullmatch(args.commit or ""):
        print("e2e_mac: --tag must be vX.Y.Z and --commit a full sha", file=sys.stderr)
        return USAGE
    try:
        run, line = readiness(Path(args.manifest), args.tag)
    except ValueError as exc:
        print(f"::error title=e2e-mac::{exc}")
        _summary(f"e2e-mac: not run. {exc}")
        return RED
    print(f"run={'true' if run else 'false'}")
    print(f"commit={args.commit}")
    print(line, file=sys.stderr)
    _summary(line)
    return DONE


# --------------------------------------------------------------- status


def judge(root: Path, manifest: Path, build_outcome: str, suite_outcome: str) -> dict:
    """The status of the run under `root`, from the runner's result, which must
    hold every group of the tag's `manifest` (a partial run is not the suite)."""
    reasons = []
    groups = []
    try:
        result = json.loads((root / suite.RESULT_FILE).read_text(encoding="utf-8"))
        outcomes = result["groups"]
        if not isinstance(outcomes, list) or not outcomes:
            raise ValueError("no group")
    except (OSError, ValueError, KeyError, TypeError):
        outcomes = None
    if outcomes is None:
        if build_outcome not in ("", "success"):
            reasons.append(
                f"the test build of the tag did not complete (its last step: {build_outcome})"
            )
        else:
            reasons.append(
                f"no {suite.RESULT_FILE}: the suite ended before it wrote its result"
                f" ({suite_outcome or 'not run'}; see the job log)"
            )
    else:
        for outcome in outcomes:
            name = str(outcome.get("name"))
            passed = outcome.get("exit") == 0
            what = "passed" if passed else suite.describe(outcome.get("result") or {})
            groups.append({"name": name, "passed": passed, "outcome": what})
            if not passed:
                reasons.append(f"group {name}: {what}")
        try:
            expected = list(suite.load_groups(manifest))
        except (OSError, ValueError) as error:
            expected = []
            reasons.append(f"the tag's groups.json cannot be read: {error}")
        ran = {group["name"] for group in groups}
        reasons += [f"group {name}: not in the result" for name in expected if name not in ran]
        if not reasons and suite_outcome not in ("", "success"):
            reasons.append(f"the suite step ended {suite_outcome} with every group passed")
    return {
        "schema": SCHEMA,
        "leg": LEG,
        "status": "GATE_RED" if reasons else "PASS",
        "reasons": reasons,
        "groups": groups,
    }


def cmd_status(args) -> int:
    if not TAG_RE.fullmatch(args.tag or "") or not COMMIT_RE.fullmatch(args.commit or ""):
        print("e2e_mac: --tag must be vX.Y.Z and --commit a full sha", file=sys.stderr)
        return USAGE
    status = judge(Path(args.root), Path(args.manifest), args.build_outcome, args.suite_outcome)
    binding = {
        "schema": SCHEMA,
        "leg": LEG,
        "tag": args.tag,
        "commit": args.commit,
        "run_id": str(args.run_id),
        "run_attempt": int(args.run_attempt),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in ((STATUS_FILE, status), (BINDING_FILE, binding)):
        (out / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"e2e-mac: {status['status']}" + "".join(f"\n  - {r}" for r in status["reasons"]))
    return DONE


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="e2e_mac.py")
    commands = parser.add_subparsers(dest="command", required=True)
    ready = commands.add_parser("ready", help="whether the tag's suite runs on macOS")
    ready.add_argument("--tag", required=True)
    ready.add_argument("--commit", required=True)
    ready.add_argument("--manifest", required=True, help="the tag's groups.json (may be absent)")
    ready.set_defaults(handler=cmd_ready)
    status = commands.add_parser("status", help="the job's status and its binding")
    status.add_argument("--root", required=True, help="the runner's --root")
    status.add_argument("--manifest", required=True, help="the tag's groups.json")
    status.add_argument("--tag", required=True)
    status.add_argument("--commit", required=True)
    status.add_argument("--run-id", required=True)
    status.add_argument("--run-attempt", required=True, type=int)
    status.add_argument("--out", required=True)
    status.add_argument("--build-outcome", default="")
    status.add_argument("--suite-outcome", default="")
    status.set_defaults(handler=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse's usage error
        return USAGE if exc.code else DONE
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
