"""Annotate a skipped real-server contract and bound the skip in time.

Usage: python scripts/ci/llama_contract_infra.py --reason "<why>" [--max-age-days 7]

backend-ci's ubuntu leg runs the minimal real-server contract
(``backend/tests/contract/test_real_llama_contract.py``) in its own step,
``STEP_NAME``. That step needs the llama.cpp submodule: when the submodule
cannot be fetched, an infrastructure failure, the step is skipped and this
script runs in its place. It:

- writes a ``::warning title=INFRA::`` annotation and a line in the job
  summary naming the cause;
- asks the Actions API (``actions: read``) for the most recent run of
  ``backend-ci.yml`` whose ``JOB_NAME`` job passed ``STEP_NAME``;
- fails (exit 1, ``::error::``) when that run is older than ``--max-age-days``
  or when there is none, so a skip never lasts unseen.

A cache miss of the compiled server is never a skip (the job compiles it),
and a server restored without its submodule fails the suite by name. Reads
``GITHUB_REPOSITORY``, ``GITHUB_API_URL``, ``GH_TOKEN`` (or ``GITHUB_TOKEN``)
and ``GITHUB_STEP_SUMMARY``. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from typing import Callable, Iterable, List, Optional, Tuple

WORKFLOW = "backend-ci.yml"
JOB_NAME = "backend-ci (ubuntu-latest)"
STEP_NAME = "Real llama-server contract"
MAX_AGE_DAYS = 7
#: How many recent runs of the workflow are searched for a green contract.
RUNS_SEARCHED = 50

Green = Tuple[datetime, str]


def _when(stamp: str) -> datetime:
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def last_green(runs: Iterable[dict], jobs_of: Callable[[int], List[dict]]) -> Optional[Green]:
    """The newest run whose ``JOB_NAME`` job passed ``STEP_NAME``: its
    start and its page, or ``None``."""
    for run in sorted(runs, key=lambda r: r["created_at"], reverse=True):
        for job in jobs_of(run["id"]):
            if job.get("name") != JOB_NAME:
                continue
            for step in job.get("steps") or []:
                if step.get("name") == STEP_NAME and step.get("conclusion") == "success":
                    return _when(run["created_at"]), run["html_url"]
    return None


def verdict(green: Optional[Green], now: datetime, max_age_days: int) -> Tuple[bool, str]:
    if green is None:
        return False, (
            f"no run of {WORKFLOW} passed '{STEP_NAME}' among the last {RUNS_SEARCHED}: "
            f"the real-server contract has not run within the {max_age_days}-day bound"
        )
    when, url = green
    age = (now - when).days
    message = (
        f"the last run that passed '{STEP_NAME}' is {age} day(s) old ({url}); "
        f"bound: {max_age_days} days"
    )
    return age <= max_age_days, message


def _summary(line: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as summary:
            summary.write(line + "\n")


def report(
    reason: str,
    *,
    runs: List[dict],
    jobs_of: Callable[[int], List[dict]],
    now: datetime,
    max_age_days: int,
) -> int:
    """Annotate the skip and apply the bound; the exit code."""
    print(f"::warning title=INFRA::{STEP_NAME} skipped: {reason}")
    ok, message = verdict(last_green(runs, jobs_of), now, max_age_days)
    if ok:
        print(f"INFRA skip within its bound: {message}")
        _summary(f"**INFRA**: {STEP_NAME} skipped ({reason}); {message}.")
        return 0
    print(f"::error title=INFRA bound passed::{message}")
    _summary(f"**INFRA bound passed**: {STEP_NAME} skipped ({reason}); {message}.")
    return 1


def _api(path: str) -> dict:
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN", "")
    request = urllib.request.Request(
        f"{base}{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as answer:
        return json.load(answer)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reason", required=True)
    parser.add_argument("--max-age-days", type=int, default=MAX_AGE_DAYS)
    args = parser.parse_args(argv)
    repo = os.environ["GITHUB_REPOSITORY"]
    try:
        runs = _api(
            f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs"
            f"?status=completed&per_page={RUNS_SEARCHED}"
        )["workflow_runs"]

        def jobs_of(run_id: int) -> List[dict]:
            return _api(f"/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100")["jobs"]

        return report(
            args.reason,
            runs=runs,
            jobs_of=jobs_of,
            now=datetime.now(timezone.utc),
            max_age_days=args.max_age_days,
        )
    except OSError as exc:
        # The API is unreachable too: the bound cannot be checked, which is
        # not a pass.
        print(
            f"::error title=INFRA::{STEP_NAME} skipped ({args.reason}) and the bound "
            f"could not be checked: {exc}"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
