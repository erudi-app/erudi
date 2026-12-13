"""The real-server contract's infrastructure rules on backend-ci's ubuntu leg.

    python scripts/ci/llama_contract_infra.py classify --head <pin> --base <pin>
    python scripts/ci/llama_contract_infra.py bound --reason "<why>" [--max-age-days 7]
    python scripts/ci/llama_contract_infra.py digest write|verify <binary>

backend-ci's ubuntu leg runs the minimal real-server contract
(``backend/tests/contract/test_real_llama_contract.py``) in its own step,
``STEP_NAME``, which needs the llama.cpp submodule.

``classify`` decides what a submodule that could not be fetched means. When
the change keeps the pin its base has (``--base``, read from the base commit),
the failure is the network's: it prints ``infra=<reason>`` for
``$GITHUB_OUTPUT`` and exits 0. When the change moves the pin, or when the
base's pin cannot be read, it is a failure (exit 1): a pin nobody can fetch
is a defect of the change, never an outage.

``bound`` runs in place of the skipped step. It writes a
``::warning title=INFRA::`` annotation and a summary line naming the cause,
then reads the Actions API (``actions: read``), page by page, for the newest
run of ``backend-ci.yml`` whose ``JOB_NAME`` job passed ``STEP_NAME``
(cancelled runs are skipped), and fails the job (exit 1) when that run is
older than ``--max-age-days`` or when none is found: the guard fails closed
on the required leg. A failure to reach the API fails it too.

``digest write`` stores the sha256 of the compiled server beside it
(``<binary>.sha256``), cached with it; ``digest verify`` fails when a
restored binary does not match it, or has none.

Reads ``GITHUB_REPOSITORY``, ``GITHUB_API_URL``, ``GH_TOKEN`` (or
``GITHUB_TOKEN``) and ``GITHUB_STEP_SUMMARY``. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Tuple

WORKFLOW = "backend-ci.yml"
JOB_NAME = "backend-ci (ubuntu-latest)"
STEP_NAME = "Real llama-server contract"
MAX_AGE_DAYS = 7
PER_PAGE = 100

Green = Tuple[datetime, str]


# ------------------------------------------------------------ classification


def classify(head_pin: str, base_pin: str) -> Tuple[str, str]:
    """``("infra", reason)`` or ``("failure", reason)`` for a submodule
    that could not be fetched at ``head_pin``."""
    if not base_pin:
        return "failure", (
            f"the llama.cpp submodule could not be fetched at {head_pin}, and the base "
            f"commit's pin could not be read: nothing shows the pin is unchanged"
        )
    if head_pin != base_pin:
        return "failure", (
            f"the llama.cpp submodule could not be fetched at {head_pin}: this change "
            f"moves the pin from {base_pin}, so the commit it names must be fetchable"
        )
    return "infra", f"the llama.cpp submodule could not be fetched at {head_pin}"


# ------------------------------------------------------------------ the bound


def _when(stamp: str) -> datetime:
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def paginated(page_of: Callable[[int], List[dict]], per_page: int = PER_PAGE) -> Iterator[dict]:
    """Every run ``page_of(1)``, ``page_of(2)``... return, until a short page."""
    number = 1
    while True:
        page = page_of(number)
        yield from page
        if len(page) < per_page:
            return
        number += 1


def last_green(runs: Iterable[dict], jobs_of: Callable[[int], List[dict]]) -> Optional[Green]:
    """The first run of ``runs`` (newest first) whose ``JOB_NAME`` job passed
    ``STEP_NAME``: its start and its page, or ``None``. Cancelled runs are
    skipped without reading their jobs."""
    for run in runs:
        if run.get("conclusion") == "cancelled":
            continue
        for job in jobs_of(run["id"]):
            if job.get("name") != JOB_NAME:
                continue
            for step in job.get("steps") or []:
                if step.get("name") == STEP_NAME and step.get("conclusion") == "success":
                    return _when(run["created_at"]), run["html_url"]
    return None


def verdict(
    green: Optional[Green], now: datetime, reason: str, max_age_days: int
) -> Tuple[bool, str]:
    bound = timedelta(days=max_age_days)
    if green is None:
        return False, (
            f"{STEP_NAME} skipped: {reason}. No run of {WORKFLOW} passed it within the "
            f"{max_age_days} days searched, so the skip has no recent green run to stand on"
        )
    when, url = green
    age = now - when
    hours = age.total_seconds() / 3600
    within = age <= bound
    return within, (
        f"{STEP_NAME} skipped: {reason}. The last run that passed it started "
        f"{hours:.1f} h ago ({url}), {'within' if within else 'beyond'} the "
        f"{max_age_days} days bound"
    )


def _summary(line: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as summary:
            summary.write(line + "\n")


def report(
    reason: str,
    *,
    runs: Iterable[dict],
    jobs_of: Callable[[int], List[dict]],
    now: datetime,
    max_age_days: int,
) -> int:
    """Annotate the skip and apply the bound; the exit code."""
    print(f"::warning title=INFRA::{STEP_NAME} skipped: {reason}")
    ok, message = verdict(last_green(runs, jobs_of), now, reason, max_age_days)
    if ok:
        print(f"INFRA skip within its bound: {message}")
        _summary(f"**INFRA**: {message}.")
        return 0
    print(f"::error title=INFRA bound passed::{message}")
    _summary(f"**INFRA bound passed**: {message}.")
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


def _bound(reason: str, max_age_days: int) -> int:
    repo = os.environ["GITHUB_REPOSITORY"]
    now = datetime.now(timezone.utc)
    since = (now - timedelta(days=max_age_days, hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def page_of(number: int) -> List[dict]:
        return _api(
            f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs?status=completed"
            f"&created=%3E%3D{since}&per_page={PER_PAGE}&page={number}"
        )["workflow_runs"]

    def jobs_of(run_id: int) -> List[dict]:
        return _api(f"/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100")["jobs"]

    try:
        return report(
            reason, runs=paginated(page_of), jobs_of=jobs_of, now=now, max_age_days=max_age_days
        )
    except OSError as exc:
        # The API is unreachable too: the bound cannot be checked, which is
        # not a pass on a required leg.
        print(
            f"::error title=INFRA::{STEP_NAME} skipped ({reason}) and its bound could not "
            f"be checked: {exc}"
        )
        return 1


# -------------------------------------------------------------------- digest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(action: str, binary: Path) -> int:
    record = binary.with_name(binary.name + ".sha256")
    if action == "write":
        record.write_text(f"{_sha256(binary)}  {binary.name}\n", encoding="utf-8")
        print(f"Wrote {record}")
        return 0
    try:
        expected = record.read_text(encoding="utf-8").split()[0]
    except (OSError, IndexError) as exc:
        print(f"::error title=llama-server digest::{binary} has no digest beside it: {exc}")
        return 1
    actual = _sha256(binary)
    if actual != expected:
        print(
            f"::error title=llama-server digest::{binary} does not match its digest "
            f"(sha256 {actual}, recorded {expected}): the cached server is not the one "
            f"that was compiled"
        )
        return 1
    print(f"{binary}: sha256 {actual} matches")
    return 0


# ----------------------------------------------------------------------- CLI


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    classify_parser = commands.add_parser("classify")
    classify_parser.add_argument("--head", required=True)
    classify_parser.add_argument("--base", default="")
    bound_parser = commands.add_parser("bound")
    bound_parser.add_argument("--reason", required=True)
    bound_parser.add_argument("--max-age-days", type=int, default=MAX_AGE_DAYS)
    digest_parser = commands.add_parser("digest")
    digest_parser.add_argument("action", choices=("write", "verify"))
    digest_parser.add_argument("binary", type=Path)
    args = parser.parse_args(argv)

    if args.command == "classify":
        kind, reason = classify(args.head, args.base)
        if kind == "infra":
            print(f"infra={reason}")
            return 0
        print(f"::error title=llama.cpp submodule::{reason}")
        return 1
    if args.command == "bound":
        return _bound(args.reason, args.max_age_days)
    return _digest(args.action, args.binary)


if __name__ == "__main__":
    sys.exit(main())
