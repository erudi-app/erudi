"""Re-run the jobs GitHub never gave a runner.

    python scripts/ci/retry_unscheduled.py --repo <owner/name> --run-id <id> --attempt <n>

GitHub's hosted macOS arm64 runners are short of capacity. A job that gets no
runner waits, then is cancelled after about 15 to 20 minutes; its check-run
annotation reads "The job was not acquired by Runner of type hosted even after
multiple attempts", it has no `runner_name` and no step. Nothing of the code
ran, so running it again loses nothing. At a release tag this used to be a
maintainer's hand (`build (mac-arm)` of release.yml, `n1 (macos-mlx)` of
release-quality.yml, `e2e-mac`); `.github/workflows/retry-unscheduled-jobs.yml`
calls this script after each workflow with macOS jobs.

**The decision** (`decide`) is yes when both hold:

- the run's attempt is below `MAX_ATTEMPTS`, so a runner shortage that lasts
  stops being retried;
- at least one job is `cancelled` with an empty `runner_name` and an
  annotation that says it "was not acquired by Runner".

The run's other jobs that did not succeed are re-run with it, and the reason
names them: a job that needs an unscheduled one fails without it (the
annotation of a release quality stage whose macOS leg never ran writes a
`GATE_RED` and fails), and only the re-run can tell such a consequence from a
failure of its own, which fails again. The first attempt keeps its record. Without an
unscheduled job the answer is no: a real failure, a job cancelled by a
concurrency group or by a person (no such annotation), a cancelled job that
did get a runner. The annotations of a job that succeeded, was skipped or
ended otherwise than cancelled are never read.

**The action** is `POST /actions/runs/{id}/rerun-failed-jobs`: the failed and
cancelled jobs of the run, and what depends on them, with the run's own
original permissions. This script never runs the run's code. Every decision is
one line in the job summary (`$GITHUB_STEP_SUMMARY`).

Reads `GH_TOKEN` (`actions: write` to re-run, `checks: read` for the
annotations). Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

HERE = Path(__file__).resolve().parent

# The run's attempts, the first included: the run is re-run while its attempt is below.
MAX_ATTEMPTS = 4
# What GitHub writes on the check run of a job it could not place.
UNSCHEDULED_MARKER = "was not acquired by Runner"
# A job that ended well enough that nothing needs to run again.
GREEN = ("success", "skipped")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decide(
    jobs: Sequence[Mapping],
    annotations: Mapping[object, Sequence[str]],
    attempt: int,
) -> tuple[bool, str]:
    """Whether to re-run, and why: (decision, one-line reason).

    `jobs` carry `id`, `name`, `conclusion` and `runner_name`; `annotations`
    maps a job's id to its annotation messages (needed for the jobs that did
    not succeed only).
    """
    if attempt >= MAX_ATTEMPTS:
        return False, f"attempt {attempt} is at the cap of {MAX_ATTEMPTS}"
    bad = [job for job in jobs if job.get("conclusion") not in GREEN]
    if not bad:
        return False, "no job failed"
    unscheduled = [
        job
        for job in bad
        if job.get("conclusion") == "cancelled"
        and not job.get("runner_name")
        and any(UNSCHEDULED_MARKER in m for m in annotations.get(job.get("id"), ()))
    ]
    if not unscheduled:
        return False, "no job of the run was left without a runner"
    names = ", ".join(repr(job.get("name")) for job in unscheduled)
    reason = f"{len(unscheduled)} job(s) never got a runner: {names}"
    others = [job for job in bad if job not in unscheduled]
    if others:
        listed = ", ".join(f"{job.get('name')!r} ({job.get('conclusion')})" for job in others)
        reason += f"; re-run with them: {listed}"
    return True, reason


def summarize(line: str) -> None:
    print(line)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as out:
            out.write(line + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args(argv)

    release_api = _load("release_api", HERE / "release_api.py")
    api = release_api.from_environment(args.repo)
    try:
        jobs = api.attempt_jobs(args.run_id, args.attempt)
        annotations = {
            job["id"]: [a.get("message") or "" for a in api.job_annotations(job["id"])]
            for job in jobs
            if job.get("conclusion") == "cancelled" and not job.get("runner_name")
        }
        rerun, reason = decide(jobs, annotations, args.attempt)
        label = f"run {args.run_id} attempt {args.attempt}"
        if not rerun:
            summarize(f"{label}: not re-run, {reason}")
            return 0
        api.rerun_failed_jobs(args.run_id)
        summarize(f"{label}: re-run, {reason}")
    except release_api.ApiError as exc:
        summarize(f"run {args.run_id} attempt {args.attempt}: API error, {exc.detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
