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
names them, only when each is a known dependent: its name starts with
`DEPENDENT_PREFIX` (`annotate`, the annotation of a release quality stage,
which writes a `GATE_RED` and fails when its macOS leg never ran). Any other
failure beside the unscheduled jobs is the run's own, a re-run would repeat it
and the answer is no, the reason naming it; so is a job cancelled by a
concurrency group or by a person (no such annotation), a cancelled job that did
get a runner, and a run without an unscheduled job. The first attempt keeps its
record. The annotations of a job that succeeded, was skipped or ended otherwise
than cancelled are never read.

**Before the POST** the run is read again (`stale`): it must be `completed` and
still at the attempt this script was started for (otherwise someone re-ran it),
and a pull request's run must still be at the head of its pull request (a newer
push would have its own run cancelled by the re-run of an old commit; a
pull_request run naming no pull request is left alone). A POST that GitHub
refuses with a 403 or a 409 (a run too old to re-run, one already running) is a
summary line and an exit 0, not a red job.

A re-run requested with `GITHUB_TOKEN` creates no `workflow_run` event of its
own, so what chains after a workflow (Release quality after Release) is not
raised by this script's re-run: the release's mac leg stays a maintainer's
re-run by hand.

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
# The jobs that fail only because a job they need never ran.
DEPENDENT_PREFIX = "annotate"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release_api = _load("release_api", HERE / "release_api.py")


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
    own = [job for job in others if not str(job.get("name") or "").startswith(DEPENDENT_PREFIX)]
    if own:
        listed = ", ".join(f"{job.get('name')!r} ({job.get('conclusion')})" for job in own)
        return False, f"{reason}, but the run has failures of its own: {listed}"
    if others:
        listed = ", ".join(f"{job.get('name')!r} ({job.get('conclusion')})" for job in others)
        reason += f"; re-run with them: {listed}"
    return True, reason


def stale(api, run: Mapping, attempt: int) -> str | None:
    """Why the run must not be re-run now, or None when it may be."""
    if run.get("status") != "completed" or run.get("run_attempt") != attempt:
        return (
            f"the run is {run.get('status')} at attempt {run.get('run_attempt')}, "
            f"not completed at attempt {attempt}: someone re-ran it"
        )
    if run.get("event") == "pull_request":
        pulls = run.get("pull_requests") or []
        if not pulls:
            return "a pull_request run that names no pull request"
        head = api.pull_head_sha(pulls[0]["number"])
        if head != run.get("head_sha"):
            return f"pull request #{pulls[0]['number']} moved past the run's commit"
    return None


def summarize(line: str) -> None:
    print(line)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as out:
            out.write(line + "\n")


def main(argv: Sequence[str] | None = None, api=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args(argv)

    api = api or release_api.from_environment(args.repo)
    label = f"run {args.run_id} attempt {args.attempt}"
    try:
        why = stale(api, api.run(args.run_id), args.attempt)
        if why:
            summarize(f"{label}: not re-run, {why}")
            return 0
        jobs = api.attempt_jobs(args.run_id, args.attempt)
        annotations = {
            job["id"]: [a.get("message") or "" for a in api.job_annotations(job["id"])]
            for job in jobs
            if job.get("conclusion") == "cancelled" and not job.get("runner_name")
        }
        rerun, reason = decide(jobs, annotations, args.attempt)
        if not rerun:
            summarize(f"{label}: not re-run, {reason}")
            return 0
        try:
            api.rerun_failed_jobs(args.run_id)
        except release_api.ApiError as exc:
            if exc.status not in (403, 409):
                raise
            summarize(f"{label}: not re-run, GitHub refused it ({exc.detail})")
            return 0
        summarize(f"{label}: re-run, {reason}")
    except release_api.ApiError as exc:
        summarize(f"{label}: API error, {exc.detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
