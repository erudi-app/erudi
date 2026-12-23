"""The release's quality stages: the gate after a release run, each stage's
"Quality" block and the draft's annotation, and the promotion's checks (the
build legs of both release runs green, both stages written on the draft, no
stage running).

    python scripts/ci/release_quality.py gate --repo <owner/name> --release-run <id> --tag vX.Y.Z \\
        --workflow .github/workflows/release.yml|.github/workflows/release-cuda.yml
    python scripts/ci/release_quality.py render --stage n1|cudabundle|e2e-mac --statuses <dir> \\
        --tag vX.Y.Z --run-id <id> --run-attempt <n> [--commit <sha>] [--ledger-source <file>] \\
        [--run-url <url>] [--out <dir>]
    python scripts/ci/release_quality.py annotate --repo <owner/name> --tag vX.Y.Z \\
        --stage n1|cudabundle|e2e-mac --statuses <dir> --run-id <id> --run-attempt <n> \\
        [--commit <sha>] [--ledger-source <file>] [--run-url <url>]
    python scripts/ci/release_quality.py busy --repo <owner/name> --tag vX.Y.Z
    python scripts/ci/release_quality.py builds --repo <owner/name> --tag vX.Y.Z
    python scripts/ci/release_quality.py statuses --repo <owner/name> --tag vX.Y.Z

**The release runs.** A tag push runs two release workflows (`RELEASES`), each
publishing its installers to the one draft and each followed by its own
quality stage: `release.yml` (the macOS, Windows CPU and Linux CPU legs) by
`n1`, `release-cuda.yml` (the two CUDA legs, the slowest) by `cudabundle`. A
build leg is a job named `build (<variant>)`.

**gate** runs first in `release-quality.yml`, after a release run: it checks
the tag, names the stage that follows the release workflow that ran
(`--workflow`, the run's path, any `@<ref>` after it dropped; any other is a
usage error) and checks that at
least one build leg of the release run (`--release-run`, jobs named
`build ...`) succeeded, so a draft exists to test. It prints `tag=<tag>`,
`stage=<stage>` and `legs=<the stage's legs, JSON>` for `$GITHUB_OUTPUT`.
Exit 0, 1 when no build leg succeeded (or the jobs cannot be read), 2 on a
usage error.

**Judging a stage.** A stage's legs are `scripts/ci/n1_leg.py`'s `STAGES`.
Each leg's status (`n1-status-<leg>.json` in `--statuses`) is read the way
every reader takes one (`backend/tests/quality/session/status.py`,
`read_status`): a missing or unreadable status is GATE_RED. Then it is held to
what it judged, the binding the leg wrote beside it (`n1-binding-<leg>.json`,
`fetch_draft_backend.py extract --binding`): the leg, the tag, the installer's
name, this run (`--run-id`) at this attempt or an earlier one
(`--run-attempt`: re-running one failed leg keeps the other legs' statuses of
the earlier attempt, which judged the same installers), and, when annotating,
the sha256 of the installer the draft holds now (its digest). A status
without its binding, or bound to anything else, is stale: GATE_RED. A status
read in place of the leg's own (missing, unreadable, stale) is *substituted*.
The stage is PASS when every leg is PASS, INFRA when the legs that are not are
INFRA alone, GATE_RED otherwise (a restricted pass is never a pass).

**The macOS end-to-end job** (`e2e-mac`, `.github/workflows/e2e-mac.yml`,
run in the `n1` stage's run) is judged the same way, as a stage of one leg:
its status is `e2e-mac-status.json` (scripts/ci/e2e_mac.py), its binding
`e2e-mac-binding.json`, and what the binding must name is the tag, the commit
the job built its test app from (`--commit`, required: the tag's commit when
the annotation runs, so a tag moved since makes the status stale) and this
run at this attempt or an earlier one. Beside the status, the annotation
uploads `e2e-mac-binding.json`: the tag, that commit, this run and attempt,
so a reader of the draft tells a current status from a leftover one. The
promotion does not read them yet.

The block sits between two markers of its own stage
(`<!-- erudi-quality:<stage>:start -->` ... `:end -->`), so the two stages of a
release each rewrite their block and nothing else of the notes: one row per
leg (its status and first reason), the ledger applied, the run. Every cell is
escaped (`|`, `<`, `>`), so no reason can close the block or open another.

**render** prints the block, appends it to the job summary and writes each
leg's status as judged to `--out`. It never reaches the release API (the
rehearsal renders this way), so it holds the statuses to their binding without
the installer's digest. Exit 0 when the stage is PASS, 1 otherwise.

**annotate** writes on the release of the tag, a draft only. It finds the
release (`release_api.py`, exactly one) and refuses unless it is a draft. Each
write (each previous status asset deleted, each status uploaded, the notes
rewritten) comes right after a read of the release that finds it a draft;
once a read finds it published, nothing more is written. A release published
between that read and the write can still take that one write; the promotion
(`release-promote.yml`) narrows that window: it refuses while a quality stage
of the tag runs (`busy`), first and again, with `builds` and `statuses`, in
its last step before publishing.
Exit 0 when the annotation is written and no status was substituted, 1 when a
status was substituted (after writing the annotation, which says so), when it
is refused or fails, 2 on a usage error or the network.

**busy** exits 1 while a run of `release-quality.yml` for the tag has not
completed (its run name is `Release quality <tag>`, both stages' runs alike),
or when the runs cannot be read; 0 otherwise. The promotion runs it.

**builds** exits 0 when the latest tag-push run of each release workflow for
the tag holds every one of its build legs, each concluded `success`, and no
other; 1 otherwise (a run missing, a leg missing, red, still running, or in
the other workflow), or when the runs cannot be read. The promotion runs it.

**statuses** exits 0 when the release of the tag (exactly one) carries, for
both stages, every leg's `n1-status-<leg>.json` among its assets, each
uploaded after the latest run of the stage's release workflow last ended (its
`updated_at`), and the stage's block in its notes; 1 otherwise (the
`cudabundle` stage not yet written while the CUDA legs build, an annotation
that failed before it wrote, a status older than a build leg re-run since,
whose stage may not have started yet), or when the release cannot be read. It reads what is there, never what a
status says: the maintainer reads the blocks. The promotion runs it.

Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
STATUS_MODULE = REPO_ROOT / "backend" / "tests" / "quality" / "session" / "status.py"
TAG_RE = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?")
STAGE_WORKFLOW = "release-quality.yml"
# The release workflows of a tag, by the path a `workflow_run` names: the
# stage that follows each, and its build legs (`build (<variant>)` jobs).
RELEASES = {
    ".github/workflows/release.yml": {
        "stage": "n1",
        "builds": ("mac-arm", "win-cpu", "linux-cpu"),
    },
    ".github/workflows/release-cuda.yml": {
        "stage": "cudabundle",
        "builds": ("win-cuda", "linux-cuda"),
    },
}
RUN_TITLE = "Release quality "  # release-quality.yml's run-name, then the tag
DONE, RED, USAGE = 0, 1, 2


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


status_module = _load("n1_status", STATUS_MODULE)
n1_leg = _load("n1_leg", HERE / "n1_leg.py")
release_api = _load("release_api", HERE / "release_api.py")
fetch_tool = _load("fetch_draft_backend", HERE / "fetch_draft_backend.py")

# The N1 stages (their legs: n1_leg.STAGES), then the macOS end-to-end job,
# judged as a stage of one leg bound to the tag's commit.
E2E_STAGE = "e2e-mac"
STAGES = {**n1_leg.STAGES, E2E_STAGE: (E2E_STAGE,)}
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
MARKERS = {
    stage: (f"<!-- erudi-quality:{stage}:start -->", f"<!-- erudi-quality:{stage}:end -->")
    for stage in STAGES
}
TITLES = {
    "n1": "N1 on the frozen backend of each installer",
    "cudabundle": "N1 on the CUDA installers' frozen backend, without a GPU",
    E2E_STAGE: "the macOS end-to-end suite on a test build of the tag's commit",
}


def status_name(stage: str, leg: str) -> str:
    """The file (and the release asset) of a leg's status."""
    return f"{E2E_STAGE}-status.json" if stage == E2E_STAGE else f"n1-status-{leg}.json"


def binding_name(stage: str, leg: str) -> str:
    return f"{E2E_STAGE}-binding.json" if stage == E2E_STAGE else f"n1-binding-{leg}.json"


def _say(message: str) -> None:
    print(f"release_quality: {message}", file=sys.stderr)


def _api(repo: str):
    return release_api.from_environment(repo)


def valid_tag(tag: str) -> bool:
    # fullmatch: a tag followed by a newline, or a second line, is no tag.
    return bool(TAG_RE.fullmatch(tag or ""))


# ------------------------------------------------------------- statuses


def _raw(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def binding_problem(
    folder: Path,
    leg: str,
    tag: str,
    run_id: str,
    run_attempt: int,
    digests: dict | None,
    stage: str | None = None,
    commit: str | None = None,
) -> str | None:
    """Why the leg's status cannot vouch for this tag's installer (the e2e-mac
    job: this tag's commit) in this run, or None when it can."""
    e2e = stage == E2E_STAGE
    record = _raw(Path(folder) / binding_name(stage, leg))
    if not isinstance(record, dict) or record.get("schema") != 1:
        what = "which commit" if e2e else "which installer"
        return f"no readable binding ({what}, which run it judged)"
    if record.get("leg") != leg:
        return f"judged leg {record.get('leg')}, not {leg}"
    if record.get("tag") != tag:
        return f"judged the release {record.get('tag')}, not {tag}"
    if e2e:
        if record.get("commit") != commit:
            return (
                f"built from {str(record.get('commit'))[:12]}," f" the tag is at {str(commit)[:12]}"
            )
        return _run_problem(record, run_id, run_attempt)
    expected_asset = fetch_tool.asset_name(leg, tag)
    if record.get("asset") != expected_asset:
        return f"judged {record.get('asset')}, not {expected_asset}"
    problem = _run_problem(record, run_id, run_attempt)
    if problem:
        return problem
    if digests is not None:
        current = digests.get(expected_asset)
        if not current:
            return f"the draft holds no {expected_asset} with a sha256 digest"
        if record.get("sha256") != current:
            return (
                f"judged {expected_asset} {str(record.get('sha256'))[:12]},"
                f" the draft now holds {current[:12]}"
            )
    return None


def _run_problem(record: dict, run_id: str, run_attempt: int) -> str | None:
    """Why a binding was not written by this run at this attempt or an earlier one."""
    if str(record.get("run_id")) != str(run_id):
        return f"written by run {record.get('run_id')}, not this run {run_id}"
    try:
        attempt = int(record.get("run_attempt"))
    except (TypeError, ValueError):
        return "no run attempt"
    if attempt > int(run_attempt):
        return f"written by attempt {attempt}, after this attempt {run_attempt}"
    return None


def judge(
    stage: str,
    folder: Path,
    *,
    tag: str,
    run_id: str,
    run_attempt: int,
    digests: dict | None = None,
    commit: str | None = None,
) -> tuple[list[tuple[str, dict]], dict[str, str]]:
    """(leg, status) for each leg of the stage, and the legs whose status was
    substituted (missing, unreadable, stale) with why."""
    folder = Path(folder)
    statuses, substituted = [], {}
    for leg in STAGES[stage]:
        name = status_name(stage, leg)
        path = folder / name
        status = status_module.read_status(path, leg=leg)
        if status != _raw(path):
            substituted[leg] = (status.get("reasons") or ["unreadable"])[0]
        else:
            problem = binding_problem(
                folder, leg, tag, run_id, run_attempt, digests, stage=stage, commit=commit
            )
            if problem:
                substituted[leg] = problem
                status = status_module.read_status(folder / "absent", leg=leg)
                status["reasons"] = [f"{name} is stale: {problem}"]
        statuses.append((leg, status))
    return statuses, substituted


def stage_verdict(statuses) -> str:
    seen = {status.get("status") for _, status in statuses}
    if seen <= {status_module.PASS}:
        return status_module.PASS
    if seen <= {status_module.PASS, status_module.INFRA}:
        return status_module.INFRA
    return status_module.GATE_RED


# ---------------------------------------------------------------- block


def _cell(text) -> str:
    text = str(text).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    # No reason may close the block or open a marker of its own.
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _first_reason(status: dict) -> str:
    reasons = status.get("reasons") or []
    if reasons:
        return str(reasons[0])
    gates = status.get("gates_red") or []
    if gates:
        g = gates[0]
        return f"armed gate {g.get('model')} {g.get('scenario')}:{g.get('step')}:{g.get('check')}"
    infra = status.get("infra") or []
    if infra:
        return str(infra[0].get("detail"))
    return ""


def render(stage, statuses, tag=None, ledger=None, run_url=None) -> str:
    start, end = MARKERS[stage]
    verdict = stage_verdict(statuses)
    red = [leg for leg, s in statuses if s.get("status") != status_module.PASS]
    title = TITLES[stage] + (f" ({_cell(tag)})" if tag else "")
    lines = [start, f"### Quality: {title}", ""]
    if verdict == status_module.PASS:
        lines.append(f"**{verdict}**: every leg passed.")
    else:
        lines.append(f"**{verdict}**: {len(red)} of {len(statuses)} legs did not pass.")
    lines += ["", "| Leg | Status | First reason |", "|---|---|---|"]
    for leg, status in statuses:
        reason = _cell(_first_reason(status))[:300]
        lines.append(f"| `{_cell(leg)}` | {_cell(status.get('status'))} | {reason} |")
    lines.append("")
    if ledger:
        commit = _cell(str(ledger.get("commit") or "")[:12])
        lines.append(
            f"Calibration ledger: {_cell(ledger.get('source'))} @ {commit},"
            f" {_cell(ledger.get('armed', 0))} armed triplets."
        )
    if stage == E2E_STAGE:
        lines.append(f"The status is the asset `{status_name(stage, E2E_STAGE)}` of this release.")
    else:
        lines.append("Each leg's status is the asset `n1-status-<leg>.json` of this release.")
    if run_url:
        lines.append(f"Run: {_cell(run_url)}")
    lines.append(end)
    text = "\n".join(lines)
    # The notes are machine-read by the promotion: ASCII only.
    return text.encode("ascii", "replace").decode("ascii")


def splice(body: str | None, stage: str, block: str) -> str:
    """The notes with the stage's block replaced, or appended when absent."""
    start, end = MARKERS[stage]
    body = body or ""
    starts, ends = body.count(start), body.count(end)
    if starts == 0 and ends == 0:
        head = body.rstrip("\n")
        return f"{head}\n\n{block}\n" if head else f"{block}\n"
    if starts == 1 and ends == 1 and body.index(start) < body.index(end):
        before = body[: body.index(start)]
        after = body[body.index(end) + len(end) :]
        return f"{before}{block}{after}"
    raise ValueError(f"the notes hold {starts} start and {ends} end markers of the {stage} block")


def _status_bytes(status: dict) -> bytes:
    return (json.dumps(status, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


# ------------------------------------------------------------- annotate


class _Published(Exception):
    pass


def _digests(release: dict) -> dict[str, str]:
    out = {}
    for asset in release.get("assets") or []:
        algorithm, _, value = str(asset.get("digest") or "").partition(":")
        if algorithm == "sha256" and value:
            out[asset.get("name")] = value
    return out


def annotate(
    api,
    tag: str,
    stage: str,
    folder: Path,
    *,
    run_id: str,
    run_attempt: int,
    ledger: dict | None = None,
    run_url: str | None = None,
    commit: str | None = None,
) -> int:
    """Write the stage's statuses and block on the draft of `tag`, each write
    right after a read of the release that finds it a draft."""
    try:
        release = api.find(tag)
    except LookupError as exc:
        print(f"::error title=Quality annotation::{exc}: nothing annotated")
        return RED
    if release.get("draft") is not True:
        print(
            f"::error title=Quality annotation::the release {tag} is not a draft:"
            " a published release is never annotated"
        )
        return RED
    statuses, substituted = judge(
        stage,
        folder,
        tag=tag,
        run_id=run_id,
        run_attempt=run_attempt,
        digests=_digests(release),
        commit=commit,
    )
    block = render(stage, statuses, tag, ledger, run_url)
    _summary(block)

    def draft_now() -> dict:
        fresh = api.release(release["id"])
        if fresh.get("draft") is not True:
            raise _Published()
        return fresh

    uploads = [(status_name(stage, leg), status) for leg, status in statuses]
    if stage == E2E_STAGE:
        # What the status was held to, beside it: a reader of the draft tells
        # a current status from a leftover one by the commit and the run.
        uploads.append(
            (
                binding_name(stage, E2E_STAGE),
                {
                    "schema": 1,
                    "leg": E2E_STAGE,
                    "tag": tag,
                    "commit": commit,
                    "run_id": str(run_id),
                    "run_attempt": int(run_attempt),
                },
            )
        )
    try:
        for name, payload in uploads:
            for asset in release.get("assets") or []:
                if asset.get("name") == name:
                    draft_now()
                    api.delete_asset(asset["id"])
            draft_now()
            api.upload_asset(release, name, _status_bytes(payload), "application/json")
        fresh = draft_now()
        try:
            body = splice(fresh.get("body"), stage, block)
        except ValueError as exc:
            print(f"::error title=Quality annotation::{exc}: the notes are left as they are")
            return RED
        draft_now()
        api.update_body(release["id"], body)
    except _Published:
        print(
            f"::error title=Quality annotation::the release {tag} was published meanwhile:"
            " nothing more is written to it"
        )
        return RED
    print(f"Annotated the draft {tag}: the {stage} block and {len(statuses)} statuses.")
    if substituted:
        for leg, why in substituted.items():
            print(f"::error title=Quality annotation::{leg}: status substituted (GATE_RED): {why}")
        return RED
    return DONE


# ---------------------------------------------------------------- gate


def gate(api, run_id: int, tag: str, workflow: str) -> int:
    stage = RELEASES[workflow]["stage"]
    jobs = api.run_jobs(run_id)
    builds = [j for j in jobs if str(j.get("name", "")).startswith("build ")]
    green = [j for j in builds if j.get("conclusion") == "success"]
    if not green:
        print(
            f"::error title=Release quality::no build leg of the release run {run_id} succeeded"
            f" ({len(builds)} legs): {tag} has no draft to test"
        )
        return RED
    for job in builds:
        if job.get("conclusion") != "success":
            print(
                f"::warning title=Release quality::{job.get('name')}: {job.get('conclusion')};"
                " its installer is missing from the draft, and its legs are red"
            )
    print(f"tag={tag}")
    print(f"stage={stage}")
    print("legs=" + json.dumps(list(STAGES[stage]), separators=(",", ":")))
    return DONE


def busy(api, tag: str) -> int:
    title = f"{RUN_TITLE}{tag}"
    active = [r for r in api.active_runs(STAGE_WORKFLOW) if r.get("display_title") == title]
    if active:
        ids = ", ".join(str(r.get("id")) for r in active)
        print(
            f"::error title=Promotion::a quality stage of {tag} is still running (run {ids}):"
            " promote once it has annotated the draft"
        )
        return RED
    print(f"No quality stage of {tag} is running.")
    return DONE


def _leg_name(variant: str) -> str:
    return f"build ({variant})"


def builds(api, tag: str) -> int:
    total = sum(len(release["builds"]) for release in RELEASES.values())
    green, problems = 0, []
    for path, release in RELEASES.items():
        workflow = Path(path).name
        expected = [_leg_name(variant) for variant in release["builds"]]
        run = api.tag_run(workflow, tag)
        if not run:
            problems.append(f"no {workflow} run for {tag}: {', '.join(expected)} missing")
            continue
        jobs = {
            str(job.get("name")): job
            for job in api.run_jobs(run["id"])
            if str(job.get("name", "")).startswith("build ")
        }
        for name in expected:
            job = jobs.pop(name, None)
            if job is None:
                problems.append(f"{name}: not in the {workflow} run {run['id']}")
            elif job.get("conclusion") != "success":
                conclusion = job.get("conclusion") or job.get("status") or "not concluded"
                problems.append(f"{name} ({workflow} run {run['id']}): {conclusion}")
            else:
                green += 1
        for name in sorted(jobs):
            problems.append(f"{name}: not a leg of {workflow} (run {run['id']})")
    print(f"Release {tag}: {green}/{total} build legs green.")
    for problem in problems:
        print(f"::error title=Promotion::{problem}")
    if problems:
        print(
            f"::error title=Promotion::refusing to promote {tag}: every build leg of both"
            " release runs must be green. Re-run the failed leg(s), then dispatch again."
        )
        return RED
    return DONE


def _time(value) -> datetime | None:
    """An API timestamp (`2026-12-23T10:00:00Z`), or None when there is none to read."""
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def statuses(api, tag: str) -> int:
    try:
        release = api.find(tag)
    except LookupError as exc:
        print(f"::error title=Promotion::{exc}")
        return RED
    assets = {a.get("name"): a for a in release.get("assets") or []}
    body = release.get("body") or ""
    problems = []
    for path, build in RELEASES.items():
        stage, workflow = build["stage"], Path(path).name
        names = [f"n1-status-{leg}.json" for leg in STAGES[stage]]
        missing = [name for name in names if name not in assets]
        if missing:
            problems.append(f"stage {stage}: no {', '.join(missing)} on the release")
        start, end = MARKERS[stage]
        if start not in body or end not in body:
            problems.append(f"stage {stage}: no block in the release notes")
        # A status judged the installers its release run had published when
        # the stage ran. A build leg re-run since replaced them, and the stage
        # that follows the re-run may not have started yet: a status written
        # before the run last ended is stale.
        run = api.tag_run(workflow, tag)
        ended = _time((run or {}).get("updated_at"))
        if ended is None:
            problems.append(f"stage {stage}: no {workflow} run of {tag} to date its statuses by")
            continue
        for name in names:
            if name in missing:
                continue
            written = _time(assets[name].get("created_at"))
            if written is None or written <= ended:
                problems.append(
                    f"stage {stage}: {name} is older than the {workflow} run {run.get('id')}"
                    f" (written {assets[name].get('created_at')}, run ended {run.get('updated_at')})"
                )
    for problem in problems:
        print(f"::error title=Promotion::{problem}")
    if problems:
        print(
            f"::error title=Promotion::refusing to promote {tag}: both quality stages must"
            " have annotated the draft (release-quality.yml) after their release run last"
            " ended. Wait for the stage, or re-run its annotation, then dispatch again."
        )
        return RED
    print(
        f"Both quality stages of {tag} are on the release, after their builds: read their blocks."
    )
    return DONE


# ------------------------------------------------------------- commands


def _ledger(path: str | None) -> dict | None:
    if not path:
        return None
    data = _raw(Path(path))
    return data if isinstance(data, dict) else None


def _summary(text: str) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n\n")


def _check_tag(tag: str) -> bool:
    if valid_tag(tag):
        return True
    _say(f"{tag!r} is not a release tag (vX.Y.Z)")
    return False


def _check_commit(args) -> bool:
    """The e2e-mac stage is judged against the tag's commit, a full sha."""
    if args.stage != E2E_STAGE or COMMIT_RE.fullmatch(args.commit or ""):
        return True
    _say(f"--stage {E2E_STAGE} needs --commit, the tag's commit (a full sha)")
    return False


def cmd_render(args) -> int:
    if not _check_tag(args.tag) or not _check_commit(args):
        return USAGE
    statuses, substituted = judge(
        args.stage,
        Path(args.statuses),
        tag=args.tag,
        run_id=args.run_id,
        run_attempt=args.run_attempt,
        commit=args.commit,
    )
    block = render(args.stage, statuses, args.tag, _ledger(args.ledger_source), args.run_url)
    print(block)
    _summary(block)
    for leg, why in substituted.items():
        print(f"::error title=Quality ({args.stage})::{leg}: status substituted (GATE_RED): {why}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for leg, status in statuses:
            (out / status_name(args.stage, leg)).write_bytes(_status_bytes(status))
    return DONE if stage_verdict(statuses) == status_module.PASS else RED


def cmd_annotate(args) -> int:
    if not _check_tag(args.tag) or not _check_commit(args):
        return USAGE
    try:
        return annotate(
            _api(args.repo),
            args.tag,
            args.stage,
            Path(args.statuses),
            run_id=args.run_id,
            run_attempt=args.run_attempt,
            ledger=_ledger(args.ledger_source),
            run_url=args.run_url,
            commit=args.commit,
        )
    except release_api.ApiError as exc:
        print(f"::error title=Quality annotation::{exc.detail}")
        return USAGE if exc.infra else RED


def cmd_gate(args) -> int:
    if not _check_tag(args.tag):
        return USAGE
    # The Actions API may name the run's workflow with the ref it ran at
    # (`<path>@<ref>`): the path alone names the workflow.
    workflow = args.workflow.split("@", 1)[0]
    if workflow not in RELEASES:
        _say(f"{args.workflow!r} is not a release workflow ({', '.join(RELEASES)})")
        return USAGE
    try:
        return gate(_api(args.repo), args.release_run, args.tag, workflow)
    except release_api.ApiError as exc:
        print(f"::error title=Release quality::the release run's jobs: {exc.detail}")
        return RED


def cmd_busy(args) -> int:
    if not _check_tag(args.tag):
        return USAGE
    try:
        return busy(_api(args.repo), args.tag)
    except release_api.ApiError as exc:
        # Fail closed: a promotion that cannot tell waits.
        print(f"::error title=Promotion::the quality stages' runs cannot be read: {exc.detail}")
        return RED


def cmd_builds(args) -> int:
    if not _check_tag(args.tag):
        return USAGE
    try:
        return builds(_api(args.repo), args.tag)
    except release_api.ApiError as exc:
        # Fail closed: a promotion that cannot read the builds does not publish.
        print(f"::error title=Promotion::the release runs cannot be read: {exc.detail}")
        return RED


def cmd_statuses(args) -> int:
    if not _check_tag(args.tag):
        return USAGE
    try:
        return statuses(_api(args.repo), args.tag)
    except release_api.ApiError as exc:
        # Fail closed, as the other checks of the promotion.
        print(f"::error title=Promotion::the release cannot be read: {exc.detail}")
        return RED


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="release_quality.py")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("render", cmd_render), ("annotate", cmd_annotate)):
        command = commands.add_parser(name)
        command.add_argument("--stage", required=True, choices=sorted(STAGES))
        command.add_argument("--statuses", required=True)
        command.add_argument("--tag", required=True)
        command.add_argument("--run-id", required=True)
        command.add_argument("--run-attempt", required=True, type=int)
        command.add_argument("--commit", help=f"the tag's commit (--stage {E2E_STAGE})")
        command.add_argument("--ledger-source")
        command.add_argument("--run-url")
        if name == "render":
            command.add_argument("--out")
        else:
            command.add_argument("--repo", required=True)
        command.set_defaults(handler=handler)

    gate_ = commands.add_parser("gate", help="whether a release run left a draft to test")
    gate_.add_argument("--repo", required=True)
    gate_.add_argument("--release-run", required=True, type=int)
    gate_.add_argument("--tag", required=True)
    gate_.add_argument("--workflow", required=True, help="the release run's workflow path")
    gate_.set_defaults(handler=cmd_gate)

    busy_ = commands.add_parser("busy", help="whether a quality stage of the tag still runs")
    busy_.add_argument("--repo", required=True)
    busy_.add_argument("--tag", required=True)
    busy_.set_defaults(handler=cmd_busy)

    builds_ = commands.add_parser("builds", help="whether every build leg of the tag is green")
    builds_.add_argument("--repo", required=True)
    builds_.add_argument("--tag", required=True)
    builds_.set_defaults(handler=cmd_builds)

    statuses_ = commands.add_parser("statuses", help="whether both stages are on the draft")
    statuses_.add_argument("--repo", required=True)
    statuses_.add_argument("--tag", required=True)
    statuses_.set_defaults(handler=cmd_statuses)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse's usage error
        return USAGE if exc.code else DONE
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
