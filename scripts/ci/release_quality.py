"""The release's quality stages: the gate after a release run, each stage's
"Quality" block and the draft's annotation, and the promotion's checks (the
build legs of both release runs green, every quality status on the draft
current and passing, every capability of the release active, no stage
running).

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
    python scripts/ci/release_quality.py statuses --repo <owner/name> --tag vX.Y.Z --commit <sha> \\
        --manifest <groups.json> --coverage <coverage.json> [--waive-infra <leg>=<issue>;...] \\
        [--waive-drift <model>=<reason>;...] [--waive-capability <capability>=<reason>;...]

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
so a reader of the draft tells a current status from a leftover one: the
promotion reads both (`statuses`).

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

**statuses** exits 0 when every quality status on the release of the tag
(exactly one) lets it go; 1 otherwise, every refusal named at once (a dry run
of the promotion shows the whole verdict), or when the release cannot be read:

- each leg of both stages: its `n1-status-<leg>.json` among the release's
  assets, uploaded after the latest run of the stage's release workflow last
  ended (its `updated_at`: a build leg re-run since makes it stale, and the
  stage that follows the re-run may not have started yet), the stage's block
  in its notes, and the status, downloaded and read through `read_status`
  (missing or unreadable: GATE_RED), PASS;
- the macOS end-to-end job, when the tag's own tree says its suite runs on
  macOS (`--manifest`, the tag's `frontend/e2e/groups.json`, absent when it has
  none; `e2e_mac.py`'s `readiness`, never what the draft holds): its status,
  its binding and its block all there, the status uploaded after the latest
  `release.yml` run of the tag ended, the binding naming the tag and the
  commit the tag names now (`--commit`), and the status PASS;
- every capability of the tag's release in its tree's `coverage.json`
  (`--coverage`, absent when it has none; `release` the tag's core version,
  `v1.5.0-rc.1` cutting `1.5.0`) `active`.

A tag of 1.5.0 or later (its core version; the release that brought both
files) is refused when its tree lacks `groups.json` or `coverage.json`, or when
its `groups.json` names no `platforms`; an older tag without them runs no
macOS suite and declares no capability. A file present is always read.

A PASS that carries a reason, an armed gate red or an infra cause, and an
INFRA that carries a reason, an armed gate red or no infra cause, contradict
what status.py writes: GATE_RED. PASS_RESTRICTED (a status over part of the
leg's matrix) is never a pass. INFRA passes only with a `--waive-infra` naming
the leg and the issue that tracks it (`#<n>` or this repository's issue URL);
an upstream drift (an `alerts` entry with `check: "D1b"`) only with a
`--waive-drift` naming that model and a reason, which covers its D1b reason,
the reasons naming its matrix pairs no run covered and its armed gates that
did not run, and nothing else (a red the drift cascaded into another model's
scenarios stays red); a capability that is not `active` only with a
`--waive-capability` naming it and a reason. Each waiver is `<name>=<value>`,
entries separated by `;` and by nothing else. A malformed waiver, a name that
is no leg, no model of the N1 matrix (`backend/tests/quality/models.json`,
read only for a drift waiver) or no capability, a name given twice, a
`waive_infra` on a leg that is GATE_RED (a missing or stale status included),
and a waiver that matches nothing are refusals: a stale waiver never passes
silently. Every `::error` line escapes `%`, CR and LF, so no text of a status
or the draft writes a workflow command. The verdict goes to the job summary.
The promotion runs it.

Standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import tempfile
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
e2e_mac = _load("e2e_mac", HERE / "e2e_mac.py")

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


def _escape(text) -> str:
    """Text for a workflow command (`::error ...::<text>`): `%`, CR and LF
    escaped, so text read from a status or the draft never ends the line and
    starts a command of its own."""
    return str(text).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _command(kind: str, title: str, message) -> None:
    print(f"::{kind} title={title}::{_escape(message)}")


def _plain(text) -> str:
    """A plain log line: no line break of its own, so none of its text starts a
    line (a workflow command) by itself."""
    return str(text).replace("\r", " ").replace("\n", " ")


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
        _command("error", "Quality annotation", f"{exc}: nothing annotated")
        return RED
    if release.get("draft") is not True:
        _command(
            "error",
            "Quality annotation",
            f"the release {tag} is not a draft:" " a published release is never annotated",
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
            _command("error", "Quality annotation", f"{exc}: the notes are left as they are")
            return RED
        draft_now()
        api.update_body(release["id"], body, tag)
    except _Published:
        _command(
            "error",
            "Quality annotation",
            f"the release {tag} was published meanwhile:" " nothing more is written to it",
        )
        return RED
    print(f"Annotated the draft {tag}: the {stage} block and {len(statuses)} statuses.")
    if substituted:
        for leg, why in substituted.items():
            _command("error", "Quality annotation", f"{leg}: status substituted (GATE_RED): {why}")
        return RED
    return DONE


# ---------------------------------------------------------------- gate


def gate(api, run_id: int, tag: str, workflow: str) -> int:
    stage = RELEASES[workflow]["stage"]
    jobs = api.run_jobs(run_id)
    builds = [j for j in jobs if str(j.get("name", "")).startswith("build ")]
    green = [j for j in builds if j.get("conclusion") == "success"]
    if not green:
        _command(
            "error",
            "Release quality",
            f"no build leg of the release run {run_id} succeeded"
            f" ({len(builds)} legs): {tag} has no draft to test",
        )
        return RED
    for job in builds:
        if job.get("conclusion") != "success":
            _command(
                "warning",
                "Release quality",
                f"{job.get('name')}: {job.get('conclusion')};"
                " its installer is missing from the draft, and its legs are red",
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
        _command(
            "error",
            "Promotion",
            f"a quality stage of {tag} is still running (run {ids}):"
            " promote once it has annotated the draft",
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
        _command("error", "Promotion", f"{problem}")
    if problems:
        _command(
            "error",
            "Promotion",
            f"refusing to promote {tag}: every build leg of both"
            " release runs must be green. Re-run the failed leg(s), then dispatch again.",
        )
        return RED
    return DONE


# ------------------------------------------------------------ promotion


def _time(value) -> datetime | None:
    """An API timestamp (`2026-12-23T10:00:00Z`), or None when there is none to read."""
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


MODELS_FILE = REPO_ROOT / "backend" / "tests" / "quality" / "models.json"
CORE_VERSION_RE = re.compile(r"v([0-9]+\.[0-9]+\.[0-9]+)")
# The release that brought the two files of a tag's tree the promotion reads
# (frontend/e2e/groups.json's `platforms`, backend/tests/quality/coverage.json):
# a tag of it or later without them is refused, an older one runs no macOS
# suite and declares no capability. A file present is read, whatever the tag.
TREE_FILES_SINCE = (1, 5, 0)
# Every leg whose status the promotion reads, the macOS end-to-end job's included.
PROMOTED_LEGS = (*(leg for stage in n1_leg.STAGES.values() for leg in stage), E2E_STAGE)
DRIFT_CHECK = "D1b"  # an upstream drift, under a status's `alerts` (status.py)
ACTIVE = "active"  # a capability's state in coverage.json once delivered


class Waivers:
    """What the maintainer waived at the promotion (release-promote.yml's
    inputs), each entry `<name>=<value>`, entries separated by `;`:
    `infra` a leg to the issue that tracks its infrastructure failure,
    `drift` a model to the reason its upstream drift may ship, `capability` a
    capability to the reason the release may go without it. `used` collects
    what a check consumed: a waiver nothing consumed is refused."""

    def __init__(self, repo: str, infra: str, drift: str, capability: str, problems: list):
        issue = re.compile(
            rf"#[1-9][0-9]*|https://github\.com/{re.escape(repo)}/issues/[1-9][0-9]*",
            re.IGNORECASE,
        )
        self.infra = {}
        for leg, ref in _entries("waive_infra", "<leg>=<issue>", infra, problems).items():
            if leg not in PROMOTED_LEGS:
                problems.append(f"waive_infra: {leg} is no leg ({', '.join(PROMOTED_LEGS)})")
            elif not issue.fullmatch(ref):
                problems.append(
                    f"waive_infra: {leg}={ref}: {ref} is not an issue of {repo}"
                    f" (#<n> or https://github.com/{repo}/issues/<n>)"
                )
            else:
                self.infra[leg] = ref
        drifts = _entries("waive_drift", "<model>=<reason>", drift, problems)
        # The matrix is read for a drift waiver only: nothing else needs it.
        models = _matrix_models(problems) if drifts else set()
        self.drift = {}
        for model, reason in drifts.items():
            if models is not None and model not in models:
                problems.append(
                    f"waive_drift: {model} is no model of the N1 matrix"
                    " (backend/tests/quality/models.json)"
                )
            else:
                self.drift[model] = reason
        self.capability = _entries(
            "waive_capability", "<capability>=<reason>", capability, problems
        )
        self.used: set[tuple[str, str]] = set()


def _entries(kind: str, shape: str, text: str | None, problems: list) -> dict[str, str]:
    entries: dict[str, str] = {}
    for raw in (text or "").split(";"):
        entry = raw.strip()
        if not entry:
            continue
        name, sep, value = entry.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name or not value:
            problems.append(f"{kind}: {entry!r} is not {shape}")
        elif name in entries:
            problems.append(f"{kind}: {name} is named twice")
        else:
            entries[name] = value
    return entries


def _matrix_models(problems: list) -> set[str] | None:
    data = _raw(MODELS_FILE)
    try:
        return {str(model["key"]) for model in data["models"]}
    except (TypeError, KeyError):
        problems.append(f"{MODELS_FILE.name} cannot be read: no drift waiver can be checked")
        return None


def _listed(status: dict, key: str) -> list:
    """A list field of a status; anything else reads as a list of itself, so a
    malformed field is still named, never iterated character by character."""
    value = status.get(key)
    return value if isinstance(value, list) else [] if value in (None, "") else [value]


def _drifted(status: dict) -> list[str]:
    """The models an upstream drift (D1b) kept out of the leg's session."""
    return sorted(
        {
            str(alert.get("model"))
            for alert in _listed(status, "alerts")
            if isinstance(alert, dict) and alert.get("check") == DRIFT_CHECK
        }
    )


def _red_beyond(status: dict, drifted: list[str]) -> list[str]:
    """What makes the status red besides the drift of `drifted`: a drifted
    model was kept out, so its D1b reason, its matrix pairs that no run
    covered and its armed gates that did not run are the drift's (status.py
    writes them so); anything else is red on its own."""
    caused = {f"D1b upstream drift: refresh the pin for {model}" for model in drifted}
    uncovered = tuple(f"no run of the model {model} under the profile " for model in drifted)
    red = [
        str(reason)
        for reason in _listed(status, "reasons")
        if str(reason) not in caused and not str(reason).startswith(uncovered)
    ]
    for gate in _listed(status, "gates_red"):
        if not isinstance(gate, dict):
            red.append(str(gate))
        elif gate.get("model") not in drifted or gate.get("why") != "did not run":
            red.append(
                f"armed gate {gate.get('model')} {gate.get('scenario')}:{gate.get('step')}"
                f":{gate.get('check')} ({gate.get('why')})"
            )
    return red


def _contradiction(status: dict, value) -> str | None:
    """Why a PASS or INFRA status says otherwise than its own value, or None.
    status.py writes PASS with nothing red and no infra cause, and INFRA with
    infra causes and nothing red (n1_leg.py's INFRA likewise); a status that
    carries more is read as GATE_RED."""
    if value not in (status_module.PASS, status_module.INFRA):
        return None
    reasons, gates = _listed(status, "reasons"), _listed(status, "gates_red")
    causes = [c for c in _listed(status, "infra") if isinstance(c, dict)]
    if reasons:
        return f"a reason: {reasons[0]}"
    if gates:
        return f"{len(gates)} armed gates red"
    if value == status_module.PASS and _listed(status, "infra"):
        return "infra causes"
    if value == status_module.INFRA and not causes:
        return "no infra cause"
    return None


def judge_for_promotion(leg: str, status: dict, waivers: Waivers, problems: list, lines: list):
    """Whether the leg's status (read through `read_status`) lets the release
    go: PASS; GATE_RED for an upstream drift alone, each drifted model waived
    (`waive_drift`); INFRA with the leg's `waive_infra`. PASS_RESTRICTED never
    does (a status over part of the matrix: no reader takes it for a pass)."""
    value = status.get("status")
    ref = waivers.infra.get(leg)
    if ref is not None:
        waivers.used.add(("infra", leg))
    matrix = status.get("matrix")
    restricted = isinstance(matrix, dict) and matrix.get("restricted") is True
    drifted = _drifted(status)
    unwaived = [model for model in drifted if model not in waivers.drift]
    waivers.used.update(("drift", model) for model in drifted if model in waivers.drift)
    for model in unwaived:
        problems.append(
            f"{leg}: upstream drift ({DRIFT_CHECK}) on {model}: promoting over it needs"
            f" waive_drift naming {model} and a reason"
        )
    if value == status_module.PASS_RESTRICTED or restricted:
        problems.append(
            f"{leg}: {value} over a restricted matrix (part of the leg's models): never a pass"
        )
        value = status_module.GATE_RED
    elif contradiction := _contradiction(status, value):
        problems.append(f"{leg}: {value} that contradicts itself ({contradiction}): GATE_RED")
        value = status_module.GATE_RED
    elif value == status_module.GATE_RED:
        red = _red_beyond(status, drifted)
        if red or not drifted:
            problems.append(f"{leg}: GATE_RED: {red[0] if red else 'no reason given'}")
        elif not unwaived:
            # Red for the waived drift alone: the rest of the status decides.
            value = status_module.INFRA if status.get("infra") else status_module.PASS
    waived = "".join(
        f"; drift on {m} waived: {waivers.drift[m]}" for m in drifted if m not in unwaived
    )
    if value == status_module.GATE_RED:
        if ref is not None:
            problems.append(
                f"waive_infra names {leg}, whose status is GATE_RED: only an INFRA status is waived"
            )
    elif value == status_module.INFRA:
        infra = [c for c in _listed(status, "infra") if isinstance(c, dict)]
        detail = _first_reason({"infra": infra}) or "infrastructure"
        if ref is None:
            problems.append(
                f"{leg}: INFRA ({detail}): promoting over it needs waive_infra naming {leg}"
                f" and the issue that tracks it ({leg}=#<n>)"
            )
        else:
            lines.append(f"{leg}: INFRA ({detail}), waived ({ref}){waived}")
    elif value == status_module.PASS:
        if ref is not None:
            problems.append(
                f"waive_infra names {leg}, whose status is PASS: a waiver that matches nothing"
            )
        else:
            lines.append(f"{leg}: PASS{waived}")


def _unjudged(leg: str, waivers: Waivers, problems: list) -> None:
    """A leg whose status is missing or stale: GATE_RED, never waived."""
    if leg in waivers.infra:
        waivers.used.add(("infra", leg))
        problems.append(
            f"waive_infra names {leg}, whose status is missing or stale: GATE_RED,"
            " only an INFRA status is waived"
        )


def _download_json(api, asset: dict, folder: Path) -> Path:
    path = folder / str(asset.get("name"))
    api.download_asset(asset["id"], path)
    return path


def _written_after(asset: dict, run: dict, workflow: str) -> str | None:
    """Why an asset does not postdate the run (a stale one), or None."""
    written, ended = _time(asset.get("created_at")), _time(run.get("updated_at"))
    if ended is None:
        return f"no {workflow} run to date {asset.get('name')} by"
    if written is None or written <= ended:
        return (
            f"{asset.get('name')} is older than the {workflow} run {run.get('id')}"
            f" (written {asset.get('created_at')}, run ended {run.get('updated_at')})"
        )
    return None


def _e2e_binding_problem(path: Path, tag: str, commit: str) -> str | None:
    record = _raw(path)
    name = binding_name(E2E_STAGE, E2E_STAGE)
    if not isinstance(record, dict) or record.get("schema") != 1:
        return f"{name} cannot be read"
    if record.get("leg") != E2E_STAGE:
        return f"{name} names the leg {record.get('leg')}, not {E2E_STAGE}"
    if record.get("tag") != tag:
        return f"{name}: judged the release {record.get('tag')}, not {tag}"
    if record.get("commit") != commit:
        return (
            f"{name}: built from {str(record.get('commit'))[:12]}," f" the tag is at {commit[:12]}"
        )
    return None


def _core(tag: str) -> tuple[int, int, int]:
    """The tag's core version: `v1.5.0-rc.1` is (1, 5, 0)."""
    return tuple(int(part) for part in CORE_VERSION_RE.match(tag).group(1).split("."))


def _capabilities(path: Path, tag: str, waivers: Waivers, problems: list, lines: list) -> None:
    """Every capability the tag's release declares (coverage.json of its tree,
    `release` its core version) must be `active`, unless waived."""
    version = CORE_VERSION_RE.match(tag).group(1)
    if not path.is_file() and _core(tag) >= TREE_FILES_SINCE:
        problems.append(
            f"the tree of {tag} has no backend/tests/quality/coverage.json: from 1.5.0 on,"
            " a release declares its capabilities there"
        )
        return
    if not path.is_file():
        declared = {}
        lines.append(f"{tag} declares no capability (no coverage.json in its tree).")
    else:
        data = _raw(path)
        declared = data.get("capabilities") if isinstance(data, dict) else None
        if not isinstance(declared, dict) or not all(
            isinstance(entry, dict) for entry in declared.values()
        ):
            problems.append(f"the coverage.json of {tag} cannot be read: its capabilities unknown")
            return
    for name, reason in waivers.capability.items():
        entry = declared.get(name)
        if entry is None:
            problems.append(
                f"waive_capability: {name} is no capability of the coverage.json of {tag}"
            )
        elif entry.get("release") != version or entry.get("status") == ACTIVE:
            problems.append(
                f"waive_capability names {name} ({entry.get('status')}, release"
                f" {entry.get('release')}), which is not a {version} capability left to"
                " activate: a waiver that matches nothing"
            )
    for name, entry in sorted(declared.items()):
        if entry.get("release") != version or entry.get("status") == ACTIVE:
            continue
        if name in waivers.capability:
            lines.append(
                f"capability {name}: {entry.get('status')}, waived: {waivers.capability[name]}"
            )
        else:
            problems.append(
                f"capability {name} of {version} is {entry.get('status')}, not {ACTIVE}:"
                f" promoting without it needs waive_capability naming {name} and a reason"
            )
    active = [
        n for n, e in declared.items() if e.get("release") == version and e.get("status") == ACTIVE
    ]
    lines.append(f"{len(active)} capabilities of {version} are {ACTIVE}.")


def statuses(
    api,
    tag: str,
    *,
    repo: str,
    commit: str,
    manifest: Path,
    coverage: Path,
    waive_infra: str = "",
    waive_drift: str = "",
    waive_capability: str = "",
) -> int:
    problems: list[str] = []
    lines: list[str] = []
    waivers = Waivers(repo, waive_infra, waive_drift, waive_capability, problems)
    try:
        release = api.find(tag)
    except LookupError as exc:
        problems.append(str(exc))
        release = None
    if release is not None:
        with tempfile.TemporaryDirectory() as folder:
            _read_the_draft(
                api, tag, commit, Path(manifest), release, Path(folder), waivers, problems, lines
            )
    _capabilities(Path(coverage), tag, waivers, problems, lines)
    for kind, table in (("infra", waivers.infra), ("drift", waivers.drift)):
        for name in table:
            if (kind, name) not in waivers.used:
                what = "needs" if kind == "infra" else f"reports drifted ({DRIFT_CHECK})"
                problems.append(
                    f"waive_{kind} names {name}, which no status of {tag} {what}:"
                    " a waiver that matches nothing"
                )
    for line in lines:
        print(_plain(line))
    for problem in problems:
        _command("error", "Promotion", f"{problem}")
    _summary(
        f"### Promotion checks of {_cell(tag)}\n\n"
        + "\n".join(f"- {_cell(line)}" for line in lines)
        + "".join(f"\n- **refused**: {_cell(problem)}" for problem in problems)
        + f"\n\n**Verdict**: {_cell(tag)}"
        + (" refuses the promotion." if problems else " lets the release go.")
    )
    if problems:
        _command(
            "error",
            "Promotion",
            f"refusing to promote {tag}: every quality status on the"
            " draft must be current and PASS (INFRA and an upstream drift only with their"
            " waiver), and every capability of its release active (or waived).",
        )
        return RED
    print(f"Every quality status of {tag} on the draft lets it go.")
    return DONE


def _read_the_draft(api, tag, commit, manifest, release, folder, waivers, problems, lines):
    assets = {a.get("name"): a for a in release.get("assets") or []}
    body = release.get("body") or ""
    runs = {}
    for path, build in RELEASES.items():
        stage, workflow = build["stage"], Path(path).name
        start, end = MARKERS[stage]
        if start not in body or end not in body:
            problems.append(f"stage {stage}: no block in the release notes")
        # A status judged the installers its release run had published when
        # the stage ran. A build leg re-run since replaced them, and the stage
        # that follows the re-run may not have started yet: a status written
        # before the run last ended is stale.
        run = api.tag_run(workflow, tag)
        if _time((run or {}).get("updated_at")) is None:
            problems.append(f"stage {stage}: no {workflow} run of {tag} to date its statuses by")
            run = None
        runs[workflow] = run
        for leg in STAGES[stage]:
            name = status_name(stage, leg)
            if name not in assets:
                problems.append(f"stage {stage}: no {name} on the release")
            elif run is not None and (stale := _written_after(assets[name], run, workflow)):
                problems.append(f"stage {stage}: {stale}")
            elif run is not None:
                status = status_module.read_status(
                    _download_json(api, assets[name], folder), leg=leg
                )
                judge_for_promotion(leg, status, waivers, problems, lines)
                continue
            _unjudged(leg, waivers, problems)
    _read_e2e(api, tag, commit, manifest, assets, body, runs, folder, waivers, problems, lines)


def _read_e2e(api, tag, commit, manifest, assets, body, runs, folder, waivers, problems, lines):
    """The macOS end-to-end job's status, when the tag's own tree says its
    suite runs on macOS (`e2e_mac.py ready`), never what the draft holds."""
    if _core(tag) >= TREE_FILES_SINCE:
        data = _raw(manifest) if manifest.is_file() else None
        why = None
        if not manifest.is_file():
            why = "has no frontend/e2e/groups.json"
        elif isinstance(data, dict) and "platforms" not in data:
            why = "has a frontend/e2e/groups.json that names no platforms"
        if why:
            problems.append(
                f"{E2E_STAGE}: the tree of {tag} {why}: from 1.5.0 on, a release names there"
                " the platforms its end-to-end suite runs on"
            )
            _unjudged(E2E_STAGE, waivers, problems)
            return
    try:
        needed, line = e2e_mac.readiness(manifest, tag)
    except ValueError as exc:
        problems.append(f"{E2E_STAGE}: {exc}")
        _unjudged(E2E_STAGE, waivers, problems)
        return
    lines.append(line)
    if not needed:
        return
    workflow = Path(next(p for p, b in RELEASES.items() if b["stage"] == "n1")).name
    status_file, binding_file = (
        status_name(E2E_STAGE, E2E_STAGE),
        binding_name(E2E_STAGE, E2E_STAGE),
    )
    found = True
    for name in (status_file, binding_file):
        if name not in assets:
            problems.append(
                f"{E2E_STAGE}: no {name} on the release (the tag's suite runs on macOS)"
            )
            found = False
    start, end = MARKERS[E2E_STAGE]
    if start not in body or end not in body:
        problems.append(f"{E2E_STAGE}: no block in the release notes")
    run = runs.get(workflow)
    if found and run is not None:
        stale = _written_after(assets[status_file], run, workflow)
        bound = _e2e_binding_problem(_download_json(api, assets[binding_file], folder), tag, commit)
        for problem in (stale, bound):
            if problem:
                problems.append(f"{E2E_STAGE}: {problem}")
        if not stale and not bound:
            status = status_module.read_status(
                _download_json(api, assets[status_file], folder), leg=E2E_STAGE
            )
            judge_for_promotion(E2E_STAGE, status, waivers, problems, lines)
            return
    _unjudged(E2E_STAGE, waivers, problems)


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
        _command("error", f"Quality ({args.stage})", f"{leg}: status substituted (GATE_RED): {why}")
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
        _command("error", "Quality annotation", f"{exc.detail}")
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
        _command("error", "Release quality", f"the release run's jobs: {exc.detail}")
        return RED


def cmd_busy(args) -> int:
    if not _check_tag(args.tag):
        return USAGE
    try:
        return busy(_api(args.repo), args.tag)
    except release_api.ApiError as exc:
        # Fail closed: a promotion that cannot tell waits.
        _command("error", "Promotion", f"the quality stages' runs cannot be read: {exc.detail}")
        return RED


def cmd_builds(args) -> int:
    if not _check_tag(args.tag):
        return USAGE
    try:
        return builds(_api(args.repo), args.tag)
    except release_api.ApiError as exc:
        # Fail closed: a promotion that cannot read the builds does not publish.
        _command("error", "Promotion", f"the release runs cannot be read: {exc.detail}")
        return RED


def cmd_statuses(args) -> int:
    if not _check_tag(args.tag):
        return USAGE
    if not COMMIT_RE.fullmatch(args.commit or ""):
        _say("--commit must be the commit the tag names (a full sha)")
        return USAGE
    try:
        return statuses(
            _api(args.repo),
            args.tag,
            repo=args.repo,
            commit=args.commit,
            manifest=Path(args.manifest),
            coverage=Path(args.coverage),
            waive_infra=args.waive_infra,
            waive_drift=args.waive_drift,
            waive_capability=args.waive_capability,
        )
    except release_api.ApiError as exc:
        # Fail closed, as the other checks of the promotion.
        _command("error", "Promotion", f"the release cannot be read: {exc.detail}")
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

    statuses_ = commands.add_parser(
        "statuses", help="whether every quality status on the draft lets the release go"
    )
    statuses_.add_argument("--repo", required=True)
    statuses_.add_argument("--tag", required=True)
    statuses_.add_argument("--commit", required=True, help="the commit the tag names now")
    statuses_.add_argument(
        "--manifest", required=True, help="the tag's frontend/e2e/groups.json (may be absent)"
    )
    statuses_.add_argument(
        "--coverage",
        required=True,
        help="the tag's backend/tests/quality/coverage.json (may be absent)",
    )
    statuses_.add_argument("--waive-infra", default="", help="<leg>=<issue>; ...")
    statuses_.add_argument("--waive-drift", default="", help="<model>=<reason>; ...")
    statuses_.add_argument("--waive-capability", default="", help="<capability>=<reason>; ...")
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
