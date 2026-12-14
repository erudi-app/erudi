"""A release stage's verdict: its "Quality" block, and the draft's annotation.

    python scripts/ci/release_quality.py render --stage n1|cudabundle --statuses <dir> \\
        [--tag vX.Y.Z] [--ledger-source <ledger-source.json>] [--run-url <url>] [--out <dir>]
    python scripts/ci/release_quality.py annotate --repo <owner/name> --tag vX.Y.Z \\
        --stage n1|cudabundle --statuses <dir> [--ledger-source <file>] [--run-url <url>]

A stage's legs are `scripts/ci/n1_leg.py`'s `STAGES`. Each leg's status
(`n1-status-<leg>.json` in `--statuses`) is read the way every reader takes
one (`backend/tests/quality/session/status.py`, `read_status`): a missing or
unreadable status is GATE_RED, never dispensable. The stage is PASS when
every leg is PASS, INFRA when the legs that are not are INFRA alone, GATE_RED
otherwise (a restricted pass is never a pass).

The block sits between two markers of its own stage
(`<!-- erudi-quality:<stage>:start -->` ... `:end -->`), so the two stages of
a release each rewrite their block and nothing else of the notes: one row per
leg (its status and first reason), the ledger applied, the run.

**render** prints the block, appends it to the job summary and writes each
leg's status as read (a missing one as the GATE_RED it stands for) to
`--out`. It never reaches the release API: the rehearsal renders this way.
Exit 0 when the stage is PASS, 1 otherwise.

**annotate** writes on the release of the tag, a draft only: it finds the
release (`release_api.py`, exactly one), refuses unless it is a draft
(`draft` is true) before any write, replaces each leg's `n1-status-<leg>.json`
among the release's assets (a missing status goes up as its GATE_RED), then
reads the release again, refuses unless it is still a draft, and rewrites the
stage's block in its notes. A published release is never written to. Exit 0
when the annotation is written (whatever the stage's verdict: the stage's
legs fail their own jobs), 1 when it is refused or fails, 2 on a usage error
or the network.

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
REPO_ROOT = HERE.parents[1]
STATUS_MODULE = REPO_ROOT / "backend" / "tests" / "quality" / "session" / "status.py"
TAG_RE = re.compile(r"^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$")
DONE, RED, USAGE = 0, 1, 2


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


status_module = _load("n1_status", STATUS_MODULE)
n1_leg = _load("n1_leg", HERE / "n1_leg.py")
release_api = _load("release_api", HERE / "release_api.py")

STAGES = n1_leg.STAGES
MARKERS = {
    stage: (f"<!-- erudi-quality:{stage}:start -->", f"<!-- erudi-quality:{stage}:end -->")
    for stage in STAGES
}
TITLES = {
    "n1": "N1 on the frozen backend of each installer",
    "cudabundle": "N1 on the CUDA installers' frozen backend, without a GPU",
}


def _say(message: str) -> None:
    print(f"release_quality: {message}", file=sys.stderr)


def _api(repo: str):
    return release_api.from_environment(repo)


def stage_statuses(stage: str, folder: Path) -> list[tuple[str, dict]]:
    """(leg, status) for each leg of the stage, a missing status as GATE_RED."""
    folder = Path(folder)
    return [
        (leg, status_module.read_status(folder / f"n1-status-{leg}.json", leg=leg))
        for leg in STAGES[stage]
    ]


def stage_verdict(statuses) -> str:
    seen = {status.get("status") for _, status in statuses}
    if seen <= {status_module.PASS}:
        return status_module.PASS
    if seen <= {status_module.PASS, status_module.INFRA}:
        return status_module.INFRA
    return status_module.GATE_RED


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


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
    title = TITLES[stage] + (f" ({tag})" if tag else "")
    lines = [start, f"### Quality: {title}", ""]
    if verdict == status_module.PASS:
        lines.append(f"**{verdict}**: every leg passed.")
    else:
        lines.append(f"**{verdict}**: {len(red)} of {len(statuses)} legs did not pass.")
    lines += ["", "| Leg | Status | First reason |", "|---|---|---|"]
    for leg, status in statuses:
        reason = _cell(_first_reason(status))[:300]
        lines.append(f"| `{leg}` | {_cell(status.get('status'))} | {reason} |")
    lines.append("")
    if ledger:
        commit = str(ledger.get("commit") or "")[:12]
        lines.append(
            f"Calibration ledger: {_cell(ledger.get('source'))} @ {commit},"
            f" {ledger.get('armed', 0)} armed triplets."
        )
    lines.append("Each leg's status is the asset `n1-status-<leg>.json` of this release.")
    if run_url:
        lines.append(f"Run: {run_url}")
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


def annotate(api, tag: str, stage: str, statuses, block: str) -> int:
    """Write the statuses and the block on the draft of `tag`; a release that
    is not a draft is never written to."""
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
    for leg, status in statuses:
        name = f"n1-status-{leg}.json"
        for asset in release.get("assets") or []:
            if asset.get("name") == name:
                api.delete_asset(asset["id"])
        api.upload_asset(release, name, _status_bytes(status), "application/json")
    fresh = api.release(release["id"])
    if fresh.get("draft") is not True:
        print(
            f"::error title=Quality annotation::the release {tag} was published meanwhile:"
            " its notes are left as they are"
        )
        return RED
    try:
        body = splice(fresh.get("body"), stage, block)
    except ValueError as exc:
        print(f"::error title=Quality annotation::{exc}: the notes are left as they are")
        return RED
    api.update_body(release["id"], body)
    print(f"Annotated the draft {tag}: the {stage} block and {len(statuses)} statuses.")
    return DONE


def _ledger(path: str | None) -> dict | None:
    if not path:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _summary(text: str) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n\n")


def cmd_render(args) -> int:
    statuses = stage_statuses(args.stage, Path(args.statuses))
    block = render(args.stage, statuses, args.tag, _ledger(args.ledger_source), args.run_url)
    print(block)
    _summary(block)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for leg, status in statuses:
            (out / f"n1-status-{leg}.json").write_bytes(_status_bytes(status))
    return DONE if stage_verdict(statuses) == status_module.PASS else RED


def cmd_annotate(args) -> int:
    if not TAG_RE.match(args.tag):
        _say(f"{args.tag!r} is not a release tag (vX.Y.Z)")
        return USAGE
    statuses = stage_statuses(args.stage, Path(args.statuses))
    block = render(args.stage, statuses, args.tag, _ledger(args.ledger_source), args.run_url)
    _summary(block)
    try:
        return annotate(_api(args.repo), args.tag, args.stage, statuses, block)
    except release_api.ApiError as exc:
        print(f"::error title=Quality annotation::{exc.detail}")
        return USAGE if exc.infra else RED


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="release_quality.py")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("render", cmd_render), ("annotate", cmd_annotate)):
        command = commands.add_parser(name)
        command.add_argument("--stage", required=True, choices=sorted(STAGES))
        command.add_argument("--statuses", required=True)
        command.add_argument("--ledger-source")
        command.add_argument("--run-url")
        if name == "render":
            command.add_argument("--tag")
            command.add_argument("--out")
        else:
            command.add_argument("--repo", required=True)
            command.add_argument("--tag", required=True)
        command.set_defaults(handler=handler)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse's usage error
        return USAGE if exc.code else DONE
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
