"""The N1 legs of `.github/workflows/quality.yml`: which legs a run plays, the
ledger a leg applies, and the leg's verdict.

    python scripts/ci/n1_leg.py legs --event pull_request --changed changed.txt
    python scripts/ci/n1_leg.py legs --event workflow_dispatch --purpose run|calibrate
    python scripts/ci/n1_leg.py legs --event push
    python scripts/ci/n1_leg.py legs --event workflow_run|workflow_dispatch [--purpose ...] --stage n1|cudabundle
    python scripts/ci/n1_leg.py ledger --event <event> --tree <calibration.json> \\
        --tree-commit <sha> --main <calibration.json of main> --main-commit <sha> --out <dir>
    python scripts/ci/n1_leg.py budget --started <epoch s> --job-minutes 240 \\
        --reserve-minutes <m> --max-minutes 170
    python scripts/ci/n1_leg.py verdict --status <n1-status-<leg>.json> --leg <leg> \\
        [--ledger-source <ledger-source.json>] [--timings <file>] [--session <dir>] \\
        [--before-session <step>=<outcome> ...] [--advisory]

``legs`` prints two lines for ``$GITHUB_OUTPUT``: ``n1_legs=<JSON>``, the
matrix of the legs the run plays (each entry: the leg, its runner, its venv
folder, its requirements, the OS part of backend-ci's pip cache key, whether
it runs the CPU engine), and ``calibration=<calibrate|>``, the kind of
calibration run this is (empty when it is none). From the sources, a pull
request plays the CPU legs when it touches the engine surface
(`n1_surface.py`), and the macOS leg when it touches the MLX surface
(`mlx_surface.py`) as well; a dispatch plays the three source legs; a tag
push none. ``--stage`` asks for a release stage on a frozen backend (a run
with `frozen_from`): the stage's legs (`STAGES`: `n1`, the three legs on each
installer's backend; `cudabundle`, the two CUDA installers' backend on a
runner without a GPU), recorded as a `tag` calibration run when they follow a
release run (`workflow_run`, release-quality.yml), as a `calibrate` one on a
`calibrate` dispatch, and not at all otherwise (a `run` dispatch, the
rehearsal). Only those two events ask for a stage, and a `workflow_run` always
does.

``budget`` prints ``minutes=<N>`` for the tests step's bound: what the job has
left before its own bound (``--job-minutes`` since ``--started``) minus the
reserve the steps after the tests need, at most ``--max-minutes``; 0 under
``MIN_TEST_MINUTES``, and the tests then do not start (their runs are missing,
which the status names).

``ledger`` picks the calibration ledger the leg's status applies: a pull
request its own tree's (the change it proposes, a ledger change included),
every other run ``main``'s, even at a tag, so a gate disarmed on ``main``
after the tag applies without a new tag. It copies it to
``<out>/calibration.json`` with ``<out>/ledger-source.json`` (where it came
from, the commit, the number of armed triplets). A ledger that cannot be read
is not handed on (exit 1): the status then reads no ledger and is GATE_RED.

``verdict`` reads the leg's status the way every reader does
(``backend/tests/quality/session/status.py``, ``read_status``: a missing or
unreadable status is GATE_RED), writes the job summary (the status, its
reasons, the gates red, the alerts, the infra causes, the runs, the
timings), prints the annotation, and exits 0 for PASS only. ``--advisory``
(a pull request) makes the annotation a warning; the exit stays 1. When no
session was started (no ``session.json`` in ``--session``) and a step before
it failed among ``--before-session`` (the requirements, the submodule, the
compile, the e5 conversion: the network or the toolchain), the leg is INFRA,
not GATE_RED: the verdict writes that status over the one the session wrote,
naming the step.

Standard library only. Exit 2 on a usage error.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
STATUS_MODULE = REPO_ROOT / "backend" / "tests" / "quality" / "session" / "status.py"

# One entry per N1 leg (the legs of backend/tests/quality/engine/checks.py,
# LEG_ENGINES). `pip_os` is the part of actions/setup-python's cache key that
# names the runner, so a leg restores backend-ci's pip entry of its OS.
LEGS: dict[str, dict] = {
    "ubuntu-cpu": {
        "leg": "ubuntu-cpu",
        "os": "ubuntu-latest",
        "venv_bin": "bin",
        "reqs": "linux-cpu.txt",
        "lock": "linux-cpu-prod.txt",
        "pip_os": "Linux-x64",
        "cpu": True,
    },
    # The runner release.yml builds the Windows CPU llama-server on.
    "windows-cpu": {
        "leg": "windows-cpu",
        "os": "windows-2022",
        "venv_bin": "Scripts",
        "reqs": "win-cpu.txt",
        "lock": "win-cpu-prod.txt",
        "pip_os": "Windows-x64",
        "cpu": True,
    },
    "macos-mlx": {
        "leg": "macos-mlx",
        "os": "macos-15",
        "venv_bin": "bin",
        "reqs": "mac-silicon.txt",
        "lock": "mac-silicon-prod.txt",
        "pip_os": "macOS-arm64",
        "cpu": False,
    },
    # The CUDA installers' frozen backend, at a release only: a runner has no
    # GPU, so the backend selects the CPU engine and runs the CPU
    # llama-server the CUDA installers ship beside the CUDA one. `reqs` and
    # `lock` name the CUDA entrypoints; a frozen leg installs no backend.
    "cudabundle-win": {
        "leg": "cudabundle-win",
        "os": "windows-2022",
        "venv_bin": "Scripts",
        "reqs": "win-cuda.txt",
        "lock": "win-cuda-prod.txt",
        "pip_os": "Windows-x64",
        "cpu": True,
    },
    "cudabundle-linux": {
        "leg": "cudabundle-linux",
        "os": "ubuntu-latest",
        "venv_bin": "bin",
        "reqs": "linux-cuda.txt",
        "lock": "linux-cuda-prod.txt",
        "pip_os": "Linux-x64",
        "cpu": True,
    },
}
CPU_LEGS = ("ubuntu-cpu", "windows-cpu")
# The legs a run from the sources plays (a pull request, a dispatch).
SOURCE_LEGS = ("ubuntu-cpu", "windows-cpu", "macos-mlx")
# The release stages, on a frozen backend (`frozen_from`).
STAGES = {
    "n1": SOURCE_LEGS,
    "cudabundle": ("cudabundle-win", "cudabundle-linux"),
}
PURPOSES = ("run", "calibrate")
# Under this, no N1 scenario can finish: the tests are not started.
MIN_TEST_MINUTES = 10
DONE, RED, USAGE = 0, 1, 2


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _say(message: str) -> None:
    print(f"n1_leg: {message}", file=sys.stderr)


# ------------------------------------------------------------------ legs


def decide(
    event: str, purpose: str = "", changed: list[str] | None = None, stage: str = ""
) -> tuple:
    """(the legs a run plays, its calibration kind)."""
    if stage:
        # A release stage on a frozen backend: the stages that follow a
        # release run (release-quality.yml, `workflow_run`) are a tag
        # calibration run, a `calibrate` dispatch a calibration run.
        if event == "workflow_run":
            return STAGES[stage], "tag"
        return STAGES[stage], "calibrate" if purpose == "calibrate" else ""
    if event == "pull_request":
        n1 = _load(HERE / "n1_surface.py", "n1_surface").touches_n1(changed or [])
        mlx = _load(HERE / "mlx_surface.py", "mlx_surface").touches_mlx(changed or [])
        legs = (CPU_LEGS + (("macos-mlx",) if mlx else ())) if n1 else ()
        return legs, ""
    if event == "workflow_dispatch":
        return SOURCE_LEGS, "calibrate" if purpose == "calibrate" else ""
    return (), ""


# ---------------------------------------------------------------- budget


def tests_budget(started: float, now: float, job: int, reserve: int, cap: int) -> int:
    left = int(job - (now - started) / 60 - reserve)
    minutes = min(cap, left)
    return minutes if minutes >= MIN_TEST_MINUTES else 0


def cmd_budget(args) -> int:
    import time

    now = args.now if args.now is not None else time.time()
    minutes = tests_budget(
        args.started, now, args.job_minutes, args.reserve_minutes, args.max_minutes
    )
    print(f"minutes={minutes}")
    if minutes == 0:
        print(
            "::warning title=N1 budget::no time left for the tests before the job's bound;"
            " they do not start"
        )
    return DONE


def cmd_legs(args) -> int:
    changed = None
    if args.event == "pull_request":
        if not args.changed:
            _say("a pull request needs --changed (git diff --name-only)")
            return USAGE
        try:
            changed = [
                line.strip()
                for line in Path(args.changed).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except OSError as exc:
            _say(f"cannot read {args.changed}: {exc}")
            return USAGE
    # A stage follows a release run or a dispatch; a source run never asks one.
    if args.stage and args.event not in ("workflow_run", "workflow_dispatch"):
        _say(f"a {args.event} run plays the sources, never a release stage")
        return USAGE
    if args.event == "workflow_run" and not args.stage:
        _say("a run that follows a release run plays a release stage")
        return USAGE
    # A release stage called from a dispatch (the rehearsal) has no purpose.
    allowed = PURPOSES + (("",) if args.stage else ())
    if args.event == "workflow_dispatch" and args.purpose not in allowed:
        _say(f"purpose must be one of {PURPOSES}")
        return USAGE
    legs, calibration = decide(args.event, args.purpose, changed, args.stage)
    print("n1_legs=" + json.dumps([LEGS[leg] for leg in legs], separators=(",", ":")))
    print(f"calibration={calibration}")
    return DONE


# ---------------------------------------------------------------- ledger


def _read_ledger(path: Path) -> dict:
    ledger = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(ledger, dict)
        or ledger.get("schema") != 1
        or not isinstance(ledger.get("triplets"), list)
    ):
        raise ValueError('a ledger is {"schema": 1, "triplets": [...]}')
    return ledger


def cmd_ledger(args) -> int:
    if args.event == "pull_request":
        path, source, commit = args.tree, "pull request", args.tree_commit
    else:
        path, source, commit = args.main, "main", args.main_commit
    try:
        ledger = _read_ledger(Path(path))
    except (OSError, ValueError) as exc:
        print(f"::error title=N1 ledger::the ledger of {source} ({path}) cannot be read: {exc}")
        return RED
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    armed = sum(1 for t in ledger["triplets"] if isinstance(t, dict) and t.get("gate") is True)
    (out / "calibration.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    (out / "ledger-source.json").write_text(
        json.dumps({"source": source, "commit": commit, "armed": armed}) + "\n", encoding="utf-8"
    )
    print(f"N1 ledger: {source} @ {commit[:12]}, {armed} armed triplets")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"N1 ledger: {source} @ {commit[:12]}, {armed} armed triplets\n")
    return DONE


# --------------------------------------------------------------- verdict


def _escape(text: str) -> str:
    """An annotation's message, with what would end or break it escaped."""
    return str(text).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _timings(path: str | None) -> list[tuple[str, str]]:
    if not path:
        return []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [tuple(line.split(None, 1)) for line in lines if len(line.split(None, 1)) == 2]


def _provisioned_bytes(session: str | None) -> int | None:
    if not session:
        return None
    try:
        state = json.loads((Path(session) / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    total = 0
    for model in (state.get("models") or {}).values():
        for entry in (model.get("files") or {}).values():
            total += entry.get("size") or 0
    return total


def _summary(status: dict, leg: str, source: dict | None, timings, provisioned) -> str:
    lines = [f"### n1 ({leg}): {status['status']}", ""]
    ledger = status.get("ledger") or {}
    if source:
        where = f"{source.get('source')} @ {str(source.get('commit'))[:12]}"
    else:
        where = "source unknown"
    applied = "applied" if ledger.get("applied") else "NOT applied"
    lines.append(f"Ledger: {applied} ({where}), {ledger.get('armed', 0)} armed triplets.")
    matrix = status.get("matrix") or {}
    pairs = matrix.get("pairs") or []
    if pairs:
        lines.append(f"Matrix: {len(pairs)} (model, profile) pairs.")
    if provisioned:
        lines.append(f"Provisioned: {provisioned / 1e9:.2f} GB of pinned files.")
    lines.append("")
    for title, items in (
        ("Reasons", status.get("reasons") or []),
        (
            "Infra",
            [f"{i.get('model') or '-'}: {i.get('detail')}" for i in status.get("infra") or []],
        ),
        (
            "Alerts",
            [
                f"{a.get('check')} {a.get('model')}: {a.get('detail')} ({a.get('action')})"
                for a in status.get("alerts") or []
            ],
        ),
    ):
        if items:
            lines.append(f"**{title}**")
            lines.extend(f"- {_cell(item)}" for item in items)
            lines.append("")
    gates = status.get("gates_red") or []
    if gates:
        lines += [
            "**Gates red**",
            "",
            "| model | scenario | step | check | why |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {_cell(g.get('model'))} | {_cell(g.get('scenario'))} | {_cell(g.get('step'))}"
            f" | {_cell(g.get('check'))} | {_cell(g.get('why'))} |"
            for g in gates
        ]
        lines.append("")
    probation = status.get("probation_red") or []
    if probation:
        lines.append(f"Probation (not armed, not blocking): {len(probation)} failing verdicts.")
        lines += [
            f"- {_cell(p.get('model'))} {_cell(p.get('scenario'))}:{_cell(p.get('step'))}"
            f":{_cell(p.get('check'))} {_cell(p.get('detail'))}"
            for p in probation[:20]
        ]
        lines.append("")
    runs = status.get("runs") or []
    if runs:
        lines += ["| model | profile | pass | fail | not measured |", "|---|---|---|---|---|"]
        lines += [
            f"| {_cell(r.get('model'))} | {_cell(r.get('profile'))} | {r.get('pass')}"
            f" | {r.get('fail')} | {r.get('not_measured')} |"
            for r in runs
        ]
        lines.append("")
    if timings:
        lines += ["| step | seconds |", "|---|---|"]
        lines += [f"| {_cell(name)} | {_cell(value)} |" for name, value in timings]
        lines.append("")
    return "\n".join(lines) + "\n"


def _infra_before_session(args) -> list[str]:
    """The steps before the session that failed, when no session started."""
    if args.session and (Path(args.session) / "session.json").is_file():
        return []
    failed = []
    for item in args.before_session or []:
        name, _, outcome = item.partition("=")
        if outcome == "failure":
            failed.append(name)
    return failed


def cmd_verdict(args) -> int:
    status_module = _load(STATUS_MODULE, "n1_status")
    failed = _infra_before_session(args)
    if failed:
        # The leg never reached its session because the network or the
        # toolchain failed first: INFRA, written where the status is read.
        infra = {
            "schema": status_module.SCHEMA,
            "leg": args.leg,
            "status": status_module.INFRA,
            "reasons": [],
            "gates_red": [],
            "probation_red": [],
            "infra": [
                {
                    "stage": "before the session",
                    "detail": f"the step {name} failed (network or toolchain); read its log",
                }
                for name in failed
            ],
            "alerts": [],
            "ledger": {"applied": False, "armed": 0},
            "runs": [],
        }
        status_module.write_status(infra, args.status)
    status = status_module.read_status(Path(args.status), leg=args.leg)
    source = None
    if args.ledger_source:
        try:
            source = json.loads(Path(args.ledger_source).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            source = None
    text = _summary(
        status, args.leg, source, _timings(args.timings), _provisioned_bytes(args.session)
    )
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    for alert in status.get("alerts") or []:
        print(
            f"::warning title=N1 {args.leg} alert::"
            + _escape(f"{alert.get('check')} {alert.get('model')}: {alert.get('detail')}")
        )
    if status["status"] == status_module.PASS:
        return DONE
    first = (status.get("reasons") or [None])[0]
    if first is None and status.get("gates_red"):
        g = status["gates_red"][0]
        first = f"armed gate {g.get('model')} {g.get('scenario')}:{g.get('step')}:{g.get('check')} {g.get('why')}"
    if first is None and status.get("infra"):
        first = "; ".join(str(i.get("detail")) for i in status["infra"])
    message = f"{status['status']}: {first or 'see the job summary'}"
    if args.advisory:
        print(f"::warning title=N1 {args.leg} (advisory)::{_escape(message)}")
    else:
        print(f"::error title=N1 {args.leg}::{_escape(message)}")
    return RED


# ------------------------------------------------------------------ main


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="n1_leg.py")
    commands = parser.add_subparsers(dest="command", required=True)

    legs = commands.add_parser("legs", help="the legs a run plays")
    legs.add_argument(
        "--event",
        required=True,
        choices=("pull_request", "workflow_dispatch", "push", "workflow_run"),
    )
    legs.add_argument("--purpose", default="")
    legs.add_argument(
        "--stage",
        default="",
        choices=("", *STAGES),
        help="a release stage on a frozen backend (frozen_from)",
    )
    legs.add_argument("--changed", help="the changed paths, one per line (pull request)")
    legs.set_defaults(handler=cmd_legs)

    ledger = commands.add_parser("ledger", help="the calibration ledger the leg applies")
    ledger.add_argument("--event", required=True)
    ledger.add_argument("--tree", required=True)
    ledger.add_argument("--tree-commit", required=True)
    ledger.add_argument("--main", required=True)
    ledger.add_argument("--main-commit", required=True)
    ledger.add_argument("--out", required=True)
    ledger.set_defaults(handler=cmd_ledger)

    verdict = commands.add_parser("verdict", help="the leg's verdict, from its status")
    verdict.add_argument("--status", required=True)
    verdict.add_argument("--leg", required=True, choices=sorted(LEGS))
    verdict.add_argument("--ledger-source")
    verdict.add_argument("--timings")
    verdict.add_argument("--session")
    verdict.add_argument("--advisory", action="store_true")
    verdict.add_argument(
        "--before-session",
        action="append",
        metavar="STEP=OUTCOME",
        help="a step before the session and its outcome (success, failure, skipped)",
    )

    budget = commands.add_parser("budget", help="the tests step's bound, in minutes")
    budget.add_argument("--started", type=float, required=True, help="the job's first step")
    budget.add_argument("--now", type=float)
    budget.add_argument("--job-minutes", type=int, required=True)
    budget.add_argument("--reserve-minutes", type=int, required=True)
    budget.add_argument("--max-minutes", type=int, required=True)
    budget.set_defaults(handler=cmd_budget)
    verdict.set_defaults(handler=cmd_verdict)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse's usage error
        return USAGE if exc.code else DONE
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
