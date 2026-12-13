"""The session command line: one workflow step per command, pytest in between.

    cd backend
    python -m tests.quality.session start --dir <folder> --leg ubuntu-cpu
    python -m tests.quality.session provision --dir <folder> --models <models.json> --model <key>
    ERUDI_QUALITY_SESSION=<folder> python -m pytest tests/quality --confcutdir=tests/quality -m quality
    python -m tests.quality.session profile --dir <folder> ctx4096
    ERUDI_QUALITY_SESSION=<folder> python -m pytest ...
    python -m tests.quality.session stop --dir <folder>
    python -m tests.quality.session status --dir <folder> --out n1-status-<leg>.json

`--dir` defaults to `ERUDI_QUALITY_SESSION`. `stop` and `status` belong in
steps that always run (`if: always()`), `stop` first: the status counts a
backend never stopped as red.

The backend outlives the command that started it: `start` hands it to a
detached supervisor (`_supervise`), which holds the backend's stdin and
drains its stdout for as long as it runs, and stops it when `stop` (or
`profile`) asks. That is how the backend is stopped the way Electron stops
it, its stdin closed, on every OS (Windows has no SIGTERM).

Exit codes: 0 done; 1 a defect (recorded in session.json, GATE_RED at the
status); 2 an infra failure (INFRA at the status). `status` exits 0 PASS,
1 GATE_RED, 2 INFRA.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..engine import SessionError
from ..engine.scenario import LEGS, PROFILE_ENV, PROFILES
from .api import BackendApi
from .launcher import (
    READY_TIMEOUT_S,
    BackendProcess,
    ProcessListingError,
    StartupFailure,
    end_orphans,
    kill_pids,
    list_processes,
    stop_grace_seconds,
)
from .provision import (
    HUB_URL,
    CatalogRowMissing,
    InfraError,
    ModelSpecError,
    PinnedWeightsInvalid,
    fetch_pinned,
    flip_catalog_row,
    load_model_specs,
)
from .state import LIVE_STATES, SessionState, read_json, write_json
from .status import GATE_RED, INFRA, PASS, armed_gates, compute_status, write_status

BACKEND = Path(__file__).resolve().parents[3]
SESSION_VARIABLE = "ERUDI_QUALITY_SESSION"
CANONICAL_PORT = 27182
DONE, DEFECT, INFRA_FAILURE = 0, 1, 2
TERMINAL = frozenset({"ready", "failed", "stopped"})
# Every variable a profile sets is cleared first, so a value in the runner's
# environment never leaks into a profile that does not set it.
_PROFILE_VARIABLES = frozenset(name for env in PROFILE_ENV.values() for name in env)


def _say(message: str) -> None:
    print(f"quality session: {message}", flush=True)


def backend_env(root: Path, profile: str) -> dict[str, str]:
    """The backend's environment: the runner's, without the hub token, the
    test seams or another profile's variables, plus the session's own."""
    env = {
        name: value
        for name, value in os.environ.items()
        if name != "HF_TOKEN"
        and not name.startswith("ERUDI_MOCK_")
        and name not in _PROFILE_VARIABLES
    }
    env.update(
        {
            "ERUDI_DATA_ROOT": str(root),
            "ERUDI_WATCH_STDIN": "1",  # the supervisor stops it by closing stdin
            "ERUDI_NO_PARENT_WATCHDOG": "1",  # its parent, the supervisor, is detached
            "PYTHONUNBUFFERED": "1",
        }
    )
    env.update(PROFILE_ENV[profile])
    return env


# ---- the supervisor ---------------------------------------------------------


def _run_file(folder: Path, index: int) -> Path:
    return folder / f"run-{index}.json"


def _stop_file(folder: Path, index: int) -> Path:
    return folder / f"stop-{index}.json"


def _finish(backend: BackendProcess, root: Path, grace: float) -> dict[str, Any]:
    watched = backend.snapshot()
    outcome = backend.stop(grace)
    outcome["orphans"] = end_orphans(root, watched)
    return outcome


def supervise(folder: Path, index: int) -> int:
    """Run one backend start to its end; report through `run-<index>.json`."""
    state = SessionState.load(folder)
    run = state.data["runs"][index]
    report: dict[str, Any] = {"state": "starting", "supervisor_pid": os.getpid()}
    path = _run_file(state.folder, index)
    write_json(path, report)
    backend = BackendProcess(
        run["argv"],
        backend_env(state.root, run["profile"]),
        state.folder / f"backend-{index}.log",
        cwd=BACKEND,
    )
    try:
        backend.start()
        report["backend_pid"] = backend.pid
        write_json(path, report)
        port = backend.wait_ready(run["ready_timeout"])
    except StartupFailure as failure:
        report.update(state="failed", kind=failure.kind, code=failure.code, detail=failure.detail)
        if backend.proc is not None:
            report["stop"] = _finish(backend, state.root, grace=10.0)
        report["events"] = backend.events[-20:]
        write_json(path, report)
        return DEFECT
    report.update(state="ready", port=port)
    write_json(path, report)

    request, unrequested = _stop_file(state.folder, index), False
    while True:
        asked = read_json(request)
        if asked is not None:
            grace = float(asked.get("grace", stop_grace_seconds()))
            break
        if backend.poll() is not None:
            unrequested, grace = True, 0.0
            break
        time.sleep(0.2)
    report["state"] = "stopping"
    write_json(path, report)
    outcome = _finish(backend, state.root, grace)
    outcome["unrequested_exit"] = unrequested
    report.update(state="stopped", stop=outcome)
    write_json(path, report)
    return DONE


def _spawn_supervisor(folder: Path, index: int) -> subprocess.Popen:
    argv = [sys.executable, "-m", "tests.quality.session", "_supervise", "--dir", str(folder)]
    argv += ["--run", str(index)]
    log = (folder / f"supervisor-{index}.log").open("ab")
    kwargs: dict[str, Any] = {
        "cwd": BACKEND,
        "stdin": subprocess.DEVNULL,
        "stdout": log,
        "stderr": subprocess.STDOUT,
    }
    try:
        if os.name != "nt":
            return subprocess.Popen(argv, start_new_session=True, **kwargs)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        try:
            # Out of the step's job object when the runner allows it, so the
            # backend outlives the step that started it.
            breakaway = flags | subprocess.CREATE_BREAKAWAY_FROM_JOB
            return subprocess.Popen(argv, creationflags=breakaway, **kwargs)
        except OSError:
            return subprocess.Popen(argv, creationflags=flags, **kwargs)
    finally:
        log.close()


# ---- the commands ------------------------------------------------------------


def _wait_report(folder: Path, index: int, supervisor, until: frozenset, timeout: float):
    """The supervisor's report once its state is in `until`; None when the
    supervisor ended or the time ran out first."""
    deadline = time.monotonic() + timeout
    path = _run_file(folder, index)
    while True:
        report = read_json(path)
        if report is not None and report.get("state") in until:
            return report
        ended = (
            supervisor.poll() is not None
            if supervisor is not None
            else not _pid_alive((report or {}).get("supervisor_pid"))
        )
        if ended:
            report = read_json(path)
            return report if report is not None and report.get("state") in until else None
        if time.monotonic() > deadline:
            return None
        time.sleep(0.1)


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        try:
            return any(proc.pid == pid for proc in list_processes())
        except ProcessListingError:
            return True  # unknown: keep waiting, the deadline still bounds it
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _launch(state: SessionState, profile: str, ready_timeout: float, port: int) -> int:
    index = len(state.data["runs"])
    run = {
        "index": index,
        "profile": profile,
        "argv": state.data["backend_argv"] + ["--port", str(port)],
        "ready_timeout": ready_timeout,
        "state": "starting",
    }
    state.data["runs"].append(run)
    state.save()
    supervisor = _spawn_supervisor(state.folder, index)
    report = _wait_report(state.folder, index, supervisor, TERMINAL, ready_timeout + 60)
    if report is None:
        report = read_json(_run_file(state.folder, index)) or {}
        kill_pids([pid for pid in (report.get("backend_pid"), supervisor.pid) if pid])
        report = {
            **report,
            "state": "failed",
            "kind": "supervisor_failed",
            "detail": f"no report from the supervisor; see supervisor-{index}.log",
            "stop": {"how": "forced", "orphans": end_orphans(state.root, [])},
        }
    run.update(
        {
            k: report[k]
            for k in ("state", "port", "supervisor_pid", "backend_pid", "stop")
            if k in report
        }
    )
    if "port" in report:
        run["url"] = f"http://127.0.0.1:{report['port']}"
    if report["state"] == "failed":
        state.add_defect(
            "start", report["kind"], report.get("detail", ""), code=report.get("code"), run=index
        )
        state.save()
        _say(f"start {index} ({profile}) failed: {report['kind']} {report.get('code') or ''}")
        return DEFECT
    state.save()
    _say(f"start {index} ({profile}) ready at {run['url']}")
    return DONE


def _clean(stop: dict[str, Any] | None) -> bool:
    return (
        bool(stop)
        and stop.get("how") != "forced"
        and not stop.get("orphans")
        and not stop.get("unrequested_exit")
    )


def _stop_current(state: SessionState, grace: float) -> int:
    run = state.current_run()
    if run is None:
        return DONE
    if "stop" not in run or run.get("state") in LIVE_STATES:
        index = run["index"]
        report = read_json(_run_file(state.folder, index)) or {}
        if report.get("state") in LIVE_STATES:
            write_json(_stop_file(state.folder, index), {"grace": grace})
            report = _wait_report(
                state.folder, index, None, frozenset({"stopped", "failed"}), grace + 60
            )
            if report is None:
                report = read_json(_run_file(state.folder, index)) or {}
                kill_pids(
                    [
                        pid
                        for pid in (report.get("backend_pid"), report.get("supervisor_pid"))
                        if pid
                    ]
                )
                report = {
                    **report,
                    "state": "stopped",
                    "stop": {
                        "how": "forced",
                        "detail": "the supervisor did not report the stop",
                        "orphans": end_orphans(state.root, []),
                    },
                }
        run.update({k: report[k] for k in ("state", "stop") if k in report})
        state.save()
    stop = run.get("stop")
    if run.get("state") == "failed":
        return DONE if not (stop or {}).get("orphans") else DEFECT
    _say(f"stop {run['index']} ({run['profile']}): {json.dumps(stop)}")
    return DONE if _clean(stop) else DEFECT


def _check_models(state: SessionState, api: BackendApi) -> list[str]:
    """What a restart lost of the provisioned models: files and ready rows."""
    lost = []
    for key, model in state.data["models"].items():
        folder = Path(model["link"])
        for name, file in model["files"].items():
            path = folder / name
            if not path.is_file() or path.stat().st_size != file["size"]:
                lost.append(f"{key}: {path} is gone or changed")
        try:
            row = api.get_json(f"/erudi/llms/{model['row_id']}")
        except SessionError as exc:
            lost.append(f"{key}: row {model['row_id']} unreadable: {exc}")
            continue
        if row.get("local") != 1 or row.get("link") != model["link"]:
            lost.append(f"{key}: row {model['row_id']} is no longer ready on {model['link']}")
    return lost


def cmd_start(args) -> int:
    folder = Path(args.dir)
    if SessionState.exists(folder):
        _say(
            f"a session already exists in {folder}: restart it with `profile`, or use a new folder"
        )
        return DEFECT
    if args.backend_exe:
        argv = [str(Path(args.backend_exe).resolve())]
    elif args.backend_argv:
        argv = json.loads(args.backend_argv)
    else:
        argv = [sys.executable, str(BACKEND / "run.py")]
    state = SessionState.create(folder, leg=args.leg, backend_argv=argv)
    state.data["port"] = args.port
    return _launch(state, args.profile, args.ready_timeout, args.port)


def cmd_provision(args) -> int:
    state = SessionState.load(Path(args.dir))
    run = state.current_run()
    if run is None or run.get("state") != "ready":
        _say("no backend ready: run `start` first")
        return DEFECT
    try:
        specs = load_model_specs(json.loads(Path(args.models).read_text(encoding="utf-8")))
        unknown = sorted(set(args.model) - set(specs))
        if unknown:
            raise ModelSpecError(f"models {unknown} are not in it")
    except (OSError, ValueError) as exc:  # ModelSpecError is a ValueError
        state.add_defect("provision", "models_file_invalid", f"{args.models}: {exc}")
        state.save()
        _say(f"the models file is invalid: {exc}")
        return DEFECT
    api = BackendApi(run["url"])
    for key in args.model:
        spec = specs[key]
        try:
            folder = fetch_pinned(spec, state.root, args.hub_url, retries=args.retries)
            row = flip_catalog_row(api, spec, folder)
        except InfraError as exc:
            state.add_infra("provision", str(exc), model=key)
        except PinnedWeightsInvalid as exc:
            state.add_defect("provision", "pinned_weights_invalid", str(exc), model=key)
        except CatalogRowMissing as exc:
            state.add_defect("provision", "catalog_row_missing", str(exc), model=key)
        except SessionError as exc:
            state.add_defect("provision", "backend_refused", str(exc), model=key)
        else:
            state.data["models"][key] = {
                "row_id": row["id"],
                "link": str(folder),
                "repo": spec.repo,
                "revision": spec.revision,
                "params_b": spec.params_b,
                "capabilities": sorted(spec.capabilities),
                "files": {
                    f.name: {"sha256": f.sha256, "size": (folder / f.name).stat().st_size}
                    for f in spec.files
                },
            }
            _say(f"provisioned {key} on row {row['id']} from {folder}")
        state.save()
    if any(d.get("model") in args.model for d in state.data["defects"]):
        return DEFECT
    if any(i.get("model") in args.model for i in state.data["infra"]):
        return INFRA_FAILURE
    return DONE


def cmd_profile(args) -> int:
    state = SessionState.load(Path(args.dir))
    previous = state.current_run()
    stopped = _stop_current(state, args.grace)
    timeout = previous["ready_timeout"] if previous else READY_TIMEOUT_S
    started = _launch(state, args.name, timeout, state.data.get("port", CANONICAL_PORT))
    if started != DONE:
        return started
    lost = _check_models(state, BackendApi(state.current_run()["url"]))
    if lost:
        state.add_defect("restart", "model_lost_on_restart", "; ".join(lost))
        state.save()
        _say(f"the restart lost provisioned models: {lost}")
        return DEFECT
    return stopped


def cmd_stop(args) -> int:
    folder = Path(args.dir)
    if not SessionState.exists(folder):
        _say(f"no session in {folder}: nothing to stop")
        return DONE
    return _stop_current(SessionState.load(folder), args.grace)


def cmd_status(args) -> int:
    folder = Path(args.dir)
    state = SessionState.load(folder) if SessionState.exists(folder) else None
    armed, ledger_error = set(), None
    if args.ledger:
        try:
            armed = armed_gates(json.loads(Path(args.ledger).read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            ledger_error = f"the ledger {args.ledger} is unreadable: {exc}"
    status = compute_status(
        state.data if state else None, state.collect_runs() if state else [], armed
    )
    if ledger_error:  # without its gates, a PASS would mean nothing
        status["status"] = GATE_RED
        status["reasons"].append(ledger_error)
    write_status(status, args.out)
    _say(f"{status['status']} ({args.out})")
    for reason in status["reasons"]:
        _say(f"  red: {reason}")
    return {PASS: DONE, GATE_RED: DEFECT, INFRA: INFRA_FAILURE}[status["status"]]


def cmd_supervise(args) -> int:
    return supervise(Path(args.dir), args.run)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tests.quality.session")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, handler, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument(
            "--dir",
            default=os.environ.get("ERUDI_QUALITY_SESSION"),
            help=f"the session folder (default: ${SESSION_VARIABLE})",
        )
        sub.set_defaults(handler=handler)
        return sub

    start = command("start", cmd_start, "start a backend on a new data root")
    start.add_argument("--leg", required=True, choices=sorted(LEGS))
    start.add_argument("--profile", default="default", choices=sorted(PROFILES))
    backend = start.add_mutually_exclusive_group()
    backend.add_argument("--backend-exe", help="a frozen backend (default: run.py from sources)")
    backend.add_argument("--backend-argv", help=argparse.SUPPRESS)  # a JSON argv, for tests
    start.add_argument("--port", type=int, default=CANONICAL_PORT)
    start.add_argument("--ready-timeout", type=float, default=READY_TIMEOUT_S)

    provision = command("provision", cmd_provision, "download pinned weights, switch a row")
    provision.add_argument("--models", required=True, help="the models file (schema 1)")
    provision.add_argument("--model", required=True, action="append", help="a model key")
    provision.add_argument("--hub-url", default=HUB_URL)
    provision.add_argument(
        "--retries", type=int, default=2, help="tries after the first, per file (default 2)"
    )

    profile = command("profile", cmd_profile, "restart the backend on the same root")
    profile.add_argument("name", choices=sorted(PROFILES))
    profile.add_argument("--grace", type=float, default=stop_grace_seconds())

    stop = command("stop", cmd_stop, "stop the backend the way Electron does")
    stop.add_argument("--grace", type=float, default=stop_grace_seconds())

    status = command("status", cmd_status, "write n1-status-<leg>.json")
    status.add_argument("--out", required=True)
    status.add_argument("--ledger", help="the calibration ledger (armed gates)")

    supervise_ = commands.add_parser("_supervise")
    supervise_.add_argument("--dir", required=True)
    supervise_.add_argument("--run", type=int, required=True)
    supervise_.set_defaults(handler=cmd_supervise)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.dir is None:
        _parser().error(f"give --dir or set {SESSION_VARIABLE}")
    return args.handler(args)
