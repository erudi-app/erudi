"""The session command line: one workflow step per command, pytest in between.

    cd backend
    python -m tests.quality.session start --dir <folder> --leg ubuntu-cpu
    python -m tests.quality.session provision --dir <folder> --models <models.json> --model <key>
        [--mode download|pin]
    ERUDI_QUALITY_SESSION=<folder> python -m pytest <files> --confcutdir=tests/quality -m quality
    python -m tests.quality.session profile --dir <folder> ctx4096
    ERUDI_QUALITY_SESSION=<folder> python -m pytest ...
    python -m tests.quality.session stop --dir <folder>
    python -m tests.quality.session status --dir <folder> --models <models.json> \
        --out n1-status-<leg>.json --ledger <l>

`--dir` defaults to `ERUDI_QUALITY_SESSION`. `stop` and `status` belong in
steps that always run (`if: always()`), `stop` first: the status counts a
backend never stopped as red. `status` takes the calibration ledger
(`--ledger`), or says it applies none (`--no-ledger`, a run that gates
nothing).

The backend outlives the command that started it: `start` hands it to a
detached supervisor (`_supervise`), which holds the backend's stdin and
drains its stdout for as long as it runs, and stops it when `stop` (or
`profile`) asks. That is how the backend is stopped the way Electron stops
it, its stdin closed, on every OS (Windows has no SIGTERM).

Exit codes: 0 done; 1 a defect (recorded in session.json, GATE_RED at the
status); 2 an infra failure (INFRA at the status). `status` exits 0 PASS,
1 GATE_RED, 2 INFRA, 3 PASS_RESTRICTED (`--model`: part of the matrix, a
local run, never a gate's pass).
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any

from ..engine import SessionError
from ..engine.scenario import LEGS, PROFILE_ENV, PROFILES
from .api import BackendApi
from .launcher import (
    READY_TIMEOUT_S,
    BackendProcess,
    StartupFailure,
    SNAPSHOT_INTERVAL_S,
    Proc,
    Watch,
    identify,
    is_running,
    kill_identified,
    requester_lineage,
    stop_budget,
    stop_grace_seconds,
    sweep,
)
from .provision import (
    HUB_URL,
    AppDownloadFailed,
    CatalogRowMissing,
    InfraError,
    ModelSpecError,
    PinnedWeightsInvalid,
    capability_problems,
    download_through_app,
    fetch_pinned,
    flip_catalog_row,
    granted_capabilities,
    load_model_specs,
)
from .state import LIVE_STATES, SessionState, read_json, write_json
from .status import (
    GATE_RED,
    INFRA,
    PASS,
    PASS_RESTRICTED,
    armed_gates,
    compute_status,
    stop_reasons,
    write_status,
)

BACKEND = Path(__file__).resolve().parents[3]
SESSION_VARIABLE = "ERUDI_QUALITY_SESSION"
CANONICAL_PORT = 27182
DONE, DEFECT, INFRA_FAILURE = 0, 1, 2
RESTRICTED = 3  # `status` over part of the leg's matrix: never a gate's pass
TERMINAL = frozenset({"ready", "failed", "stopping", "stopped"})
# A start that failed is stopped with this grace before its tree is killed.
FAILED_START_GRACE_S = 10.0
# A restart whose backend finds the data folder still held by the previous
# one (DATA_DIR_IN_USE) is tried again, for as long as Electron does.
DATA_DIR_RETRY_S = 30.0
DATA_DIR_RETRY_PAUSE_S = 1.0
# What the supervisor needs to come up, and to report, beyond those budgets.
SUPERVISOR_MARGIN_S = 30.0
HEALTH_TIMEOUT_S = 10.0
# Cleared from the backend's environment unless the profile sets them: what
# would change its behaviour or reach the network on the runner's say-so (a
# proxy, a hub token, a QA seam, another profile's variable), and the test
# seams (`ERUDI_MOCK_*`), since the gate runs real inference.
_CLEARED = frozenset(
    {
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        # The app downloads from the Hub, online: never offline nor elsewhere
        # on the runner's say-so (an INFRA it would then report).
        "HF_HUB_OFFLINE",
        "HF_ENDPOINT",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "ERUDI_FORCE_MEMORY_PRESSURE",
        "ERUDI_MEMORY_PRIOR_SCALE",
        "ERUDI_VRAM_OVERRIDE_GB",
        "ERUDI_FORCE_CPU",
        "ERUDI_MAX_TOKENS",
        "ERUDI_LOG_LEVEL",  # a level above ERROR would hide the cut-short lines
    }
    | {name.upper() for env in PROFILE_ENV.values() for name in env}
)


def _say(message: str) -> None:
    print(f"quality session: {message}", flush=True)


def backend_env(root: Path, profile: str, session_token: str) -> dict[str, str]:
    """The backend's environment: the runner's, without the variables in
    `_CLEARED` (in any case: `http_proxy` as `HTTP_PROXY`) nor the test seams,
    plus the session's own (its session token among them, #89) and the
    profile's."""
    env = {
        name: value
        for name, value in os.environ.items()
        if name.upper() not in _CLEARED and not name.upper().startswith("ERUDI_MOCK_")
    }
    env.update(
        {
            "ERUDI_DATA_ROOT": str(root),
            "ERUDI_SESSION_TOKEN": session_token,
            "ERUDI_WATCH_STDIN": "1",  # the supervisor stops it by closing stdin
            "ERUDI_NO_PARENT_WATCHDOG": "1",  # its parent, the supervisor, is detached
            "PYTHONUNBUFFERED": "1",
        }
    )
    env.update(PROFILE_ENV[profile])
    return env


def launch_budget(ready_timeout: float, data_dir_retry: float) -> float:
    """How long `start` waits for the supervisor's report: the readiness
    timeout, the DATA_DIR_IN_USE retries, the cleanup of a failed start (a
    stop and its sweep) and the supervisor's own start."""
    return (
        ready_timeout
        + data_dir_retry
        + HEALTH_TIMEOUT_S
        + stop_budget(FAILED_START_GRACE_S)
        + SUPERVISOR_MARGIN_S
    )


# ---- the supervisor ---------------------------------------------------------


def _run_file(folder: Path, index: int) -> Path:
    return folder / f"run-{index}.json"


def _stop_file(folder: Path, index: int) -> Path:
    return folder / f"stop-{index}.json"


def _finish(
    backend: BackendProcess,
    root: Path,
    grace: float,
    protect: list[int] | None,
    watch: Watch,
    report: dict[str, Any],
) -> dict[str, Any]:
    """Stop the backend and sweep what it left. The last snapshot of its
    descendants is taken just before its stdin closes."""
    watch.take()
    report.update(watched=watch.to_json(), snapshot_failures=watch.failures)
    outcome = backend.stop(grace)
    since = (backend.identity or {}).get("started")
    outcome["orphans"] = sweep(
        root, watched=watch.procs, since=since, protect=protect, uncertain=watch.failures
    )
    return outcome


def _start_backend(state: SessionState, run: dict[str, Any], index: int, report, path):
    """Start the backend until it serves; a DATA_DIR_IN_USE is waited out for
    `data_dir_retry_s`. Returns the backend and its port."""
    deadline = time.monotonic() + run.get("data_dir_retry_s", 0.0)
    while True:
        backend = BackendProcess(
            run["argv"],
            backend_env(state.root, run["profile"], state.session_token),
            state.folder / f"backend-{index}.log",
            cwd=BACKEND,
        )
        try:
            backend.start()
            report["backend"] = backend.identity
            write_json(path, report)
            port = backend.wait_ready(run["ready_timeout"])
        except StartupFailure as failure:
            retry = failure.code == "DATA_DIR_IN_USE" and time.monotonic() < deadline
            if not retry:
                raise _Failed(backend, failure) from failure
            if backend.proc is not None:
                backend.proc.wait(timeout=60)
            time.sleep(DATA_DIR_RETRY_PAUSE_S)
            continue
        _check_serving(backend, port, state)
        _keep_the_bundled_catalog(backend, port, state)
        return backend, port


class _Failed(Exception):
    def __init__(self, backend: BackendProcess, failure: StartupFailure):
        super().__init__(str(failure))
        self.backend = backend
        self.failure = failure


def _check_serving(backend: BackendProcess, port: int, state: SessionState) -> None:
    """`ready` must mean a backend that answers: one that exited right after,
    or that does not serve its health route, failed its start."""
    try:
        state.api(f"http://127.0.0.1:{port}", timeout=HEALTH_TIMEOUT_S).get_json("/erudi/health/")
        if backend.poll() is None:
            return
    except SessionError as exc:
        detail = f"its health route does not answer: {exc}"
    else:
        detail = "it exited right after `ready`"
    try:
        backend.proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        raise _Failed(backend, StartupFailure("not_serving", detail)) from None
    failure = StartupFailure(
        "exited_after_ready", f"{detail} (exit code {backend.proc.returncode})"
    )
    raise _Failed(backend, failure)


def _keep_the_bundled_catalog(backend: BackendProcess, port: int, state: SessionState) -> None:
    """Turn the model catalog's refresh off, before its first check (ten seconds after the
    start, ``src/database/catalog_refresh.py``): a run is judged on the catalog of its own
    code, not on what was published that week. A frozen backend older than the setting has no
    refresh to turn off."""
    try:
        api = state.api(f"http://127.0.0.1:{port}", timeout=HEALTH_TIMEOUT_S)
        if "catalog_refresh_enabled" in api.get_json("/erudi/user_settings/"):
            api.put_json("/erudi/user_settings/", {"catalog_refresh_enabled": False})
    except SessionError as exc:
        detail = f"its catalog refresh cannot be turned off: {exc}"
        raise _Failed(backend, StartupFailure("not_serving", detail)) from exc


def supervise(folder: Path, index: int) -> int:
    """Run one backend start to its end; report through `run-<index>.json`."""
    state = SessionState.load(folder)
    run = state.data["runs"][index]
    report: dict[str, Any] = {"state": "starting", "supervisor": identify(os.getpid())}
    path = _run_file(state.folder, index)
    write_json(path, report)
    try:
        backend, port = _start_backend(state, run, index, report, path)
    except _Failed as failed:
        failure, backend = failed.failure, failed.backend
        report.update(state="failed", kind=failure.kind, code=failure.code, detail=failure.detail)
        if backend.proc is not None:
            watch = Watch(backend.pid, (backend.identity or {}).get("started"))
            protect = run.get("protect")
            report["stop"] = _finish(
                backend, state.root, FAILED_START_GRACE_S, protect, watch, report
            )
        report["events"] = backend.events[-20:]
        write_json(path, report)
        return DEFECT
    watch = Watch(backend.pid, (backend.identity or {}).get("started"))
    watch.take()
    report.update(state="ready", port=port, watched=watch.to_json())
    report["snapshot_failures"] = watch.failures
    write_json(path, report)

    request, unrequested = _stop_file(state.folder, index), False
    next_snapshot = time.monotonic() + SNAPSHOT_INTERVAL_S
    while True:
        asked = read_json(request)
        if asked is not None:
            grace = float(asked.get("grace", stop_grace_seconds()))
            protect = asked.get("protect")  # None: the asking command's lineage is unknown
            # Gone before it was asked: it exited on its own, whatever its code.
            unrequested = backend.poll() is not None
            break
        if backend.poll() is not None:
            unrequested, grace, protect = True, 0.0, []
            break
        if time.monotonic() >= next_snapshot:
            watch.take()
            report.update(watched=watch.to_json(), snapshot_failures=watch.failures)
            write_json(path, report)
            next_snapshot = time.monotonic() + SNAPSHOT_INTERVAL_S
        time.sleep(0.2)
    report["state"] = "stopping"
    write_json(path, report)
    outcome = _finish(backend, state.root, grace, protect, watch, report)
    outcome["unrequested_exit"] = unrequested
    report.update(state="stopped", stop=outcome)
    write_json(path, report)
    return DONE


def supervisor_env() -> dict[str, str]:
    """The supervisor's environment: the runner's, in UTC (the backend it
    starts inherits it, as on the hosted runners, which run in UTC)."""
    return {**os.environ, "TZ": "UTC"}


def _spawn_supervisor(folder: Path, index: int) -> subprocess.Popen:
    argv = [sys.executable, "-m", "tests.quality.session", "_supervise", "--dir", str(folder)]
    argv += ["--run", str(index)]
    log = (folder / f"supervisor-{index}.log").open("ab")
    kwargs: dict[str, Any] = {
        "cwd": BACKEND,
        "env": supervisor_env(),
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
        if supervisor is not None:
            ended = supervisor.poll() is not None
        else:  # a supervisor another command started: by its identity
            ended = is_running((report or {}).get("supervisor")) is False
        if ended:
            report = read_json(path)
            return report if report is not None and report.get("state") in until else None
        if time.monotonic() > deadline:
            return None
        time.sleep(0.1)


def _abandon(state: SessionState, report: dict[str, Any], why: str) -> dict[str, Any]:
    """The supervisor did not report: end its backend (its own group, its
    identified tree on Windows) and the supervisor itself, by identity only (a
    pid alone is never killed), then sweep with the snapshots it recorded."""
    killed = []
    if kill_identified(report.get("backend"), own_group=True, tree=os.name == "nt"):
        killed.append("backend")
    if kill_identified(report.get("supervisor")):
        killed.append("supervisor")
    watched = [Proc(**proc) for proc in report.get("watched") or []]
    return {
        "how": "forced",
        "detail": f"{why}; killed by identity: {killed or 'nothing'}",
        "orphans": sweep(
            state.root,
            watched=watched,
            since=(report.get("backend") or {}).get("started"),
            protect=requester_lineage(),
            uncertain=list(report.get("snapshot_failures") or []),
        ),
    }


def _launch(
    state: SessionState, profile: str, ready_timeout: float, port: int, data_dir_retry: float
) -> int:
    index = len(state.data["runs"])
    run = {
        "index": index,
        "profile": profile,
        "argv": state.data["backend_argv"] + ["--port", str(port)],
        "ready_timeout": ready_timeout,
        "data_dir_retry_s": data_dir_retry,
        "protect": requester_lineage(),  # the sweep of a failed start spares them
        "state": "starting",
    }
    state.data["runs"].append(run)
    state.save()
    supervisor = _spawn_supervisor(state.folder, index)
    budget = launch_budget(ready_timeout, data_dir_retry)
    report = _wait_report(state.folder, index, supervisor, TERMINAL, budget)
    if report is None:
        report = read_json(_run_file(state.folder, index)) or {}
        why = f"no report from the supervisor within {budget:g} s; see supervisor-{index}.log"
        report = {
            **report,
            "state": "failed",
            "kind": "supervisor_failed",
            "detail": why,
            "stop": _abandon(state, report, why),
        }
    elif report["state"] in ("stopping", "stopped"):
        # Ready, then gone before the start returned: not a backend to test.
        report = _wait_report(
            state.folder, index, supervisor, frozenset({"stopped"}), stop_budget(0) + 30
        ) or {**report, "stop": {"how": "forced", "detail": "no stop report"}}
        report = {
            **report,
            "state": "failed",
            "kind": "exited_after_ready",
            "detail": "the backend ended before the start returned",
        }
    run.update(
        {k: report[k] for k in ("state", "port", "supervisor", "backend", "stop") if k in report}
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


def _stop_current(state: SessionState, grace: float) -> int:
    run = state.current_run()
    if run is None:
        return DONE
    if "stop" not in run or run.get("state") in LIVE_STATES:
        index = run["index"]
        report = read_json(_run_file(state.folder, index)) or {}
        if report.get("state") in LIVE_STATES:
            request = {"grace": grace, "protect": requester_lineage()}
            write_json(_stop_file(state.folder, index), request)
            budget = stop_budget(grace) + SUPERVISOR_MARGIN_S
            done = _wait_report(state.folder, index, None, frozenset({"stopped", "failed"}), budget)
            if done is None:
                why = f"the supervisor did not report the stop within {budget:g} s"
                done = {**report, "state": "stopped", "stop": _abandon(state, report, why)}
            report = done
        run.update({k: report[k] for k in ("state", "stop") if k in report})
        state.save()
    reasons = stop_reasons(run)
    _say(f"stop {run['index']} ({run['profile']}): {json.dumps(run.get('stop'))}")
    for reason in reasons:
        _say(f"  unclean: {reason}")
    return DEFECT if reasons else DONE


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
    try:
        state = SessionState.create(folder, leg=args.leg, backend_argv=argv)
    except ValueError as exc:
        _say(str(exc))
        return DEFECT
    state.data["port"] = args.port
    return _launch(state, args.profile, args.ready_timeout, args.port, 0.0)


# The network classes a provisioning step can meet outside `fetch_pinned`'s own
# classification: INFRA, like the ones it classifies.
_NETWORK_ERRORS = (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException)


LISTINGS = BACKEND / "tests" / "quality" / "fixtures" / "hub_listings.json"


def _listing(spec) -> list[str] | None:
    """The repository's recorded file listing at its pin, when it is recorded."""
    entry = (read_json(LISTINGS) or {}).get(spec.key) or {}
    if (entry.get("repo"), entry.get("revision")) != (spec.repo, spec.revision):
        return None
    return entry.get("files")


def _provision_one(state: SessionState, api: BackendApi, spec, args) -> None:
    """One model, `--mode download` (the app's own download path, a user's
    row) or `--mode pin` (the pinned files and a PUT, no capability computed);
    provision.py says what each leaves."""
    key = spec.key
    drift: list[str] = []
    if state.leg not in spec.legs:
        detail = f"{key} runs on {sorted(spec.legs)}, not on this session's leg {state.leg}"
        state.add_defect("provision", "model_not_on_leg", detail, model=key)
        return
    try:
        if args.mode == "download":
            outcome = download_through_app(
                api, spec, state.root, args.hub_url, retries=args.retries, listing=_listing(spec)
            )
            folder, row, drift = outcome.folder, outcome.row, outcome.drift
        else:
            folder = fetch_pinned(spec, state.root, args.hub_url, retries=args.retries)
            row = flip_catalog_row(api, spec, folder)
    except InfraError as exc:
        state.add_infra("provision", str(exc), model=key)
    except PinnedWeightsInvalid as exc:
        state.add_defect("provision", "pinned_weights_invalid", str(exc), model=key)
    except CatalogRowMissing as exc:
        state.add_defect("provision", "catalog_row_missing", str(exc), model=key)
    except AppDownloadFailed as exc:
        state.add_defect("provision", "app_download_failed", str(exc), model=key)
    except SessionError as exc:
        state.add_defect("provision", "backend_refused", str(exc), model=key)
    except _NETWORK_ERRORS as exc:
        state.add_infra("provision", f"{type(exc).__name__}: {exc}", model=key)
    except Exception as exc:  # anything else (a ProvisionError, a bug): recorded, never lost
        state.add_defect("provision", "provision_failed", f"{type(exc).__name__}: {exc}", model=key)
    else:
        if drift:
            # D1b: the Hub serves other bytes than the pin. The model is kept
            # out: its row was finalized on bytes the gate never calibrated.
            state.data.setdefault("drift", []).append(
                {
                    "model": key,
                    "files": drift,
                    "detail": f"{spec.repo} moved on since {spec.revision}: {drift}",
                }
            )
            _say(f"{key}: the repository moved on since the pin ({drift}); refresh the pin")
            return
        if args.mode == "download":
            # D2: what the matrix declares, the app must have granted the row.
            for problem in capability_problems(spec, row):
                state.add_defect("provision", "capability_mismatch", problem, model=key)
        state.data["models"][key] = {
            "row_id": row["id"],
            "link": str(folder),
            "repo": spec.repo,
            "revision": spec.revision,
            "mode": args.mode,
            "params_b": spec.params_b,
            "capabilities": sorted(spec.capabilities),
            "row_capabilities": granted_capabilities(row),
            "files": {
                f.name: {
                    "sha256": f.sha256,
                    "git_blob": f.git_blob,
                    "size": (folder / f.name).stat().st_size,
                }
                for f in spec.files
            },
        }
        _say(f"provisioned {key} ({args.mode}) on row {row['id']} from {folder}")


def cmd_provision(args) -> int:
    state = SessionState.load(Path(args.dir))
    run = state.current_run()
    if run is None or run.get("state") != "ready":
        state.add_defect("provision", "no_backend", "no backend ready: `start` first")
        state.save()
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
    api = state.api(run["url"])
    for key in args.model:
        _provision_one(state, api, specs[key], args)
        state.save()
    if any(d.get("model") in args.model for d in state.data["defects"]):
        return DEFECT
    if any(i.get("model") in args.model for i in state.data["infra"]):
        return INFRA_FAILURE
    if any(d.get("model") in args.model for d in state.data.get("drift", [])):
        return DEFECT  # D1b: refresh the pin; running again changes nothing
    return DONE


def cmd_profile(args) -> int:
    state = SessionState.load(Path(args.dir))
    previous = state.current_run()
    stopped = _stop_current(state, args.grace)
    timeout = previous["ready_timeout"] if previous else READY_TIMEOUT_S
    port = state.data.get("port", CANONICAL_PORT)
    started = _launch(state, args.name, timeout, port, DATA_DIR_RETRY_S)
    if started != DONE:
        return started
    lost = _check_models(state, state.api(state.current_run()["url"]))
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
    leg = state.leg if state else None
    matrix, matrix_error = [], None
    try:
        specs = load_model_specs(json.loads(Path(args.models).read_text(encoding="utf-8")))
        named = args.model or [k for k, spec in specs.items() if leg in spec.legs]
        unknown = sorted(set(named) - set(specs))
        if unknown:
            raise ModelSpecError(f"models {unknown} are not in it")
        matrix = [(key, profile) for key in named for profile in specs[key].profiles_on(leg)]
    except (OSError, ValueError) as exc:
        matrix_error = f"the models file {args.models} is unreadable: {exc}"
    armed, ledger_error = set(), None
    if args.ledger:
        try:
            armed = armed_gates(json.loads(Path(args.ledger).read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            ledger_error = f"the ledger {args.ledger} is unreadable: {exc}"
    status = compute_status(
        state.data if state else None,
        state.collect_runs() if state else [],
        armed,
        ledger_applied=bool(args.ledger) and ledger_error is None,
        matrix=matrix,
        restricted=bool(args.model),
    )
    if matrix_error:  # without the leg's matrix, a PASS would mean nothing
        status["status"] = GATE_RED
        status["reasons"].append(matrix_error)
    if ledger_error:  # without its gates, a PASS would mean nothing
        status["status"] = GATE_RED
        status["reasons"].append(ledger_error)
    write_status(status, args.out)
    ledger = status["ledger"]
    _say(
        f"{status['status']} ({args.out}); ledger "
        + (f"applied, {ledger['armed']} armed triplets" if ledger["applied"] else "not applied")
    )
    for reason in status["reasons"]:
        _say(f"  red: {reason}")
    return {PASS: DONE, GATE_RED: DEFECT, INFRA: INFRA_FAILURE, PASS_RESTRICTED: RESTRICTED}[
        status["status"]
    ]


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
    provision.add_argument(
        "--mode",
        choices=("download", "pin"),
        default="download",
        help="download: the app's own download path, a user's row (default); "
        "pin: the pinned files and a PUT, no capability computed (local runs)",
    )

    profile = command("profile", cmd_profile, "restart the backend on the same root")
    profile.add_argument("name", choices=sorted(PROFILES))
    profile.add_argument("--grace", type=float, default=stop_grace_seconds())

    stop = command("stop", cmd_stop, "stop the backend the way Electron does")
    stop.add_argument("--grace", type=float, default=stop_grace_seconds())

    status = command("status", cmd_status, "write n1-status-<leg>.json")
    status.add_argument("--out", required=True)
    status.add_argument("--models", required=True, help="the models file: the leg's matrix")
    status.add_argument(
        "--model",
        action="append",
        help="cover only these models (a local run; the status says it is restricted)",
    )
    ledger = status.add_mutually_exclusive_group(required=True)
    ledger.add_argument("--ledger", help="the calibration ledger: its armed gates apply")
    ledger.add_argument(
        "--no-ledger", action="store_true", help="apply no gate (the status says so)"
    )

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
