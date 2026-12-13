#!/usr/bin/env python3
"""Launch the PACKAGED Electron app on a runner, prove it comes up, close it.

The full-app smoke (app-build-smoke.yml) boots the bundled backend executable on
its own; this script launches the whole packaged app (Electron main process, which
spawns that backend) and checks, in order:

  1. the app starts with `--remote-debugging-port=0`; Chromium writes the port it
     got to `<root>/electron/DevToolsActivePort` (the user data folder main.js
     moves under ERUDI_DATA_ROOT), and `GET /json/version` answers on plain HTTP
     with an Electron user agent;
  2. the backend the app spawned: its port is read from the app log line
     `Backend reported ready on port N` (`<root>/logs/erudi-backend.log`), and
     `/erudi/health/` answers there with `status` and `db` both `ok`;
  3. the app closes the way the OS closes it (page close on Windows and Linux,
     SIGTERM, a non-forced `taskkill` on Windows), so main's `before-quit` stops
     the backend and its PostgreSQL: the app log says `Stopping backend process
     before quit`, the health route no longer answers and no `postmaster.pid` is
     left under the data root. Every stage waits longer than Electron itself waits
     for the backend (shutdown_budget.json), so an escalation never cuts the
     backend's own shutdown short.

The app runs against a throwaway data root (ERUDI_DATA_ROOT: data, logs and
Electron's folders all live under it), never the runner's real home. All
durations count from the moment the app is started.

Stdlib only. Everything is printed with timestamps so a CI log alone shows where
a run stopped; a short Markdown summary goes to --summary-file (the workflow
passes $GITHUB_STEP_SUMMARY) and a JSON result to --result-file.

Usage:
    python scripts/ci/launch_packaged_app.py <app-executable> --data-root <dir>
        [--xvfb] [--summary-file F] [--result-file F]

Exit codes: 0 = launched, answered, closed cleanly; 1 = any of those failed.
"""

import argparse
import dataclasses
import json
import os
import pathlib
import select
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HEALTH_PATH = "/erudi/health/"
READY_MARKER = "Backend reported ready on port "
STOP_MARKER = "Stopping backend process before quit"
SHUTDOWN_BUDGET = (
    pathlib.Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "shutdown_budget.json"
)
GRACE_MARGIN_SECONDS = 10
PLATFORM = sys.platform
_T0 = time.monotonic()


def log(message: str) -> None:
    print(f"[launch +{time.monotonic() - _T0:6.1f}s] {message}", flush=True)


def electron_grace_seconds() -> float:
    """How long Electron waits for the backend before its own hard kill."""
    data = json.loads(SHUTDOWN_BUDGET.read_text(encoding="utf-8"))
    return data["electron"]["backend_shutdown_grace_ms"] / 1000


def default_grace() -> float:
    """Seconds to wait after each quit request: Electron's own wait plus a margin."""
    return electron_grace_seconds() + GRACE_MARGIN_SECONDS


@dataclasses.dataclass
class PollResult:
    ok: bool
    elapsed: float
    status: int | None = None
    body: str = ""
    detail: str = ""
    port: int | None = None


def poll_http(
    url, timeout, interval=0.5, alive=None, request_timeout=3.0, accept=None
) -> PollResult:
    """GET `url` until it answers 200 (and `accept(body)` is true) or `timeout`
    seconds pass. urllib follows redirects. `alive`, when given, is called between
    attempts: a false answer (the app has exited) ends the wait at once.
    """
    start = time.monotonic()
    detail = "no attempt made"
    while True:
        if alive is not None and not alive():
            return PollResult(False, time.monotonic() - start, detail="app exited while waiting")
        try:
            with urllib.request.urlopen(url, timeout=request_timeout) as response:
                body = response.read(65536).decode("utf-8", "replace")
                if response.status != 200:
                    detail = f"HTTP {response.status}"
                elif accept is not None and not accept(body):
                    detail = f"unexpected body: {body.strip()[:200]}"
                else:
                    return PollResult(True, time.monotonic() - start, response.status, body)
        except urllib.error.HTTPError as error:
            detail = f"HTTP {error.code}"
        except (urllib.error.URLError, OSError, ValueError) as error:
            detail = f"{type(error).__name__}: {error}"
        if time.monotonic() - start >= timeout:
            return PollResult(False, time.monotonic() - start, detail=detail)
        time.sleep(interval)


def wait_for(read, timeout, interval=0.3, alive=None):
    """Call `read()` until it returns something other than None; None on timeout
    or when the app has exited."""
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if value is not None:
            return value
        if (alive is not None and not alive()) or time.monotonic() >= deadline:
            return None
        time.sleep(interval)


def read_devtools_port(data_root) -> int | None:
    """The port Chromium bound for --remote-debugging-port=0 (first line of
    DevToolsActivePort in the user data folder, `<root>/electron`)."""
    try:
        text = (pathlib.Path(data_root) / "electron" / "DevToolsActivePort").read_text()
        return int(text.splitlines()[0])
    except (OSError, ValueError, IndexError):
        return None


def app_log_path(data_root) -> pathlib.Path:
    return pathlib.Path(data_root) / "logs" / "erudi-backend.log"


def read_app_log(data_root) -> str:
    try:
        return app_log_path(data_root).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def read_backend_port(data_root) -> int | None:
    """The port named by the last `Backend reported ready on port N` app log line."""
    port = None
    for line in read_app_log(data_root).splitlines():
        if READY_MARKER in line:
            tail = line.split(READY_MARKER, 1)[1]
            digits = "".join(ch for ch in tail.split(";")[0] if ch.isdigit())
            port = int(digits) if digits else port
    return port


def health_ok(body: str) -> bool:
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return data.get("status") == "ok" and data.get("db") == "ok"


def is_electron(body: str) -> bool:
    try:
        return "Electron/" in json.loads(body).get("User-Agent", "")
    except ValueError:
        return False


def process_group_kwargs() -> dict:
    """Popen options that put the app in a group of its own."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree(proc) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def close_pages(cdp_port: int) -> None:
    """Close every page target over the DevTools HTTP endpoint.

    On Windows and Linux the last window closing quits the app (main.js,
    `window-all-closed`), which runs its graceful backend shutdown. macOS keeps
    an app alive without a window, so it never uses this.
    """
    if not isinstance(cdp_port, int) or cdp_port <= 0:
        raise ValueError(f"no DevTools port to close pages on: {cdp_port!r}")
    base = f"http://127.0.0.1:{cdp_port}"
    with urllib.request.urlopen(f"{base}/json/list", timeout=5) as response:
        targets = json.loads(response.read())
    for target in targets:
        if target.get("type") == "page":
            try:
                with urllib.request.urlopen(f"{base}/json/close/{target['id']}", timeout=5):
                    pass
            except OSError:
                # The app may exit while answering its last close request.
                pass


def _taskkill(proc) -> None:
    # No /F: a close request, not a termination (a hard kill would skip the
    # backend's lifespan).
    subprocess.run(
        ["taskkill", "/PID", str(proc.pid), "/T"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _sigterm(proc) -> None:
    # The app's pid only: the process group would take the backend down hard.
    os.kill(proc.pid, signal.SIGTERM)


def shutdown_stages(platform: str, cdp_port: int | None):
    """The graceful ways to ask the app to quit, gentlest first.

    Electron on POSIX turns SIGTERM into app.quit(), hence before-quit. macOS
    has no page-close stage: closing the last window never quits there.
    """
    # Without a DevTools port (the app never published one) there is no page to
    # close: the OS-level stages still run.
    close = [("cdp-close-pages", lambda proc: close_pages(cdp_port))] if cdp_port else []
    if platform == "win32":
        return [*close, ("taskkill", _taskkill)]
    if platform == "darwin":
        return [("sigterm", _sigterm)]
    return [*close, ("sigterm", _sigterm)]


@dataclasses.dataclass
class StopResult:
    stage: str
    graceful: bool
    elapsed: float
    errors: list = dataclasses.field(default_factory=list)


def stop_app(proc, stages, grace: float) -> StopResult:
    """Run each stage, waiting `grace` seconds for the exit after it; kill last."""
    start = time.monotonic()
    errors = []
    if proc.poll() is not None:
        return StopResult("already-exited", True, 0.0)
    for name, action in stages:
        log(f"shutdown stage: {name}")
        try:
            action(proc)
        except Exception as error:  # a stage that cannot run must not stop the ladder
            errors.append(f"{name}: {type(error).__name__}: {error}")
            log(f"shutdown stage {name} failed: {error}")
        try:
            proc.wait(timeout=grace)
            return StopResult(name, True, time.monotonic() - start, errors)
        except subprocess.TimeoutExpired:
            log(f"app still running {grace:g}s after {name}")
    log("app ignored every graceful stage: killing its process tree")
    kill_tree(proc)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        errors.append("kill: process still alive after 30s")
    return StopResult("kill", False, time.monotonic() - start, errors)


def leftover_postmasters(data_root) -> list:
    """`postmaster.pid` files left under the data root (PostgreSQL removes its own
    on a clean stop)."""
    return sorted(pathlib.Path(data_root).rglob("postmaster.pid"))


def render_summary(result: dict) -> str:
    def seconds(key):
        return f"{result[key]:.1f} s" if result.get(key) is not None else "not reached"

    lines = [
        f"### Packaged app launch ({result.get('os', '?')}, advisory)",
        "",
        f"- Launched: {'yes' if result.get('launched') else 'no'}",
        f"- Time to /json/version: {seconds('cdp_seconds')}",
        f"- Backend health: {seconds('health_seconds')}"
        + (f" (port {result['health_port']})" if result.get("health_port") else ""),
        f"- Clean shutdown: {'yes' if result.get('shutdown_clean') else 'no'}"
        + (
            f" (stage {result['shutdown_stage']}, {result['shutdown_seconds']:.1f} s)"
            if result.get("shutdown_stage")
            else ""
        ),
        f"- Graceful backend stop logged: {'yes' if result.get('backend_stop_logged') else 'no'}",
    ]
    if result.get("leftover_postmasters"):
        lines.append(f"- Leftover postmaster.pid: {', '.join(result['leftover_postmasters'])}")
    for error in result.get("errors", []):
        lines.append(f"- Error: {error}")
    return "\n".join(lines) + "\n"


def _start_xvfb():
    """Start Xvfb on a display it picks itself (-displayfd); return (proc, display)."""
    xvfb = shutil.which("Xvfb")
    if not xvfb:
        raise RuntimeError("Xvfb is not installed (apt-get install xvfb)")
    read_fd, write_fd = os.pipe()
    proc = subprocess.Popen(
        [xvfb, "-displayfd", str(write_fd), "-screen", "0", "1280x1024x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        pass_fds=(write_fd,),
    )
    os.close(write_fd)
    try:
        ready, _, _ = select.select([read_fd], [], [], 20)
        number = os.read(read_fd, 32).decode().strip() if ready else ""
    finally:
        os.close(read_fd)
    if not number.isdigit():
        proc.kill()
        raise RuntimeError(f"Xvfb gave no display number within 20s (exit {proc.poll()})")
    return proc, f":{number}"


def _tail(path: pathlib.Path, lines: int = 60) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(unreadable)"


def _write(path, text, mode) -> None:
    if path:
        with open(path, mode, encoding="utf-8") as handle:
            handle.write(text)


def _check_launch(proc, started, data_root, args, result) -> None:
    """Steps 1 and 2: the DevTools endpoint, then the backend's health."""
    alive = lambda: proc.poll() is None  # noqa: E731
    port = wait_for(lambda: read_devtools_port(data_root), args.cdp_timeout, alive=alive)
    if port is None:
        result["errors"].append("DevToolsActivePort never appeared")
        log("DevToolsActivePort never appeared")
    else:
        result["cdp_port"] = port
        left = max(1.0, args.cdp_timeout - (time.monotonic() - started))
        cdp = poll_http(f"http://127.0.0.1:{port}/json/version", left, alive=alive)
        if cdp.ok and not is_electron(cdp.body):
            cdp.ok, cdp.detail = False, f"not an Electron user agent: {cdp.body.strip()[:200]}"
        if cdp.ok:
            result["cdp_seconds"] = round(time.monotonic() - started, 1)
            log(f"/json/version answered on {port} at +{result['cdp_seconds']}s")
        else:
            result["errors"].append(f"/json/version: {cdp.detail}")
            log(f"/json/version FAILED: {cdp.detail}")

    backend_port = wait_for(lambda: read_backend_port(data_root), args.health_timeout, alive=alive)
    if backend_port is None:
        result["errors"].append(f"app log never said '{READY_MARKER}N'")
        log(f"app log never said '{READY_MARKER}N'")
        return
    health = poll_http(
        f"http://127.0.0.1:{backend_port}{HEALTH_PATH}",
        args.health_poll_timeout,
        alive=alive,
        accept=health_ok,
    )
    if health.ok:
        result["health_seconds"] = round(time.monotonic() - started, 1)
        result["health_port"] = backend_port
        log(f"backend health ok on {backend_port} at +{result['health_seconds']}s")
    else:
        result["errors"].append(f"backend health: {health.detail}")
        log(f"backend health FAILED: {health.detail}")


def _check_shutdown(proc, data_root, args, result) -> None:
    """Step 3: close the app, then look for what it must not leave behind."""
    stages = shutdown_stages(PLATFORM, result.get("cdp_port") or read_devtools_port(data_root))
    stop = stop_app(proc, stages, args.grace)
    result["shutdown_stage"] = stop.stage
    result["shutdown_seconds"] = round(stop.elapsed, 1)
    result["errors"].extend(stop.errors)
    log(f"app closed through {stop.stage} in {stop.elapsed:.1f}s (graceful={stop.graceful})")

    result["backend_stop_logged"] = STOP_MARKER in read_app_log(data_root)
    log(f"'{STOP_MARKER}' in the app log: {result['backend_stop_logged']}")

    backend_gone = True
    if result["health_port"]:
        url = f"http://127.0.0.1:{result['health_port']}{HEALTH_PATH}"
        deadline = time.monotonic() + 15  # the backend's own moment to release the port
        while poll_http(url, timeout=0, request_timeout=2.0).ok and time.monotonic() < deadline:
            time.sleep(1)
        backend_gone = not poll_http(url, timeout=0, request_timeout=2.0).ok
        if not backend_gone:
            result["errors"].append("backend still answers after the app exited")
    leftovers = leftover_postmasters(data_root)
    result["leftover_postmasters"] = [str(p) for p in leftovers]
    if leftovers:
        result["errors"].append("postmaster.pid left behind")
    if not result["backend_stop_logged"]:
        result["errors"].append(f"app log lacks '{STOP_MARKER}': the graceful path did not run")
    result["shutdown_clean"] = (
        stop.graceful and backend_gone and not leftovers and result["backend_stop_logged"]
    )


def run(args) -> dict:
    result = {
        "os": {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}.get(
            sys.platform, sys.platform
        ),
        "launched": False,
        "cdp_port": None,
        "cdp_seconds": None,
        "health_seconds": None,
        "health_port": None,
        "shutdown_clean": False,
        "shutdown_stage": None,
        "shutdown_seconds": None,
        "backend_stop_logged": False,
        "leftover_postmasters": [],
        "errors": [],
    }
    data_root = pathlib.Path(args.data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    output_log = data_root / "launch-output.log"

    env = dict(os.environ)
    env["ERUDI_DATA_ROOT"] = str(data_root)
    env.setdefault("ERUDI_FORCE_CPU", "1")  # no GPU on the runner
    env.setdefault("ERUDI_LOG_LEVEL", "DEBUG")

    xvfb = None
    if args.xvfb:
        try:
            xvfb, display = _start_xvfb()
            env["DISPLAY"] = display
            log(f"Xvfb up on {display}")
        except (RuntimeError, OSError) as error:
            result["errors"].append(f"xvfb: {error}")
            return result

    command = [args.exe, *args.arg, "--remote-debugging-port=0"]
    log(f"launching: {' '.join(command)}")
    log(f"ERUDI_DATA_ROOT={data_root}")
    proc = None
    try:
        with open(output_log, "wb") as sink:
            try:
                started = time.monotonic()
                proc = subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    **process_group_kwargs(),
                )
            except OSError as error:
                result["errors"].append(f"launch: {error}")
                return result
        result["launched"] = True
        log(f"app started, pid {proc.pid}")
        _check_launch(proc, started, data_root, args, result)
    finally:
        if proc is not None:
            _check_shutdown(proc, data_root, args, result)
        if xvfb is not None:
            xvfb.terminate()
            try:
                xvfb.wait(timeout=10)
            except subprocess.TimeoutExpired:
                xvfb.kill()
    if result["errors"]:
        log("--- app output (tail) ---")
        print(_tail(output_log), flush=True)
        for log_file in sorted(data_root.glob("logs/*.log")):
            log(f"--- {log_file.name} (tail) ---")
            print(_tail(log_file, 40), flush=True)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exe", help="the packaged app's executable")
    parser.add_argument("--arg", action="append", default=[], help="extra argument for the app")
    parser.add_argument("--data-root", required=True, help="throwaway ERUDI_DATA_ROOT")
    parser.add_argument("--cdp-timeout", type=float, default=120)
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=300,
        help="seconds, from the launch, for the app log to name the backend port",
    )
    parser.add_argument(
        "--health-poll-timeout",
        type=float,
        default=60,
        help="seconds, once the port is named, for /erudi/health/ to answer status and db ok",
    )
    parser.add_argument(
        "--grace",
        type=float,
        default=default_grace(),
        help="seconds to wait after each quit request (default: Electron's own wait + margin)",
    )
    parser.add_argument("--xvfb", action="store_true", help="start Xvfb and set DISPLAY (Linux)")
    parser.add_argument("--summary-file", default=os.environ.get("GITHUB_STEP_SUMMARY"))
    parser.add_argument("--result-file")
    args = parser.parse_args(argv)

    result = run(args)
    ok = (
        result["launched"]
        and result["cdp_seconds"] is not None
        and result["health_seconds"] is not None
        and result["shutdown_clean"]
    )
    summary = render_summary(result)
    print(summary, flush=True)
    _write(args.summary_file, summary, "a")
    _write(args.result_file, json.dumps(result, indent=2), "w")
    log("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
