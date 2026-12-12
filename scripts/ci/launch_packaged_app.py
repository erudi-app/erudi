#!/usr/bin/env python3
"""Launch the PACKAGED Electron app on a runner, prove it comes up, close it.

The full-app smoke (app-build-smoke.yml) boots the bundled backend executable on
its own; this script launches the whole packaged app (Electron main process, which
spawns that backend) and checks, in order:

  1. the app starts with --remote-debugging-port, and `GET /json/version` answers
     on plain HTTP (the Chromium DevTools endpoint a CDP driver connects to);
  2. the backend the app spawned answers its health route
     (`/erudi/health/`, redirects followed) on a port of the 27182-27199 window;
  3. the app closes the way a user closes it, so main's `before-quit` stops the
     backend and its PostgreSQL: after the exit, the backend's health route no
     longer answers and no `postmaster.pid` is left under the data root.

The app runs against a throwaway data root (ERUDI_DATA_ROOT: data, logs and
Electron's folders all live under it), never the runner's real home.

Stdlib only. Everything is printed with timestamps so a CI log alone shows where
a run stopped; a short Markdown summary goes to --summary-file (the workflow
passes $GITHUB_STEP_SUMMARY) and a JSON result to --result-file.

Usage:
    python scripts/ci/launch_packaged_app.py <app-executable> --data-root <dir>
        [--xvfb] [--cdp-port 9222] [--summary-file F] [--result-file F]

Exit codes: 0 = launched, answered, closed cleanly; 1 = any of those failed.
"""

import argparse
import dataclasses
import json
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

BACKEND_PORTS = range(27182, 27200)  # backend/run.py scans 27182-27199
HEALTH_PATH = "/erudi/health/"
_T0 = time.monotonic()


def log(message: str) -> None:
    print(f"[launch +{time.monotonic() - _T0:6.1f}s] {message}", flush=True)


@dataclasses.dataclass
class PollResult:
    ok: bool
    elapsed: float
    status: int | None = None
    body: str = ""
    detail: str = ""
    port: int | None = None


def poll_http(url, timeout, interval=0.5, alive=None, request_timeout=3.0) -> PollResult:
    """GET `url` until it answers 200 or `timeout` seconds pass.

    urllib follows redirects. `alive`, when given, is called between attempts:
    a false answer (the app has exited) ends the wait at once.
    """
    start = time.monotonic()
    detail = "no attempt made"
    while True:
        if alive is not None and not alive():
            return PollResult(False, time.monotonic() - start, detail="app exited while waiting")
        try:
            with urllib.request.urlopen(url, timeout=request_timeout) as response:
                body = response.read(65536).decode("utf-8", "replace")
                if response.status == 200:
                    return PollResult(True, time.monotonic() - start, response.status, body)
                detail = f"HTTP {response.status}"
        except urllib.error.HTTPError as error:
            detail = f"HTTP {error.code}"
        except (urllib.error.URLError, OSError, ValueError) as error:
            detail = f"{type(error).__name__}: {error}"
        if time.monotonic() - start >= timeout:
            return PollResult(False, time.monotonic() - start, detail=detail)
        time.sleep(interval)


def find_health(ports, timeout, interval=0.5, alive=None) -> PollResult:
    """Wait for the backend's health route on whichever port of `ports` answers."""
    start = time.monotonic()
    ports = list(ports)
    detail = "no port tried"
    while True:
        if alive is not None and not alive():
            return PollResult(False, time.monotonic() - start, detail="app exited while waiting")
        for port in ports:
            result = poll_http(
                f"http://127.0.0.1:{port}{HEALTH_PATH}", timeout=0, alive=None, request_timeout=2.0
            )
            if result.ok:
                result.port = port
                result.elapsed = time.monotonic() - start
                return result
            detail = f"port {port}: {result.detail}"
        if time.monotonic() - start >= timeout:
            return PollResult(False, time.monotonic() - start, detail=f"last {detail}")
        time.sleep(interval)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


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
    `window-all-closed`), which runs its graceful backend shutdown.
    """
    base = f"http://127.0.0.1:{cdp_port}"
    with urllib.request.urlopen(f"{base}/json/list", timeout=5) as response:
        targets = json.loads(response.read())
    for target in targets:
        if target.get("type") == "page":
            with urllib.request.urlopen(f"{base}/json/close/{target['id']}", timeout=5):
                pass


def shutdown_stages(platform: str, cdp_port: int):
    """The graceful ways to ask the app to quit, gentlest first."""
    stages = [("cdp-close-pages", lambda proc: close_pages(cdp_port))]
    if platform == "win32":
        # No /F: a close request, not a termination (a hard kill would skip
        # the backend's lifespan).
        stages.append(
            (
                "taskkill",
                lambda proc: subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                ),
            )
        )
        return stages
    if platform == "darwin":
        # Closing the last window leaves a macOS app running; Quit does not.
        stages.append(
            (
                "osascript-quit",
                lambda proc: subprocess.run(
                    ["osascript", "-e", 'tell application "Erudi" to quit'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=20,
                    check=False,
                ),
            )
        )
    stages.append(("sigterm", lambda proc: os.kill(proc.pid, signal.SIGTERM)))
    return stages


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

    launched = result.get("launched")
    lines = [
        f"### Packaged app launch ({result.get('os', '?')}, advisory)",
        "",
        f"- Launched: {'yes' if launched else 'no'}",
        f"- Time to /json/version: {seconds('cdp_seconds')}",
        f"- Backend health: {seconds('health_seconds')}"
        + (f" (port {result['health_port']})" if result.get("health_port") else ""),
        f"- Clean shutdown: {'yes' if result.get('shutdown_clean') else 'no'}"
        + (
            f" (stage {result['shutdown_stage']}, {result['shutdown_seconds']:.1f} s)"
            if result.get("shutdown_stage")
            else ""
        ),
    ]
    if result.get("leftover_postmasters"):
        lines.append(f"- Leftover postmaster.pid: {', '.join(result['leftover_postmasters'])}")
    for error in result.get("errors", []):
        lines.append(f"- Error: {error}")
    return "\n".join(lines) + "\n"


def _start_xvfb(display: str):
    xvfb = shutil.which("Xvfb")
    if not xvfb:
        raise RuntimeError("Xvfb is not installed (apt-get install xvfb)")
    proc = subprocess.Popen(
        [xvfb, display, "-screen", "0", "1280x1024x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    socket_path = pathlib.Path("/tmp/.X11-unix") / f"X{display.lstrip(':')}"
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if socket_path.exists():
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"Xvfb exited with {proc.returncode}")
        time.sleep(0.2)
    proc.kill()
    raise RuntimeError("Xvfb did not create its socket within 15s")


def _tail(path: pathlib.Path, lines: int = 60) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(unreadable)"


def _write(path, text, mode) -> None:
    if path:
        with open(path, mode, encoding="utf-8") as handle:
            handle.write(text)


def run(args) -> dict:
    result = {
        "os": {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}.get(
            sys.platform, sys.platform
        ),
        "launched": False,
        "cdp_seconds": None,
        "health_seconds": None,
        "health_port": None,
        "shutdown_clean": False,
        "shutdown_stage": None,
        "shutdown_seconds": None,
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
        env["DISPLAY"] = args.display
        try:
            xvfb = _start_xvfb(args.display)
            log(f"Xvfb up on {args.display}")
        except (RuntimeError, OSError) as error:
            result["errors"].append(f"xvfb: {error}")
            return result

    command = [args.exe, *args.arg, f"--remote-debugging-port={args.cdp_port}"]
    log(f"launching: {' '.join(command)}")
    log(f"ERUDI_DATA_ROOT={data_root}")
    proc = None
    try:
        with open(output_log, "wb") as sink:
            try:
                proc = subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.PIPE if args.stdin_quit else subprocess.DEVNULL,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    **process_group_kwargs(),
                )
            except OSError as error:
                result["errors"].append(f"launch: {error}")
                return result
        result["launched"] = True
        log(f"app started, pid {proc.pid}")
        alive = lambda: proc.poll() is None  # noqa: E731

        cdp = poll_http(
            f"http://127.0.0.1:{args.cdp_port}/json/version", args.cdp_timeout, alive=alive
        )
        if cdp.ok:
            result["cdp_seconds"] = round(cdp.elapsed, 1)
            log(f"/json/version answered after {cdp.elapsed:.1f}s: {cdp.body.strip()[:200]}")
        else:
            result["errors"].append(f"/json/version: {cdp.detail}")
            log(f"/json/version FAILED after {cdp.elapsed:.1f}s: {cdp.detail}")

        health = find_health(args.health_ports, args.health_timeout, alive=alive)
        if health.ok:
            result["health_seconds"] = round(health.elapsed, 1)
            result["health_port"] = health.port
            log(f"backend health answered on {health.port} after {health.elapsed:.1f}s")
        else:
            result["errors"].append(f"backend health: {health.detail}")
            log(f"backend health FAILED after {health.elapsed:.1f}s: {health.detail}")
    finally:
        if proc is not None:
            stages = shutdown_stages(sys.platform, args.cdp_port)
            if args.stdin_quit:
                stages = [("stdin-quit", _stdin_quit)]
            stop = stop_app(proc, stages, args.grace)
            result["shutdown_stage"] = stop.stage
            result["shutdown_seconds"] = round(stop.elapsed, 1)
            result["errors"].extend(stop.errors)
            log(
                f"app closed through {stop.stage} in {stop.elapsed:.1f}s (graceful={stop.graceful})"
            )
            backend_gone = True
            if result["health_port"]:
                # Give the backend its own moment to release the port.
                health_url = f"http://127.0.0.1:{result['health_port']}{HEALTH_PATH}"
                deadline = time.monotonic() + 15
                after = poll_http(health_url, timeout=0, request_timeout=2.0)
                while after.ok and time.monotonic() < deadline:
                    time.sleep(1)
                    after = poll_http(health_url, timeout=0, request_timeout=2.0)
                backend_gone = not after.ok
                if not backend_gone:
                    result["errors"].append("backend still answers after the app exited")
            leftovers = leftover_postmasters(data_root)
            result["leftover_postmasters"] = [str(p) for p in leftovers]
            if leftovers:
                result["errors"].append("postmaster.pid left behind")
            result["shutdown_clean"] = stop.graceful and backend_gone and not leftovers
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


def _stdin_quit(proc) -> None:
    proc.stdin.write(b"quit\n")
    proc.stdin.flush()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exe", help="the packaged app's executable")
    parser.add_argument("--arg", action="append", default=[], help="extra argument for the app")
    parser.add_argument("--data-root", required=True, help="throwaway ERUDI_DATA_ROOT")
    parser.add_argument("--cdp-port", type=int, default=9222)
    parser.add_argument(
        "--health-ports",
        type=lambda s: [int(p) for p in s.split(",")],
        default=list(BACKEND_PORTS),
    )
    parser.add_argument("--cdp-timeout", type=float, default=120)
    parser.add_argument("--health-timeout", type=float, default=300)
    parser.add_argument("--grace", type=float, default=45, help="seconds per shutdown stage")
    parser.add_argument("--xvfb", action="store_true", help="start Xvfb and set DISPLAY (Linux)")
    parser.add_argument("--display", default=":99")
    parser.add_argument("--summary-file", default=os.environ.get("GITHUB_STEP_SUMMARY"))
    parser.add_argument("--result-file")
    parser.add_argument("--stdin-quit", action="store_true", help=argparse.SUPPRESS)  # test hook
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
