#!/usr/bin/env python3
"""Boot smoke-test for the FROZEN backend.

Launches the PyInstaller-built backend executable and watches its stdout for the
newline-delimited JSON lifecycle events emitted by run.py. It is a pure boot
check — it does NOT load any model (inference spawns llama-server lazily, on the
first request). Success = the backend reaches `{"event": "ready"}` (embedded
PostgreSQL up + FastAPI lifespan complete). This is exactly the chain where the
mac packaging surfaced 7 freeze bugs; on Windows the risk is higher because
multiprocessing uses spawn (not fork).

Usage:
    python scripts/ci/smoke_boot.py <path-to-frozen-exe> [--port N]
        [--log-file PATH [--forbid-in-log TEXT ...] [--require-in-log TEXT ...]]

With --log-file, once the backend has reached `ready` and ended, the log file
must exist, contain none of the --forbid-in-log texts and every one of the
--require-in-log texts. The release builds' canary boot uses it to prove the release
backend ignores every seam variable: its backend.log (under ERUDI_DATA_ROOT)
must not say "inference mock active" nor "inference mock refused", and must say
"seam variable set but seam inactive" (src/core/build_flags.py), so a backend
that stopped checking cannot pass by saying nothing.

Exit codes: 0 = booted (ready seen, log clean), 1 = startup_error / timeout /
crash / log check failed.
Env: SMOKE_TIMEOUT (seconds, default 240).
"""

import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
from pathlib import Path


def boot_env(environ) -> dict:
    """The backend's environment: the caller's, with the CPU engine and
    unbuffered output unless the caller set them, and a session token of this
    boot's own, as the Electron app gives the backend it starts (#89): the boot
    then reads it the way a real one does, and does not log that it has none."""
    env = dict(environ)
    env.setdefault("ERUDI_FORCE_CPU", "1")  # no GPU on the runner — keep it explicit
    env.setdefault("PYTHONUNBUFFERED", "1")
    env["ERUDI_SESSION_TOKEN"] = secrets.token_urlsafe(32)
    return env


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Boot a frozen Erudi backend to 'ready'.")
    parser.add_argument("exe", help="the frozen backend executable")
    # Erudi's canonical port (digits of e); see backend/run.py
    parser.add_argument("--port", default="27182")
    parser.add_argument("--log-file", type=Path, help="the backend.log to read after the boot")
    parser.add_argument(
        "--forbid-in-log",
        action="append",
        default=[],
        metavar="TEXT",
        help="fail if the log file contains TEXT (repeatable)",
    )
    parser.add_argument(
        "--require-in-log",
        action="append",
        default=[],
        metavar="TEXT",
        help="fail unless the log file contains TEXT (repeatable)",
    )
    args = parser.parse_args(argv)
    if args.forbid_in_log and args.log_file is None:
        parser.error("--forbid-in-log needs --log-file")
    if args.require_in_log and args.log_file is None:
        parser.error("--require-in-log needs --log-file")
    return args


def log_errors(log_file: Path, forbidden, required=()) -> list[str]:
    """What the backend log says that it must not, or lacks (or that it is missing)."""
    if not log_file.is_file():
        return [f"log file not found at {log_file}: nothing to check"]
    text = log_file.read_text(encoding="utf-8", errors="replace")
    errors = []
    for needle in forbidden:
        lines = [line for line in text.splitlines() if needle in line]
        if lines:
            errors.append(f"{log_file} contains {needle!r}: {lines[0].strip()}")
    for needle in required:
        if needle not in text:
            errors.append(f"{log_file} does not contain {needle!r}")
    return errors


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    exe = args.exe
    port = args.port
    timeout = int(os.environ.get("SMOKE_TIMEOUT", "240"))

    if not os.path.exists(exe):
        print(f"SMOKE FAIL: exe not found at {exe}", flush=True)
        return 1

    env = boot_env(os.environ)

    print(f"SMOKE: launching {exe} --port {port} (timeout {timeout}s)", flush=True)
    proc = subprocess.Popen(
        [exe, "--port", port],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    # Watchdog: terminate the process after the timeout so the readline loop ends.
    timed_out = {"hit": False}

    def _kill_on_timeout():
        timed_out["hit"] = True
        proc.terminate()

    watchdog = threading.Timer(timeout, _kill_on_timeout)
    watchdog.start()

    ready = False
    failure = None
    try:
        for raw in proc.stdout:
            sys.stdout.write(raw)
            sys.stdout.flush()
            line = raw.strip()
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("event")
            if kind == "ready":
                ready = True
                break
            if kind == "startup_error":
                failure = f"startup_error: {event.get('code')} {event.get('message', '')}"
                break
    finally:
        watchdog.cancel()
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

    if ready:
        # Read after the process has ended, so every record is on disk.
        errors = (
            log_errors(args.log_file, args.forbid_in_log, args.require_in_log)
            if args.log_file
            else []
        )
        for error in errors:
            print(f"SMOKE FAIL: {error}", flush=True)
        if errors:
            return 1
        print("SMOKE PASS: backend reached 'ready'", flush=True)
        return 0
    if timed_out["hit"]:
        print(f"SMOKE FAIL: timed out after {timeout}s without 'ready'", flush=True)
        return 1
    print(f"SMOKE FAIL: {failure or 'backend exited before ready'}", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
