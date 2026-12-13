"""A backend process, started and stopped through the launcher contract.

`backend/run.py` (from sources or frozen) writes newline-delimited JSON
events on stdout, mixed with log lines: `starting`, `phase`, `ready` with the
port it bound, `shutdown`, or `startup_error` with a code. The session reads
those events, never a port it guessed. It stops the backend the way Electron
does (`frontend/src/utils/backendShutdown.js`): it closes the backend's stdin
(`ERUDI_WATCH_STDIN=1`), waits as long as Electron waits
(`backend/tests/fixtures/shutdown_budget.json`), then kills the process tree.

Afterwards nothing the backend started may still run: the session looks for
the backend's descendants it saw before the stop, and for any process whose
command line names the session's data root (the embedded postgres, which
`pg_ctl` detaches from the backend, carries `-D <root>/data/...`; a llama.cpp
child carries `-m <root>/pinned/...`). Each one found is an orphan: recorded,
then ended.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BUDGET = Path(__file__).resolve().parents[2] / "fixtures" / "shutdown_budget.json"
# run.py waits up to 300 s for a first start (initdb); the session a minute more.
READY_TIMEOUT_S = 360.0
# A child the backend stopped may take a moment to leave the process table.
ORPHAN_SETTLE_S = 5.0


def stop_grace_seconds() -> float:
    """Electron's wait before its hard kill: longer than the backend can take
    to stop on its own, so a forced stop is always a backend that hung."""
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    return budget["electron"]["backend_shutdown_grace_ms"] / 1000


class StartupFailure(Exception):
    """The backend never reported `ready`.

    `kind`: `startup_error` (the launcher's event, `code` set),
    `exited_before_ready`, `ready_timeout` or `spawn_failed`.
    """

    def __init__(self, kind: str, detail: str, code: str | None = None):
        super().__init__(f"{kind}{f' {code}' if code else ''}: {detail}")
        self.kind = kind
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    command: str


class ProcessListingError(OSError):
    """The system gave no process listing: no orphan can be ruled out."""


def list_processes() -> list[Proc]:
    """Every process of the machine with its parent and command line."""
    if os.name == "nt":
        script = (
            "Get-CimInstance Win32_Process | ForEach-Object "
            "{ '{0}`t{1}`t{2}' -f $_.ProcessId, $_.ParentProcessId, $_.CommandLine }"
        )
        argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]
    else:
        argv = ["ps", "-A", "-ww", "-o", "pid=", "-o", "ppid=", "-o", "command="]
    try:
        done = subprocess.run(argv, capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProcessListingError(f"{argv[0]}: {exc}") from exc
    if done.returncode != 0:
        raise ProcessListingError(f"{argv[0]} exited with code {done.returncode}")
    procs = []
    for line in done.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split("\t", 2) if os.name == "nt" else line.split(None, 2)
        if len(parts) < 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
            continue
        command = parts[2].strip() if len(parts) > 2 else ""
        procs.append(Proc(int(parts[0]), int(parts[1]), command))
    return procs


def descendants(pid: int, procs: list[Proc]) -> list[Proc]:
    children: dict[int, list[Proc]] = {}
    for proc in procs:
        children.setdefault(proc.ppid, []).append(proc)
    found, queue = [], [pid]
    while queue:
        for child in children.get(queue.pop(), []):
            if child.pid != pid and child not in found:
                found.append(child)
                queue.append(child.pid)
    return found


def kill_pids(pids: list[int]) -> None:
    for pid in pids:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=60
            )
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass  # already gone: what the kill wanted


def _normalized(text: str) -> str:
    return text.replace("/", "\\").lower() if os.name == "nt" else text


def _ancestors(procs: list[Proc]) -> set[int]:
    """This process and its parents: the session itself never counts."""
    by_pid = {proc.pid: proc for proc in procs}
    pid, seen = os.getpid(), set()
    while pid and pid not in seen:
        seen.add(pid)
        pid = by_pid[pid].ppid if pid in by_pid else 0
    return seen


def find_orphans(root: Path, watched: list[Proc]) -> list[Proc]:
    """What still runs of the backend's processes: a descendant seen before
    the stop that is still alive with the same command line, or any process
    whose command line names the data root."""
    procs = list_processes()
    excluded = _ancestors(procs)
    marker = _normalized(str(root))
    seen_before = {(proc.pid, proc.command) for proc in watched}
    return [
        proc
        for proc in procs
        if proc.pid not in excluded
        and (marker in _normalized(proc.command) or (proc.pid, proc.command) in seen_before)
    ]


def end_orphans(
    root: Path, watched: list[Proc], settle: float = ORPHAN_SETTLE_S
) -> list[dict[str, Any]]:
    """Find the orphans, end them, and say which they were. A process still
    exiting when the backend ended is given `settle` seconds to go; one the
    session cannot see for want of a process listing counts as an orphan."""
    deadline = time.monotonic() + settle
    try:
        orphans = find_orphans(root, watched)
        while orphans and time.monotonic() < deadline:
            time.sleep(0.5)
            orphans = find_orphans(root, watched)
    except ProcessListingError as exc:
        return [{"pid": None, "command": f"no orphan can be ruled out: {exc}"}]
    kill_pids([proc.pid for proc in orphans])
    return [{"pid": proc.pid, "command": proc.command[:500]} for proc in orphans]


class BackendProcess:
    """One backend process: its events, its readiness, its stop."""

    def __init__(self, argv: list[str], env: dict[str, str], log_path: Path, cwd: Path):
        self.argv = list(argv)
        self.env = env
        self.log_path = log_path
        self.cwd = cwd
        self.events: list[dict[str, Any]] = []
        self._changed = threading.Condition()
        self._reader: threading.Thread | None = None
        self.proc: subprocess.Popen | None = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def start(self) -> None:
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True  # the hard kill takes its whole group
        try:
            self.proc = subprocess.Popen(
                self.argv,
                cwd=self.cwd,
                env=self.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                **kwargs,
            )
        except OSError as exc:
            raise StartupFailure("spawn_failed", f"{self.argv[0]}: {exc}") from exc
        self._reader = threading.Thread(target=self._read, name="backend-stdout", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("ab") as log:
            for raw in self.proc.stdout:
                log.write(raw)
                log.flush()
                event = _event(raw)
                if event is not None:
                    with self._changed:
                        self.events.append(event)
                        self._changed.notify_all()
        with self._changed:
            self._changed.notify_all()

    def poll(self) -> int | None:
        return self.proc.poll() if self.proc else None

    def wait_ready(self, timeout: float = READY_TIMEOUT_S) -> int:
        """The port of the `ready` event; StartupFailure otherwise."""
        deadline = time.monotonic() + timeout
        seen = 0
        with self._changed:
            while True:
                for event in self.events[seen:]:
                    if event["event"] == "ready" and isinstance(event.get("port"), int):
                        return event["port"]
                    if event["event"] == "startup_error":
                        raise StartupFailure(
                            "startup_error", str(event.get("message", "")), str(event.get("code"))
                        )
                seen = len(self.events)
                reader_done = self._reader is not None and not self._reader.is_alive()
                if reader_done and self.poll() is not None:
                    raise StartupFailure(
                        "exited_before_ready",
                        f"the backend exited with code {self.poll()} before `ready`",
                    )
                left = deadline - time.monotonic()
                if left <= 0:
                    raise StartupFailure("ready_timeout", f"no `ready` within {timeout:g} s")
                self._changed.wait(min(left, 0.5))

    def snapshot(self) -> list[Proc]:
        """The backend's descendants now; none known without a listing (the
        sweep by data root, and its own listing failure, still apply)."""
        if not self.pid:
            return []
        try:
            return descendants(self.pid, list_processes())
        except ProcessListingError:
            return []

    def stop(self, grace: float) -> dict[str, Any]:
        """Close stdin, wait `grace` seconds, then kill the tree."""
        assert self.proc is not None
        started = time.monotonic()
        if self.proc.poll() is not None:
            how = "already_exited"
        else:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except OSError:
                pass  # a stdin already broken: the wait below still bounds the stop
            try:
                self.proc.wait(timeout=grace)
                how = "graceful"
            except subprocess.TimeoutExpired:
                how = "forced"
                self.kill_tree()
                self.proc.wait(timeout=60)
        if self._reader is not None:
            self._reader.join(timeout=10)
        return {
            "how": how,
            "returncode": self.proc.returncode,
            "shutdown_event": any(event["event"] == "shutdown" for event in self.events),
            "seconds": round(time.monotonic() - started, 2),
        }

    def kill_tree(self) -> None:
        assert self.proc is not None
        if os.name == "nt":
            kill_pids([self.proc.pid])  # taskkill /T: the tree, as Electron's hard kill
            return
        tree = [proc.pid for proc in self.snapshot()]
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            pass  # the group is gone already
        kill_pids(tree)


def _event(raw: bytes) -> dict[str, Any] | None:
    line = raw.decode("utf-8", "replace").strip()
    if not line.startswith("{"):
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return None
    if isinstance(event, dict) and isinstance(event.get("event"), str):
        return event
    return None
