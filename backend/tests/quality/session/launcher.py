"""A backend process, started and stopped through the launcher contract.

`backend/run.py` (from sources or frozen) writes newline-delimited JSON
events on stdout, mixed with log lines: `starting`, `phase`, `ready` with the
port it bound, `shutdown`, or `startup_error` with a code. The session reads
those events, never a port it guessed. It stops the backend the way Electron
does (`frontend/src/utils/backendShutdown.js`): it closes the backend's stdin
(`ERUDI_WATCH_STDIN=1`), waits as long as Electron waits
(`backend/tests/fixtures/shutdown_budget.json`), then kills the process tree.

Afterwards nothing the backend started may still run: any process whose
command line names the session's data root (the embedded postgres, which
`pg_ctl` detaches from the backend, carries `-D <root>/data/...`; a llama.cpp
child carries `-m <root>/pinned/...`) is an orphan: recorded, then ended, a
postmaster by `pg_ctl stop -m immediate` first (a killed postmaster leaks its
SysV shared memory on macOS). A process whose command line does not name the
root (a console host, ...) is never touched.

No pid is ever killed on its number alone: the session keeps each process's
identity (pid and start time, as the process listing reports them) and a
fallback kill checks both first.
"""

from __future__ import annotations

import base64
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

BUDGET = Path(__file__).resolve().parents[2] / "fixtures" / "shutdown_budget.json"
# run.py waits up to 300 s for a first start (initdb); the session a minute more.
READY_TIMEOUT_S = 360.0
# The bounded waits of a stop, after the grace: they make up `stop_budget`.
LISTING_TIMEOUT_S = 30.0  # one process listing
KILL_WAIT_S = 60.0  # the backend's exit after the hard kill
READER_JOIN_S = 10.0  # the stdout reader, after the exit
ORPHAN_SETTLE_S = 5.0  # a child the backend stopped may take a moment to leave
PG_STOP_TIMEOUT_S = 30  # pg_ctl stop -m immediate -t <this>
# What run.py logs when it gives up waiting for its own shutdown (the hard
# limit, or a server loop that never began it): the database may not have
# stopped, so such a stop is never clean.
CUT_SHORT_MARKERS = ("Shutdown not finished", "did not start its shutdown")


def stop_grace_seconds() -> float:
    """Electron's wait before its hard kill: longer than the backend can take
    to stop on its own, so a forced stop is always a backend that hung."""
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    return budget["electron"]["backend_shutdown_grace_ms"] / 1000


def stop_budget(grace: float) -> float:
    """The longest a stop with this grace can take, the sweep included: the
    grace, the wait after the kill, the reader, the settle time, a pg_ctl
    stop, and the listings (the snapshot before the kill, the one of the
    kill, the first of the sweep and the last one the settle loop starts)."""
    return (
        grace
        + KILL_WAIT_S
        + READER_JOIN_S
        + ORPHAN_SETTLE_S
        + 1.0  # the settle loop's last pause
        + PG_STOP_TIMEOUT_S
        + 10.0  # pg_ctl's own start and exit
        + 4 * LISTING_TIMEOUT_S
    )


class StartupFailure(Exception):
    """The backend never reported `ready`.

    `kind`: `startup_error` (the launcher's event, `code` set),
    `exited_before_ready`, `exited_after_ready`, `ready_timeout` or
    `spawn_failed`.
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
    started: str
    command: str


class ProcessListingError(OSError):
    """The system gave no usable process listing: no orphan can be ruled out,
    and no pid can be checked before a kill."""


# Win32_Process through CIM, as JSON (a tab-separated format string would need
# PowerShell's double-quoted escapes, which the command line mangles): sent
# with -EncodedCommand, so nothing of it is quoted on the way.
_WINDOWS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$all = @(Get-CimInstance Win32_Process | ForEach-Object {
  $started = ''
  if ($_.CreationDate) { $started = $_.CreationDate.ToUniversalTime().ToString('o') }
  [pscustomobject]@{
    pid = [int64]$_.ProcessId
    ppid = [int64]$_.ParentProcessId
    cmd = [string]$_.CommandLine
    started = $started
  }
})
ConvertTo-Json -Compress -InputObject $all
"""


def parse_windows_listing(text: str) -> list[Proc]:
    """The processes of the Windows script's JSON (an array, or one object)."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ProcessListingError(f"the Windows process listing is not JSON: {exc}") from exc
    entries = [data] if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ProcessListingError("the Windows process listing is not a list")
    procs = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pid, ppid = entry.get("pid"), entry.get("ppid")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (pid, ppid)):
            continue
        procs.append(Proc(pid, ppid, str(entry.get("started") or ""), str(entry.get("cmd") or "")))
    if not procs:
        raise ProcessListingError("the Windows process listing parsed to no process")
    return procs


def parse_ps_listing(text: str) -> list[Proc]:
    """`ps -o pid= -o ppid= -o lstart= -o command=` under LC_ALL=C: a start
    time of five words (`Sat Dec 13 00:03:25 2026`) before the command."""
    procs = []
    for line in text.splitlines():
        parts = line.split(None, 7)
        if len(parts) < 7 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        command = parts[7].strip() if len(parts) > 7 else ""
        procs.append(Proc(int(parts[0]), int(parts[1]), " ".join(parts[2:7]), command))
    if not procs:
        raise ProcessListingError("the ps listing parsed to no process")
    return procs


def list_processes() -> list[Proc]:
    """Every process of the machine with its parent, start time and command
    line. A listing that cannot be read, or that misses the process asking
    for it, is an error: never an empty machine."""
    if os.name == "nt":
        encoded = base64.b64encode(_WINDOWS_SCRIPT.encode("utf-16-le")).decode("ascii")
        argv = ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
        env, parse = None, parse_windows_listing
    else:
        argv = ["ps", "-A", "-ww", "-o", "pid=", "-o", "ppid=", "-o", "lstart=", "-o", "command="]
        env, parse = {**os.environ, "LC_ALL": "C"}, parse_ps_listing
    try:
        done = subprocess.run(argv, capture_output=True, timeout=LISTING_TIMEOUT_S, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProcessListingError(f"{argv[0]}: {exc}") from exc
    if done.returncode != 0:
        stderr = done.stderr.decode("utf-8", "replace").strip()[:300]
        raise ProcessListingError(f"{argv[0]} exited with code {done.returncode}: {stderr}")
    procs = parse(done.stdout.decode("utf-8", "replace"))
    if not any(proc.pid == os.getpid() for proc in procs):
        raise ProcessListingError(f"{argv[0]}: the listing misses this very process")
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


# ---- identities: never kill a pid on its number alone ---------------------


def identify(pid: int | None) -> dict[str, Any] | None:
    """`{"pid", "started"}` of a running process, or None when unknown."""
    if not pid:
        return None
    try:
        procs = list_processes()
    except ProcessListingError:
        return None
    for proc in procs:
        if proc.pid == pid and proc.started:
            return {"pid": pid, "started": proc.started}
    return None


def is_running(identity: dict[str, Any] | None) -> bool | None:
    """Whether that very process still runs; None when it cannot be told."""
    if not identity or not identity.get("pid") or not identity.get("started"):
        return None
    try:
        procs = list_processes()
    except ProcessListingError:
        return None
    return any(p.pid == identity["pid"] and p.started == identity["started"] for p in procs)


def _kill(pid: int) -> None:
    if os.name == "nt":
        # /T: the tree, as Electron's hard kill.
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=60)
        return
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGKILL)  # a group leader: its whole group
            return
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass  # already gone: what the kill wanted


def kill_identified(identity: dict[str, Any] | None) -> bool:
    """Kill the process (its group when it leads one, its tree on Windows)
    only when the pid still names the process identified; True when killed."""
    if is_running(identity) is not True:
        return False
    _kill(identity["pid"])
    return True


def requester_lineage() -> list[int]:
    """This process and its parents, for a supervisor to spare: the command
    that asks for a stop (and the shell that ran it) may name the data root."""
    try:
        return sorted(_ancestors(list_processes()))
    except ProcessListingError:
        return [os.getpid()]


# ---- orphans --------------------------------------------------------------


def _normalized(text: str) -> str:
    return text.replace("/", "\\").lower() if os.name == "nt" else text


def _ancestors(procs: list[Proc], pid: int | None = None) -> set[int]:
    """A process (this one by default) and its parents."""
    by_pid = {proc.pid: proc for proc in procs}
    pid, seen = pid or os.getpid(), set()
    while pid and pid not in seen:
        seen.add(pid)
        pid = by_pid[pid].ppid if pid in by_pid else 0
    return seen


def start_epoch(started: str) -> float | None:
    """A listing's start time in seconds: `ps` lstart (C locale) or the
    Windows script's ISO 8601 UTC; None when it cannot be read."""
    try:
        if "T" in started:
            iso = re.sub(r"(\.\d{6})\d*", r"\1", started).replace("Z", "+00:00")
            return datetime.fromisoformat(iso).timestamp()
        return time.mktime(time.strptime(started, "%a %b %d %H:%M:%S %Y"))
    except (ValueError, OverflowError):
        return None


def find_orphans(
    root: Path, *, since: str | None = None, protect: Iterable[int] = ()
) -> list[Proc]:
    """The processes whose command line names the data root, but never this
    process, its parents, the `protect`ed ones (the command that asked, and
    its parents), nor a process started before `since` (the backend's own
    start: an older process cannot be its orphan)."""
    procs = list_processes()
    excluded = _ancestors(procs) | set(protect)
    marker = _normalized(str(root))
    floor = start_epoch(since) if since else None
    found = []
    for proc in procs:
        if proc.pid in excluded or marker not in _normalized(proc.command):
            continue
        began = start_epoch(proc.started)
        if floor is not None and began is not None and began < floor - 1:
            continue  # one second of slack: lstart counts whole seconds
        found.append(proc)
    return found


_POSTMASTER = re.compile(
    r'(?P<exe>"[^"]*?postgres(?:\.exe)?"|\S*?postgres(?:\.exe)?)\s(?:.*?\s)?-D\s+(?P<dir>"[^"]+"|\S+)',
    re.IGNORECASE,
)


def _stop_postmaster(proc: Proc) -> bool:
    """`pg_ctl stop -m immediate` on a leftover postmaster, beside its binary."""
    match = _POSTMASTER.search(proc.command)
    if match is None:
        return False
    exe = Path(match.group("exe").strip('"'))
    if exe.name.lower() not in ("postgres", "postgres.exe"):
        return False
    pg_ctl = exe.with_name("pg_ctl.exe" if exe.suffix.lower() == ".exe" else "pg_ctl")
    if not pg_ctl.is_file():
        return False
    data_dir = match.group("dir").strip('"')
    argv = [str(pg_ctl), "stop", "-D", data_dir, "-m", "immediate", "-w"]
    argv += ["-t", str(PG_STOP_TIMEOUT_S)]
    try:
        subprocess.run(argv, capture_output=True, timeout=PG_STOP_TIMEOUT_S + 10)
    except (OSError, subprocess.SubprocessError):
        return False  # the kill below still ends it
    return True


def end_orphans(
    root: Path,
    settle: float = ORPHAN_SETTLE_S,
    *,
    since: str | None = None,
    protect: Iterable[int] = (),
) -> list[dict[str, Any]]:
    """Find the orphans (`find_orphans`), end them, and say which they were.
    A process still exiting when the backend ended is given `settle` seconds
    to go; without a process listing no orphan can be ruled out, which counts
    as one."""
    deadline = time.monotonic() + settle
    protect = list(protect)

    def find() -> list[Proc]:
        return find_orphans(root, since=since, protect=protect)

    try:
        orphans = find()
        while orphans and time.monotonic() < deadline:
            time.sleep(0.5)
            orphans = find()
        if any([_stop_postmaster(proc) for proc in orphans]):
            left = {(p.pid, p.started) for p in find()}
        else:
            left = {(p.pid, p.started) for p in orphans}
    except ProcessListingError as exc:
        return [{"pid": None, "command": f"no orphan can be ruled out: {exc}"}]
    for proc in orphans:
        if (proc.pid, proc.started) in left:
            kill_identified({"pid": proc.pid, "started": proc.started})
    return [{"pid": proc.pid, "command": proc.command[:500]} for proc in orphans]


# ---- the backend process --------------------------------------------------


class BackendProcess:
    """One backend process: its events, its readiness, its stop."""

    def __init__(self, argv: list[str], env: dict[str, str], log_path: Path, cwd: Path):
        self.argv = list(argv)
        self.env = env
        self.log_path = log_path
        self.cwd = cwd
        self.events: list[dict[str, Any]] = []
        self.cut_short = False
        self.identity: dict[str, Any] | None = None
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
        self.identity = identify(self.proc.pid)
        self._reader = threading.Thread(target=self._read, name="backend-stdout", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("ab") as log:
            for raw in self.proc.stdout:
                log.write(raw)
                log.flush()
                text = raw.decode("utf-8", "replace")
                if any(marker in text for marker in CUT_SHORT_MARKERS):
                    self.cut_short = True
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
                self.proc.wait(timeout=KILL_WAIT_S)
        if self._reader is not None:
            self._reader.join(timeout=READER_JOIN_S)
        return {
            "how": how,
            "returncode": self.proc.returncode,
            "shutdown_event": any(event["event"] == "shutdown" for event in self.events),
            "cut_short": self.cut_short,
            "seconds": round(time.monotonic() - started, 2),
        }

    def kill_tree(self) -> None:
        """The backend is this process's own child, so its pid cannot have been
        reused while unreaped: its group (POSIX) or tree (Windows) goes."""
        assert self.proc is not None
        if os.name == "nt":
            _kill(self.proc.pid)
            return
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            pass  # the group is gone already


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
