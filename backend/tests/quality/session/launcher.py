"""A backend process, started and stopped through the launcher contract.

`backend/run.py` (from sources or frozen) writes newline-delimited JSON
events on stdout, mixed with log lines: `starting`, `phase`, `ready` with the
port it bound, `shutdown`, or `startup_error` with a code. The session reads
those events, never a port it guessed. It stops the backend the way Electron
does (`frontend/src/utils/backendShutdown.js`): it closes the backend's stdin
(`ERUDI_WATCH_STDIN=1`), waits as long as Electron waits
(`backend/tests/fixtures/shutdown_budget.json`), then kills the process group
its start created (on Windows its descendants by start time, leaves first,
each through a handle checked against its start, then the backend last
through its own handle; never `taskkill /T`: see `_tree`).

Afterwards nothing the backend started may still run (`sweep`). An orphan is:
1. a process still alive with the identity (pid and start time) of one of
   the backend's descendants, as the supervisor's snapshots saw them (at
   `ready`, every `SNAPSHOT_INTERVAL_S`, and just before stdin closes),
   whatever its command line: the MLX child and the embedders name no root;
   one that started before the backend is reported, never killed;
2. or a process that started after the backend, was reparented (its parent
   is pid 1, a subreaper, gone, or younger than it) and whose command line
   names the data root at a path boundary: a postmaster `pg_ctl` detached
   (`-D <root>/data/...`).
Nothing else is ever touched: a user's `tail -f <root>/...` or editor (their
parent lives), a sibling `<root>2`, an older process, the command that asked
for the stop and its parents. Without a floor (the backend's start time
unknown, a snapshot failed, the asking command's lineage unknown) only (1)
applies, and the sweep reports that orphans cannot be ruled out. Each orphan
is killed by itself, never its group; a postmaster is first stopped by
`pg_ctl stop -m immediate` when its `postmaster.pid` names it (a killed
postmaster leaks its SysV shared memory on macOS).

No pid is ever killed on its number alone: the session keeps each process's
identity (pid and start time, as the process listing reports them, in UTC)
and checks both first. A descendant never started before its parent: Windows
keeps a dead parent's pid in its children's records, so a process older than
the pid it names as its parent is someone else's, never killed, and every
process refused that way is written on stderr (pid, parent pid, start time,
command line). Limits: `ps` start times have whole seconds, so a
process of the backend's own start second is reported, not killed; a clock
step (NTP) between two starts can misorder them.
"""

from __future__ import annotations

import base64
import calendar
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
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
# The listings of a stop: the snapshot just before stdin closes, the hard
# kill's (Windows: the backend's tree), the sweep's first, the last one its
# settle loop starts, the one after a pg_ctl stop, and one spare; the kills
# reuse the listing before them, and each kill is one system call through a
# handle (Windows) or a signal (POSIX): no wait of its own.
STOP_LISTINGS = 6
# How often the supervisor snapshots the backend's descendants while it runs.
SNAPSHOT_INTERVAL_S = 30.0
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
    stop, and `STOP_LISTINGS` process listings."""
    return (
        grace
        + KILL_WAIT_S
        + READER_JOIN_S
        + ORPHAN_SETTLE_S
        + 1.0  # the settle loop's last pause
        + PG_STOP_TIMEOUT_S
        + 10.0  # pg_ctl's own start and exit
        + STOP_LISTINGS * LISTING_TIMEOUT_S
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
        # UTC and the C locale: start times read the same on every runner.
        env, parse = {**os.environ, "LC_ALL": "C", "TZ": "UTC"}, parse_ps_listing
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


# ---- start times ------------------------------------------------------------

_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T")


def start_epoch(started: str) -> float | None:
    """A listing's start time in seconds since the epoch: the Windows
    script's ISO 8601 UTC, or `ps` lstart, which `list_processes` asks in UTC
    and the C locale (`Tue Dec 15 10:00:00 2026`, whole seconds). None when
    it cannot be read."""
    try:
        if _ISO.match(started):
            iso = re.sub(r"(\.\d{6})\d*", r"\1", started).replace("Z", "+00:00")
            return datetime.fromisoformat(iso).timestamp()
        return float(calendar.timegm(time.strptime(started, "%a %b %d %H:%M:%S %Y")))
    except (ValueError, OverflowError):
        return None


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


def _kill_pid(pid: int) -> bool:
    """One process by its number, never its group nor its tree (POSIX only:
    Windows kills go through a handle, `_win_terminate`). False when it was
    already gone."""
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        return False  # already gone: what the kill wanted
    return True


# How far a handle's creation time may sit from the listing's start time:
# the listing reads the same clock, rounded to the microsecond.
_SAME_START_S = 0.01


def _filetime_epoch(high: int, low: int) -> float:
    """A Windows FILETIME (100 ns ticks since 1601-01-01 UTC) in seconds
    since the epoch."""
    return ((high << 32) | low) / 10**7 - 11644473600


def _win_terminate(pid: int, started: float | None) -> str:
    """Terminate the process through a handle, only when that handle's
    creation time is the listed one: a pid freed since the listing (every
    process of a job object dies with its root) may name any process by the
    time of the kill, and a handle pins the process it names. `killed`,
    `gone` (no such process, or exited), `other` (the pid names another
    process now) or `denied`."""
    import ctypes
    from ctypes import wintypes

    kernel32 = _kernel32()
    access = 0x0001 | 0x1000 | 0x00100000  # TERMINATE, QUERY_LIMITED, SYNCHRONIZE
    error_invalid_parameter, error_access_denied, still_active = 87, 5, 259
    handle = kernel32.OpenProcess(access, False, pid)
    if not handle:
        gone = ctypes.get_last_error() == error_invalid_parameter
        return "gone" if gone else "denied"

    def exited() -> bool:
        return kernel32.WaitForSingleObject(handle, 0) == 0  # WAIT_OBJECT_0

    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return "denied"
        code = wintypes.DWORD()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != still_active:
            return "gone"  # exited; its object outlives it
        created = _filetime_epoch(times[0].dwHighDateTime, times[0].dwLowDateTime)
        if started is None or abs(created - started) > _SAME_START_S:
            return "other"
        if kernel32.TerminateProcess(handle, 1):
            return "killed"
        # A process that exits while it is being terminated answers access
        # denied: it is gone, not refused.
        denied = ctypes.get_last_error() == error_access_denied
        return "gone" if denied and exited() else "denied"
    finally:
        kernel32.CloseHandle(handle)


def _kernel32():
    """kernel32 with the signatures `_win_terminate` calls (a HANDLE is
    pointer-wide: never let ctypes default it to a C int)."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "OpenProcess": (wintypes.HANDLE, (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)),
        "GetProcessTimes": (
            wintypes.BOOL,
            (wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4),
        ),
        "GetExitCodeProcess": (wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))),
        "TerminateProcess": (wintypes.BOOL, (wintypes.HANDLE, wintypes.UINT)),
        "WaitForSingleObject": (wintypes.DWORD, (wintypes.HANDLE, wintypes.DWORD)),
        "CloseHandle": (wintypes.BOOL, (wintypes.HANDLE,)),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(kernel32, name)
        function.restype, function.argtypes = restype, argtypes
    return kernel32


def _kill(proc: Proc) -> str:
    """One listed process, never its group nor its tree: on Windows through
    a handle whose creation time must be the listed start (else refused and
    written on stderr; a process already gone is skipped); on POSIX by its
    number, which the session checked against the listing just before.
    `killed`, `gone`, `other` or `denied` (`_win_terminate`)."""
    if os.name != "nt":
        return "killed" if _kill_pid(proc.pid) else "gone"
    outcome = _win_terminate(proc.pid, start_epoch(proc.started))
    if outcome == "other":
        report_refused("a kill: its pid names another process now", [proc])
    elif outcome == "denied":
        report_refused("a kill: the system denied it", [proc])
    return outcome


def _tree(root: Proc, procs: list[Proc], refused: list[Proc] | None = None) -> list[Proc]:
    """The process and its descendants, each started no earlier than its
    parent. Windows never updates a process's parent pid when that parent
    dies, so an older 'child' names a parent pid reused since: not ours, and
    never killed with the tree (nor is a child whose start time cannot be
    read). `refused` collects those processes."""
    children: dict[int, list[Proc]] = {}
    for proc in procs:
        children.setdefault(proc.ppid, []).append(proc)
    found, queue = [root], [root]
    while queue:
        parent = queue.pop()
        for child in children.get(parent.pid, []):
            if child in found or child.pid == root.pid:
                continue
            began, parent_began = start_epoch(child.started), start_epoch(parent.started)
            if began is None or parent_began is None or began < parent_began:
                if refused is not None and child not in refused:
                    refused.append(child)
                continue
            found.append(child)
            queue.append(child)
    return found


def descendants(pid: int, procs: list[Proc], refused: list[Proc] | None = None) -> list[Proc]:
    """The descendants of the process `pid` names in the listing, by `_tree`'s
    rule: a child never starts before its parent. None when the listing does
    not show that pid. `refused` collects what that rule excluded."""
    root = next((proc for proc in procs if proc.pid == pid), None)
    return [] if root is None else _tree(root, procs, refused)[1:]


def report_refused(what: str, procs: Iterable[Proc]) -> None:
    """Write each process a kill or a snapshot refused on stderr (pid, parent
    pid, start time, command line): the evidence of a stale parent pid."""
    for proc in procs:
        print(
            f"session: refused {what}: pid={proc.pid} ppid={proc.ppid} "
            f"started={proc.started or '?'} command={proc.command[:300]}",
            file=sys.stderr,
            flush=True,
        )


def kill_identified(
    identity: dict[str, Any] | None,
    *,
    procs: list[Proc] | None = None,
    own_group: bool = False,
    tree: bool = False,
    floor: float | None = None,
) -> bool:
    """Kill the process only when its pid still names the process identified
    (pid and start time, in `procs` or a fresh listing); True only when that
    process was killed (not when it was gone, refused or denied).

    `own_group`: the backend, which leads the group its start created
    (POSIX), goes with that group; never used on another process. `tree`: its
    descendants go too, each started no earlier than its parent and killed by
    itself (on Windows, in place of `taskkill /T`, which follows recorded
    parent pids alone). `floor`: the watched backend's start; a process that
    started before it (or whose start cannot be read) is never its
    descendant and is refused. Every refusal is written on stderr."""
    if not identity or not identity.get("pid") or not identity.get("started"):
        return False
    if procs is None:
        try:
            procs = list_processes()
        except ProcessListingError:
            return False
    match = [p for p in procs if p.pid == identity["pid"] and p.started == identity["started"]]
    if not match:
        return False
    if floor is not None:
        began = start_epoch(match[0].started)
        if began is None or began < floor:
            report_refused("a kill: it started before the backend", match)
            return False
    if own_group and os.name != "nt":
        try:
            if os.getpgid(match[0].pid) == match[0].pid:
                os.killpg(match[0].pid, signal.SIGKILL)
                return True
        except OSError:
            pass  # not a group leader any more: the process alone below
    refused: list[Proc] = []
    descendants = _tree(match[0], procs, refused)[1:] if tree else []
    try:
        # Leaves first, the root last: on Windows a root killed first takes
        # the processes of its job object with it, and their pids are free.
        for proc in reversed(descendants):
            _kill(proc)
        report_refused("a tree kill: it started before its recorded parent", refused)
    finally:
        outcome = _kill(match[0])
    return outcome == "killed"


def requester_lineage() -> list[int] | None:
    """This process and its parents, for a supervisor to spare: the command
    that asks for a stop (and the shell that ran it) may name the data root.
    None when it cannot be told: the sweep then ends only the backend's
    identified descendants."""
    try:
        return sorted(_ancestors(list_processes()))
    except ProcessListingError:
        return None


def check_root(root: Path) -> None:
    """A session root must sit at least two levels below the top of the disk:
    the sweep looks for it in command lines, and `/` or `/tmp` would name
    half the machine."""
    for path in (Path(root), Path(root).resolve()):
        if len(path.parts) < 3:
            raise ValueError(
                f"{root}: a session root must not be the top of the disk or a top-level folder"
            )


# ---- orphans ----------------------------------------------------------------

# The processes an orphan is handed to when its parent dies.
SUBREAPERS = frozenset({"init", "launchd", "systemd", "tini", "dumb-init", "catatonit"})


def _ancestors(procs: list[Proc], pid: int | None = None) -> set[int]:
    """A process (this one by default) and its parents."""
    by_pid = {proc.pid: proc for proc in procs}
    pid, seen = pid or os.getpid(), set()
    while pid and pid not in seen:
        seen.add(pid)
        pid = by_pid[pid].ppid if pid in by_pid else 0
    return seen


def names_root(command: str, root: Path, *, fold_case: bool | None = None) -> bool:
    """Whether the command line names the data root as a path: the root at
    the start of a word (or after `=`, `:`, a quote) and followed by a path
    separator, a quote, a space or the end; `<root>2` or `/x<root>` is not
    it. Without case on Windows and macOS, whose file systems ignore it."""
    if fold_case is None:
        fold_case = os.name == "nt" or sys.platform == "darwin"
    text, marker = command, str(root)
    if os.name == "nt":
        text, marker = text.replace("/", "\\"), marker.replace("/", "\\")
    pattern = r"(?:^|(?<=[\s\"'=:]))" + re.escape(marker) + r"(?=[/\\\"'\s]|$)"
    return re.search(pattern, text, re.IGNORECASE if fold_case else 0) is not None


def reparented(proc: Proc, procs: list[Proc]) -> bool:
    """Whether the process lost the parent that started it: its parent is
    pid 1 (or 0), gone, younger than it (a reused pid), or a subreaper."""
    if proc.ppid in (0, 1):
        return True
    parent = next((p for p in procs if p.pid == proc.ppid), None)
    if parent is None:
        return True
    began, parent_began = start_epoch(proc.started), start_epoch(parent.started)
    if began is not None and parent_began is not None and parent_began > began:
        return True
    first = (
        parent.command.strip().split('"')[1]
        if parent.command.startswith('"')
        else (parent.command.split() or [""])[0]
    )
    name = re.split(r"[\\/]", first)[-1].lstrip("-").lower().removesuffix(".exe")
    return name in SUBREAPERS


class Watch:
    """The backend's descendants, as identified snapshots of the process
    listing (pid, start time, parent, command line), every one ever seen."""

    def __init__(self, pid: int | None, started: str | None = None):
        self.pid = pid
        self.started = started  # the backend's start time, when it was identified
        self._seen: dict[tuple[int, str], Proc] = {}
        self._refused: set[tuple[int, str]] = set()
        self.failures: list[str] = []

    def take(self) -> None:
        if not self.pid:
            self.failures.append("a snapshot failed: the backend has no pid")
            return
        try:
            procs = list_processes()
        except ProcessListingError as exc:
            self.failures.append(f"a snapshot failed: {exc}")
            return
        root = next((proc for proc in procs if proc.pid == self.pid), None)
        if self.started and root is None:
            # Gone: on Windows its children still name its pid as their parent.
            # Safe only because the supervisor holds the backend's Popen
            # handle: Windows never gives a pid to a new process while a
            # handle to the old one is open, so no child of another process
            # can name it. On POSIX a dead parent's children are reparented,
            # so this root names none.
            root = Proc(self.pid, 0, self.started, "")
        if root is None or (self.started and root.started != self.started):
            return  # unlisted, or its pid names another process now
        refused: list[Proc] = []
        for proc in _tree(root, procs, refused)[1:]:
            self._seen[(proc.pid, proc.started)] = proc
        new = [proc for proc in refused if (proc.pid, proc.started) not in self._refused]
        self._refused.update((proc.pid, proc.started) for proc in new)
        report_refused("as a descendant: it started before its recorded parent", new)

    @property
    def procs(self) -> list[Proc]:
        return list(self._seen.values())

    def to_json(self) -> list[dict[str, Any]]:
        return [asdict(proc) for proc in self.procs]


_POSTMASTER = re.compile(
    r'(?P<exe>"[^"]*?postgres(?:\.exe)?"|\S*?postgres(?:\.exe)?)\s(?:.*?\s)?-D\s+(?P<dir>"[^"]+"|\S+)',
    re.IGNORECASE,
)
_DESCENDANT = "a descendant of the backend"
_ROOTED = "reparented, names the data root"
_OLDER = (
    "recorded as a descendant, but older than the backend or of an unreadable "
    "start (a stale parent pid); not killed"
)


def _stop_postmaster(proc: Proc) -> bool:
    """`pg_ctl stop -m immediate` on a leftover postmaster, beside its binary,
    only when its data folder's `postmaster.pid` names that very process."""
    match = _POSTMASTER.search(proc.command)
    if match is None:
        return False
    exe = Path(match.group("exe").strip('"'))
    if exe.name.lower() not in ("postgres", "postgres.exe"):
        return False
    pg_ctl = exe.with_name("pg_ctl.exe" if exe.suffix.lower() == ".exe" else "pg_ctl")
    data_dir = match.group("dir").strip('"')
    try:
        first = (Path(data_dir) / "postmaster.pid").read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return False
    if first.strip() != str(proc.pid) or not pg_ctl.is_file():
        return False
    argv = [str(pg_ctl), "stop", "-D", data_dir, "-m", "immediate", "-w"]
    argv += ["-t", str(PG_STOP_TIMEOUT_S)]
    try:
        subprocess.run(argv, capture_output=True, timeout=PG_STOP_TIMEOUT_S + 10)
    except (OSError, subprocess.SubprocessError):
        return False  # the kill below still ends it
    return True


def sweep(
    root: Path,
    *,
    watched: list[Proc],
    since: str | None,
    protect: list[int] | None,
    settle: float = ORPHAN_SETTLE_S,
    uncertain: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """What the backend left running after its stop: found, ended, reported.

    An orphan is (1) a process still alive with the identity (pid and start
    time) of one of the backend's descendants the supervisor saw (`watched`),
    whatever its command line (the MLX child names no root), unless it
    started before the backend or its start cannot be read (a stale parent
    pid: reported, written on stderr, never killed); or (2) a
    process started after the backend (`since`), reparented, whose command
    line names the data root at a path boundary (a postmaster `pg_ctl`
    detached). Nothing else is touched: not this process nor its parents,
    not the command that asked for the stop nor its parents (`protect`), not
    a user's `tail -f <root>/...` (its parent lives), not an older process. A
    process of (2) started in the backend's own second (whole-second start
    times) cannot be told older or younger: reported, never killed.

    Without a floor (the backend's start unknown, a snapshot failed:
    `uncertain`, the asking command's lineage unknown) only (1) applies, and
    the report says that orphans cannot be ruled out. Each orphan is killed
    by itself, its identity checked against the sweep's last listing; a
    postmaster is first stopped by `pg_ctl stop -m immediate`. A process
    still leaving is given `settle` seconds."""
    doubts = list(uncertain)
    floor = start_epoch(since) if since else None
    if floor is None:
        doubts.append("the backend's start time is unknown")
    if protect is None:
        doubts.append("the lineage of the command that asked is unknown")
    # The backend's start, whatever the doubts: no process that started
    # before it (a stale parent pid in a snapshot) is ever its descendant.
    began_at = start_epoch(since) if since else None
    if doubts:
        floor = None
    seen = {(proc.pid, proc.started) for proc in watched}

    def classify(procs: list[Proc]) -> tuple[list[tuple[Proc, str]], list[tuple[Proc, str]]]:
        excluded = _ancestors(procs) | set(protect or ())
        kill, report = [], []
        for proc in procs:
            if proc.pid in excluded or proc.command.endswith("<defunct>"):
                continue  # a zombie has exited: only its parent's wait is left
            if (proc.pid, proc.started) in seen:
                began = start_epoch(proc.started)
                if began is None or (began_at is not None and began < began_at):
                    report.append((proc, _OLDER))
                else:
                    kill.append((proc, _DESCENDANT))
                continue
            if floor is None or not names_root(proc.command, root) or not reparented(proc, procs):
                continue
            began = start_epoch(proc.started)
            if began is not None and began < floor:
                continue  # older than the backend: never its orphan
            if began is None or began == floor:
                why = "names the data root, but whether it started after the backend cannot be told"
                report.append((proc, why + "; not killed"))
            else:
                kill.append((proc, _ROOTED))
        return kill, report

    deadline = time.monotonic() + settle
    try:
        procs = list_processes()
        kill, report = classify(procs)
        while kill and time.monotonic() < deadline:
            time.sleep(0.5)
            procs = list_processes()
            kill, report = classify(procs)
        if any([_stop_postmaster(proc) for proc, why in kill if why == _ROOTED]):
            procs = list_processes()
    except ProcessListingError as exc:
        return [{"pid": None, "command": f"no orphan can be ruled out: {exc}"}]
    for proc, _ in kill:
        identity = {"pid": proc.pid, "started": proc.started}
        kill_identified(identity, procs=procs, floor=began_at)
    report_refused("an orphan: " + _OLDER, [proc for proc, why in report if why == _OLDER])
    found = [
        {"pid": proc.pid, "command": proc.command[:500], "why": why} for proc, why in kill + report
    ]
    if doubts:
        found.append({"pid": None, "command": "orphans cannot be ruled out: " + "; ".join(doubts)})
    return found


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
        reused while unreaped: its group (POSIX) or its tree (Windows) goes.

        On Windows never `taskkill /T`, which takes every process whose
        recorded parent pid is the backend's, and Windows never updates that
        pid when a parent dies: an older process can name a pid the backend
        was given since. Its descendants as one listing shows them, each
        started no earlier than its parent (`_tree`), go first, leaves first,
        each through a handle checked against its listed start (`_kill`);
        the backend last, through the handle this process holds (its job
        object then ends whatever it started since the listing). Without a
        listing the backend goes alone, and the sweep reports what it left."""
        assert self.proc is not None
        if os.name == "nt":
            try:
                procs = list_processes()
            except ProcessListingError as exc:
                print(f"session: hard kill of the backend alone: {exc}", file=sys.stderr)
                procs = []
            root = next((proc for proc in procs if proc.pid == self.proc.pid), None)
            try:
                if root is not None:
                    refused: list[Proc] = []
                    # Leaves first: the backend's job object would take them
                    # all with it, and their freed pids could be anyone's.
                    for proc in reversed(_tree(root, procs, refused)[1:]):
                        _kill(proc)
                    report_refused("a tree kill: it started before its recorded parent", refused)
            finally:
                self.proc.kill()  # the root last, through the handle this process holds
            return
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)  # the group its start created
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
