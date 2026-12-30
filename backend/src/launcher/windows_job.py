"""Windows Job Object binding child-process lifetime to this process (#341).

The parent-death watchdog (#224) and the stdin-EOF watcher both detect a dead
Electron parent from WITHIN this process and then run the FastAPI lifespan
shutdown, which stops the embedded Postgres cluster deterministically. Both
depend on this process staying alive long enough to notice and react.

That assumption breaks when the backend itself is torn down at the same time
as Electron: recent Electron versions place their spawned child processes
(this backend included) inside a Windows Job Object with
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, so a hard-killed Electron main process
cascades an OS-level TerminateProcess onto this process within milliseconds --
faster than the 0.25s/2s poll intervals of either watchdog. Postgres and
llama-server, spawned as OUR children via plain subprocess.Popen (and, for
Postgres, deliberately given their own console by the #162 fix so a dead
CONSOLE alone never takes them down), are not members of that job and have no
mechanism at all tying their lifetime to ours in this scenario -- so they
survive orphaned indefinitely, holding the data directory and the port.

The fix mirrors the same trick one level down: create OUR OWN job with
KILL_ON_JOB_CLOSE, assign this process to it, and keep the handle open for the
life of the process. Every child this process spawns afterwards (Postgres and
its ~10 forked helpers, llama-server) automatically joins the same job unless
it explicitly requests CREATE_BREAKAWAY_FROM_JOB -- nothing in this codebase
does, so no other file needs to change. Windows nests job objects natively
(8+/Server 2012+), so this composes cleanly whether or not Electron's own job
already contains this process: whenever THIS process's last handle closes --
clean exit, watchdog-triggered shutdown, or an external TerminateProcess --
the kernel tears down every member of our job too, with no Python code
required to run at all. This is deliberately independent of (and a safety net
under) the graceful stop_postgres() shutdown path: that path still runs first
when there's time for it; this one covers the case where there isn't.

No-op on non-Windows platforms and swallowed on any failure: the app must
keep working even where job objects are unavailable or restricted (e.g. under
some sandboxes) -- it just loses this extra layer of orphan protection.

The second half of this module gives each stoppable child a job of its own
(`ChildJob`, `contain_suspended_child`), so the stop of ONE child while the
backend runs reaches every process that child started (#910); see the
section comment there and `src.core.child_stop`.
"""

from __future__ import annotations

import ctypes
import functools
import platform
import threading
import time
from ctypes import wintypes

from src.core.logging import logger

# Kept alive for the process lifetime so the job is never closed early: closing
# our only handle to the job is exactly the "job close" event that triggers
# KILL_ON_JOB_CLOSE, so an early close would kill this process's own children
# immediately instead of only on exit.
_job_handle: int | None = None

JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def bind_children_to_this_process() -> bool:
    """Create a kill-on-close Job Object and assign this process to it.

    Idempotent-ish: safe to call more than once (a second call just creates
    and leaks a second job doing the same thing), but callers should only call
    it once, early at startup and before spawning Postgres/llama-server, so
    every child inherits membership from the start.

    Returns True if the job was created and assigned, False if anything about
    it failed (already logged) -- the caller never needs to branch on this,
    it exists for tests.
    """
    global _job_handle

    if platform.system() != "Windows":
        return False

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            logger.warning(
                f"CreateJobObjectW failed (error={ctypes.get_last_error()}); "
                "Postgres/llama-server may survive a hard-killed parent (#341)"
            )
            return False

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

        ok = kernel32.SetInformationJobObject(
            wintypes.HANDLE(job),
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            logger.warning(
                f"SetInformationJobObject failed (error={ctypes.get_last_error()}); "
                "Postgres/llama-server may survive a hard-killed parent (#341)"
            )
            kernel32.CloseHandle(wintypes.HANDLE(job))
            return False

        # GetCurrentProcess() returns a pseudo-handle (-1) valid for this call
        # without needing OpenProcess/PROCESS_SET_QUOTA|PROCESS_TERMINATE rights.
        current_process = kernel32.GetCurrentProcess()
        ok = kernel32.AssignProcessToJobObject(
            wintypes.HANDLE(job), wintypes.HANDLE(current_process)
        )
        if not ok:
            logger.warning(
                f"AssignProcessToJobObject failed (error={ctypes.get_last_error()}); "
                "Postgres/llama-server may survive a hard-killed parent (#341)"
            )
            kernel32.CloseHandle(wintypes.HANDLE(job))
            return False

        _job_handle = job  # keep alive: see module docstring
        logger.info(
            "Windows job object bound: Postgres/llama-server now die with this "
            "process even on a hard kill (#341)"
        )
        return True
    except Exception as exc:
        logger.warning(f"Could not set up the Windows job object (#341): {exc}")
        return False


# ----------------------------------------------------------------------
# One child's process tree (#910)
# ----------------------------------------------------------------------
#
# The job above ties every child to the backend's lifetime; it does nothing
# for the stop of ONE child while the backend runs. `Popen.terminate` is a
# TerminateProcess on the child alone, and a child may have started processes
# of its own: a venv's `python.exe` is a redirector that runs the base
# interpreter as its child, and that interpreter inherits the child's
# handles (its log file, its pipe). Stopping the redirector left the
# interpreter running for a moment, still holding the log the stop then
# deleted (WinError 32 at a quit, #910).
#
# So each child the backend stops gets a job of its own: started suspended,
# assigned to the job before it runs a single instruction, then resumed.
# Everything it starts joins the job (nothing in the tree asks to break
# away, and the job does not allow it), and the stop terminates the job:
# every member at once, then a wait until each one is gone. A process is
# signalled only once its handle table has been closed, so when the wait
# returns no member holds a file any more. The job nests inside the
# backend's own (Windows 8 and later), and is kill-on-close too: closing its
# handle ends whatever is left in it.

CREATE_SUSPENDED = 0x00000004
JobObjectBasicAccountingInformation = 1
JobObjectBasicProcessIdList = 3
TH32CS_SNAPTHREAD = 0x00000004
THREAD_SUSPEND_RESUME = 0x0002
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_RESUME_FAILED = 0xFFFFFFFF

#: How many member pids one listing reads: a child's tree is a handful (the
#: venv redirector and its interpreter); members past it are still killed
#: by the job and waited for through its process count.
_MAX_LISTED_MEMBERS = 64

#: How often the wait reads the job's process count once the listed members
#: are gone (a member started after the listing).
_EMPTY_POLL_S = 0.02


class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class _JOBOBJECT_BASIC_PROCESS_ID_LIST(ctypes.Structure):
    _fields_ = [
        ("NumberOfAssignedProcesses", wintypes.DWORD),
        ("NumberOfProcessIdsInList", wintypes.DWORD),
        ("ProcessIdList", ctypes.c_size_t * _MAX_LISTED_MEMBERS),
    ]


class _THREADENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", wintypes.LONG),
        ("tpDeltaPri", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
    ]


@functools.cache
def _kernel32():
    """kernel32 with the return types of the calls below declared: a handle
    is pointer-wide, and ctypes' default `int` result would truncate it.
    Loaded once per process."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name in ("CreateJobObjectW", "OpenProcess", "OpenThread", "CreateToolhelp32Snapshot"):
        getattr(kernel32, name).restype = wintypes.HANDLE
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    return kernel32


def _last_error() -> int:
    """The Windows error code the last kernel32 call left (0 elsewhere)."""
    return getattr(ctypes, "get_last_error", lambda: 0)()


def _os_error(what: str, code: int | None = None) -> OSError:
    """The failed call, with the Windows error code it left: ``code`` when
    the caller read it at the failing call, else read now (right after it)."""
    return OSError(f"{what} failed (error={_last_error() if code is None else code})")


#: Whether a job Windows refused has been said this process: the refusal is
#: the machine's (a sandbox, a parent job with UI limits), so it repeats at
#: every spawn and is said once.
_job_refusal_logged = False


class ChildJob:
    """A kill-on-close job object holding one child and every process it
    starts (see the section comment above). Every method is a no-op once
    :meth:`close` has run."""

    def __init__(self, handle: int, kernel32) -> None:
        self._handle = handle
        self._kernel32 = kernel32
        # Handles to the members alive when the job was terminated: what
        # `wait_gone` waits on. Opened BEFORE the kill, while each pid still
        # names a member (checked with IsProcessInJob), never by number later.
        self._dying: list = []
        self._lock = threading.Lock()

    def terminate(self, exit_code: int = 1) -> None:
        """Kill every member at once (TerminateJobObject).

        ``exit_code`` 1 is what ``Popen.terminate`` gives the child on
        Windows, so the child's recorded exit code does not change.
        """
        with self._lock:
            if self._handle is None:
                return
            opened = self._open_members()
            if not self._kernel32.TerminateJobObject(wintypes.HANDLE(self._handle), exit_code):
                error = _os_error("TerminateJobObject")
                # Nothing was killed, so nothing is to be waited for.
                for process in opened:
                    self._kernel32.CloseHandle(wintypes.HANDLE(process))
                raise error
            self._dying.extend(opened)

    def wait_gone(self, timeout: float) -> bool:
        """Wait until every member is gone, at most ``timeout`` seconds.

        True when the job holds no process any more and every member seen
        at :meth:`terminate` has ended (its handles closed with it).
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._lock:
            if self._handle is None:
                return True
            while self._dying:
                remaining_ms = int(max(0.0, deadline - time.monotonic()) * 1000)
                process = self._dying[0]
                waited = self._kernel32.WaitForSingleObject(wintypes.HANDLE(process), remaining_ms)
                if waited != WAIT_OBJECT_0:
                    return False
                self._kernel32.CloseHandle(wintypes.HANDLE(process))
                self._dying.pop(0)
            while True:
                active = self._active_processes()
                if active == 0:
                    return True
                if active is None or time.monotonic() >= deadline:
                    return False
                time.sleep(_EMPTY_POLL_S)

    def close(self) -> None:
        """Close the job (idempotent). Kill-on-close: a member still in it
        ends with it."""
        with self._lock:
            for process in self._dying:
                self._kernel32.CloseHandle(wintypes.HANDLE(process))
            self._dying = []
            if self._handle is not None:
                self._kernel32.CloseHandle(wintypes.HANDLE(self._handle))
                self._handle = None

    def _open_members(self) -> list:
        """A SYNCHRONIZE handle to each member listed now, kept only when the
        process it opens is still in this job (a pid freed in between may
        name any process)."""
        listing = _JOBOBJECT_BASIC_PROCESS_ID_LIST()
        # A tree past the listing's size fails with ERROR_MORE_DATA and
        # still fills what fits; the rest is waited for through the count.
        self._kernel32.QueryInformationJobObject(
            wintypes.HANDLE(self._handle),
            JobObjectBasicProcessIdList,
            ctypes.byref(listing),
            ctypes.sizeof(listing),
            None,
        )
        handles = []
        for index in range(min(listing.NumberOfProcessIdsInList, _MAX_LISTED_MEMBERS)):
            process = self._kernel32.OpenProcess(
                SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
                False,
                listing.ProcessIdList[index],
            )
            if not process:
                continue  # already gone: nothing to wait for
            in_job = wintypes.BOOL(False)
            if (
                self._kernel32.IsProcessInJob(
                    wintypes.HANDLE(process), wintypes.HANDLE(self._handle), ctypes.byref(in_job)
                )
                and in_job.value
            ):
                handles.append(process)
            else:
                self._kernel32.CloseHandle(wintypes.HANDLE(process))
        return handles

    def _active_processes(self) -> int | None:
        """How many processes the job holds, or None when it cannot be read."""
        info = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
        if not self._kernel32.QueryInformationJobObject(
            wintypes.HANDLE(self._handle),
            JobObjectBasicAccountingInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
            None,
        ):
            return None
        return info.ActiveProcesses


def _new_child_job(kernel32) -> int:
    """An empty kill-on-close job; raises OSError."""
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise _os_error("CreateJobObjectW")
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(
        wintypes.HANDLE(job),
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        error = _os_error("SetInformationJobObject")
        kernel32.CloseHandle(wintypes.HANDLE(job))
        raise error
    return job


def _assign(kernel32, job: int, pid: int) -> None:
    """Put the (suspended) process ``pid`` in ``job``; raises OSError."""
    process = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
    if not process:
        raise _os_error("OpenProcess")
    try:
        if not kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(process)):
            raise _os_error("AssignProcessToJobObject")
    finally:
        kernel32.CloseHandle(wintypes.HANDLE(process))


def _resume(kernel32, pid: int) -> None:
    """Resume the threads of a process started with CREATE_SUSPENDED (its
    one main thread); raises OSError when none could be resumed."""
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    if not snapshot or snapshot == _INVALID_HANDLE_VALUE:
        raise _os_error("CreateToolhelp32Snapshot")
    resumed = 0
    # The code of the call that failed, read right after it: by the end of
    # the walk the last error is Thread32Next's ERROR_NO_MORE_FILES (18).
    failure = ("Thread32First of the threads of", None)
    try:
        entry = _THREADENTRY32()
        entry.dwSize = ctypes.sizeof(entry)
        more = kernel32.Thread32First(wintypes.HANDLE(snapshot), ctypes.byref(entry))
        if not more:
            failure = ("Thread32First of the threads of", _last_error())
        while more:
            if entry.th32OwnerProcessID == pid:
                thread = kernel32.OpenThread(THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if not thread:
                    failure = ("OpenThread of", _last_error())
                else:
                    if kernel32.ResumeThread(wintypes.HANDLE(thread)) != _RESUME_FAILED:
                        resumed += 1
                    else:
                        failure = ("ResumeThread of", _last_error())
                    kernel32.CloseHandle(wintypes.HANDLE(thread))
            more = kernel32.Thread32Next(wintypes.HANDLE(snapshot), ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(wintypes.HANDLE(snapshot))
    if not resumed:
        what, code = failure
        if code is None:
            raise OSError(f"ResumeThread of pid {pid} failed: no thread of that process listed")
        raise _os_error(f"{what} pid {pid}", code)


def contain_suspended_child(pid: int) -> ChildJob | None:
    """Give a child started with ``CREATE_SUSPENDED`` a job of its own, then
    resume it.

    Returns the job, or None when it could not be made, whatever the
    failure (a WARNING, once per process): the child then runs outside it,
    and its stop reaches it alone.

    Raises:
        OSError: The child could not be resumed. It is still suspended, and
            the caller kills it (as for any other exception raised here).
    """
    global _job_refusal_logged
    kernel32 = _kernel32()
    job = None
    try:
        job = _new_child_job(kernel32)
        _assign(kernel32, job, pid)
    except Exception as exc:
        reason = exc if isinstance(exc, OSError) else f"{type(exc).__name__}: {exc}"
        record = logger.debug if _job_refusal_logged else logger.warning
        _job_refusal_logged = True
        record(
            f"Child pid {pid} runs without a job of its own ({reason}): its stop "
            "reaches it alone, not the processes it starts"
        )
        if job:
            # Empty: the assignment is what failed, so this kills nothing.
            kernel32.CloseHandle(wintypes.HANDLE(job))
        job = None
    try:
        _resume(kernel32, pid)
    except BaseException:
        if job:
            # Kill-on-close: the suspended child goes with its job.
            kernel32.CloseHandle(wintypes.HANDLE(job))
        raise
    return ChildJob(job, kernel32) if job else None
