"""Tests for the Windows job-object orphan fix (#341).

See src/launcher/windows_job.py for the full rationale: a hard-killed
Electron parent can take this process down before either the parent-death
watchdog or the stdin-EOF watcher get a chance to run, so Postgres and
llama-server need their lifetime tied to this process at the kernel level
instead of relying on Python code reacting in time.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.launcher import windows_job

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.unit
def test_noop_off_windows(monkeypatch):
    """Off Windows the function must be a safe, side-effect-free no-op."""
    from src.launcher import windows_job

    monkeypatch.setattr(windows_job.platform, "system", lambda: "Darwin")
    assert windows_job.bind_children_to_this_process() is False


INTERMEDIARY_SOURCE = textwrap.dedent(
    """
    # Stand-in for backend.exe: bind ourselves to a kill-on-close job, spawn a
    # grandchild that just sleeps, report its pid, then idle until killed.
    import json
    import subprocess
    import sys
    import time

    sys.path.insert(0, {backend_dir!r})
    from src.launcher.windows_job import bind_children_to_this_process

    bind_children_to_this_process()

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
    print(json.dumps({{"event": "child_spawned", "child_pid": child.pid}}), flush=True)
    while True:
        time.sleep(3600)
    """
)


@pytest.mark.integration
@pytest.mark.skipif(platform.system() != "Windows", reason="job-object cascade is Windows-only")
def test_grandchild_dies_with_hard_killed_intermediary(tmp_path):
    """The exact #341 reproduction: kill the binder, the grandchild must die too.

    Mirrors test_parent_watchdog_spawn.py's POSIX SIGKILL reproduction, one
    level down: there the assertion is "the backend notices its parent died
    and shuts down cleanly"; here it is "even if the backend gets NO chance to
    react at all, its own children still die" -- the safety net under that
    watchdog, not a replacement for it.
    """
    script = tmp_path / "intermediary.py"
    script.write_text(INTERMEDIARY_SOURCE.format(backend_dir=str(BACKEND_DIR)))

    intermediary = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    import psutil

    # The grandchild as a process object, taken while it lives: its checks
    # and its kill compare its creation time, never its pid alone (a pid
    # freed by the job's kill may name any new process by then).
    grandchild: psutil.Process | None = None
    try:
        # Skip past any log lines the import path writes to the same stdout
        # (e.g. the logger.info in bind_children_to_this_process itself) --
        # only the printed JSON line matters here.
        deadline = time.time() + 30
        payload = None
        while time.time() < deadline:
            raw = intermediary.stdout.readline()
            if not raw:
                continue
            try:
                candidate = json.loads(raw.decode("utf-8", "replace").strip())
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and "child_pid" in candidate:
                payload = candidate
                break
        assert payload is not None, "intermediary never reported the grandchild pid"
        grandchild = psutil.Process(payload["child_pid"])

        # Hard-kill the intermediary the same way Task Manager "End task"
        # would (TerminateProcess, through the handle this test holds): no
        # cleanup, no signal delivered to its children.
        intermediary.terminate()
        intermediary.wait(timeout=10)

        deadline = time.time() + 10
        while time.time() < deadline and grandchild.is_running():
            time.sleep(0.5)
        assert not grandchild.is_running(), (
            f"grandchild (pid {grandchild.pid}) survived the intermediary's hard kill: "
            "the job-object binding did not cascade (#341 regression)"
        )
    finally:
        if grandchild is not None and grandchild.is_running():
            try:
                grandchild.kill()  # psutil refuses a pid that names another process now
            except psutil.Error:
                pass  # gone, or no longer the grandchild: nothing of ours to end
        if intermediary.poll() is None:
            intermediary.kill()
        try:
            intermediary.stdout.close()
        except OSError:
            pass


# =====================================================================
# One child's process tree (#910): the Win32 calls, against a fake kernel32
# =====================================================================


def _value(arg):
    """A handle or a pointer as the fake receives it, back to its Python value."""
    obj = getattr(arg, "_obj", None)  # ctypes.byref(...)
    if obj is not None:
        return obj
    return getattr(arg, "value", arg)


class FakeKernel32:
    """The kernel32 calls `windows_job`'s child-tree code makes, recorded.

    ``threads`` is the system's thread list as (thread id, owner pid);
    ``members`` the pids the job lists; ``foreign`` pids whose process is no
    longer in the job when opened; ``gone`` pids that cannot be opened;
    ``active`` the process counts the job reports, one per read (the last
    one repeats); ``hung`` pids whose wait times out.
    """

    def __init__(self, *, threads=(), members=(), foreign=(), gone=(), active=(0,), hung=()):
        self.threads = list(threads)
        self.members = list(members)
        self.foreign = set(foreign)
        self.gone = set(gone)
        self.active = list(active)
        self.hung = set(hung)
        self.refuse = set()
        self.raises = {}
        self.last_error = 0
        self.calls = []
        self.closed = []
        self._next = 1000
        self._opened = {}

    def _handle(self, kind, ref=None):
        self._next += 1
        self._opened[self._next] = (kind, ref)
        return self._next

    def CreateJobObjectW(self, attrs, name):
        self.calls.append(("CreateJobObjectW",))
        return None if "CreateJobObjectW" in self.refuse else self._handle("job")

    def SetInformationJobObject(self, job, info_class, info, size):
        flags = _value(info).BasicLimitInformation.LimitFlags
        self.calls.append(("SetInformationJobObject", info_class, flags))
        return 1

    def OpenProcess(self, access, inherit, pid):
        self.calls.append(("OpenProcess", access, pid))
        if pid in self.gone:
            return None
        return self._handle("process", pid)

    def AssignProcessToJobObject(self, job, process):
        pid = self._opened[_value(process)][1]
        self.calls.append(("AssignProcessToJobObject", _value(job), pid))
        if "AssignProcessToJobObject" in self.raises:
            raise self.raises["AssignProcessToJobObject"]
        return 0 if "AssignProcessToJobObject" in self.refuse else 1

    def CloseHandle(self, handle):
        self.closed.append(_value(handle))
        return 1

    def CreateToolhelp32Snapshot(self, flags, pid):
        self._cursor = 0
        return self._handle("snapshot")

    def _fill_thread(self, entry):
        if self._cursor >= len(self.threads):
            self.last_error = 18  # ERROR_NO_MORE_FILES, as Thread32Next leaves it
            return 0
        entry.th32ThreadID, entry.th32OwnerProcessID = self.threads[self._cursor]
        self._cursor += 1
        return 1

    def Thread32First(self, snapshot, entry):
        return self._fill_thread(_value(entry))

    def Thread32Next(self, snapshot, entry):
        return self._fill_thread(_value(entry))

    def OpenThread(self, access, inherit, tid):
        return self._handle("thread", tid)

    def ResumeThread(self, thread):
        self.calls.append(("ResumeThread", self._opened[_value(thread)][1]))
        if "ResumeThread" in self.refuse:
            self.last_error = 5  # ERROR_ACCESS_DENIED
            return 0xFFFFFFFF
        return 1

    def QueryInformationJobObject(self, job, info_class, info, size, returned):
        info = _value(info)
        if info_class == windows_job.JobObjectBasicProcessIdList:
            info.NumberOfAssignedProcesses = len(self.members)
            info.NumberOfProcessIdsInList = len(self.members)
            for index, pid in enumerate(self.members):
                info.ProcessIdList[index] = pid
        else:
            info.ActiveProcesses = self.active.pop(0) if len(self.active) > 1 else self.active[0]
        return 1

    def IsProcessInJob(self, process, job, result):
        pid = self._opened[_value(process)][1]
        _value(result).value = pid not in self.foreign
        return 1

    def TerminateJobObject(self, job, exit_code):
        self.calls.append(("TerminateJobObject", _value(job), exit_code))
        return 0 if "TerminateJobObject" in self.refuse else 1

    def WaitForSingleObject(self, process, timeout_ms):
        pid = self._opened[_value(process)][1]
        self.calls.append(("WaitForSingleObject", pid))
        return 0x102 if pid in self.hung else windows_job.WAIT_OBJECT_0

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


@pytest.fixture
def kernel32(monkeypatch):
    """Install a FakeKernel32 (returned by a factory taking its settings)."""

    def install(**settings):
        fake = FakeKernel32(**settings)
        monkeypatch.setattr(windows_job, "_kernel32", lambda: fake)
        monkeypatch.setattr(windows_job, "_last_error", lambda: fake.last_error)
        monkeypatch.setattr(windows_job, "_job_refusal_logged", False)
        return fake

    return install


@pytest.mark.unit
class TestContainSuspendedChild:
    def test_a_child_gets_a_kill_on_close_job_before_it_resumes(self, monkeypatch):
        fake = FakeKernel32(threads=[(1, 99), (2, 4242), (3, 7)])
        monkeypatch.setattr(windows_job, "_kernel32", lambda: fake)

        job = windows_job.contain_suspended_child(4242)

        assert isinstance(job, windows_job.ChildJob)
        assert fake.named("SetInformationJobObject") == [
            (
                "SetInformationJobObject",
                windows_job.JobObjectExtendedLimitInformation,
                windows_job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            )
        ]
        names = [c[0] for c in fake.calls]
        # Assigned while still suspended, and only then resumed: its own thread.
        assert names.index("AssignProcessToJobObject") < names.index("ResumeThread")
        assert fake.named("ResumeThread") == [("ResumeThread", 2)]

    def test_a_job_windows_refuses_costs_the_tree_stop_never_the_child(self, monkeypatch, caplog):
        import logging

        fake = FakeKernel32(threads=[(2, 4242)])
        fake.refuse.add("AssignProcessToJobObject")
        monkeypatch.setattr(windows_job, "_kernel32", lambda: fake)

        with caplog.at_level(logging.WARNING):
            job = windows_job.contain_suspended_child(4242)

        assert job is None
        assert fake.named("ResumeThread") == [("ResumeThread", 2)]
        assert any("without a job of its own" in r.getMessage() for r in caplog.records)

    def test_a_refused_job_is_said_once_per_process(self, kernel32, caplog):
        import logging

        fake = kernel32(threads=[(2, 4242), (3, 4343)])
        fake.refuse.add("AssignProcessToJobObject")

        with caplog.at_level(logging.WARNING):
            windows_job.contain_suspended_child(4242)
            windows_job.contain_suspended_child(4343)

        warnings = [r for r in caplog.records if "without a job" in r.getMessage()]
        assert len(warnings) == 1
        assert fake.named("ResumeThread") == [("ResumeThread", 2), ("ResumeThread", 3)]

    def test_any_failure_making_the_job_still_resumes_the_child(self, kernel32, caplog):
        import logging

        fake = kernel32(threads=[(2, 4242)])
        fake.raises["AssignProcessToJobObject"] = ValueError("argument 2: wrong type")

        with caplog.at_level(logging.WARNING):
            assert windows_job.contain_suspended_child(4242) is None

        assert fake.named("ResumeThread") == [("ResumeThread", 2)]
        assert any("ValueError" in r.getMessage() for r in caplog.records)

    def test_a_refused_resume_reports_its_own_error_code(self, kernel32):
        """The code is read at the failing call, not after the thread walk
        ended on ERROR_NO_MORE_FILES (18)."""
        fake = kernel32(threads=[(2, 4242)])
        fake.refuse.add("ResumeThread")

        with pytest.raises(OSError, match=r"error=5\b"):
            windows_job.contain_suspended_child(4242)

    def test_kernel32_is_loaded_once(self, monkeypatch):
        loads = []

        class FakeDLL:
            def __init__(self, name, use_last_error=False):
                loads.append(name)

            def __getattr__(self, name):
                function = SimpleNamespace(restype=None)
                setattr(self, name, function)
                return function

        windows_job._kernel32.cache_clear()
        monkeypatch.setattr(windows_job.ctypes, "WinDLL", FakeDLL, raising=False)
        try:
            assert windows_job._kernel32() is windows_job._kernel32()
            assert loads == ["kernel32"]
        finally:
            windows_job._kernel32.cache_clear()

    def test_a_child_that_cannot_resume_raises_and_its_job_is_closed(self, monkeypatch):
        fake = FakeKernel32(threads=[(1, 99)])  # no thread of 4242
        monkeypatch.setattr(windows_job, "_kernel32", lambda: fake)

        with pytest.raises(OSError, match="ResumeThread"):
            windows_job.contain_suspended_child(4242)
        job_handle = fake.named("AssignProcessToJobObject")[0][1]
        # Kill-on-close: closing the job ends the suspended child.
        assert job_handle in fake.closed


@pytest.mark.unit
class TestChildJob:
    def _job(self, fake):
        return windows_job.ChildJob(fake.CreateJobObjectW(None, None), fake)

    def test_every_member_is_killed_at_once_and_waited_for(self):
        # 10 is a member; 11 is gone already; 12's pid names a process
        # outside the job by the time it is opened: never waited for.
        fake = FakeKernel32(members=[10, 11, 12], gone=[11], foreign=[12])
        job = self._job(fake)

        job.terminate()
        assert job.wait_gone(5.0) is True

        assert fake.named("TerminateJobObject")[0][2] == 1  # Popen.terminate's code
        assert fake.named("WaitForSingleObject") == [("WaitForSingleObject", 10)]
        names = [c[0] for c in fake.calls]
        # Members are opened while they are still members, before the kill.
        assert names.index("OpenProcess") < names.index("TerminateJobObject")

    def test_a_refused_termination_waits_for_nothing_and_keeps_no_handle(self):
        fake = FakeKernel32(members=[10, 11])
        fake.refuse.add("TerminateJobObject")
        job = self._job(fake)

        with pytest.raises(OSError, match="TerminateJobObject"):
            job.terminate()

        opened = [c[2] for c in fake.named("OpenProcess")]
        assert opened == [10, 11]
        member_handles = [h for h, (kind, _) in fake._opened.items() if kind == "process"]
        assert set(member_handles) <= set(fake.closed)
        assert job.wait_gone(5.0) is True  # never waits on a member
        assert fake.named("WaitForSingleObject") == []

    def test_a_member_that_outlives_the_bound_is_reported(self):
        fake = FakeKernel32(members=[10], hung=[10])
        job = self._job(fake)

        job.terminate()

        assert job.wait_gone(0.1) is False

    def test_a_member_started_after_the_listing_is_waited_for_through_the_count(self):
        fake = FakeKernel32(members=[], active=[1, 1, 0])
        job = self._job(fake)

        job.terminate()

        assert job.wait_gone(5.0) is True
        assert fake.active == [0]

    def test_close_releases_every_handle_and_ends_the_job(self):
        fake = FakeKernel32(members=[10], hung=[10])
        job = self._job(fake)
        job.terminate()
        job.wait_gone(0.0)
        handles_before = set(fake.closed)

        job.close()
        job.close()  # idempotent
        job.terminate()  # no-op once closed
        assert job.wait_gone(1.0) is True

        assert len(fake.named("TerminateJobObject")) == 1
        assert len(set(fake.closed) - handles_before) == 2  # the member, the job


TREE_SOURCE = textwrap.dedent(
    """
    # Stand-in for a venv's python.exe: it runs another interpreter as its own
    # child, which inherits its stdout (the log file), then idles.
    import subprocess
    import sys
    import time

    subprocess.Popen(
        [sys.executable, "-c", "import os, time; print(os.getpid(), flush=True); time.sleep(3600)"]
    )
    time.sleep(3600)
    """
)


@pytest.mark.integration
@pytest.mark.skipif(platform.system() != "Windows", reason="job objects are Windows-only")
def test_a_child_s_stop_ends_the_process_it_started_and_frees_its_log(tmp_path):
    """The #910 reproduction: a child whose own child holds the log open.

    Before the child's job, the stop ended the child alone; the process it
    started still held the log, and deleting it failed with WinError 32.
    """
    import psutil

    from src.core.child_stop import CHILD_TERMINATED, start_child, stop_child_tree
    from src.core.subprocess_flags import hidden_console_creationflags

    log = tmp_path / "embedder-child-27400.log"
    with open(log, "ab") as handle:
        proc = start_child(
            [sys.executable, "-c", TREE_SOURCE],
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            creationflags=hidden_console_creationflags(),
        )
    grandchild: psutil.Process | None = None
    try:
        deadline = time.time() + 30
        while time.time() < deadline and grandchild is None:
            text = log.read_text(encoding="utf-8", errors="replace").strip()
            if text.isdigit():
                grandchild = psutil.Process(int(text))
            else:
                time.sleep(0.1)
        assert grandchild is not None, "the child never started its own child"

        assert stop_child_tree(proc) == CHILD_TERMINATED

        assert not grandchild.is_running(), "the stop left the child's own child running"
        # Raised WinError 32 while the grandchild held it. Deleted the way the
        # backend deletes it, so a scanner's brief read is waited out too.
        from src.engines.mlx_child_log import discard_child_log

        discard_child_log(log)
        assert not log.exists()
    finally:
        if grandchild is not None and grandchild.is_running():
            try:
                grandchild.kill()
            except psutil.Error:
                pass  # gone, or no longer the grandchild: nothing of ours to end
        if proc.poll() is None:
            proc.kill()
