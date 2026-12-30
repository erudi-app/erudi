"""A child's stop reaches its whole process tree on Windows (#910).

`child_stop.start_child` starts a Windows child suspended, in a job object of
its own, and `stop_child_tree` terminates that job and waits for every member
to be gone, so no process the child started still holds its log when the
backend deletes it. Elsewhere both are the plain `Popen` start and the
SIGINT / wait / SIGKILL stop. The OS is replaced here: a fake `Popen`, the
platform name, and a `ChildJob` double; `test_windows_job.py` covers the
job's own Win32 calls.
"""

from __future__ import annotations

import logging
import signal
import subprocess
from types import SimpleNamespace

import pytest

from src.core import child_stop
from src.launcher import windows_job

pytestmark = pytest.mark.unit


class FakeStream:
    closed = False

    def close(self):
        self.closed = True


class FakeProc:
    """The `Popen` surface the stop reads; `wait` times out while `alive`."""

    def __init__(self, *, alive=True, exits_on_signal=True, pid=4242):
        self.pid = pid
        self.alive = alive
        self.exits_on_signal = exits_on_signal
        self.returncode = None if alive else 0
        self.calls = []
        self.stdout = FakeStream()

    def poll(self):
        return None if self.alive else self.returncode

    def _end(self, code):
        self.alive = False
        self.returncode = code

    def send_signal(self, sig):
        self.calls.append(("signal", sig))
        if self.exits_on_signal:
            self._end(0)

    def terminate(self):
        self.calls.append(("terminate",))
        if self.exits_on_signal:
            self._end(1)

    def kill(self):
        self.calls.append(("kill",))
        self._end(1)

    def wait(self, timeout=None):
        self.calls.append(("wait", timeout))
        if self.alive:
            raise subprocess.TimeoutExpired("child", timeout)
        return self.returncode


class FakeJob(windows_job.ChildJob):
    """A job whose members end when it is terminated, unless `stuck`."""

    def __init__(self, proc, *, stuck=False, refuses=False, child_survives=False):
        self.proc = proc
        self.stuck = stuck
        self.refuses = refuses
        self.child_survives = child_survives
        self.calls = []

    def terminate(self, exit_code=1):
        self.calls.append(("terminate", exit_code))
        if self.refuses:
            raise OSError("TerminateJobObject failed (error=5)")
        if not self.child_survives:
            self.proc._end(exit_code)

    def wait_gone(self, timeout):
        self.calls.append(("wait_gone", timeout))
        return not self.stuck

    def close(self):
        self.calls.append(("close",))


@pytest.fixture
def on(monkeypatch):
    def set_system(name):
        monkeypatch.setattr(child_stop.platform, "system", lambda: name)

    return set_system


def _with_job(proc, **kwargs):
    job = FakeJob(proc, **kwargs)
    setattr(proc, child_stop.CHILD_JOB_ATTR, job)
    return job


# ====================== start_child ======================


class TestStartChild:
    def test_posix_is_popen_unchanged(self, monkeypatch, on):
        on("Linux")
        seen = {}

        def fake_popen(argv, **kwargs):
            seen.update(argv=argv, kwargs=kwargs)
            return SimpleNamespace(pid=7)

        monkeypatch.setattr(child_stop.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(
            windows_job,
            "contain_suspended_child",
            lambda pid: pytest.fail("no job off Windows"),
        )

        proc = child_stop.start_child(["srv", "--port", "1"], stdout=subprocess.PIPE)

        assert seen == {"argv": ["srv", "--port", "1"], "kwargs": {"stdout": subprocess.PIPE}}
        assert not hasattr(proc, child_stop.CHILD_JOB_ATTR)

    def test_windows_starts_suspended_in_a_job_of_its_own(self, monkeypatch, on):
        on("Windows")
        seen = {}
        proc = FakeProc()
        job = FakeJob(proc)

        def fake_popen(argv, **kwargs):
            seen.update(kwargs)
            return proc

        def contain(pid):
            seen["contained"] = pid
            return job

        monkeypatch.setattr(child_stop.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(windows_job, "contain_suspended_child", contain)

        started = child_stop.start_child(["srv"], creationflags=0x08000000)

        # The caller's flag (CREATE_NO_WINDOW) is kept, CREATE_SUSPENDED added.
        assert seen["creationflags"] == 0x08000000 | windows_job.CREATE_SUSPENDED
        assert seen["contained"] == proc.pid
        assert getattr(started, child_stop.CHILD_JOB_ATTR) is job

    def test_a_popen_double_never_meets_kernel32(self, monkeypatch, on):
        """A test that replaces `subprocess.Popen` gets its double back, never
        containment of a pid no process carries (tests/conftest.py)."""
        on("Windows")
        double = SimpleNamespace(pid=4242)
        monkeypatch.setattr(child_stop.subprocess, "Popen", lambda argv, **kw: double)
        monkeypatch.setattr(
            windows_job, "_kernel32", lambda: pytest.fail("kernel32 reached by a double")
        )

        assert child_stop.start_child(["srv"]) is double

    def test_windows_without_a_job_still_runs_the_child(self, monkeypatch, on):
        on("Windows")
        proc = FakeProc()
        monkeypatch.setattr(child_stop.subprocess, "Popen", lambda argv, **kw: proc)
        monkeypatch.setattr(windows_job, "contain_suspended_child", lambda pid: None)

        assert child_stop.start_child(["srv"]) is proc
        assert not hasattr(proc, child_stop.CHILD_JOB_ATTR)

    def test_windows_child_that_cannot_resume_is_killed_and_the_start_fails(self, monkeypatch, on):
        on("Windows")
        proc = FakeProc()
        monkeypatch.setattr(child_stop.subprocess, "Popen", lambda argv, **kw: proc)

        def refuse(pid):
            raise OSError("ResumeThread of pid 4242 failed (error=5)")

        monkeypatch.setattr(windows_job, "contain_suspended_child", refuse)

        with pytest.raises(OSError, match="ResumeThread"):
            child_stop.start_child(["srv"])
        assert ("kill",) in proc.calls
        assert proc.stdout.closed

    def test_any_other_failure_before_the_resume_kills_the_child_too(self, monkeypatch, on):
        """Not only an OSError: whatever fails between Popen and the resume
        must not leave a suspended child holding its log, and reaches the
        callers as the OSError they map to EngineException."""
        on("Windows")
        proc = FakeProc()
        monkeypatch.setattr(child_stop.subprocess, "Popen", lambda argv, **kw: proc)

        def broken(pid):
            raise ValueError("argument 2: wrong type")

        monkeypatch.setattr(windows_job, "contain_suspended_child", broken)

        with pytest.raises(OSError, match="ValueError: argument 2: wrong type"):
            child_stop.start_child(["srv"])
        assert ("kill",) in proc.calls
        assert proc.stdout.closed

    def test_an_interrupt_before_the_resume_kills_the_child_and_goes_on(self, monkeypatch, on):
        on("Windows")
        proc = FakeProc()
        monkeypatch.setattr(child_stop.subprocess, "Popen", lambda argv, **kw: proc)

        def interrupted(pid):
            raise KeyboardInterrupt

        monkeypatch.setattr(windows_job, "contain_suspended_child", interrupted)

        with pytest.raises(KeyboardInterrupt):
            child_stop.start_child(["srv"])
        assert ("kill",) in proc.calls

    def test_the_job_closes_with_the_handle_never_at_interpreter_exit(self, monkeypatch, on):
        """The engines' own exit handlers stop their children and record how;
        a job closed first at exit would leave them a child already dead."""
        import weakref

        on("Windows")
        proc = FakeProc()
        monkeypatch.setattr(child_stop.subprocess, "Popen", lambda argv, **kw: proc)
        monkeypatch.setattr(windows_job, "contain_suspended_child", lambda pid: FakeJob(proc))
        finalizers = []
        real_finalize = weakref.finalize

        def record(obj, func, *args):
            finalizer = real_finalize(obj, func, *args)
            finalizers.append(finalizer)
            return finalizer

        monkeypatch.setattr(child_stop.weakref, "finalize", record)

        child_stop.start_child(["srv"])

        assert len(finalizers) == 1
        assert finalizers[0].atexit is False
        finalizers[0].detach()


# ====================== stop_child_tree ======================


class TestStopOffWindows:
    def test_sigint_then_the_bounded_wait(self, on):
        on("Linux")
        proc = FakeProc()

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_TERMINATED
        assert proc.calls == [
            ("signal", signal.SIGINT),
            ("wait", child_stop.CHILD_STOP_TIMEOUT_S),
        ]

    def test_a_child_deaf_to_sigint_is_killed_and_reaped(self, on):
        on("Darwin")
        proc = FakeProc(exits_on_signal=False)

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_KILLED
        assert proc.calls[-2:] == [("kill",), ("wait", child_stop.CHILD_KILL_TIMEOUT_S)]

    def test_an_exited_child_is_left_alone(self, on):
        on("Linux")
        proc = FakeProc(alive=False)

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_ALREADY_EXITED
        assert proc.calls == []


class TestStopOnWindows:
    def test_the_job_is_terminated_and_every_member_waited_for(self, on):
        on("Windows")
        proc = FakeProc()
        job = _with_job(proc)

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_TERMINATED
        # The job, never the child alone; the wait covers the tree.
        assert ("terminate",) not in proc.calls
        assert job.calls[0] == ("terminate", 1)
        assert job.calls[1][0] == "wait_gone"
        assert 0 <= job.calls[1][1] <= child_stop.CHILD_STOP_TIMEOUT_S
        assert job.calls[-1] == ("close",)

    def test_a_child_still_running_after_the_stop_bound_is_killed(self, on):
        on("Windows")
        proc = FakeProc()
        job = _with_job(proc, stuck=True, child_survives=True)

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_KILLED
        assert ("kill",) in proc.calls
        assert job.calls[-1] == ("close",)

    def test_a_tree_still_there_after_the_stop_bound_is_killed(self, on):
        """The child left at once; a process it started did not. The outcome
        says so, never that the child itself ignored the stop."""
        on("Windows")
        proc = FakeProc()
        job = _with_job(proc, stuck=True)

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_TREE_KILLED
        assert [c for c in job.calls if c[0] == "terminate"] == [("terminate", 1)] * 2
        assert ("kill",) in proc.calls
        waits = [c[1] for c in job.calls if c[0] == "wait_gone"]
        assert len(waits) == 2 and waits[1] <= child_stop.CHILD_KILL_TIMEOUT_S
        assert job.calls[-1] == ("close",)

    def test_an_exited_child_s_leftover_tree_is_ended(self, on):
        on("Windows")
        proc = FakeProc(alive=False)
        job = _with_job(proc)

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_ALREADY_EXITED
        assert job.calls == [
            ("terminate", 1),
            ("wait_gone", child_stop.CHILD_KILL_TIMEOUT_S),
            ("close",),
        ]

    def test_a_job_windows_refuses_falls_back_to_the_child_alone(self, on, caplog):
        on("Windows")
        proc = FakeProc()
        _with_job(proc, refuses=True)

        job = getattr(proc, child_stop.CHILD_JOB_ATTR)
        job.stuck = True  # members nothing ended: never waited for

        with caplog.at_level(logging.WARNING):
            outcome = child_stop.stop_child_tree(proc)

        assert outcome == child_stop.CHILD_TERMINATED
        assert ("terminate",) in proc.calls
        assert ("kill",) not in proc.calls
        assert not [c for c in job.calls if c[0] == "wait_gone"]
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        assert "stopping the child alone" in warnings[0].getMessage()

    def test_a_child_without_a_job_is_terminated_alone(self, on):
        on("Windows")
        proc = FakeProc()

        assert child_stop.stop_child_tree(proc) == child_stop.CHILD_TERMINATED
        assert proc.calls[0] == ("terminate",)

    def test_a_test_double_s_auto_attribute_is_never_taken_for_a_job(self, on):
        from unittest.mock import MagicMock

        on("Windows")
        proc = MagicMock()
        proc.poll.return_value = None

        child_stop.stop_child_tree(proc)

        proc.terminate.assert_called_once()
