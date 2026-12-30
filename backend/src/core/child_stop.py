"""How the backend starts a child process it will stop, and how it stops it.

Every ``llama-server`` child (the chat child, the Knowledge Base embedding
child) is started with :func:`start_child` and stopped with
:func:`stop_child_tree`: the polite stop signal (SIGINT on macOS and Linux),
a wait of ``CHILD_STOP_TIMEOUT_S``, then the kill and a wait of
``CHILD_KILL_TIMEOUT_S`` for it to be reaped.

On Windows the stop reaches the child's whole process tree, never the child
alone: :func:`start_child` starts it suspended, puts it in a job object of its
own and resumes it (`src.launcher.windows_job.ChildJob`), so everything it
starts is in that job too, and the stop terminates the job and waits until
every member is gone. A child that runs another program (a venv's
``python.exe`` runs the base interpreter as its own child) would otherwise
leave that program holding the child's log and pipe after the child itself
was reaped (#910). Windows has no polite stop for a console child the backend
started without a console of its own, so the stop there was already a
termination; it now terminates the tree.

The lifespan shutdown stops two children (the chat child, the Knowledge Base
embedding child), so both bounds are part of the shutdown budget shared with
Electron (``backend/tests/fixtures/shutdown_budget.json``).

The MLX children (macOS) are ``multiprocessing`` processes with their own stop
(`MLX_Engine._terminate_process`, `mlx_embedder.terminate`); they share the
two bounds.
"""

from __future__ import annotations

import platform
import signal
import subprocess
import time
import weakref
from typing import Any, List

from src.core.logging import logger

CHILD_STOP_TIMEOUT_S = 5.0
CHILD_KILL_TIMEOUT_S = 2.0

#: The outcomes :func:`stop_child_tree` returns.
CHILD_ALREADY_EXITED = "already exited"
CHILD_TERMINATED = "terminated"
CHILD_KILLED = "killed (after the stop signal timed out)"
CHILD_TREE_KILLED = "killed (processes it started outlived the stop signal)"

#: Where :func:`start_child` keeps a Windows child's job, on its ``Popen``:
#: the job lives exactly as long as the child's handle, with no registry.
CHILD_JOB_ATTR = "erudi_child_job"


def _windows() -> bool:
    return platform.system() == "Windows"


def start_child(argv: List[str], **popen_kwargs: Any) -> subprocess.Popen:
    """``subprocess.Popen(argv, **popen_kwargs)``, its tree stoppable as one.

    On Windows the child starts suspended, joins a job object of its own and
    only then runs (``popen_kwargs["creationflags"]`` is kept and
    ``CREATE_SUSPENDED`` added), so not one process it starts escapes the job.
    A job that cannot be made costs the tree stop (one WARNING), never the
    spawn. Elsewhere this is ``Popen`` unchanged.

    Raises:
        OSError: What ``Popen`` raises, or, on Windows, anything that failed
            between the start and the resume (the child is killed first; a
            failure that is not an OSError is carried in one, so the callers
            report it as a failed start). An interrupt (``KeyboardInterrupt``,
            ``SystemExit``) also kills the child, and goes on as it is.
    """
    if not _windows():
        return subprocess.Popen(argv, **popen_kwargs)
    from src.launcher import windows_job

    flags = popen_kwargs.pop("creationflags", 0) | windows_job.CREATE_SUSPENDED
    proc = subprocess.Popen(argv, creationflags=flags, **popen_kwargs)
    try:
        job = windows_job.contain_suspended_child(proc.pid)
    except BaseException as exc:
        # A child left suspended would hold its port and its files forever.
        _discard_unstarted(proc)
        if isinstance(exc, OSError) or not isinstance(exc, Exception):
            raise
        raise OSError(f"{type(exc).__name__}: {exc}") from exc
    if job is not None:
        setattr(proc, CHILD_JOB_ATTR, job)
        # A child whose handle is dropped without a stop takes its job's
        # handle with it (kill-on-close ends what is left in it). Never at
        # interpreter exit: the engines' own exit handlers stop their
        # children and record how, and the process's end closes the handle
        # anyway.
        weakref.finalize(proc, job.close).atexit = False
    return proc


def _discard_unstarted(proc: Any) -> None:
    """Kill a child that never ran and close its pipes (best effort)."""
    try:
        proc.kill()
        proc.wait(timeout=CHILD_KILL_TIMEOUT_S)
    except Exception:
        # Best effort: the failure that got here is what the caller reports.
        pass
    for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            # Closing a pipe of a dead child: nothing left to report.
            pass


def _job_of(proc: Any):
    """The child's Windows job, or None (never a test double's attribute)."""
    from src.launcher.windows_job import ChildJob

    job = getattr(proc, CHILD_JOB_ATTR, None)
    return job if isinstance(job, ChildJob) else None


def _still_running(proc: Any, job: Any, timeout: float) -> str | None:
    """Wait at most ``timeout`` for the child and, given its job, every member.

    Returns None when all of them ended, ``"child"`` when the child itself
    still runs, ``"tree"`` when only processes it started do.
    """
    deadline = time.monotonic() + timeout
    try:
        proc.wait(timeout=timeout)
    except Exception:
        # TimeoutExpired: still running (a test double raises TimeoutError).
        return "child"
    if job is None or job.wait_gone(max(0.0, deadline - time.monotonic())):
        return None
    return "tree"


def _terminate_job(proc: Any, job: Any) -> bool:
    """Terminate the child's job; False (one WARNING) when Windows refused."""
    try:
        job.terminate()
        return True
    except OSError as exc:
        logger.warning(
            f"Could not end the processes of child pid {getattr(proc, 'pid', '?')} "
            f"as one ({exc}): stopping the child alone"
        )
        return False


def stop_child_tree(proc: Any) -> str:
    """Stop a child from :func:`start_child`, and on Windows every process it
    started, then wait for them (bounded, see the module docstring).

    Returns :data:`CHILD_ALREADY_EXITED`, :data:`CHILD_TERMINATED`,
    :data:`CHILD_KILLED` (the child itself outlived the stop signal) or
    :data:`CHILD_TREE_KILLED` (the child ended, a process it started did
    not). A child that had already exited still has what is left of its tree
    ended. When Windows refuses to terminate the job (one WARNING) the child
    is stopped alone, and only the child is waited for. The child's job is
    closed on the way out.

    Raises:
        Exception: What ``poll``, the signal or the kill raise when the
            handle is already gone; callers treat the stop as best effort.
    """
    job = _job_of(proc)
    try:
        if proc.poll() is not None:
            if job is not None and _terminate_job(proc, job):
                job.wait_gone(CHILD_KILL_TIMEOUT_S)
            return CHILD_ALREADY_EXITED
        # The job whose termination worked: the one the waits cover.
        tree = None
        if not _windows():
            proc.send_signal(signal.SIGINT)
        elif job is not None and _terminate_job(proc, job):
            tree = job
        else:
            proc.terminate()
        running = _still_running(proc, tree, CHILD_STOP_TIMEOUT_S)
        if running is None:
            return CHILD_TERMINATED
        if tree is not None:
            _terminate_job(proc, tree)
        proc.kill()
        _still_running(proc, tree, CHILD_KILL_TIMEOUT_S)
        return CHILD_KILLED if running == "child" else CHILD_TREE_KILLED
    finally:
        if job is not None:
            job.close()
