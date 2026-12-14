"""Launch and quit the installed app. The harness only ever signals the app's main process."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .discovery import DiscoveryContext, ProcInfo, classify_snapshot, is_main_binary
from .layout import AppLayout


def running_erudi(
    procs: list[ProcInfo], layout: AppLayout, api_port: int, exclude: set[int]
) -> dict[int, str]:
    """{pid: category} of Erudi processes of this installation already running."""
    ctx = DiscoveryContext(
        install_dirs=layout.install_dirs,
        data_root=str(layout.data_root),
        api_port=api_port,
        exclude_pids=frozenset(exclude),
    )
    _, classified = classify_snapshot(procs, ctx)
    return {pid: c.category for pid, c in classified.items()}


def clean_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """The harness runs inside a uv virtualenv: do not leak it into the app (its frozen backend, pg tools)."""
    env = dict(os.environ if env is None else env)
    venv = env.pop("VIRTUAL_ENV", None)
    for key in list(env):
        if key.startswith(("UV_", "PYTHON")) or key == "__PYVENV_LAUNCHER__":
            env.pop(key)
    if venv and "PATH" in env:
        env["PATH"] = os.pathsep.join(
            p for p in env["PATH"].split(os.pathsep) if not p.startswith(venv)
        )
    return env


def launch(layout: AppLayout, cdp_port: int, console_log: Path) -> subprocess.Popen:
    """Exec the main binary directly (not `open -a`) so the harness knows the main PID."""
    if not layout.main_exe or not Path(layout.main_exe).exists():
        raise FileNotFoundError(f"app binary not found: {layout.main_exe}")
    console_log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(console_log, "ab")
    kwargs: dict = {
        "stdout": fh,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "env": clean_env(),
    }
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP
        )  # Ctrl+C in the harness does not reach the app
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen([str(layout.main_exe), f"--remote-debugging-port={cdp_port}"], **kwargs)


def quit_command(layout: AppLayout, main_pid: int) -> list[str] | None:
    """The quit command, or None when a signal to the process is the graceful path.

    Windows: taskkill without /F on the PID. macOS and Linux: SIGTERM, which Electron handles as a
    graceful quit. Every path is addressed by PID, never by application name: with two installs
    running, a name could resolve to the other one.
    """
    if layout.os_name == "windows":
        return ["taskkill", "/PID", str(main_pid)]
    return None


class QuitRefused(Exception):
    """The process about to be signalled is not the Erudi main the harness elected."""


@dataclass
class LiveProcess:
    """A process read just now, and the way to signal that very process (psutil re-checks that the
    pid still names it)."""

    info: ProcInfo
    send_signal: Callable[[int], None] | None = None


def process_info(pid: int) -> LiveProcess | None:
    """The live process `pid`, or None when it is gone or unreadable."""
    import psutil

    try:
        proc = psutil.Process(pid)
        info = ProcInfo(
            pid=pid,
            ppid=proc.ppid(),
            name=proc.name(),
            exe=proc.exe() or "",
            cmdline=tuple(proc.cmdline()),
            create_time=proc.create_time(),
        )
        return LiveProcess(info, proc.send_signal)
    except (psutil.Error, OSError):
        return None


def launched_identity(
    launched, main_pid: int, lookup: Callable[[int], LiveProcess | None] = process_info
) -> float | None:
    """Start time of the app the harness itself launched, while it is not reaped (its pid cannot be
    reused), for a quit that comes before the sampler has read the main process."""
    if launched is None or launched.pid != main_pid or launched.poll() is not None:
        return None
    live = lookup(main_pid)
    return live.info.create_time if live is not None and live.info.create_time > 0 else None


def verify_main(
    pid: int,
    created: float | None,
    ctx: DiscoveryContext,
    lookup: Callable[[int], LiveProcess | None] = process_info,
) -> LiveProcess:
    """The live process `pid`, once it is checked to be this installation's Erudi main binary and,
    when `created` is given, the very process that was elected (PIDs are reused). Raises QuitRefused."""
    live = lookup(pid)
    if live is None:
        raise QuitRefused(f"pid {pid} is gone")
    proc = live.info
    if not is_main_binary(proc, ctx):
        raise QuitRefused(
            f"pid {pid} ({proc.exe or proc.name}) is not this installation's Erudi main"
        )
    if created is not None:
        if proc.create_time <= 0:
            raise QuitRefused(f"pid {pid} start time is unreadable, its identity cannot be checked")
        if abs(proc.create_time - created) >= 1.0:
            raise QuitRefused(
                f"pid {pid} started at another time than the elected main (pid reused)"
            )
    return live


def graceful_quit(
    layout: AppLayout,
    main_pid: int,
    ctx: DiscoveryContext,
    created: float | None,
    lookup: Callable[[int], LiveProcess | None] = process_info,
    run_cmd: Callable[..., object] = subprocess.run,
) -> str:
    """Quit the elected main. The target is verified again right before anything is sent: the same
    process (create time) and still this installation's Erudi binary, else QuitRefused and nothing
    is sent. `created` is required: a main whose start time was never read is not signalled.
    On macOS and Linux the SIGTERM goes to the verified process object, on Windows a taskkill
    by PID."""
    if created is None or created <= 0:
        raise QuitRefused(f"pid {main_pid} has no recorded start time")
    live = verify_main(main_pid, created, ctx, lookup)
    cmd = quit_command(layout, main_pid)
    if cmd:
        run_cmd(cmd, capture_output=True, timeout=30)
        return " ".join(cmd)
    live.send_signal(signal.SIGTERM)
    return f"SIGTERM {main_pid}"
