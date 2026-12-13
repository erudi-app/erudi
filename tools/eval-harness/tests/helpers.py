"""Helpers shared by the tests that run the fake app as separate processes."""

import sys
import sysconfig
from pathlib import Path

import psutil


def real_python() -> Path:
    """The interpreter binary that really runs Python.

    On a macOS framework build (python.org `.pkg`, what setup-python installs), `bin/python3.X` is a
    stub that re-execs `Python.app/Contents/MacOS/Python` and rewrites argv[0], so a link to it never
    shows up under its own name in the process list. A link to the real binary does.
    """
    framework = sysconfig.get_config_var("PYTHONFRAMEWORK")
    if not framework:
        return Path(sys.executable)
    version = sysconfig.get_config_var("py_version_short")
    prefix = Path(sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX"))
    return (
        prefix
        / f"{framework}.framework"
        / "Versions"
        / version
        / "Resources"
        / "Python.app"
        / "Contents"
        / "MacOS"
        / framework
    )


def kill_tree(proc: psutil.Process, created: float) -> None:
    """Kill `proc` and everything below it, once `proc` is checked to be the process started at
    `created` (PIDs are reused, so a PID alone proves nothing)."""
    try:
        if abs(proc.create_time() - created) >= 5:
            return
        victims = [*proc.children(recursive=True), proc]
    except psutil.Error:
        return
    for victim in victims:
        try:
            victim.kill()
        except psutil.Error:
            pass  # already gone
