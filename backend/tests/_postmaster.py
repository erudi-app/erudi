"""The postmaster of a test's own cluster, as its `postmaster.pid` names it.

A pid file outlives a postmaster that was killed, and the pid it names may
belong to any process since: on Windows a pid is soon reused, and a kill is
`TerminateProcess` on whoever holds it. A test therefore kills only a process
that is a postgres and that started when the file says its postmaster did
(the third line: the postmaster's start, in whole seconds since the epoch).
Anything else is left alone, with a note on stderr saying what was found.
"""

from __future__ import annotations

import sys
from pathlib import Path

import psutil

# How far a process's creation may sit from the start the file records: the
# postmaster writes it (whole seconds) just after it is created, and Linux
# derives creation times from the boot time, itself in whole seconds.
LATE_S = 2.0
# How long a postmaster may take, on a loaded runner, between its creation
# and the start it records.
EARLY_S = 60.0


def cluster_postmaster(data_dir: Path | str) -> psutil.Process | None:
    """The live postmaster `<data_dir>/postmaster.pid` names, or None: no
    file, a file half written, a pid gone, or a pid that is not that very
    postmaster (noted on stderr)."""
    pid_file = Path(data_dir) / "postmaster.pid"
    try:
        lines = pid_file.read_text(encoding="utf-8").splitlines()
        pid, recorded = int(lines[0]), float(lines[2])
    except (OSError, ValueError, IndexError):
        return None  # nothing named, or not yet: no postmaster to stop
    try:
        proc = psutil.Process(pid)
        name, created = proc.name(), proc.create_time()
    except psutil.Error:
        return None  # gone: what the caller wanted
    if name.lower().startswith("postgres") and recorded - EARLY_S <= created <= recorded + LATE_S:
        return proc
    print(
        f"{pid_file} names pid {pid} ({name}, created at {created:.0f}; the file "
        f"records a postmaster started at {recorded:.0f}): not this cluster's "
        "postmaster, not killed",
        file=sys.stderr,
    )
    return None
