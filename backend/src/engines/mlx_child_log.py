"""Keep what the `mlx_vlm.server` child prints, so its death has last words.

`llama-server` is a `subprocess.Popen`: its merged stdout+stderr is a pipe the
parent drains into a bounded tail (`child_output.ChildOutputDrainer`), and that
tail is what a crash report quotes. The MLX child is a
`multiprocessing.Process`, which has no pipe -- its file descriptors are the
BACKEND's own, so before this module the child's output went to the backend's
stdout (the newline-delimited JSON channel `run.py` owns) and nothing of it
reached `backend.log` or the Diagnostics page. A probe timeout or a Metal
failure surfaced as an exit code and nothing else.

Since the parent cannot read the child, the child captures itself: this module
redirects its output into a per-spawn file in the backend's log directory, and
the parent reads the tail of that file exactly where the llama-cpp engines read
their drainer.

Why `os.dup2` and not `contextlib.redirect_stdout`
--------------------------------------------------
`redirect_stdout`/`redirect_stderr` rebind the `sys.stdout` / `sys.stderr`
OBJECTS, which covers Python-level writes and nothing else:

  - mlx and Metal are native code. A GPU command-buffer error, an allocator
    abort, a dyld failure -- the things that kill this child -- are written
    straight to file descriptor 1 or 2 by C, which never consults `sys.stdout`.
    Those are the last words worth having, and `dup2` is the only way to get
    them.
  - Handlers built before the redirect keep the stream they captured.
    `mlx_vlm.server.cli.main` calls `logging.basicConfig`, and uvicorn
    configures its own handlers, both AFTER this runs -- but any handler built
    earlier (in an import) would keep writing to the inherited descriptor.
  - `dup2` also stops the child from writing into the backend's stdout, which
    the Electron main process parses as launcher events.

`sys.stdout` / `sys.stderr` are additionally rebound to line-buffered wrappers
over the redirected descriptors: Python block-buffers 8 KiB when its output is
a file, and a child killed with a full buffer would take its last lines with
it.

Layout and lifetime
-------------------
One file per spawn, named after the port the child serves
(``mlx-child-<port>.log`` in the log directory `runtime_paths` resolves). Each
spawn rolls the previous file to ``.1`` and drops what falls off, so a port
keeps at most :data:`KEEP_PER_PORT` files; a size guard keeps the live file
under :data:`MAX_CHILD_LOG_BYTES` the same way while the child runs -- by
copying it aside and truncating it, since the child holds it open -- so a
chatty server cannot fill the disk. An orderly stop
deletes the files (a file Windows still holds open after a bounded retry is
left, with a WARNING, for the next spawn on that port to roll); a child that
died on its own keeps them, because that is the only account of the death
there is.

Nothing secret reaches the file: the child receives its ``--api-key`` through
the pickled argv, and neither `mlx_vlm.server.cli` nor uvicorn ever prints it
(cli.py exports it to ``MLX_VLM_SERVER_API_KEY`` and moves on).
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Union

from src.launcher import ensure_runtime_paths_initialized

#: One live file plus one previous, per port.
KEEP_PER_PORT = 2

#: Roll the live file once it grows past this. mlx-vlm logs a line per request
#: and, at DEBUG, per generation step.
MAX_CHILD_LOG_BYTES = 2 * 1024 * 1024

#: How often the in-child guard looks at the file size.
SIZE_CHECK_INTERVAL_S = 5.0

#: How much of the tail a crash report quotes, matching the llama-cpp engines.
DEFAULT_TAIL_CHARS = 2000

CHILD_LOG_PREFIX = "mlx-child-"

_CHILD_LOGGER_NAME = "erudi.mlx-child"


def _log_dir() -> Path:
    """The backend's log directory, beside ``backend.log``."""
    return ensure_runtime_paths_initialized().log_dir


def child_log_path(port: int, log_dir: Optional[Path] = None) -> Path:
    """Where the child serving ``port`` writes what it prints."""
    return (log_dir if log_dir is not None else _log_dir()) / f"{CHILD_LOG_PREFIX}{port}.log"


def prepare_child_log(port: int, log_dir: Optional[Path] = None) -> Path:
    """Make room for a new spawn's file and return its path.

    Called in the PARENT, before the child starts: only the parent knows where
    the log directory is (a frozen child re-executes the binary with
    uninitialized runtime paths, and would resolve the development layout
    inside a read-only bundle), so the resolved path travels down as a spawn
    argument.

    Raises:
        OSError: If the directory cannot be created or the previous file
            cannot be rolled. The caller treats capture as best effort.
    """
    path = child_log_path(port, log_dir=log_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    roll_child_log(path)
    return path


def roll_child_log(path: Union[str, Path], keep: int = KEEP_PER_PORT) -> None:
    """Roll ``path`` to ``path.1`` (then ``.2`` ...), dropping the oldest.

    A no-op when nothing has been written yet. ``keep`` counts the live file,
    so the default keeps ``path`` and ``path.1``.
    """
    path = Path(path)
    if keep <= 1:
        path.unlink(missing_ok=True)
        return
    Path(f"{path}.{keep - 1}").unlink(missing_ok=True)
    for index in range(keep - 2, 0, -1):
        source = Path(f"{path}.{index}")
        if source.exists():
            os.replace(source, f"{path}.{index + 1}")
    if path.exists():
        os.replace(path, f"{path}.1")


def discard_child_log(path: Union[str, Path], keep: int = KEEP_PER_PORT) -> None:
    """Delete a port's files. Used after an orderly stop, never after a crash.

    Never raises. Windows refuses to delete a file another process still
    holds open (a sharing violation, ``PermissionError`` with ``winerror``
    32): a process the
    stopped child started that is still being torn down, or a scanner
    reading the file. Each refusal is retried for at most
    :data:`DISCARD_RETRY_S` in all, then the file is left in place with one
    WARNING naming it, and the next spawn on that port rolls it
    (:func:`roll_child_log`), so a port still never holds more than
    ``keep`` files. Any other failure leaves the file at once, also with one
    WARNING: the child is stopped either way, and a file left behind is not
    a failed stop.
    """
    path = Path(path)
    deadline = _monotonic() + DISCARD_RETRY_S
    for target in [path, *(Path(f"{path}.{index}") for index in range(1, keep))]:
        _unlink_until(target, deadline)


#: How long, in all, a stopped child's files may refuse their deletion before
#: they are left in place. Part of the shutdown budget
#: (``backend/tests/fixtures/shutdown_budget.json``): the lifespan deletes the
#: embedding child's files after its stop.
DISCARD_RETRY_S = 1.0

#: The Windows error of a file another process holds open.
_ERROR_SHARING_VIOLATION = 32

#: The first pause between two tries, doubled after each one.
_DISCARD_FIRST_PAUSE_S = 0.05

# Seams for the tests (a fake clock), never patched globally.
_monotonic = time.monotonic
_sleep = time.sleep


def _unlink_until(target: Path, deadline: float) -> None:
    """Delete ``target`` (absent is fine), retrying a sharing violation
    until ``deadline``; a file left behind is said once at WARNING."""
    pause = _DISCARD_FIRST_PAUSE_S
    while True:
        try:
            target.unlink(missing_ok=True)
            return
        except PermissionError as exc:
            remaining = deadline - _monotonic()
            # Only a Windows sharing violation passes; EACCES on macOS or
            # Linux (a folder without write permission) does not.
            if getattr(exc, "winerror", None) != _ERROR_SHARING_VIOLATION or remaining <= 0:
                _warn_left(target, exc)
                return
            _sleep(min(pause, remaining))
            pause *= 2
        except OSError as exc:
            _warn_left(target, exc)
            return


def _warn_left(target: Path, exc: OSError) -> None:
    # Imported here: this module also runs inside the MLX child, which must
    # never import the backend's logger (it would open a second writer on
    # backend.log). Deleting a stopped child's files is parent-side only.
    from src.core.logging import logger

    logger.warning(
        f"Could not delete the stopped child's log {target} "
        f"({type(exc).__name__}: {exc}); left in place, the next child on "
        f"this port rolls it"
    )


def read_child_log_tail(
    path: Union[str, Path],
    max_chars: int = DEFAULT_TAIL_CHARS,
    since: Optional[float] = None,
) -> str:
    """The child's last ``max_chars`` characters, oldest first, or ``""``.

    Reads the rolled ``.1`` file too: a roll that happened moments before the
    crash would otherwise leave a tail of two lines.

    ``since`` is the spawn's start time (``time.time()``), and it decides
    whether that ``.1`` belongs to this child at all. Ports are reused and a
    crashed child keeps its file, so the next spawn on the same port rolls a
    DEAD child's output to ``.1``; quoting it would put the previous failure
    at the top of this one's report -- two crashes read as one, the wrong one
    first. A ``.1`` last written before the spawn began is therefore skipped.
    Passing ``None`` reads whatever is there (tests, and any caller with no
    spawn to speak of).

    Never raises -- an absent, unreadable or half-written file is answered
    with what could be read.
    """
    path = Path(path)
    tail = _read_tail(path, max_chars)
    if len(tail) < max_chars:
        rolled = Path(f"{path}.1")
        if _belongs_to_spawn(rolled, since):
            previous = _read_tail(rolled, max_chars - len(tail))
            if previous:
                tail = f"{previous}{tail}"
    return tail


def log_size(path: Union[str, Path]) -> int:
    """The live file's size in bytes, the mark ``read_child_log_from`` reads
    from; 0 when it is absent or unreadable."""
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def read_child_log_from(
    path: Union[str, Path], offset: int, max_chars: int = DEFAULT_TAIL_CHARS
) -> str:
    """What the live file gained after ``offset`` (a ``log_size`` mark), at
    most its last ``max_chars`` characters, or ``""``.

    A file smaller than the mark was rolled or truncated since (the size cap,
    ``roll_open_log``): everything in it is newer, so it is read whole. The
    rolled ``.1`` is not read: a line is attributed to a turn only when it is
    certainly from the turn. Never raises.
    """
    path = Path(path)
    if log_size(path) < offset:
        offset = 0
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            raw = handle.read()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    return text[-max_chars:] if len(text) > max_chars else text


def _belongs_to_spawn(path: Path, since: Optional[float]) -> bool:
    """Whether ``path`` was last written after the spawn at ``since`` began.

    That is what tells the two ways a ``.1`` comes to exist apart. A dead
    child's file is set aside by the next spawn with a rename
    (:func:`roll_child_log`), and a rename does not touch the modification
    time, so it still carries that child's last write -- older than the spawn
    that inherited it. This child's own roll (:func:`roll_open_log`) copies
    bytes into a new file, so the copy is stamped as it happens -- inside the
    spawn, and kept.
    """
    if since is None:
        return True
    try:
        return path.stat().st_mtime >= since
    except OSError:
        return False


def _read_tail(path: Path, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            # 4 bytes is the widest a UTF-8 character gets, so this always
            # holds at least `max_chars` characters.
            if size > max_chars * 4:
                handle.seek(size - max_chars * 4)
            raw = handle.read()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    return text[-max_chars:] if len(text) > max_chars else text


# ----------------------------------------------------------------------
# In-child: capture
# ----------------------------------------------------------------------


def redirect_stdio_to(
    path: Union[str, Path],
    *,
    max_bytes: int = MAX_CHILD_LOG_BYTES,
    check_interval: float = SIZE_CHECK_INTERVAL_S,
    keep: int = KEEP_PER_PORT,
) -> None:
    """Send this process's descriptors 1 and 2 to ``path`` (child side).

    After this call every write -- `print`, the stdlib logging handlers
    mlx-vlm and uvicorn build next, and anything native code writes straight to
    a descriptor -- lands in ``path``, line by line.

    A daemon thread watches the file and rolls it past ``max_bytes`` so an
    endless child cannot fill the disk; pass ``max_bytes=0`` to disable it.

    Raises:
        OSError: If the file cannot be opened. The caller keeps the server
            running without capture rather than failing the spawn.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _bind_stdio(path)
    if max_bytes > 0:
        threading.Thread(
            target=_size_guard,
            args=(path, max_bytes, check_interval, keep),
            name="mlx-child-log-guard",
            daemon=True,
        ).start()


def _bind_stdio(path: Path) -> None:
    """Point descriptors 1 and 2 at ``path`` and rebind the Python streams."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None:
                stream.flush()
        except Exception:
            # A stream that cannot be flushed is one we are replacing anyway.
            pass
    handle = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.dup2(handle, 1)
        os.dup2(handle, 2)
    finally:
        os.close(handle)
    # Line buffering: a child killed mid-load must not take its last lines
    # away in an 8 KiB block buffer. `closefd=False` so these wrappers never
    # close the descriptors they borrow.
    sys.stdout = open(1, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False)
    sys.stderr = open(2, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False)


def roll_open_log(path: Union[str, Path], fd: int = 1, keep: int = KEEP_PER_PORT) -> None:
    """Roll a file the caller is HOLDING OPEN, without renaming it.

    This is what `logrotate` calls ``copytruncate``, and it exists for exactly
    this situation. The child writes through descriptors 1 and 2; renaming that
    file works on POSIX but not on Windows, which refuses to rename a file with
    open handles -- so the rename-and-reopen dance silently disabled the size
    cap there, and would do the same for any future child using this helper.
    Copying the bytes aside and truncating through the descriptor that is
    already bound needs no rename and no second `dup2`, and behaves the same
    everywhere.

    The trade: a line written between the copy and the truncate is lost. That
    is `copytruncate`'s known cost and the right one here -- this is a size cap
    on a diagnostic file, not an audit trail.

    The already-rolled ``.1``, ``.2`` ... files are closed, so those are moved
    with a plain rename. Truncation goes through ``fd``, which was opened
    ``O_APPEND``: every later write still lands at the (new) end of the file,
    with no sparse hole where the old bytes were.
    """
    path = Path(path)
    if keep > 1:
        Path(f"{path}.{keep - 1}").unlink(missing_ok=True)
        for index in range(keep - 2, 0, -1):
            source = Path(f"{path}.{index}")
            if source.exists():
                os.replace(source, f"{path}.{index + 1}")
        shutil.copyfile(path, f"{path}.1")
    os.ftruncate(fd, 0)


def _size_guard(path: Path, max_bytes: int, check_interval: float, keep: int) -> None:
    """Roll ``path`` whenever it outgrows ``max_bytes`` (daemon thread)."""
    while True:
        time.sleep(check_interval)
        try:
            if path.stat().st_size <= max_bytes:
                continue
            roll_open_log(path, fd=1, keep=keep)
        except OSError as exc:
            # The cap is best effort: a file that cannot be copied or truncated
            # costs the bound and nothing else. Recorded once and then given up
            # on, because retrying every interval would fill the very file it
            # failed to bound.
            child_warning(f"child log size cap disabled: {type(exc).__name__}: {exc}")
            return


def write_child_record(level: str, message: str) -> None:
    """Write one levelled line to the captured stderr, as the backend would.

    Deliberately not the stdlib `logging` module: this runs before mlx-vlm's
    own `logging.basicConfig`, `src.core.logging` must not be imported in the
    child (it would open a SECOND writer on `backend.log`, with two processes
    rotating one file), and `sys.stderr` has to be resolved at call time
    because a roll replaces it.
    """
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    try:
        stream = sys.stderr
        if stream is None:
            return
        stream.write(f"[{level}] {stamp}Z - {_CHILD_LOGGER_NAME} - {message}\n")
        stream.flush()
    except Exception:
        # The child's own diagnostics must never be what kills the child.
        pass


def child_warning(message: str) -> None:
    """Record a degraded-but-running condition from inside the child."""
    write_child_record("WARNING", message)
