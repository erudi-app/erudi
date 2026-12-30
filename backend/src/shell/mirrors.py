"""Where the shell's mirrors live, and how they go (#541).

Every mirror is a folder of ``<home>/mirrors/<instance id>/``: one per run
of a turn (``new_mirror_dir``), which bashkit mounts at ``/workspace``, and
which each command fills (``cow.build_mirror``) and empties again. The home
holds the work folders too, so a mirror sits on their volume, as hard links
and clones require.

Nothing here waits on a deletion: a used mirror's entries are moved aside in
one rename each (``cow.empty_folder``) and deleted in the background
(``discard``), off the critical path of the next command. ``drain`` waits for
the deletions in flight, bounded (the shutdown's ``SHELL_MIRROR_DRAIN_SECONDS``);
what it leaves, like what a crash leaves, goes at the next start
(``sweep_at_start``), which only ever touches this instance's folder.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import uuid
from pathlib import Path

from src.core.logging import logger
from src.domains.conversations.workdirs import instance_id
from src.launcher.runtime_paths import ensure_home_dir, home_dir

MIRRORS_FOLDER = "mirrors"
# How long the shutdown waits for the mirror deletions in flight (a command
# Stop detached may still run: up to its own 30 s timeout, which the
# shutdown does not wait for; the next start deletes what is left).
SHELL_MIRROR_DRAIN_SECONDS = 2.0

_deletions: set = set()


class PendingRestore:
    """The metadata a stopped command on a hard-link mirror may have changed
    on the real files (``touch``, ``chmod``): restored once it returns, or
    by the shutdown's drain, whichever comes first (``take``), never for a
    path a later command applied a change to meanwhile (``skip``)."""

    def __init__(self, workdir: Path, R0: dict, restore):
        self.workdir = workdir
        self.R0 = R0
        self.skip: set = set()
        self._restore = restore

    def run(self) -> None:
        self._restore(self.workdir, self.R0, frozenset(self.skip))


_restores: list = []


def add_restore(pending: PendingRestore) -> None:
    _restores.append(pending)


def take_restore(pending: PendingRestore) -> bool:
    """Whether ``pending`` is still to run (and from now on the caller's)."""
    try:
        _restores.remove(pending)
    except ValueError:
        return False
    return True


def note_applied(workdir: Path, paths) -> None:
    """A command applied changes to ``paths`` of ``workdir``: no pending
    restore puts their metadata back."""
    for pending in _restores:
        if pending.workdir == workdir:
            pending.skip.update(paths)


def mirrors_root() -> Path:
    """This instance's mirror folder, whether or not it exists."""
    return home_dir() / MIRRORS_FOLDER / instance_id()


def new_mirror_dir() -> Path:
    """A new, empty mirror folder of this instance."""
    ensure_home_dir()
    root = mirrors_root()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / uuid.uuid4().hex[:12]
    folder.mkdir()
    return folder


def _unlink_read_only(path: str) -> None:
    """Windows: delete one name of a read-only file. ``os.unlink`` refuses it,
    and clearing the attribute first would clear it on the user's file too,
    which the mirror's name is a hard link of."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        wintypes.DWORD, wintypes.HANDLE,
    ]  # fmt: skip
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.SetFileInformationByHandle.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
    ]  # fmt: skip
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    # DELETE access, every share mode, OPEN_EXISTING, the name itself (never
    # what a reparse point leads to).
    handle = kernel32.CreateFileW(path, 0x00010000, 0x7, None, 3, 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # FileDispositionInfoEx: DELETE, POSIX_SEMANTICS, IGNORE_READONLY_ATTRIBUTE.
        flags = wintypes.DWORD(0x1 | 0x2 | 0x10)
        if not kernel32.SetFileInformationByHandle(
            handle, 21, ctypes.byref(flags), ctypes.sizeof(flags)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(handle)


def delete_tree(path: Path) -> None:
    """Delete a mirror, or what one held: only names, never an original. What
    cannot be deleted now stays for the next start's sweep."""

    def failed(function, name, exc) -> None:
        if os.name == "nt" and function is os.unlink and isinstance(exc, PermissionError):
            try:
                _unlink_read_only(str(name))
            except OSError:
                pass  # held by another program: the sweep tries again

    shutil.rmtree(path, onexc=failed)


def discard(path: Path) -> None:
    """Delete ``path`` (a mirror, or what one held) in the background."""

    async def delete() -> None:
        await asyncio.to_thread(delete_tree, path)

    task = asyncio.get_running_loop().create_task(delete())
    _deletions.add(task)
    task.add_done_callback(_deletions.discard)


def track(task: asyncio.Task) -> None:
    """Count ``task`` (a detached command's cleanup) among the deletions
    ``drain`` waits for."""
    _deletions.add(task)
    task.add_done_callback(_deletions.discard)


async def drain(timeout: float = SHELL_MIRROR_DRAIN_SECONDS) -> None:
    """Restore what stopped commands left (the process is ending: none of
    them changes anything after it), then wait for the deletions in flight,
    at most ``timeout`` seconds."""
    while _restores:
        pending = _restores.pop()
        try:
            await asyncio.to_thread(pending.run)
        except OSError as exc:
            logger.warning(f"Shell metadata restore at shutdown failed: {exc}")
    if not _deletions:
        return
    done, left = await asyncio.wait(set(_deletions), timeout=timeout)
    if left:
        logger.info(
            f"Shell mirrors still being deleted at shutdown: {len(left)}; "
            f"the next start deletes what is left"
        )


def sweep_at_start() -> int:
    """Delete every mirror this instance left (a crash, a shutdown that did
    not wait); returns how many. Never another instance's."""
    root = mirrors_root()
    if not root.is_dir():
        return 0
    entries = list(root.iterdir())
    for entry in entries:
        if entry.is_dir() and not entry.is_symlink():
            delete_tree(entry)
        else:
            entry.unlink(missing_ok=True)
    return len(entries)
