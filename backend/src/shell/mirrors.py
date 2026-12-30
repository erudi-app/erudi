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
import uuid
from pathlib import Path

from src.core.logging import logger
from src.domains.conversations.workdirs import instance_id
from src.launcher.runtime_paths import ensure_home_dir, home_dir
from src.utils.delete_tree import delete_tree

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

    def __init__(self, workdir: Path, R0: dict, restore, ended_ns: int):
        self.workdir = workdir
        self.R0 = R0
        self.skip: set = set()
        self._restore = restore
        self._ended_ns = ended_ns

    def run(self) -> None:
        self._restore(self.workdir, self.R0, self._ended_ns, frozenset(self.skip))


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
    if not _restores:
        return
    changed = [os.path.join(str(workdir), *p.split("/")) for p in paths]
    for pending in _restores:  # a folder may hold the one another works in
        top = str(pending.workdir) + os.sep
        pending.skip.update(
            c[len(top) :].replace(os.sep, "/") for c in changed if c.startswith(top)
        )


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


# What a deletion left behind (an entry another program holds): each later
# one tries it again, and the next start's sweep takes the rest.
_left: set = set()


def delete(path: Path) -> None:
    """Delete ``path`` (a mirror, or what one held) and what earlier
    deletions left. Never raises."""
    for folder in (path, *_left):
        delete_tree(folder, ignore_errors=True)
        if os.path.lexists(folder):
            _left.add(folder)
        else:
            _left.discard(folder)


def discard(path: Path) -> None:
    """``delete`` in the background."""

    async def delete_it() -> None:
        await asyncio.to_thread(delete, path)

    task = asyncio.get_running_loop().create_task(delete_it())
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
            delete_tree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)
    return len(entries)
