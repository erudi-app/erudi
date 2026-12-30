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


def discard(path: Path) -> None:
    """Delete ``path`` (a mirror, or what one held) in the background."""

    async def delete() -> None:
        await asyncio.to_thread(shutil.rmtree, path, True)

    task = asyncio.get_running_loop().create_task(delete())
    _deletions.add(task)
    task.add_done_callback(_deletions.discard)


def track(task: asyncio.Task) -> None:
    """Count ``task`` (a detached command's cleanup) among the deletions
    ``drain`` waits for."""
    _deletions.add(task)
    task.add_done_callback(_deletions.discard)


def pending() -> int:
    return len(_deletions)


async def drain(timeout: float = SHELL_MIRROR_DRAIN_SECONDS) -> None:
    """Wait for the deletions in flight, at most ``timeout`` seconds."""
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
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)
    return len(entries)
