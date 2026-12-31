"""What the shell shows beside its folder, read-only: ``/erudi`` (#578, #890).

Folders of Erudi's own, mounted themselves: the memory (``/erudi/memory``,
``/erudi/notes``, ``src.memory.shelf``), the skills in use
(``/erudi/skills/<name>``, ``src.skills.shelf``) and what is attached to the
conversation (``/erudi/attachments``). The file system refuses every write
there, whatever the command.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

MOUNT = "/erudi"


@dataclass(frozen=True)
class Shown:
    """``folder`` at ``/erudi/<name>`` (a name, or a path of several), empty
    while it does not exist."""

    name: str
    folder: Path


def _state(folder: Path):
    """What tells a folder from another put at its place; None: absent."""
    try:
        st = folder.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def refresh(bash, folders: Iterable[Shown], root: Path, mounted: Optional[tuple]) -> tuple:
    """Mount ``folders`` in ``bash`` unless it already shows the ones of now
    (``mounted``: what this returned for it). They are mounted in an instance
    of their own, whose file system is then mounted whole: a folder that
    appears later is mounted the same way, which the constructor of the
    shell's instance cannot do. One that is a link (a synced folder of the
    user's) is mounted where it leads."""
    from bashkit import Bash

    folders = tuple(folders)
    state = tuple((shown.name, _state(shown.folder)) for shown in folders)
    if not folders or state == mounted:
        return state
    places = {
        shown.name: os.path.realpath(shown.folder)
        for shown, (_name, there) in zip(folders, state)
        if there is not None
    }
    holder = Bash(
        mounts=[
            {"host_path": place, "vfs_path": f"/{name}", "writable": False}
            for name, place in places.items()
        ],
        allowed_mount_paths=[str(root), *places.values()],
    )
    for shown in folders:
        # ``ls`` and a glob see no folder above a mount until it is made.
        above = shown.name.rpartition("/")[0]
        if above:
            holder.mkdir(f"/{above}", recursive=True)
        if shown.name not in places:
            holder.mkdir(f"/{shown.name}", recursive=True)
    bash.mount(MOUNT, holder.fs(), read_only=True)
    return state


def hide(bash) -> None:
    """Show nothing at ``/erudi`` any more: the folders shown are let go
    (Windows moves no folder that is open)."""
    from bashkit import FileSystem

    bash.mount(MOUNT, FileSystem(), read_only=True)
