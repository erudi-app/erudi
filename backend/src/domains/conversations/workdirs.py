"""The conversations' work folders, in the agent's home.

A conversation's work folder is ``<home>/conversations/<workdir_id>``
(``runtime_paths.home_dir``, ``Conversation.workdir_id``): what the shell
mounts at ``/workspace``. Its life:

* **created lazily** (``ensure_workdir``), at the first file the agent writes
  there or the first one attached to the conversation
  (``src.domains.conversations.attachments``), never when the conversation is
  created: many hold neither;
* **marked** at creation with ``MARKER_NAME``, which names the instance that
  created it (``instance_id``: one per data folder) and whether the
  conversation is ephemeral. Every name at the root of a work folder that
  starts with ``RESERVED_PREFIX`` is Erudi's own (the marker, the shell's
  apply folders): the shell never shows it to the agent;
* **disposed of with its conversation** (``dispose_workdir``): to the Trash
  for a conversation the user deletes, permanently for an ephemeral one,
  whose point is that nothing stays;
* **swept at start** (``sweep_orphans``): a work folder of this instance
  whose conversation is gone (a delete that stopped between the rows and the
  folder) is disposed of the same way, from what its marker says.

Nothing here ever touches a folder another instance created (an explicit
``ERUDI_HOME_DIR`` shared by two data folders), nor one without a readable
marker: those are left in place and logged.

Blocking (file system): call from a thread.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from src.core.logging import logger
from src.launcher.runtime_paths import ensure_home_dir, ensure_runtime_paths_initialized, home_dir
from src.utils.delete_tree import delete_tree
from src.utils.trash import send_to_trash

# The folder of the work folders, in the agent's home.
CONVERSATIONS_FOLDER = "conversations"
# Names at a work folder's root that belong to Erudi, never to the agent.
RESERVED_PREFIX = ".erudi-"
MARKER_NAME = f"{RESERVED_PREFIX}workdir.json"
# A work folder being created (``ensure_workdir``).
CREATING_PREFIX = ".creating-"
# The file, in the data folder, that names this instance.
INSTANCE_ID_FILE = "erudi_instance_id"

# What ``dispose_workdir`` did.
DISPOSED_ABSENT = "absent"
DISPOSED_TRASHED = "trashed"
DISPOSED_DELETED = "deleted"
DISPOSED_SKIPPED = "skipped"

_instance_id: Optional[str] = None


def instance_id() -> str:
    """This instance's id: a UUID written once in its data folder, so two
    backends sharing one home never touch each other's folders."""
    global _instance_id
    if _instance_id is None:
        path = ensure_runtime_paths_initialized().data_dir / INSTANCE_ID_FILE
        try:
            value = path.read_text(encoding="utf-8").strip()
            uuid.UUID(value)
        except (OSError, ValueError):
            value = str(uuid.uuid4())
            path.write_text(value + "\n", encoding="utf-8")
        _instance_id = value
    return _instance_id


def _valid_workdir_id(workdir_id: str) -> str:
    """The id as a folder name: a UUID only, so no id can name a path."""
    return str(uuid.UUID(str(workdir_id)))


def conversations_dir() -> Path:
    return home_dir() / CONVERSATIONS_FOLDER


def workdir_path(workdir_id: str) -> Path:
    """The work folder of ``workdir_id``, whether or not it exists."""
    return conversations_dir() / _valid_workdir_id(workdir_id)


@dataclass(frozen=True)
class WorkdirMarker:
    instance: str
    workdir_id: str
    ephemeral: bool


def read_marker(folder: Path) -> Optional[WorkdirMarker]:
    """The marker of a work folder, or None when it is missing or unreadable."""
    try:
        data = json.loads((folder / MARKER_NAME).read_text(encoding="utf-8"))
        return WorkdirMarker(
            instance=str(data["instance"]),
            workdir_id=_valid_workdir_id(data["workdir_id"]),
            ephemeral=bool(data["ephemeral"]),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def ensure_workdir(workdir_id: str, *, ephemeral: bool) -> Path:
    """The work folder of ``workdir_id``, created and marked if it does not
    exist yet. The marker is written before anything else goes in."""
    folder = workdir_path(workdir_id)
    if folder.is_dir():
        return folder
    ensure_home_dir()
    conversations_dir().mkdir(exist_ok=True)
    # Built with its marker under a name of its own, then renamed into
    # place: the folder is never visible without its marker (a crash leaves
    # a ``.creating-`` folder the sweep removes).
    # The draft's name is its own: two creations of one id never share it.
    building = conversations_dir() / f"{CREATING_PREFIX}{folder.name}-{uuid.uuid4().hex[:8]}"
    building.mkdir()
    marker = {"instance": instance_id(), "workdir_id": folder.name, "ephemeral": ephemeral}
    (building / MARKER_NAME).write_text(json.dumps(marker), encoding="utf-8")
    try:
        os.replace(building, folder)
    except OSError:
        if not folder.is_dir():
            raise
        # Another call made it meanwhile: this one's draft goes.
        (building / MARKER_NAME).unlink(missing_ok=True)
        building.rmdir()
    logger.info(f"Work folder created: {folder.name} (ephemeral={ephemeral})")
    return folder


def _ours(folder: Path) -> Optional[WorkdirMarker]:
    marker = read_marker(folder)
    if marker is None or marker.instance != instance_id() or marker.workdir_id != folder.name:
        return None
    return marker


def dispose_workdir(workdir_id: str, *, ephemeral: bool) -> str:
    """Dispose of a deleted conversation's work folder: to the Trash, or
    permanently for an ephemeral conversation. A folder this instance did
    not create is left in place. Raises ``OSError`` when the Trash or the
    delete fails (the start sweep tries again)."""
    folder = workdir_path(workdir_id)
    if not folder.exists():
        return DISPOSED_ABSENT
    if _ours(folder) is None:
        logger.warning(
            f"Work folder {folder.name} left in place: its marker does not name this instance"
        )
        return DISPOSED_SKIPPED
    return _dispose(folder, ephemeral)


def _dispose(folder: Path, ephemeral: bool) -> str:
    if ephemeral:
        # Erudi's own folder, of a conversation meant to leave nothing:
        # gone for good, what is read-only in it included.
        delete_tree(folder)
        return DISPOSED_DELETED
    send_to_trash(folder)
    return DISPOSED_TRASHED


def own_workdirs() -> list:
    """This instance's work folders, with their markers."""
    root = conversations_dir()
    if not root.is_dir():
        return []
    found = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        marker = _ours(entry)
        if marker is not None:
            found.append((entry, marker))
    return found


def _remove_unfinished_creations() -> None:
    """A creation a crash stopped holds this instance's marker and nothing
    else: removed file by file (anything more is left in place)."""
    root = conversations_dir()
    if not root.is_dir():
        return
    for entry in root.iterdir():
        if not entry.name.startswith(CREATING_PREFIX) or entry.is_symlink() or not entry.is_dir():
            continue
        marker = read_marker(entry)
        if marker is None or marker.instance != instance_id():
            continue
        if [p.name for p in entry.iterdir()] == [MARKER_NAME]:
            (entry / MARKER_NAME).unlink()
            entry.rmdir()


def sweep_orphans(known_workdir_ids: Iterable[str]) -> dict:
    """Dispose of every work folder of this instance whose conversation is
    gone; returns the counts. A folder that cannot be disposed of stays for
    the next start (one WARNING each)."""
    known = {str(i) for i in known_workdir_ids}
    counts = {DISPOSED_TRASHED: 0, DISPOSED_DELETED: 0, "failed": 0}
    _remove_unfinished_creations()
    for folder, marker in own_workdirs():
        if marker.workdir_id in known:
            continue
        try:
            counts[_dispose(folder, marker.ephemeral)] += 1
        except OSError:
            counts["failed"] += 1
            logger.warning(
                f"Orphan work folder {folder.name} could not be disposed of; "
                f"the next start tries again",
                exc_info=True,
            )
    return counts
