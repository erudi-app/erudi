"""Which memories a conversation reads and writes (#578).

``memory_access`` is the one place that decides, for a turn, its context
count, and whatever else reads or writes a memory on a conversation's behalf:

* an ephemeral conversation (a panel of the Arena is one) has none: it leaves
  nothing behind, and nothing from elsewhere enters it;
* with the general switch off (Settings) no conversation has any, notes
  included;
* with a conversation's own switch off, it keeps its notes and neither reads
  nor writes the global memory;
* the same on a cloud model, unless "Use the global memory with cloud models"
  is on in Settings (#901).

Titles and summaries never ask: they read no memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from src.launcher.runtime_paths import home_dir

# The global memory's folder in the agent's home, and a conversation's notes in
# its work folder.
MEMORY_FOLDER = "memory"
NOTES_FOLDER = "notes"


def global_folder() -> Path:
    return home_dir() / MEMORY_FOLDER


def notes_folder(workdir_id: str) -> Path:
    from src.domains.conversations.workdirs import workdir_path

    return workdir_path(workdir_id) / NOTES_FOLDER


@dataclass(frozen=True)
class MemoryAccess:
    """The folders a conversation may use: its ``notes``, and the global
    memory (``shared``) or None. ``make_notes`` makes the work folder the
    notes are in; ``make_shared`` the agent's home."""

    notes: Path
    shared: Optional[Path]
    make_notes: Callable[[], object]
    make_shared: Callable[[], object]


def memory_access(conversation, *, enabled: bool, shared: bool = True) -> Optional[MemoryAccess]:
    """See the module docstring. ``enabled``: the general switch; ``shared``:
    whether the conversation's model may use the global memory."""
    from functools import partial

    from src.domains.conversations.workdirs import ensure_workdir
    from src.launcher.runtime_paths import ensure_home_dir

    if conversation.ephemeral or not enabled:
        return None
    return MemoryAccess(
        notes=notes_folder(conversation.workdir_id),
        shared=global_folder() if shared and conversation.global_memory_enabled else None,
        make_notes=partial(ensure_workdir, conversation.workdir_id, ephemeral=False),
        make_shared=ensure_home_dir,
    )
