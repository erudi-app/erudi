"""The one door to the system's Trash (``send2trash``).

Everything Erudi puts in the Trash goes through ``send_to_trash``: what a
shell command destroyed or replaced in a work folder
(``src.shell.cow``), and a deleted conversation's work folder
(``src.domains.conversations.workdirs``). The macOS Trash, the Windows
Recycle Bin and the freedesktop Trash on Linux keep the item's original
location, so the user can put it back.

``send2trash`` is imported on the first call: nothing at boot needs it.
Blocking (a rename on the item's volume, a system call on Windows and
macOS): call it from a thread. The test suite replaces the Trash with a
folder of its own (``set_trash_override``), so no test ever reaches the
real one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

_override: Optional[Callable[[Path], None]] = None


def set_trash_override(handler: Optional[Callable[[Path], None]]) -> None:
    """Replace the Trash with ``handler`` (None: the system's Trash again)."""
    global _override
    _override = handler


def send_to_trash(path: Path) -> None:
    """Move ``path`` (a file, a symlink or a whole folder) to the Trash.
    Raises ``OSError`` when the item cannot go there."""
    if _override is not None:
        _override(Path(path))
        return
    from send2trash import send2trash

    send2trash(str(path))
