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

Windows deletes for good, without a word, what its Recycle Bin does not take:
one the user turned off, or an item larger than the bin (the call answers a
success all the same). ``keeps`` says so beforehand, so that nothing promised
to the Trash is ever lost: the caller then leaves everything in place.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

from src.utils.delete_tree import plain_path

_override: Optional[Callable[[Path], None]] = None


def set_trash_override(handler: Optional[Callable[[Path], None]]) -> None:
    """Replace the Trash with ``handler`` (None: the system's Trash again)."""
    global _override
    _override = handler


def send_to_trash(path: Path) -> None:
    """Move ``path`` (a file, a symlink or a whole folder) to the Trash.
    Raises ``OSError`` when the item cannot go there."""
    path = Path(plain_path(path))
    if _override is not None:
        _override(path)
        return
    from send2trash import send2trash

    send2trash(str(path))


def keeps(folder: Path, size: int) -> bool:
    """Whether the Trash of ``folder``'s disk keeps ``size`` bytes, rather
    than deleting them for good (Windows; always true elsewhere, where an
    item the Trash refuses is an error)."""
    if os.name != "nt" or _override is not None:
        return True
    return _recycle_bin_keeps(folder, size)


_EXPLORER = r"Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket"
_POLICY = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"


def _registry_number(root, key: str, name: str) -> Optional[int]:
    import winreg

    try:
        with winreg.OpenKey(root, key) as opened:
            value, _kind = winreg.QueryValueEx(opened, name)
            return int(value)
    except (OSError, ValueError, TypeError):
        return None


def _recycle_bin_keeps(folder: Path, size: int) -> bool:
    import ctypes
    import shutil
    import winreg

    user, machine = winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE
    if any(_registry_number(root, _POLICY, "NoRecycleFiles") for root in (user, machine)):
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mount = ctypes.create_unicode_buffer(1024)
    volume = ctypes.create_unicode_buffer(64)
    if not kernel32.GetVolumePathNameW(str(folder), mount, len(mount)):
        return False
    if not kernel32.GetVolumeNameForVolumeMountPointW(mount.value, volume, len(volume)):
        return False  # a network share has no Recycle Bin
    guid = volume.value[volume.value.index("{") : volume.value.index("}") + 1]
    key = rf"{_EXPLORER}\Volume\{guid}"
    if _registry_number(user, key, "NukeOnDelete"):
        return False
    megabytes = _registry_number(user, key, "MaxCapacity")
    if megabytes is not None:
        return size < megabytes * 1024 * 1024
    # Never opened on this disk: Windows' own default is about a twentieth.
    return size < shutil.disk_usage(mount.value).total // 20
