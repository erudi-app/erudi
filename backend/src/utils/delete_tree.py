"""Delete a folder of Erudi's own for good, whatever is locked in it (#541):
a shell mirror, an ephemeral conversation's work folder.

``shutil.rmtree`` alone stops at a read-only file or folder on Windows, and
elsewhere at a folder that cannot be listed or written, and at what the
Finder locked. A name deleted here may be a hard link of a file of the
user's: nothing is ever changed on a file that has another name.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path


def long_path(path: Path | str) -> str:
    """``path`` as Windows takes one of any length (``\\\\?\\``: past 260
    characters a plain one does not exist for it); elsewhere, as it is."""
    text = str(path)
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    text = os.path.abspath(text)
    return "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text


def plain_path(path: Path | str) -> str:
    """``long_path`` undone, for what takes no such path."""
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    return text[4:] if text.startswith("\\\\?\\") else text


def _delete_read_only(path: str) -> None:
    """Windows: delete a read-only name (a file, or an empty folder), which
    ``os.unlink`` and ``os.rmdir`` refuse. Clearing the attribute first would
    clear it on every other name of the file."""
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
    # DELETE access, every share mode, OPEN_EXISTING; a folder too
    # (BACKUP_SEMANTICS), the name itself, never what a link leads to
    # (OPEN_REPARSE_POINT).
    handle = kernel32.CreateFileW(path, 0x00010000, 0x7, None, 3, 0x02200000, None)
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


def unlock(path: str) -> None:
    """Let this process list, change and delete the entry ``path`` of a
    folder of Erudi's own: a folder gets its owner's rights back, and what
    the Finder locked is unlocked (macOS). A file with another name is left
    as it is. Does nothing on Windows, where a folder has no such mode."""
    if os.name == "nt":
        return
    st = os.lstat(path)
    folder = stat.S_ISDIR(st.st_mode)
    locks = getattr(st, "st_flags", 0) & (stat.UF_IMMUTABLE | stat.UF_APPEND)
    if locks and (folder or st.st_nlink == 1):
        os.chflags(path, st.st_flags & ~locks, follow_symlinks=False)
    mode = stat.S_IMODE(st.st_mode)
    if folder and mode & 0o700 != 0o700:
        os.chmod(path, mode | 0o700)


def _unlock_tree(path: str) -> None:
    unlock(path)
    for base, folders, files in os.walk(path):  # each folder unlocked before it is listed
        for name in folders + files:
            unlock(os.path.join(base, name))


def delete_tree(path: Path | str, *, ignore_errors: bool = False) -> None:
    """Delete the folder ``path`` and all it holds; a symbolic link goes,
    never what it leads to, ``path`` itself included. Raises the first
    ``OSError`` that left something behind, unless ``ignore_errors``."""
    path = long_path(path)
    if os.path.islink(path) or os.path.isjunction(path):
        try:
            os.unlink(path)
        except OSError:
            if not ignore_errors:
                raise
        return
    left: list[OSError] = []

    def failed(function, name, exc) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        if os.name == "nt" and isinstance(exc, PermissionError):
            if function in (os.unlink, os.rmdir):
                try:
                    _delete_read_only(str(name))
                    return
                except OSError as again:
                    exc = again
        left.append(exc)

    shutil.rmtree(path, onexc=failed)
    if left and os.name != "nt":
        left.clear()
        try:
            _unlock_tree(str(path))
        except OSError:
            pass  # not this process's to unlock: the deletion below says it
        shutil.rmtree(path, onexc=failed)
    if left and not ignore_errors:
        raise left[0]
