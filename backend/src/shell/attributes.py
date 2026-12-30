"""What a rewritten file keeps of the one it replaces (#541).

A command that rewrites a file makes a new one (``src.shell.cow``), which
would lose who may read or write it and the user's Finder tags. ``carry``
copies the access list and the extended attributes of the replaced original
to it; the mode is ``cow``'s. Blocking (file system).
"""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys


def carry(source: str, target: str) -> None:
    """Give ``target`` the access list and the extended attributes of
    ``source``, both regular files; its mode stays. Raises ``OSError`` for
    the first that could not be copied, the others copied all the same."""
    if os.name == "nt":
        _carry_windows(source, target)
        return
    mode = stat.S_IMODE(os.lstat(target).st_mode)
    # An attribute is written only on a file its owner may write.
    if not mode & stat.S_IWUSR:
        os.chmod(target, mode | stat.S_IWUSR)
    try:
        (_carry_macos if sys.platform == "darwin" else _carry_linux)(source, target)
    finally:
        # A Linux access list carries the group's rights with it.
        if stat.S_IMODE(os.lstat(target).st_mode) != mode:
            os.chmod(target, mode)


def _carry_macos(source: str, target: str) -> None:
    from src.shell.cow import _libc

    copyfile = _libc().copyfile
    copyfile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32]
    acl, xattr, nofollow = 1 << 0, 1 << 2, (1 << 18) | (1 << 19)
    # The attributes first: the access list may refuse to write them.
    for what in (xattr, acl):
        if copyfile(os.fsencode(source), os.fsencode(target), None, what | nofollow) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), target)


def _carry_linux(source: str, target: str) -> None:
    failed = None
    for name in os.listxattr(source, follow_symlinks=False):
        # The security module labels a file by its place, not by its past.
        if name.startswith("security."):
            continue
        try:
            value = os.getxattr(source, name, follow_symlinks=False)
            os.setxattr(target, name, value, follow_symlinks=False)
        except OSError as exc:
            if exc.errno != errno.ENODATA:  # taken off since it was listed
                failed = failed or exc
    if failed is not None:
        raise failed


def _carry_windows(source: str, target: str) -> None:
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.GetFileSecurityW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]  # fmt: skip
    advapi32.SetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID]
    dacl = 4  # DACL_SECURITY_INFORMATION
    size = wintypes.DWORD()
    advapi32.GetFileSecurityW(source, dacl, None, 0, ctypes.byref(size))
    descriptor = ctypes.create_string_buffer(size.value)
    if not size.value or not advapi32.GetFileSecurityW(
        source, dacl, descriptor, size, ctypes.byref(size)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    if not advapi32.SetFileSecurityW(target, dacl, descriptor):
        raise ctypes.WinError(ctypes.get_last_error())
