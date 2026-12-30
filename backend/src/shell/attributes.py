"""What a rewritten file keeps of the one it replaces (#541).

A command that rewrites a file makes a new one (``src.shell.cow``), which
would lose who may read or write it and the user's Finder tags. ``carry``
copies the access list and the extended attributes of the replaced original
to it; the mode is ``cow``'s. ``state`` tells what a file has of them, so an
apply finished later never replaces what the user set meanwhile. Blocking
(file system).
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import stat
import sys


_DACL = 4  # DACL_SECURITY_INFORMATION (Windows)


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


def state(path: str) -> str | None:
    """A digest of the access list and the extended attributes of a file;
    None when they cannot be read."""
    try:
        if os.name == "nt":
            parts = [_access_windows(path).raw]
        elif sys.platform == "darwin":
            parts = [access_list(path), *_attributes_macos(path)]
        else:
            names = sorted(n for n in os.listxattr(path) if not n.startswith("security."))
            parts = [p for n in names for p in (os.fsencode(n), os.getxattr(path, n))]
    except OSError:
        return None
    digest = hashlib.sha256()
    for part in parts:
        digest.update(len(part).to_bytes(8, "big") + part)
    return digest.hexdigest()


def access_list(path: str) -> bytes:
    """The access list of a file on macOS, as text; empty when it has none."""
    from src.shell.cow import _libc

    libc = _libc()
    libc.acl_get_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int]
    libc.acl_get_link_np.restype = ctypes.c_void_p
    libc.acl_to_text.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    libc.acl_to_text.restype = ctypes.c_void_p
    libc.acl_free.argtypes = [ctypes.c_void_p]
    acl = libc.acl_get_link_np(os.fsencode(path), 0x100)  # ACL_TYPE_EXTENDED
    if not acl:
        code = ctypes.get_errno()
        if code == errno.ENOENT and os.path.lexists(path):
            return b""
        raise OSError(code, os.strerror(code), path)
    text = libc.acl_to_text(acl, None)
    try:
        return ctypes.string_at(text) if text else b"?"
    finally:
        libc.acl_free(text)
        libc.acl_free(acl)


def may_have_access_list(path: str) -> bool:
    """macOS: whether a file has an access list, or cannot say."""
    try:
        return bool(access_list(path))
    except OSError:
        return True


def _attributes_macos(path: str) -> list[bytes]:
    """The names and values, but the mark the system itself puts on files."""
    from src.shell.cow import _libc

    libc, name, nofollow = _libc(), os.fsencode(path), 0x1
    libc.listxattr.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.listxattr.restype = ctypes.c_ssize_t
    libc.getxattr.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.c_int,
    ]  # fmt: skip
    libc.getxattr.restype = ctypes.c_ssize_t

    def read(call) -> bytes:
        size = call(None, 0)
        buffer = ctypes.create_string_buffer(max(size, 1))
        got = call(buffer, size) if size > 0 else size
        if got < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), path)
        return buffer.raw[:got]

    listed = read(lambda buffer, size: libc.listxattr(name, buffer, size, nofollow))
    parts = []
    for key in sorted(k for k in listed.split(b"\0") if k and k != b"com.apple.provenance"):
        value = read(lambda buffer, size, k=key: libc.getxattr(name, k, buffer, size, 0, nofollow))
        parts += [key, value]
    return parts


def _access_windows(path: str):
    """The security descriptor of a file, its access list alone."""
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.GetFileSecurityW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]  # fmt: skip
    size = wintypes.DWORD()
    advapi32.GetFileSecurityW(path, _DACL, None, 0, ctypes.byref(size))
    descriptor = ctypes.create_string_buffer(size.value)
    if not size.value or not advapi32.GetFileSecurityW(
        path, _DACL, descriptor, size, ctypes.byref(size)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return descriptor


def _carry_windows(source: str, target: str) -> None:
    """The entries set on the file itself, and whether it refuses its
    folder's; the inherited ones come from the target's own folder, so a
    later change of its rights still reaches the file."""
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    pointer, dword = ctypes.POINTER, wintypes.DWORD
    advapi32.GetSecurityDescriptorControl.argtypes = [
        wintypes.LPVOID, pointer(wintypes.WORD), pointer(dword),
    ]  # fmt: skip
    advapi32.GetSecurityDescriptorDacl.argtypes = [
        wintypes.LPVOID, pointer(wintypes.BOOL), pointer(wintypes.LPVOID), pointer(wintypes.BOOL),
    ]  # fmt: skip
    advapi32.GetAce.argtypes = [wintypes.LPVOID, dword, pointer(wintypes.LPVOID)]
    advapi32.DeleteAce.argtypes = [wintypes.LPVOID, dword]
    advapi32.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR, ctypes.c_int, dword, wintypes.LPVOID, wintypes.LPVOID, wintypes.LPVOID,
        wintypes.LPVOID,
    ]  # fmt: skip
    advapi32.SetNamedSecurityInfoW.restype = dword

    def done(answer) -> None:
        if not answer:
            raise ctypes.WinError(ctypes.get_last_error())

    descriptor = _access_windows(source)
    control, revision = wintypes.WORD(), dword()
    done(
        advapi32.GetSecurityDescriptorControl(
            descriptor, ctypes.byref(control), ctypes.byref(revision)
        )
    )
    present, defaulted, dacl = wintypes.BOOL(), wintypes.BOOL(), wintypes.LPVOID()
    done(
        advapi32.GetSecurityDescriptorDacl(
            descriptor, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)
        )
    )
    protected = bool(control.value & 0x1000)  # SE_DACL_PROTECTED
    if dacl.value and not protected:
        # ACL.AceCount, then each entry's flags (ACE_HEADER.AceFlags).
        count = ctypes.cast(dacl, pointer(wintypes.WORD))[2]
        for index in reversed(range(count)):
            entry = wintypes.LPVOID()
            done(advapi32.GetAce(dacl, index, ctypes.byref(entry)))
            if ctypes.cast(entry, pointer(ctypes.c_ubyte))[1] & 0x10:  # INHERITED_ACE
                done(advapi32.DeleteAce(dacl, index))
    # [UN]PROTECTED_DACL_SECURITY_INFORMATION, on a file (SE_FILE_OBJECT).
    what = _DACL | (0x80000000 if protected else 0x20000000)
    code = advapi32.SetNamedSecurityInfoW(target, 1, what, None, None, dacl, None)
    if code != 0:
        raise ctypes.WinError(code)
