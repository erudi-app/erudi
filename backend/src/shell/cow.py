"""Copy-on-write for the shell: a command runs on a mirror, its effects are
measured, and only then applied to the real folder (#541).

A command runs on a mirror of the folder, built into an empty folder of the
same volume (``build_mirror``): an APFS clone of each top-level entry on
macOS (``clone=True``: separate inodes, blocks shared until written, so not
even a ``touch`` reaches the real file before the apply), else hard links
(any volume with hard links: NTFS, ext4, APFS). A volume without either, or a
folder that changes while it is mirrored, raises ``MirrorUnsupported``: the
shell then runs in its fallback mode (``src.shell.session``). Afterwards the
mirror is compared with its own snapshot taken before the command, by
IDENTITY:

  * a regular file is its REAL inode: the mirror inode of each file is mapped to
    the real inode at the same path when the mirror was built (the identity map for
    hard links; for a clone it also rejoins the user's hard links, which clonefile
    splits);
  * a directory or a symlink of the mirror is its mirror inode, mapped back to
    the real object at the same path when the mirror was built.

Every object of the folder is then either KEPT where it was (same parent object,
same name), MOVED (its own rename, a dir carries its children), or DESTROYED
(its identity is gone from the mirror). Every path of the mirror after the
command is either an original object or NEW content.

The apply never deletes and never copies an original:

  phase 0  prepare  : conflict checks, new content hard-linked into
                      <real>/.erudi-apply-<token>/n, journal written (fsync).
  phase 1  detach   : deepest first, every moved original is renamed into
                      .../s/<i> and every destroyed original into .../t/<i>/<name>.
  phase 2  attach   : shallowest first, every final path is produced by a
                      no-replace rename (or mkdir for a new dir); extra names
                      of a file are hard links, made last. Then a rewritten file
                      gets the access list and the extended attributes of the
                      original it replaces (``src.shell.attributes``), best
                      effort: a failure is logged and holds nothing back.
  phase 3  trash    : destroyed originals go to the Trash, from their original
                      path when it is free again (so "Put back"/Restore point at
                      it), else from the staging folder. Trash is last.

Every original is, at every instant, at exactly one place inside the real
folder (renames are atomic on one volume) or in the Trash. A crash leaves the
journal; recover() rolls the plan forward (ops are idempotent, checked by inode).
An error that is not a crash (a file in use on Windows, a path taken meanwhile)
rolls back the ops already done, in reverse.

Every name at the folder's root that starts with ``RESERVED_PREFIX`` is
Erudi's (the work folder's marker, the apply folders): never mirrored, never
scanned as the folder's content, and a command that creates one at the root
of the mirror is refused whole (``ReservedName``), so a command can never
forge an apply folder that ``recover`` would act on.

Blocking (file system walks and renames): run it from a thread. Ported from
the 1.6.0 trial (work/160/trial-bashkit/cow2.py, COW_MOVES.md), whose corpus,
crash and rollback sweeps are ``backend/tests/test_shell_cow*.py``.
"""

from __future__ import annotations

import bisect
import ctypes
import ctypes.util
import errno
import json
import os
import re
import shutil
import stat
import sys
import time
import unicodedata
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterator

from src.shell import attributes
from src.utils.delete_tree import delete_tree, long_path, unlock

# Names at a folder's root that belong to Erudi (the work folder's marker,
# the apply folders); ``src.domains.conversations.workdirs`` uses the same.
RESERVED_PREFIX = ".erudi-"
APPLY_PREFIX = f"{RESERVED_PREFIX}apply-"
ROOTKEY = ("root",)


# --------------------------------------------------------------------------- fs helpers


class MirrorUnsupported(Exception):
    """The folder cannot be mirrored with hard links (other volume inside, ...)."""


class MirrorUnreadable(MirrorUnsupported):
    """Something in the folder cannot be read, so not mirrored: ``path``
    names it (``""``: the folder itself), ``kind`` is ``folder`` or ``file``."""

    def __init__(self, path: str, kind: str):
        super().__init__(f"the {kind} {path!r} cannot be read")
        self.path = path
        self.kind = kind


class TooLarge(MirrorUnsupported):
    """The folder holds more entries than a mirror is worth (``limit``)."""


class FolderChanging(MirrorUnsupported):
    """The folder kept changing while it was mirrored."""


class HeldOpen(Exception):
    """Another program holds ``paths`` open and does not let them be moved,
    replaced or deleted (Windows); nothing was applied."""

    def __init__(self, paths: list):
        super().__init__(f"{len(paths)} path(s) open in another program")
        self.paths = paths


class Conflict(Exception):
    """The real folder changed during the command; nothing was applied."""


class ApplyError(Exception):
    """The apply could not finish; what it did is rolled back, or left in
    the apply folder for ``recover``."""


class RollbackIncomplete(ApplyError):
    """An apply failed before the Trash phase and could not be undone
    whole: its journal stays, and ``recover`` finishes the command at the
    next start."""


class TrashIncomplete(ApplyError):
    """An apply failed in its Trash phase: every rename and creation is
    done; ``pending`` (the paths the command removed that are not in the
    Trash yet) waits at its place or in ``folder``, the apply folder, until
    ``recover`` sends it to the Trash at the next start."""

    def __init__(self, message: str, *, pending: list, folder: str):
        super().__init__(message)
        self.pending = pending
        self.folder = folder


class ReservedName(Exception):
    """The command created a name Erudi reserves at the folder's root."""


def _libc():
    if sys.platform not in ("darwin",) and not sys.platform.startswith("linux"):
        return None
    name = ctypes.util.find_library("c")
    return ctypes.CDLL(name, use_errno=True) if name else None


def _load_rename_noreplace():
    libc = _libc()
    if libc is not None and sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        fn = libc.renamex_np
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        RENAME_EXCL = 0x00000004

        def _r(src: str, dst: str) -> None:
            if fn(os.fsencode(src), os.fsencode(dst), RENAME_EXCL) != 0:
                e = ctypes.get_errno()
                raise OSError(e, os.strerror(e), dst)

        return _r
    if libc is not None and sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        fn = libc.renameat2
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        AT_FDCWD, RENAME_NOREPLACE = -100, 1

        def _r(src: str, dst: str) -> None:
            if fn(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_NOREPLACE) != 0:
                e = ctypes.get_errno()
                raise OSError(e, os.strerror(e), dst)

        return _r

    def _r(src: str, dst: str) -> None:
        # Windows: MoveFileExW without MOVEFILE_REPLACE_EXISTING, which refuses
        # an existing target; the check before it keeps a glibc without
        # renameat2 from replacing one.
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        os.rename(src, dst)

    return _r


rename_noreplace = _load_rename_noreplace()


def _lstat(p: str):
    try:
        return os.lstat(p)
    except FileNotFoundError:
        return None


def _kind(mode: int) -> str | None:
    if stat.S_ISREG(mode):
        return "f"
    if stat.S_ISDIR(mode):
        return "d"
    if stat.S_ISLNK(mode):
        return "l"
    return None  # fifo, socket, device: invisible to the command, never touched


def _abs(root: Path | str, rel: str) -> str:
    root = long_path(root)
    return os.path.join(root, *rel.split("/")) if rel else root


def _parent(p: str) -> str:
    return p.rsplit("/", 1)[0] if "/" in p else ""


def _base(p: str) -> str:
    return p.rsplit("/", 1)[-1]


def _depth(p: str) -> int:
    return p.count("/")


def _under(p: str, anc: str) -> bool:
    return p.startswith(anc + "/")


def _descendants(sorted_paths: list, root: str) -> list:
    """The paths of ``sorted_paths`` strictly under ``root``: one range of the
    sorted list ('/' sorts just before '0')."""
    lo = bisect.bisect_left(sorted_paths, root + "/")
    hi = bisect.bisect_left(sorted_paths, root + "0")
    return sorted_paths[lo:hi]


# An apply folder's name: the prefix and a 12-hex token (what ``diff`` makes).
_TOKEN_RE = re.compile(r"[0-9a-f]{12}")
_OPS = {"rename", "mkdir", "link", "trash", "meta", "carry"}


class InvalidJournal(Exception):
    """A journal names a path or an op ``recover`` must not act on."""


def _valid_rel(rel) -> bool:
    """A path relative to the folder, '/'-joined: no empty, ``.`` or ``..``
    part, not absolute, no drive, no backslash."""
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = rel.split("/")
    drive = len(parts[0]) >= 2 and parts[0][1] == ":" and parts[0][0].isalpha()
    return all(p not in ("", ".", "..") for p in parts) and not (os.name == "nt" and drive)


def _staging(rel: str, folder: str, sub: str) -> bool:
    """Whether ``rel`` is a staging path ``<folder>/<sub>/<digits>[/<name>]``."""
    parts = rel.split("/")
    return (
        len(parts) in (3, 4)
        and parts[0] == folder
        and parts[1] == sub
        and parts[2].isdigit()
        and (len(parts) == 3 or sub == "t")
    )


_INT = (int,)
_INT_OR_NONE = (int, type(None))
# The keys each op is read with, and their types (``bool`` is never an int here).
_SHAPES = {
    "rename": {"src": (str,), "dst": (str,), "ino": _INT_OR_NONE, "phase": _INT},
    "mkdir": {"dst": (str,), "phase": _INT},
    "link": {"src": (str,), "dst": (str,), "ino": _INT_OR_NONE, "phase": _INT},
    "meta": {
        "dst": (str,), "ino": _INT, "mtime_ns": _INT, "mode": _INT, "old_mtime_ns": _INT,
        "old_mode": _INT, "phase": _INT,
    },
    "carry": {
        "src": (str,), "dst": (str,), "ino": _INT, "to": _INT_OR_NONE,
        "state": (str, type(None)), "phase": _INT,
    },
    "trash": {"at": (str,), "origin": (str,), "ino": _INT, "destroyed": (bool,), "phase": _INT},
}  # fmt: skip


def _check_shape(op: dict) -> None:
    for key, types in _SHAPES[op["op"]].items():
        if key not in op:
            raise InvalidJournal(f"{op['op']} op without {key}")
        value = op[key]
        if not isinstance(value, types) or (bool not in types and isinstance(value, bool)):
            raise InvalidJournal(f"{op['op']} op with a {type(value).__name__} {key}")
    if op["phase"] not in (1, 2, 3):
        raise InvalidJournal(f"{op['op']} op in phase {op['phase']!r}")


def validate_ops(ops, token: str) -> None:
    """Raise ``InvalidJournal`` unless every op is one ``diff`` makes, on
    paths inside the folder: final paths outside Erudi's names, staging
    paths inside this apply folder only."""
    folder = APPLY_PREFIX + token
    if not isinstance(ops, list):
        raise InvalidJournal("ops is not a list")
    for op in ops:
        if not isinstance(op, dict) or op.get("op") not in _OPS:
            raise InvalidJournal(f"unknown op {op!r}")
        _check_shape(op)
        names = [op.get(k) for k in ("src", "dst", "at", "origin") if k in op]
        for rel in names:
            if not _valid_rel(rel):
                raise InvalidJournal(f"path {rel!r} is not inside the folder")
            top = rel.split("/")[0]
            if top.startswith(RESERVED_PREFIX):
                if top != folder or not any(_staging(rel, folder, sub) for sub in ("s", "n", "t")):
                    raise InvalidJournal(f"path {rel!r} is not this apply's staging")
        if op["op"] == "trash" and not _staging(op.get("at", ""), folder, "t"):
            raise InvalidJournal(f"trash from {op.get('at')!r}")
        if op["op"] == "carry" and not _staging(op["src"], folder, "t"):
            raise InvalidJournal(f"carry from {op['src']!r}")


def _no_symlink_parent(real: Path, rel: str) -> None:
    """Refuse a path whose parent inside the folder is a symlink (an op must
    never act through one)."""
    parts = rel.split("/")[:-1]
    current = long_path(real)
    for part in parts:
        current = os.path.join(current, part)
        st = _lstat(current)
        if st is None:
            return
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ApplyError(f"{rel}: a parent is not a folder of the work folder")


@dataclass(frozen=True)
class Node:
    kind: str  # f d l
    ino: int
    size: int
    mtime_ns: int
    nlink: int
    target: str | None = None
    mode: int = 0
    marked: bool = False  # a mirror folder ``_mark_folder`` marked


# Why an entry of the folder is not in its snapshot (``Snapshot.hidden``).
HIDDEN_ERUDI = "erudi"  # excluded: a folder of Erudi's own inside the user's
HIDDEN_SPECIAL = "special"  # a socket, a pipe, a device
HIDDEN_JUNCTION = "junction"  # Windows: a folder that is another place's


class Snapshot(dict):
    """A folder as ``scan`` found it: relative path -> ``Node``. ``hidden``:
    what it holds that the command never sees nor touches, and why.
    ``online``: the files and folders that are only online
    (``online_only``), whose mirror is a stand-in. ``erudi``: Erudi's own
    folders in it, whether or not they are there; ``links``: the links on the
    way to one, given by the caller (``src.shell.folders.ErudiParts``)."""

    def __init__(self, *args, erudi: frozenset = frozenset()):
        super().__init__(*args)
        self.erudi = erudi
        self.links: frozenset = frozenset()
        self.hidden: dict[str, str] = {}
        self.online: set[str] = set()


# macOS: SF_DATALESS, an iCloud Drive (or another provider's) file evicted
# from the disk. Windows: FILE_ATTRIBUTE_OFFLINE, _RECALL_ON_OPEN and
# _RECALL_ON_DATA_ACCESS, a OneDrive "online-only" file.
_SF_DATALESS = 0x40000000
_RECALL = 0x1000 | 0x40000 | 0x400000


def online_only(st) -> bool:
    """Whether the entry's content is not on this computer: opening it would
    download it. Read from its status alone, which downloads nothing."""
    if os.name == "nt":
        return bool((getattr(st, "st_file_attributes", 0) or 0) & _RECALL)
    return bool(getattr(st, "st_flags", 0) & _SF_DATALESS) and sys.platform == "darwin"


def _is_junction(st) -> bool:
    """Windows: a folder that stands for another place (a junction, a mounted
    volume), by its reparse tag's name-surrogate bit: following it could
    leave the folder, or never end. A symbolic link is one too, but is known
    as such (``S_ISLNK``); a OneDrive folder is not."""
    tag = getattr(st, "st_reparse_tag", 0) or 0
    return bool(tag & 0x20000000) and not stat.S_ISLNK(st.st_mode)


# A mirror's folders have inodes of their own, which nothing holds: once the
# command deletes one, Linux file systems (ext4 at once) give its inode to the
# next folder made, which then reads as the first one renamed. An extended
# attribute tells them apart: every folder of a new mirror carries it, through
# renames, and one the command makes does not. Linux only: APFS never uses an
# inode again, and NTFS counts the uses in the number itself. A volume that
# keeps no such attribute gets the fallback mode (``probe_mode``). (A symlink
# needs no mark: ``diff`` compares its target, all a symlink holds. A file of
# the mirror is the real one, whose inode the folder holds.)
INODES_COME_BACK = sys.platform.startswith("linux")
_FOLDER_MARK = "user.erudi.mirror"


def _mark_folder(path: str) -> bool:
    """Mark a folder of a new mirror, where inodes come back."""
    if not INODES_COME_BACK:
        return False
    try:
        os.setxattr(path, _FOLDER_MARK, b"1", follow_symlinks=False)
    except (AttributeError, OSError) as exc:
        raise MirrorUnsupported(f"no mark on a folder: {exc}") from exc
    return True


def _is_marked(path: str) -> bool:
    """Whether a mirror folder carries the mark. An attribute that cannot be
    read raises: nothing is decided on a guess."""
    if not INODES_COME_BACK:
        return False
    try:
        return os.getxattr(path, _FOLDER_MARK, follow_symlinks=False) == b"1"
    except OSError as exc:
        if exc.errno == errno.ENODATA:
            return False
        raise


def _marks_hold(parent: Path) -> bool:
    """Whether a folder made in ``parent`` keeps the mark, through a rename,
    and a new one has none (always true where no mark is needed)."""
    if not INODES_COME_BACK:
        return True
    made = parent / f"probe-{uuid.uuid4().hex[:8]}"
    moved = Path(f"{made}.moved")
    made.mkdir()
    try:
        fresh = not _is_marked(str(made))
        _mark_folder(str(made))
        os.rename(made, moved)
        return fresh and _is_marked(str(moved))
    except (MirrorUnsupported, OSError):
        return False
    finally:
        for folder in (made, moved):
            if folder.is_dir():
                folder.rmdir()


def _node(st, path: str) -> Node | None:
    k = _kind(st.st_mode)
    if k is None:
        return None
    return Node(
        k,
        st.st_ino,
        st.st_size if k == "f" else 0,
        st.st_mtime_ns,
        st.st_nlink,
        os.readlink(path) if k == "l" else None,
        stat.S_IMODE(st.st_mode),
    )


def scan(
    root: Path | str,
    *,
    skip_reserved: bool = True,
    exclude: frozenset = frozenset(),
    limit: int | None = None,
    one_volume: bool = False,
    inner: bool = False,
) -> Snapshot:
    """Relative path ('/'-joined, names exactly as stored) -> Node. Skips the
    names Erudi reserves at the root, unless ``skip_reserved`` is False (a
    mirror after the command, where such a name is the command's, whose
    folders' marks are read, and whose locked folders are unlocked: they are
    the mirror's own, never the user's; each node keeps the mode it had).

    ``exclude``: relative paths left out whole. ``limit``: ``TooLarge`` past
    that many entries. ``one_volume``: ``MirrorUnsupported`` when a volume is
    mounted inside. ``inner``: ``root`` is a folder of the user's inside the
    work folder, where no name is reserved. Nothing is opened but folders, and an online-only folder
    is not even listed: a scan downloads nothing."""
    out = Snapshot(erudi=exclude)
    root = long_path(root)
    if not os.path.isdir(root):
        return out
    if not skip_reserved:
        unlock(str(root))
    device = os.lstat(root).st_dev if one_volume else None
    seen = 0
    stack = [("", str(root))]
    while stack:
        rel, absdir = stack.pop()
        with os.scandir(absdir) as it:
            for e in it:
                if skip_reserved and not inner and not rel and e.name.startswith(RESERVED_PREFIX):
                    continue
                r = f"{rel}/{e.name}" if rel else e.name
                if r in exclude:
                    out.hidden[r] = HIDDEN_ERUDI
                    continue
                seen += 1
                if limit is not None and seen > limit:
                    raise TooLarge(f"more than {limit} entries")
                # os.lstat, never DirEntry.stat(): on Windows that one
                # carries no inode and no device (always 0).
                try:
                    st = os.lstat(e.path)
                    n = _node(st, e.path)
                except FileNotFoundError:
                    continue  # deleted since it was listed
                if n is None or _is_junction(st):
                    out.hidden[r] = HIDDEN_SPECIAL if n is None else HIDDEN_JUNCTION
                    continue
                if device is not None and st.st_dev != device:
                    raise MirrorUnsupported(f"other volume inside the folder: {e.path}")
                if n.kind == "d" and not skip_reserved:
                    unlock(e.path)
                    n = replace(n, marked=_is_marked(e.path))
                out[r] = n
                if n.kind != "l" and online_only(st):
                    out.online.add(r)
                elif n.kind == "d":
                    stack.append((r, e.path))
    return out


def _look_through(root: Path, exclude: frozenset) -> Iterator[bool]:
    """Every entry this account can see in the folder, one by one: whether it
    is only online. What cannot be listed is passed over, and an online-only
    folder is not listed."""
    stack = [("", long_path(root))]
    while stack:
        rel, absdir = stack.pop()
        try:
            with os.scandir(absdir) as it:
                for e in it:
                    r = f"{rel}/{e.name}" if rel else e.name
                    if r in exclude:
                        continue
                    try:
                        st = os.lstat(e.path)
                    except FileNotFoundError:
                        continue  # deleted since it was listed
                    away = not stat.S_ISLNK(st.st_mode) and online_only(st)
                    yield away
                    if stat.S_ISDIR(st.st_mode) and not away and not _is_junction(st):
                        stack.append((r, e.path))
        except OSError:
            continue


def larger_than(root: Path, limit: int, exclude: frozenset = frozenset()) -> bool:
    """Whether the folder holds more than ``limit`` entries, whatever in it
    cannot be read."""
    return any(seen > limit for seen, _ in enumerate(_look_through(root, exclude), 1))


def holds_online(root: Path, exclude: frozenset = frozenset(), *, timeout: float) -> bool:
    """Whether a command that reads the whole folder would download
    something: it holds a file or a folder that is only online, or it could
    not be looked through whole in ``timeout`` seconds. What this account
    cannot list, the command cannot read either."""
    deadline = time.monotonic() + timeout
    return any(away or time.monotonic() >= deadline for away in _look_through(root, exclude))


def survey(real: Path, *, exclude: frozenset = frozenset(), limit: int | None = None) -> Snapshot:
    """The folder as a mirror of it would have to hold it: ``TooLarge`` or
    ``MirrorUnsupported`` when it cannot be mirrored."""
    return scan(real, exclude=exclude, limit=limit, one_volume=True)


def _stand_in(path: str) -> None:
    """The mirror's copy of a file that is only online: an empty file nobody
    can read, so a command that reads it fails instead of taking nothing for
    its content."""
    with open(path, "xb"):
        pass
    if os.name != "nt":
        os.chmod(path, 0)
    else:
        _deny_reading(path)


def _deny_reading(path: str) -> None:
    """Windows: nobody reads the file's content; it is renamed, replaced and
    deleted as any other."""
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID), wintypes.LPVOID,
    ]  # fmt: skip
    advapi32.SetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID]
    kernel32.LocalFree.argtypes = [wintypes.LPVOID]
    descriptor = wintypes.LPVOID()
    # Deny FILE_READ_DATA (0x1) to everyone, before full control to everyone.
    if not convert("D:P(D;;0x1;;;WD)(A;;FA;;;WD)", 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not advapi32.SetFileSecurityW(path, 4, descriptor):  # DACL_SECURITY_INFORMATION
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.LocalFree(descriptor)


def _check_volume(real: Path, mirror: Path) -> None:
    if os.path.isdir(real) and os.lstat(real).st_dev != os.lstat(mirror).st_dev:
        raise MirrorUnsupported("the mirror is on another volume than the folder")


def _parts_kept_aside(R0: Snapshot) -> set[str]:
    """The folders of ``R0`` above an entry the mirror leaves out or stands
    in for: made and filled one by one, where the others are cloned whole."""
    out: set[str] = set()
    for p in (*R0.hidden, *R0.online):
        p = _parent(p)
        while p and p not in out:
            out.add(p)
            p = _parent(p)
    return out


def _lock_like(mirror: Path, M0: Snapshot, modes: dict[str, int]) -> None:
    """Give the mirror's folders the mode of the real ones their owner
    cannot write in, so the command fails there as it would on the folder.
    Once filled, the deepest first."""
    if os.name == "nt":
        return
    for r in sorted(modes, key=lambda p: (-_depth(p), p)):
        if modes[r] & 0o700 != 0o700:
            os.chmod(_abs(mirror, r), modes[r])
            M0[r] = replace(M0[r], mode=modes[r])


def build_mirror_hardlinks(
    real: Path,
    mirror: Path,
    *,
    exclude: frozenset = frozenset(),
    limit: int | None = None,
) -> tuple[Snapshot, Snapshot]:
    """Hard-link mirror into the empty folder ``mirror``. Returns (real
    snapshot R0, mirror snapshot M0), same keys. Files share their inode;
    dirs and symlinks get mirror inodes, and a folder its owner cannot write
    gets that mode too. A folder that does not exist yet mirrors as empty.
    A symbolic link this account may not make (Windows) is left out, like a
    junction."""
    _check_volume(real, mirror)
    R0 = scan(real, exclude=exclude, limit=limit, one_volume=True)
    M0 = Snapshot()
    M0.online = set(R0.online)
    for r in sorted(R0, key=_depth):  # a folder before what it holds
        n, dst = R0[r], _abs(mirror, r)
        if n.kind == "d":
            os.mkdir(dst)
            M0[r] = replace(_node(os.lstat(dst), dst), marked=_mark_folder(dst))
        elif n.kind == "l":
            try:
                os.symlink(n.target, dst)
            except OSError:
                if os.name != "nt":
                    raise
                R0.hidden[r] = HIDDEN_JUNCTION
                continue
            M0[r] = _node(os.lstat(dst), dst)
        elif r in R0.online:
            _stand_in(dst)
            M0[r] = _node(os.lstat(dst), dst)
        else:
            try:
                os.link(_abs(real, r), dst)
            except FileNotFoundError as exc:
                raise FolderChanging(f"{r} went away") from exc
            except OSError as exc:  # FAT/exFAT, a network share: no hard links
                raise MirrorUnsupported(f"no hard link: {exc}") from exc
            M0[r] = n
    for r in [r for r in R0 if r in R0.hidden]:
        del R0[r]
    _lock_like(mirror, M0, {r: n.mode for r, n in R0.items() if n.kind == "d"})
    return R0, M0


def _load_clonefile():
    if sys.platform != "darwin":
        return None
    libc = _libc()
    if libc is None or not hasattr(libc, "clonefile"):
        return None
    fn = libc.clonefile
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    clone_nofollow = 0x0001  # a symlink is cloned as a symlink, never followed

    def _c(src: str, dst: str) -> None:
        if fn(os.fsencode(src), os.fsencode(dst), clone_nofollow) != 0:
            e = ctypes.get_errno()
            raise OSError(e, os.strerror(e), dst)

    return _c


clonefile = _load_clonefile()


def clone_supported() -> bool:
    """Whether this system can clone (macOS ``clonefile``; the volume must
    be APFS too, which ``build_mirror_clone`` finds out)."""
    return clonefile is not None


MODE_CLONE = "clone"
MODE_HARDLINKS = "hardlinks"
MODE_FALLBACK = "fallback"

_mode_cache: dict = {}


def probe_mode(mirror_parent: Path, place: Path) -> str:
    """How this system mirrors a folder of ``place``'s volume (the folder
    itself, or the one it will be made in) into
    ``mirror_parent``: a clone, hard links, or neither (the fallback mode).
    Hard links need the folders' marks where inodes come back
    (``_mark_folder``). Measured once per pair of volumes, with throwaway
    entries."""
    devices = (os.lstat(mirror_parent).st_dev, os.lstat(place).st_dev)
    if devices[0] != devices[1]:
        return MODE_FALLBACK
    if devices in _mode_cache:
        return _mode_cache[devices]
    probe = mirror_parent / f"probe-{uuid.uuid4().hex[:8]}"
    probe.write_bytes(b"probe")
    mode = MODE_FALLBACK
    try:
        for candidate, make in (
            (MODE_CLONE, clonefile),
            (MODE_HARDLINKS, os.link),
        ):
            if make is None:
                continue
            target = Path(f"{probe}.{candidate}")
            try:
                make(str(probe), str(target))
            except OSError:
                continue
            target.unlink()
            if candidate == MODE_HARDLINKS and not _marks_hold(mirror_parent):
                break
            mode = candidate
            break
    finally:
        probe.unlink(missing_ok=True)
    _mode_cache[devices] = mode
    return mode


def build_mirror_clone(
    real: Path,
    mirror: Path,
    *,
    exclude: frozenset = frozenset(),
    limit: int | None = None,
) -> tuple[Snapshot, Snapshot]:
    """APFS: clone the folder into the empty folder ``mirror`` (separate
    inodes, blocks shared until written), whole subfolders at a time but
    around what is left out or only online (cloning such a file would
    download it). The identity of every object is then positional: mirror
    path p at clone time <-> real path p.

    The folder is listed first: a file saved between the listing and the
    clone shows a size or a date of its own (``FolderChanging``), so the
    mirror never holds another version than the one ``R0`` describes."""
    if clonefile is None:
        raise MirrorUnsupported("clonefile unavailable")
    _check_volume(real, mirror)
    R0 = scan(real, exclude=exclude, limit=limit, one_volume=True)
    aside = _parts_kept_aside(R0)
    modes: dict[str, int] = {}
    for r in sorted(R0, key=_depth):
        parent = _parent(r)
        if parent and parent not in aside:
            continue  # cloned with its folder
        dst = _abs(mirror, r)
        if r in R0.online and R0[r].kind == "f":
            _stand_in(dst)
        elif r in aside or r in R0.online:
            os.mkdir(dst)
            modes[r] = R0[r].mode
        else:
            try:
                clonefile(_abs(real, r), dst)
            except FileNotFoundError as exc:
                raise FolderChanging(f"{r} went away") from exc
            except OSError as exc:  # EXDEV, ENOTSUP (not APFS)
                raise MirrorUnsupported(str(exc)) from exc
    M0 = scan(mirror)
    M0.online = set(R0.online)
    _lock_like(mirror, M0, modes)
    for r in R0.keys() | M0.keys():
        n, m = R0.get(r), M0.get(r)
        if n is None or m is None or n.kind != m.kind:
            raise FolderChanging(f"{r} changed while mirroring")
        if n.kind == "f" and r not in R0.online and (n.size, n.mtime_ns) != (m.size, m.mtime_ns):
            raise FolderChanging(f"{r} was saved while mirroring")
    return R0, M0


# How many times a folder that changes while it is mirrored is mirrored again.
_BUILD_ATTEMPTS = 3


def build_mirror(
    real: Path,
    mirror: Path,
    *,
    clone: bool,
    exclude: frozenset = frozenset(),
    limit: int | None = None,
) -> tuple[Snapshot, Snapshot]:
    """Mirror ``real`` into the empty folder ``mirror``; on
    ``MirrorUnsupported`` the caller empties ``mirror`` (``empty_folder``).
    ``MirrorUnreadable`` when something in it cannot be read, ``TooLarge``
    past ``limit`` entries, ``FolderChanging`` when it still changes after
    ``_BUILD_ATTEMPTS`` tries."""
    build = build_mirror_clone if clone else build_mirror_hardlinks
    try:
        for attempt in range(_BUILD_ATTEMPTS):
            try:
                return build(real, mirror, exclude=exclude, limit=limit)
            except FolderChanging:
                if attempt == _BUILD_ATTEMPTS - 1:
                    raise
                aside = mirror.parent / f"{mirror.name}.again-{attempt}"
                empty_folder(mirror, aside)
                delete_tree(aside, ignore_errors=True)
        raise AssertionError("unreachable")
    except (TooLarge, FolderChanging):
        raise
    except (MirrorUnsupported, PermissionError) as exc:
        unreadable = _first_unreadable(real, files=clone, exclude=exclude)
        if unreadable is not None:
            raise MirrorUnreadable(*unreadable) from exc
        if isinstance(exc, MirrorUnsupported):
            raise
        raise MirrorUnsupported(str(exc)) from exc


def _first_unreadable(
    root: Path, *, files: bool, exclude: frozenset = frozenset()
) -> tuple[str, str] | None:
    """The first folder of ``root`` that cannot be read (its list, or what it
    lists), or with ``files`` the first such file: ``(path, kind)``."""
    stack = [("", long_path(root))]
    while stack:
        rel, absdir = stack.pop()
        try:
            entries = [
                (name, os.lstat(os.path.join(absdir, name))) for name in sorted(os.listdir(absdir))
            ]
        except PermissionError:
            return rel, "folder"
        for name, st in entries:
            if not rel and name.startswith(RESERVED_PREFIX):
                continue
            r, path = f"{rel}/{name}" if rel else name, os.path.join(absdir, name)
            if r in exclude:
                continue
            if online_only(st):
                continue  # a stand-in in the mirror: neither listed nor read
            if stat.S_ISDIR(st.st_mode):
                stack.append((r, path))
            elif files and stat.S_ISREG(st.st_mode) and not os.access(path, os.R_OK):
                return r, "file"
    return None


def empty_folder(folder: Path, into: Path) -> None:
    """Move every entry of ``folder`` (a mirror: Erudi's) into the new folder
    ``into`` on the same volume, one rename each, so ``folder`` is empty at
    once and ``into`` can be deleted later, off the critical path. An entry
    that is locked (a clone keeps the user's modes, a command sets its own)
    is unlocked first: it is the mirror's."""
    os.mkdir(into)
    unlock(str(folder))
    with os.scandir(folder) as it:
        names = [e.name for e in it]
    for name in names:
        src, dst = os.path.join(long_path(folder), name), os.path.join(long_path(into), name)
        try:
            os.rename(src, dst)
        except PermissionError:
            unlock(src)
            os.rename(src, dst)


# --------------------------------------------------------------------------- identical rewrites


def _open_to_compare(path: str) -> int:
    """``path`` itself, never what a link put at its place leads to."""
    return os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))


def _same_bytes(new: str, old: str, node: Node) -> bool:
    """Whether the file ``new`` holds what ``old`` holds, ``old`` being the
    version ``node`` describes from the first byte to the last: the user may
    save it meanwhile. A file that cannot be read is not the same."""

    def as_read(fd: int) -> bool:
        st = os.fstat(fd)
        return (st.st_ino, st.st_size, st.st_mtime_ns) == (node.ino, node.size, node.mtime_ns)

    try:
        a = _open_to_compare(new)
        try:
            b = _open_to_compare(old)
            try:
                if not as_read(b) or os.fstat(a).st_size != node.size:
                    return False
                while True:
                    block = os.read(a, 1 << 20)
                    if block != os.read(b, 1 << 20):
                        return False
                    if not block:
                        return as_read(b)
            finally:
                os.close(b)
        finally:
            os.close(a)
    except OSError:
        return False


def without_identical_rewrites(
    mirror: Path, real: Path, R0: Snapshot, M0: Snapshot, M1: Snapshot
) -> Snapshot:
    """``M1`` where a file the command wrote again with the bytes it already
    held (a ``sed -i`` that matches nothing) is the original it stands for:
    ``diff`` then sees nothing done to it, so nothing asks, nothing goes to
    the Trash and the user's file stays, with its date and attributes.

    Only a file at its own path, in the same folders, with the same size and
    rights, whose original is nowhere else in the mirror and which is no
    other original put there. Compared by size first, then by bytes with the
    user's file, still the version the command read (``_same_bytes``).

    This only ever takes an effect away. Taken for the same or not, nothing
    is written without the rules having seen it: a file the user saves right
    after the comparison is left as they saved it."""
    originals = {n.ino for n in M0.values()}
    there: dict[int, int] = defaultdict(int)
    for n in M1.values():
        there[n.ino] += 1

    def same_folders(q: str) -> bool:
        while q := _parent(q):
            a, b = M0.get(q), M1[q]
            if a is None or a.ino != b.ino or (a.marked and not b.marked):
                return False
        return True

    same = {}
    for q, n in M1.items():
        was = M0.get(q)
        if (
            was is not None
            and n.kind == was.kind == "f"
            and (n.size, n.mode) == (was.size, was.mode)
            and n.ino not in originals
            and there[n.ino] == 1
            and was.ino not in there
            and q not in R0.online
            and same_folders(q)
            and _same_bytes(_abs(mirror, q), _abs(real, q), R0[q])
        ):
            same[q] = was
    if not same:
        return M1
    out = Snapshot(M1, erudi=M1.erudi)
    out.hidden, out.online = M1.hidden, M1.online
    out.update(same)
    return out


# --------------------------------------------------------------------------- diff


@dataclass
class Effects:
    created: list[str] = field(default_factory=list)  # top-level new paths
    moved: list[tuple[str, str]] = field(default_factory=list)  # original object, old -> new path
    modified: list[str] = field(default_factory=list)  # content replaced; previous version -> Trash
    overwritten: list[tuple[str, str]] = field(
        default_factory=list
    )  # (path, by old path): previous -> Trash
    deleted: list[str] = field(default_factory=list)  # gone, nothing at its place
    unlinked: list[str] = field(
        default_factory=list
    )  # a removed name of a file that still exists elsewhere
    linked: list[tuple[str, str]] = field(
        default_factory=list
    )  # new extra name (hard link) of a file
    trashed: list[str] = field(
        default_factory=list
    )  # every top-level original path sent to the Trash
    metadata_only: list[str] = field(
        default_factory=list
    )  # touch/chmod: already on the real file (shared inode)
    inplace_writes: list[str] = field(
        default_factory=list
    )  # same inode, size changed: reached the real file

    @property
    def any(self) -> bool:
        return any(getattr(self, name) for name in _EFFECT_FIELDS)

    def to_dict(self) -> dict:
        return {
            name: [list(v) if isinstance(v, tuple) else v for v in getattr(self, name)]
            for name in _EFFECT_FIELDS
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Effects":
        def value(item):
            return tuple(item) if isinstance(item, list) else item

        return cls(
            **{name: [value(v) for v in (data or {}).get(name) or []] for name in _EFFECT_FIELDS}
        )

    def summary(self) -> str:
        parts = []
        for name in (
            "created",
            "moved",
            "modified",
            "overwritten",
            "deleted",
            "unlinked",
            "linked",
            "metadata_only",
            "inplace_writes",
        ):
            v = getattr(self, name)
            if v:
                parts.append(f"{name}={v if len(v) <= 4 else v[:4] + [f'... {len(v)} in all']}")
        return " ".join(parts) or "no effect"


_EFFECT_FIELDS = (
    "created",
    "moved",
    "modified",
    "overwritten",
    "deleted",
    "unlinked",
    "linked",
    "trashed",
    "metadata_only",
    "inplace_writes",
)


@dataclass
class Plan:
    token: str
    effects: Effects
    new_content: list[tuple[str, str, str]]  # (kind f|l, mirror rel path, staging rel path)
    ops: list[dict]
    touched0: dict[str, Node]  # S0 paths phase 1 detaches, with their real node (conflict check)
    destroyed_dirs: list[str]  # trashed dirs: their real subtree must still be what the mirror saw
    targets: list[str]  # produced S1 paths whose parent is already final in the real folder
    # S1 paths whose object is new content (``diff``'s ``n*`` identities): what the
    # command itself wrote, never an original moved, renamed or linked there
    new_paths: frozenset = frozenset()
    # S0 paths whose content the folder loses (deleted or replaced), and the files
    # whose date or mode the apply sets: still the version the command read, or
    # nothing is applied (``_check_conflicts``)
    versions: frozenset = frozenset()
    # S0 paths that go to the Trash, each path under a trashed folder included
    lost: frozenset = frozenset()
    # What it would do to Erudi's own in the chosen folder (``_protected``)
    protected: tuple = ()


def kept_mode(node: Node, before: Node | None = None) -> int:
    """The mode the apply gives a file: the command's, but never without its
    owner's right to read it. A file nobody can read cannot be mirrored, so
    every later command would be refused, the ``chmod`` that undoes it
    included. (Taking the right to write locks nothing: it is applied.) A
    mode the command did not change (``before``) is left as it is."""
    if before is not None and before.mode == node.mode:
        return node.mode
    return node.mode | stat.S_IRUSR


def diff(
    R0: dict[str, Node],
    M0: dict[str, Node],
    M1: dict[str, Node],
    token: str | None = None,
    content_changed: Callable[[str, str], bool] | None = None,
) -> Plan:
    """content_changed(mirror path, real path) is given for a mirror that does not share
    inodes with the folder (clone): an original whose mirror copy was written in place is
    then NEW content (the real file is replaced, its previous version trashed)."""
    for q in M1:
        if "/" not in q and q.startswith(RESERVED_PREFIX):
            raise ReservedName(q)
    token = token or uuid.uuid4().hex[:12]
    T = APPLY_PREFIX + token

    # identities of the originals. A file is its REAL inode (one object for all its names,
    # the user's hard links included); a dir or symlink is its mirror inode. With the
    # hard-link mirror the two inodes of a file are the same; with a clone mirror,
    # m2r maps every mirror inode of a file (clonefile splits hard links) to the real one.
    key0: dict[str, tuple] = {}
    names0: dict[tuple, list[str]] = defaultdict(list)
    real_ino: dict[tuple, int] = {}
    m2r: dict[int, int] = {}
    m0_by_ino: dict[int, tuple[str, Node]] = {}
    # A file only online has a stand-in of the mirror's own: its identity is
    # the stand-in's, and it holds nothing, so any change to it is new content.
    stand_ins: dict[int, Node] = {}
    online = getattr(R0, "online", ())
    for p, m in M0.items():
        if m.kind == "f" and p in online:
            stand_ins[m.ino] = m
            k = ("o", m.ino)
        elif m.kind == "f":
            m2r[m.ino] = R0[p].ino
            m0_by_ino[m.ino] = (p, m)
            k = ("f", R0[p].ino)
        else:
            k = (m.kind, m.ino)
        key0[p] = k
        names0[k].append(p)
        real_ino[k] = R0[p].ino

    key1: dict[str, tuple] = {}
    names1: dict[tuple, list[str]] = defaultdict(list)
    for q, n in M1.items():
        if n.kind == "f" and n.ino in stand_ins:
            a = stand_ins[n.ino]
            same = (a.size, a.mtime_ns) == (n.size, n.mtime_ns)
            k = ("o", n.ino) if same else ("nf", n.ino)
        elif n.kind == "f":
            k = ("f", m2r[n.ino]) if n.ino in m2r else ("nf", n.ino)  # new files grouped by inode
            if k[0] == "f" and content_changed is not None:
                p0, a = m0_by_ino[n.ino]
                if (a.size, a.mtime_ns) != (n.size, n.mtime_ns) and (
                    a.size != n.size or content_changed(q, p0)
                ):
                    k = ("nf", n.ino)  # written in place in the clone: new content
        else:
            k = (n.kind, n.ino)
            if k not in names0:
                k = ("n" + n.kind, q)  # new dir / symlink
            elif n.kind == "l" and M0[names0[k][0]].target != n.target:
                k = ("nl", q)  # inode reused by another symlink (ext4): new
            elif n.kind == "d" and M0[names0[k][0]].marked and not n.marked:
                k = ("nd", q)  # inode reused by a folder the command made: new
        key1[q] = k
        names1[k].append(q)

    def pkey0(p: str) -> tuple:
        par = _parent(p)
        return key0[par] if par else ROOTKEY

    def pkey1(q: str) -> tuple:
        par = _parent(q)
        return key1[par] if par else ROOTKEY

    # kept names: same object, same parent object, same name (byte-exact: case and
    # Unicode normalisation differences are renames)
    kept0: set[str] = set()
    kept1: set[str] = set()
    for k, qs in names1.items():
        if k not in names0:
            continue
        for q in qs:
            for p in names0[k]:
                if p not in kept0 and _base(p) == _base(q) and pkey0(p) == pkey1(q):
                    kept0.add(p)
                    kept1.add(q)
                    break

    eff = Effects()
    moves: list[tuple[str, str, tuple]] = []  # (S0 path, S1 path, key)
    links: list[tuple[str, str, tuple]] = []  # (carrier S1 path, extra S1 path, key)
    trash_names: list[tuple[str, tuple]] = []  # (S0 path, key)
    destroyed = {k for k in names0 if k not in names1}
    for k, ps in names0.items():
        rem = sorted(p for p in ps if p not in kept0)
        add = sorted(q for q in names1.get(k, []) if q not in kept1)
        for p, q in zip(rem, add):
            moves.append((p, q, k))
        carrier = sorted(q for q in names1.get(k, []) if q in kept1) + add[: len(rem)]
        for q in add[len(rem) :]:
            links.append((carrier[0], q, k))
        for p in rem[len(add) :]:
            trash_names.append((p, k))
    for k, qs in names1.items():
        if (
            k[0] == "nf" and len(qs) > 1
        ):  # new file with several names (hard links made by the command)
            qs = sorted(qs)
            for q in qs[1:]:
                links.append((qs[0], q, k))

    # only the top-level trashed names move: a trashed dir carries its trashed children
    trash_set = {p for p, _ in trash_names}

    def has_trashed_ancestor(p: str) -> bool:
        a = _parent(p)
        while a:
            if a in trash_set:
                return True
            a = _parent(a)
        return False

    top_trash = sorted(
        ((p, k) for p, k in trash_names if not has_trashed_ancestor(p)), key=lambda x: x[0]
    )

    # ---- effects (what the card and the rules see)
    by_path1 = {q: key1[q] for q in M1}
    for p, k in top_trash:
        eff.trashed.append(p)
        if k not in destroyed:
            eff.unlinked.append(p)
            continue
        k1 = by_path1.get(p)
        if k1 is None:
            eff.deleted.append(p)
        elif k1 in names0:
            eff.overwritten.append((p, names0[k1][0]))
        else:
            eff.modified.append(p)
    eff.moved = sorted((p, q) for p, q, _ in moves)
    eff.linked = sorted((c, q) for c, q, _ in links)
    replaced = set(eff.modified) | {p for p, _b in eff.overwritten}
    linked_names = {x for _c, x, _k in links}
    for q, k in key1.items():
        if k[0].startswith("n") and q not in linked_names and q not in replaced:
            par = _parent(q)
            if not par or not key1[par][0].startswith("n"):
                eff.created.append(q)
    eff.created.sort()
    for k, qs in names1.items():
        if k[0] == "f" and k in names0:
            a, b = m0_by_ino[M1[qs[0]].ino][1], M1[qs[0]]
            if a.size != b.size:
                eff.inplace_writes.append(qs[0])
            elif a.mtime_ns != b.mtime_ns or a.mode != b.mode:
                eff.metadata_only.append(
                    qs[0]
                )  # touch/chmod, or a same-size in-place write (undetectable)

    # ---- ops
    ops: list[dict] = []
    new_content: list[tuple[str, str, str]] = []
    phase1: list[tuple[str, dict]] = []
    stage_of: dict[str, str] = {}
    for i, (p, q, k) in enumerate(moves):
        s = f"{T}/s/{i}"
        stage_of[q] = s
        phase1.append((p, {"op": "rename", "src": p, "dst": s, "ino": real_ino[k], "phase": 1}))
    for i, (p, k) in enumerate(top_trash):
        t = f"{T}/t/{i}/{_base(p)}"
        phase1.append((p, {"op": "rename", "src": p, "dst": t, "ino": real_ino[k], "phase": 1}))
    phase1.sort(key=lambda x: (-_depth(x[0]), x[0]))
    ops += [o for _p, o in phase1]

    versions = {p for p, k in top_trash if k in destroyed}
    link_dsts = {q for _c, q, _k in links}
    produced = sorted(
        (q for q in M1 if q not in kept1 and q not in link_dsts), key=lambda q: (_depth(q), q)
    )
    for j, q in enumerate(produced):
        k = key1[q]
        if q in stage_of:
            ops.append(
                {"op": "rename", "src": stage_of[q], "dst": q, "ino": real_ino[k], "phase": 2}
            )
        elif k[0] == "nd":
            ops.append({"op": "mkdir", "dst": q, "phase": 2})
        else:  # new file or symlink, prepared in phase 0
            s = f"{T}/n/{j}"
            new_content.append((k[0][1], q, s))
            ops.append({"op": "rename", "src": s, "dst": q, "ino": None, "phase": 2})
    for c, q, k in sorted(links, key=lambda x: (_depth(x[1]), x[1])):
        ops.append({"op": "link", "src": c, "dst": q, "ino": real_ino.get(k), "phase": 2})
    for k, qs in names1.items():
        if k[0] != "f" or k not in names0:
            continue
        a, b = R0[names0[k][0]], M1[qs[0]]
        mode = kept_mode(b, a)
        before = len(ops)
        # A clone's touch and chmod stayed in the mirror: carried over. Under
        # hard links they are on the file already, but for the mode it keeps.
        carried = content_changed is not None and (a.mtime_ns, a.mode) != (b.mtime_ns, b.mode)
        if carried or mode != b.mode:
            ops.append(
                {
                    "op": "meta",
                    "dst": sorted(qs)[0],
                    "ino": real_ino[k],
                    "mtime_ns": b.mtime_ns,
                    "mode": mode,
                    "old_mtime_ns": a.mtime_ns,
                    "old_mode": a.mode,
                    "phase": 2,
                }
            )
        if len(ops) > before and content_changed is not None:
            versions.add(names0[k][0])
    # A rewritten file is new content at the place of an original: the same
    # path, or the same name in the same folder, wherever that one went.
    written = {(pkey1(q), _base(q)): q for q, k in key1.items() if k[0] == "nf"}
    for i, (p, k) in enumerate(top_trash):
        q = p if key1.get(p, ("",))[0] == "nf" else written.get((pkey0(p), _base(p)))
        if k[0] == "f" and q is not None:
            t = f"{T}/t/{i}/{_base(p)}"
            ops.append(
                {
                    "op": "carry",
                    "src": t,
                    "dst": q,
                    "ino": real_ino[k],
                    "to": None,
                    "state": None,
                    "phase": 2,
                }
            )
    for i, (p, k) in enumerate(top_trash):
        ops.append(
            {
                "op": "trash",
                "at": f"{T}/t/{i}/{_base(p)}",
                "origin": p,
                "ino": real_ino[k],
                "destroyed": k in destroyed,
                "phase": 3,
            }
        )

    touched0 = {o["src"]: R0[o["src"]] for _p, o in phase1}
    destroyed_dirs = [p for p, k in top_trash if k[0] == "d"]
    # a produced path whose ancestors are all kept has the same real path before and after:
    # whatever occupies it now must be an original that phase 1 detaches
    stable = set()
    for q in sorted(kept1, key=_depth):
        if not _parent(q) or _parent(q) in stable:
            stable.add(q)
    targets = [q for q in produced if not _parent(q) or _parent(q) in stable]
    new_paths = frozenset(q for q, k in key1.items() if k[0].startswith("n"))
    return Plan(
        token, eff, new_content, ops, touched0, destroyed_dirs, targets, new_paths,
        frozenset(versions), frozenset(trash_set), _protected(R0, M1, touched0),
    )  # fmt: skip


# --------------------------------------------------------------------------- apply


TrashFn = Callable[[str], None]


def _saved_since(node: Node, size: int, mtime_ns: int, touches: bool) -> bool:
    """Whether a file is another version than the one the command read: the
    user saved it in place. ``touches``: the command may have given a
    hard-linked file a new date itself, so only its size tells."""
    if node.kind != "f":
        return False
    return size != node.size or (mtime_ns != node.mtime_ns and not touches)


def _same_name(rel: str) -> str:
    """One spelling for the names a volume may take for one."""
    text = unicodedata.normalize("NFC", rel)
    return text if sys.platform.startswith("linux") else text.casefold()


def _protected(R0, M1, touched0) -> tuple:
    """What a command does to Erudi's own in the chosen folder: the folders it
    moves or deletes that hold a part of it, the links on the way to one that
    it moves, deletes or replaces, and what it puts at the place of one of
    Erudi's folders, in it, or as something else than a folder above it."""
    own = {_same_name(p) for p in getattr(R0, "erudi", ())}
    links = {_same_name(p) for p in getattr(R0, "links", ())}
    if not own and not links:
        return ()
    held = {
        p
        for p in touched0
        for name in [_same_name(p)]
        if name in links or any(_under(q, name) for q in own | links)
    }
    above = {q[:i] for q in own for i, c in enumerate(q) if c == "/"}
    for q, n in M1.items():
        name = _same_name(q)
        there = R0.get(q)
        if name in own or any(_under(name, o) for o in own):
            held.add(q)
        elif name in above and n.kind != "d" and (there is None or there.kind == "d"):
            held.add(q)
    return tuple(sorted(held))


def _check_conflicts(real: Path, plan: Plan, R0: Snapshot, touches: bool = False) -> None:
    if plan.protected:
        raise Conflict(f"{plan.protected[0]} is or holds Erudi's own")
    for p in plan.touched0.keys() | plan.versions:
        n = R0[p]
        st = _lstat(_abs(real, p))
        if st is None or st.st_ino != n.ino or _kind(st.st_mode) != n.kind:
            raise Conflict(f"{p} changed in the folder during the command")
        if p in plan.versions and _saved_since(n, st.st_size, st.st_mtime_ns, touches):
            raise Conflict(f"{p} was saved in the folder during the command")
    paths = sorted(R0) if plan.destroyed_dirs else []
    hidden = getattr(R0, "hidden", {})
    for d in plan.destroyed_dirs:  # the Trash must receive exactly what the command destroyed
        want = {p: R0[p] for p in _descendants(paths, d)}
        now = scan(_abs(real, d), inner=True)
        got = {f"{d}/{p}": n for p, n in now.items()}
        for p in [p for p in got if p in hidden]:
            del got[p]
        if want.keys() != got.keys() or any(want[p].ino != got[p].ino for p in want):
            raise Conflict(f"{d}/ changed in the folder during the command")
        for p, n in want.items():
            if _saved_since(n, got[p].size, got[p].mtime_ns, touches):
                raise Conflict(f"{p} was saved in the folder during the command")
    vacated = {n.ino for n in plan.touched0.values()}
    for (
        q
    ) in plan.targets:  # case/normalisation-insensitive volumes: the occupant may be a variant name
        st = _lstat(_abs(real, q))
        if st is not None and st.st_ino not in vacated:
            raise Conflict(f"{q} was created in the folder during the command")


def held_open(path: str) -> bool:
    """Windows: whether a program has ``path`` open without letting it be
    moved or deleted (``FILE_SHARE_DELETE``), as Word does. Asked by opening
    it for deletion, sharing everything; nothing is deleted."""
    if os.name != "nt":
        return False
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        wintypes.DWORD, wintypes.HANDLE,
    ]  # fmt: skip
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    # DELETE access, every share mode, OPEN_EXISTING, BACKUP_SEMANTICS (a
    # folder too) | OPEN_REPARSE_POINT (the name itself).
    handle = kernel32.CreateFileW(path, 0x00010000, 0x7, None, 3, 0x02200000, None)
    if handle == wintypes.HANDLE(-1).value:
        return ctypes.get_last_error() == 32  # ERROR_SHARING_VIOLATION
    kernel32.CloseHandle(handle)
    return False


def held_paths(real: Path, plan: Plan, R0: dict[str, Node]) -> list[str]:
    """The originals ``plan`` moves, replaces or deletes, and what the
    folders among them hold, that another program holds open."""
    paths = sorted(R0)
    touched = set(plan.touched0)
    for p, node in plan.touched0.items():
        if node.kind == "d":
            touched.update(_descendants(paths, p))
    return [p for p in sorted(touched) if held_open(_abs(real, p))]


def _fsync_dir(p: str) -> None:
    if os.name == "nt":
        return
    fd = os.open(p, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare(
    real: Path,
    mirror: Path,
    plan: Plan,
    R0: dict[str, Node],
    M1: dict[str, Node],
    before_commit: Callable[[], None] | None = None,
    touches: bool = False,
) -> list[dict]:
    """Phase 0. Returns the ops with the new content's inodes filled in.
    ``before_commit`` is a test hook, called right before the journal's
    commit point."""
    validate_ops(plan.ops, plan.token)
    _check_conflicts(real, plan, R0, touches)
    T = _abs(real, APPLY_PREFIX + plan.token)
    os.mkdir(T)
    for sub in ("s", "n", "t"):
        os.mkdir(os.path.join(T, sub))
    for i in range(sum(1 for o in plan.ops if o["op"] == "trash")):
        os.mkdir(os.path.join(T, "t", str(i)))
    ino_of: dict[str, int] = {}
    for kind, q, s in plan.new_content:
        src, dst = _abs(mirror, q), _abs(real, s)
        if kind == "f":
            if kept_mode(M1[q]) != M1[q].mode:
                os.chmod(src, kept_mode(M1[q]))  # the mirror's own file, now the folder's
            try:
                os.link(src, dst)  # same volume: no copy, same inode
            except OSError:
                shutil.copy2(src, dst)
        else:
            os.symlink(M1[q].target, dst)
        ino_of[s] = os.lstat(dst).st_ino
    placed = {o["dst"]: o["src"] for o in plan.ops if o["op"] == "rename" and o["ino"] is None}

    def filled(op: dict) -> dict:
        if op["op"] == "rename" and op["ino"] is None:
            return dict(op, ino=ino_of[op["src"]])
        if op["op"] == "link" and op["ino"] is None:  # a second name of a new file
            return dict(op, ino=ino_of[placed[op["src"]]])
        if op["op"] == "carry" and op["dst"] in placed:
            made = placed[op["dst"]]
            return dict(op, to=ino_of[made], state=attributes.state(_abs(real, made)))
        return op

    ops = [filled(op) for op in plan.ops]
    j = os.path.join(T, "journal.json")
    with open(j + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"version": 1, "token": plan.token, "ops": ops}, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    if before_commit is not None:
        before_commit()
    os.replace(j + ".tmp", j)  # the commit point: from here the plan is rolled forward
    _fsync_dir(T)
    return ops


def _set_aside(real: Path, op: dict, trash: TrashFn) -> bool:
    """A resumed apply: new content of the command's whose place the user
    took since goes to the Trash, under its name; theirs stays. An original
    of theirs in that case stays where it is: only the caller's rename says
    so, by failing."""
    folder, *staged = op["src"].split("/")
    if not folder.startswith(APPLY_PREFIX) or staged[0] != "n":
        return False
    src, dst = _abs(real, op["src"]), _abs(real, op["dst"])
    # Beside what the command removed (``t/<i>``), past any index of its own.
    aside = _abs(real, f"{folder}/t/9{staged[1].zfill(9)}/{_base(op['dst'])}")
    s, d = _lstat(src), _lstat(dst)
    if s is not None and s.st_ino == op["ino"] and d is not None and d.st_ino != op["ino"]:
        os.makedirs(os.path.dirname(aside), exist_ok=True)
        rename_noreplace(src, aside)
    if _lstat(aside) is None:
        return False
    trash(aside)
    return True


def _do(
    real: Path,
    op: dict,
    trash: TrashFn,
    resume: bool,
    later: tuple[str, ...] = (),
) -> bool:
    """Run one op if not already done. Returns True when it acted. `later`: the
    destinations of the same object's next renames (resume: it may be further on).
    No op acts through a symlink of the folder."""
    for key in ("src", "dst", "at", "origin"):
        if key in op:
            _no_symlink_parent(real, op[key])
    if op["op"] == "rename":
        src, dst = _abs(real, op["src"]), _abs(real, op["dst"])
        s = _lstat(src)
        if resume and _set_aside(real, op, trash):
            return True
        if s is not None and s.st_ino == op["ino"]:
            rename_noreplace(src, dst)
            return True
        for p in (op["dst"], *later):
            d = _lstat(_abs(real, p))
            if d is not None and d.st_ino == op["ino"]:
                return False
        if resume:
            # In the Trash already, or moved, deleted or saved anew by the
            # user since the interruption: nothing of it is left to do.
            return False
        raise ApplyError(f"object {op['ino']} found neither at {op['src']} nor at {op['dst']}")
    if op["op"] == "mkdir":
        dst = _abs(real, op["dst"])
        try:
            os.mkdir(dst)
            return True
        except FileExistsError:
            if resume and os.path.isdir(dst) and not os.path.islink(dst):
                return False
            raise
    if op["op"] == "link":
        src, dst = _abs(real, op["src"]), _abs(real, op["dst"])
        st = _lstat(src)
        if st is None or st.st_ino != op["ino"]:
            if resume:
                return False  # the user moved, deleted or saved it anew since
            raise ApplyError(f"{op['src']} is not the expected object")
        if not stat.S_ISREG(st.st_mode):
            raise ApplyError(f"{op['src']} is not a file")
        d = _lstat(dst)
        if d is not None and (resume or d.st_ino == st.st_ino):
            return False  # made already, or the user took the name since
        os.link(src, dst)
        return True
    if op["op"] == "carry":
        src, dst = _abs(real, op["src"]), _abs(real, op["dst"])
        s, d = _lstat(src), _lstat(dst)
        if s is None or s.st_ino != op["ino"] or d is None or not stat.S_ISREG(d.st_mode):
            return False  # resume: the original is in the Trash already
        if op["to"] is not None and d.st_ino != op["to"]:
            return False
        if resume and (op["state"] is None or attributes.state(dst) != op["state"]):
            return False  # carried already, or the user gave it their own since
        attributes.carry(src, dst)
        return True
    if op["op"] == "trash":
        at, origin = _abs(real, op["at"]), _abs(real, op["origin"])
        a = _lstat(at)
        if a is not None and a.st_ino == op["ino"]:
            if (
                op["destroyed"]
                and _lstat(origin) is None
                and os.path.isdir(os.path.dirname(origin))
            ):
                rename_noreplace(
                    at, origin
                )  # back to where it was: the Trash records that location
                trash(origin)
            else:
                trash(at)
            return True
        o = _lstat(origin)
        if resume and op["destroyed"] and o is not None and o.st_ino == op["ino"]:
            trash(origin)  # crashed between the return and the trash
            return True
        return False
    if op["op"] == "meta":
        dst = _abs(real, op["dst"])
        st = _lstat(dst)
        if st is None or st.st_ino != op["ino"] or not stat.S_ISREG(st.st_mode):
            if resume:
                return False  # the user moved, deleted or saved it anew since
            raise ApplyError(f"{op['dst']} is not the expected file")
        if (st.st_mtime_ns, stat.S_IMODE(st.st_mode)) == (op["mtime_ns"], op["mode"]):
            return False
        os.chmod(dst, op["mode"])
        os.utime(dst, ns=(st.st_atime_ns, op["mtime_ns"]))
        return True
    raise ValueError(op)


def _undo(real: Path, op: dict) -> None:
    if op["op"] == "rename":
        rename_noreplace(_abs(real, op["dst"]), _abs(real, op["src"]))
    elif op["op"] == "mkdir":
        os.rmdir(_abs(real, op["dst"]))
    elif op["op"] == "link":
        os.unlink(_abs(real, op["dst"]))  # only a name this apply created; the inode has others
    elif op["op"] == "meta":
        dst = _abs(real, op["dst"])
        os.chmod(dst, op["old_mode"])
        os.utime(dst, ns=(os.lstat(dst).st_atime_ns, op["old_mtime_ns"]))


def _cleanup(real: Path, token: str) -> None:
    T = _abs(real, APPLY_PREFIX + token)
    if not os.path.isdir(T):
        return
    j = os.path.join(T, "journal.json")
    for p in (j, j + ".tmp"):
        if os.path.exists(p):
            os.unlink(p)
    # rmdir only: anything still inside is a bug and must stay visible, never deleted
    for sub in ("t",):
        d = os.path.join(T, sub)
        if os.path.isdir(d):
            for c in os.listdir(d):
                os.rmdir(os.path.join(d, c))
    for sub in ("s", "n", "t"):
        d = os.path.join(T, sub)
        if os.path.isdir(d):
            os.rmdir(d)
    os.rmdir(T)


def execute(
    real: Path,
    ops: list[dict],
    trash: TrashFn,
    token: str,
    *,
    resume: bool = False,
    on_op: Callable[[int, dict], None] | None = None,
) -> int:
    """Run the journaled ops. A failure before the Trash phase rolls back what was
    done; a failure in the Trash phase leaves the rest for recover(). A
    ``BaseException`` that is not an ``Exception`` (the process going away) is
    neither rolled back nor cleaned up: the journal stays for recover().
    ``on_op`` is a test hook, called after each op that acted."""
    done: list[dict] = []
    acted = 0
    op = None
    later: dict[int, list[str]] = defaultdict(list)  # op index -> next destinations of its object
    seen: dict[int, list[int]] = defaultdict(list)
    for i, o in enumerate(ops):
        if o["op"] == "rename":
            for j in seen[o["ino"]]:
                later[j].append(o["dst"])
            seen[o["ino"]].append(i)
    not_carried: list[OSError] = []
    try:
        for i, op in enumerate(ops):
            try:
                did = _do(real, op, trash, resume, tuple(later[i]))
            except OSError as exc:
                if op["op"] != "carry":
                    raise
                not_carried.append(exc)
                did = False
            if did:
                acted += 1
                if op["op"] != "trash":
                    done.append(op)
                if on_op is not None:  # test hook: crash, intruder, file in use
                    on_op(acted, op)
    except Exception as failure:
        if not resume and op is not None and op["phase"] < 3:
            try:
                for d in reversed(done):  # nothing went to the Trash yet: put everything back
                    _undo(real, d)
                _discard(real, token)
            except (
                Exception
            ) as exc:  # a path retaken meanwhile: the journal stays, recover() finishes
                raise RollbackIncomplete(
                    f"rollback incomplete ({exc}); the folder's objects are all under "
                    f"{APPLY_PREFIX}{token} or in place"
                ) from exc
        if not resume and op is not None and op["phase"] == 3:
            pending = [o["origin"] for o in ops[i:] if o["op"] == "trash"]
            raise TrashIncomplete(
                f"{len(pending)} item(s) could not go to the Trash ({failure})",
                pending=pending,
                folder=APPLY_PREFIX + token,
            ) from failure
        raise
    if not_carried:
        # Imported here: the logger makes the data folder, and ``backend
        # --bashkit-probe`` runs this module without one.
        from src.core.logging import logger

        logger.warning(
            f"Shell apply {token}: access rights or attributes not kept on {len(not_carried)} "
            f"rewritten file(s): {type(not_carried[0]).__name__}, errno {not_carried[0].errno}"
        )
    _cleanup(real, token)
    return acted


def _remove_uncommitted(T: str, *, rolled_back: bool = False) -> bool:
    """Remove an apply folder that holds nothing but what phase 0 made (the
    links of new content and the new symlinks in ``n/``, an uncommitted journal, empty ``s/`` and
    ``t/<i>/``), entry by entry: never ``rmtree``. Returns False, touching
    nothing, when it holds anything else. ``rolled_back``: its plan was
    rolled back in this process, so its committed journal goes too."""
    try:
        entries = set(os.listdir(T))
        allowed = {"s", "n", "t", "journal.json.tmp"} | ({"journal.json"} if rolled_back else set())
        if not entries <= allowed:
            return False
        for sub in ("s", "n", "t"):
            d = os.path.join(T, sub)
            if sub in entries and (os.path.islink(d) or not os.path.isdir(d)):
                return False
        n = os.path.join(T, "n")
        n_files = os.listdir(n) if "n" in entries else []
        if any(
            not name.isdigit()
            or not (
                stat.S_ISREG(mode := os.lstat(os.path.join(n, name)).st_mode) or stat.S_ISLNK(mode)
            )
            for name in n_files
        ):
            return False
        if "s" in entries and os.listdir(os.path.join(T, "s")):
            return False
        t = os.path.join(T, "t")
        t_dirs = os.listdir(t) if "t" in entries else []
        for name in t_dirs:
            d = os.path.join(t, name)
            if not name.isdigit() or os.path.islink(d) or not os.path.isdir(d) or os.listdir(d):
                return False
    except OSError:
        return False
    for name in n_files:
        os.unlink(os.path.join(n, name))
    for name in ("journal.json", "journal.json.tmp"):
        if name in entries:
            os.unlink(os.path.join(T, name))
    for name in t_dirs:
        os.rmdir(os.path.join(t, name))
    for sub in ("s", "n", "t"):
        if sub in entries:
            os.rmdir(os.path.join(T, sub))
    os.rmdir(T)
    return True


def _discard(real: Path, token: str) -> None:
    """Remove the apply folder of a plan that was rolled back (only new-content links remain)."""
    T = _abs(real, APPLY_PREFIX + token)
    j = os.path.join(T, "journal.json")
    if os.path.lexists(j) and not _remove_uncommitted(T, rolled_back=True):
        raise ApplyError(f"{APPLY_PREFIX}{token} still holds originals; left for recover()")
    if os.path.isdir(T) and not _remove_uncommitted(T):
        raise ApplyError(f"{APPLY_PREFIX}{token} still holds originals; left for recover()")


def recover(real: Path, trash: TrashFn, *, tokens: set | None = None) -> list[str]:
    """Startup: finish what a crash interrupted in ``real``, one line per apply
    folder in the report.

    Only a folder of Erudi's shape is acted on: named ``APPLY_PREFIX`` and a
    12-hex token. With a journal whose every op is one ``diff`` makes on paths
    inside the folder (``validate_ops``), the plan is rolled forward (ops are
    idempotent, checked by inode, never through a symlink). Without a
    journal, it is removed entry by entry when it holds only what phase 0
    makes (``_remove_uncommitted``). Anything else -- another name, a
    stranger inside, an invalid journal -- is left in place, untouched, and
    said in the report ("left ..."); so is a roll-forward an op of which
    fails (a file in use, a parent that became a symlink): what is done
    stays done, the rest waits for the next start. Nothing is ever
    ``rmtree``'d, and ``recover`` raises only on its own bugs. ``tokens``
    (a folder of the user's): only these applies, never another."""
    report = []
    if not os.path.isdir(real):
        return report
    for name in sorted(os.listdir(real)):
        if not name.startswith(APPLY_PREFIX):
            continue
        T = os.path.join(str(real), name)
        token = name[len(APPLY_PREFIX) :]
        if tokens is not None and token not in tokens:
            continue
        if not _TOKEN_RE.fullmatch(token) or os.path.islink(T) or not os.path.isdir(T):
            report.append(f"{name}: not an apply folder of Erudi's; left in place")
            continue
        j = os.path.join(T, "journal.json")
        if not os.path.lexists(j):
            if _remove_uncommitted(T):
                report.append(f"{name}: discarded (not committed)")
            else:
                report.append(f"{name}: holds more than an uncommitted apply; left in place")
            continue
        try:
            with open(j, encoding="utf-8") as f:
                ops = json.load(f)["ops"]
            validate_ops(ops, token)
        except (OSError, ValueError, KeyError, TypeError, InvalidJournal) as exc:
            report.append(f"{name}: journal not valid ({exc}); left in place")
            continue
        try:
            n = execute(real, ops, trash, token, resume=True)
        except (ApplyError, OSError) as exc:
            # What is done stays done (each op is idempotent); the rest waits
            # for the next start, the apply folder in place.
            report.append(f"{name}: could not finish ({exc}); left in place")
            continue
        report.append(f"{name}: rolled forward ({n} ops)")
    return report


def apply(
    real: Path,
    mirror: Path,
    plan: Plan,
    R0: dict[str, Node],
    M1: dict[str, Node],
    trash: TrashFn,
    *,
    on_op: Callable[[int, dict], None] | None = None,
    before_commit: Callable[[], None] | None = None,
    touches: bool = False,
) -> int:
    """Apply a measured command to the real folder, all or nothing: phase 0
    then the journaled ops. A ``Conflict`` (the folder changed during the
    command) applies nothing and leaves no apply folder; an error before
    the Trash phase rolls back (``HeldOpen`` when another program holds what
    it touches); an error in it leaves the rest for ``recover``. Returns the
    number of ops that acted. ``touches``: see ``_saved_since``."""
    if not plan.ops:
        return 0
    try:
        ops = prepare(real, mirror, plan, R0, M1, before_commit=before_commit, touches=touches)
    except Conflict:
        _discard_quiet(real, plan.token)
        raise
    try:
        return execute(real, ops, trash, plan.token, on_op=on_op)
    except (RollbackIncomplete, TrashIncomplete):
        raise
    except (ApplyError, OSError) as exc:  # rolled back whole
        held = held_paths(real, plan, R0)
        if held:
            raise HeldOpen(held) from exc
        raise


def file_sha(p: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def content_changed_in(mirror: Path, real: Path) -> Callable[[str, str], bool]:
    """The ``content_changed`` of ``diff`` for a clone mirror. A file the
    command made unreadable is the clone's own: read all the same (its mode
    is in the scan already)."""

    def changed(q: str, p: str) -> bool:
        path = _abs(mirror, q)
        if not os.access(path, os.R_OK):
            os.chmod(path, os.lstat(path).st_mode | stat.S_IRUSR)
        return file_sha(path) != file_sha(_abs(real, p))

    return changed


def _discard_quiet(real: Path, token: str) -> None:
    T = _abs(real, APPLY_PREFIX + token)
    if os.path.isdir(T):
        _discard(real, token)
