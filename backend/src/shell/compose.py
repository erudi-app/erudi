"""The user's home folder mounted without what is Erudi's in it (#541).

A folder the user chose may hold folders of Erudi's own (their whole home:
``folders.erudi_parts``). bashkit compares names by bytes where the disk
ignores case, so a mask over those folders is missed by another spelling,
and a folder above them can be renamed or deleted with them inside. So the
chosen folder itself is never mounted: ``compose`` makes a small folder of
Erudi's, mounted READ-ONLY at ``/workspace``, that holds the *levels* alone
(the chosen folder and each folder above one of Erudi's, or above a link on
the way to one), and names, for
each folder of a level that holds nothing of Erudi's, a mount of its own.
Erudi's folders are nowhere in it: no spelling and no link leads there.

A level is composed of:

* its loose files, a clone or a hard link of each, so the version of now
  (it is composed again for each command); an online-only one is a stand-in;
* its symbolic links, as they are: bashkit follows none out of a mount;
* an empty folder nobody can open under each mount, so that a mount that
  fails says "Permission denied" and never shows the folder as empty (on
  Windows, nothing: the folder is then not there).

What can be neither cloned nor linked, listed, or opened without a download
is left out and named (``Composed.left_out``). Nothing can be created,
changed, moved or deleted in a level: it is read-only, and bashkit removes
no folder that is a mount, nor one above a mount, before touching anything
in it (tests/test_shell_bashkit.py holds it).

Blocking (file system): call it from a thread.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from src.shell import attributes, cow
from src.shell.folders import ErudiParts

# Open files kept for the rest of the process when the mounts take theirs
# (one each), and the limit asked for so it is asked once.
_FILES_KEPT = 512
_FILES_ASKED = 4096


class TooManyFolders(Exception):
    """The process may not open as many folders as there are to mount."""


@dataclass
class Composed:
    """What ``compose`` made: ``mounts``, ``(path in the folder, folder)``
    each; the ``levels``, read-only; and what is ``left_out`` of them."""

    mounts: list = field(default_factory=list)
    levels: list = field(default_factory=list)
    left_out: list = field(default_factory=list)


def _identity(path) -> tuple | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return _of(st)


def _of(st) -> tuple | None:
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _copy(source: str, target: str) -> bool:
    """A clone of a file, else a hard link. On macOS an access list may deny
    the deletion of every name of a file: none is linked."""
    makers = [cow.clonefile] if cow.clonefile is not None else []
    if sys.platform != "darwin" or not attributes.may_have_access_list(source):
        makers.append(os.link)
    for make in makers:
        try:
            make(source, target)
            return True
        except OSError:
            continue
    return False


def _nameable(name: str) -> bool:
    try:
        name.encode()
    except UnicodeEncodeError:  # a name that is no text (Linux)
        return False
    return True


def _opens(folder: str) -> bool:
    """Whether this account may open the folder."""
    try:
        os.scandir(folder).close()
    except OSError:
        return False
    return True


def _closed(target: str) -> None:
    """What a mount goes over: a folder nobody can open. Windows has no such
    mode: nothing is there, and only a mount shows."""
    if os.name != "nt":
        os.mkdir(target, 0)


def compose(folder: Path, parts: ErudiParts, base: Path) -> Composed:
    """Fill the empty folder ``base`` with the levels of ``folder`` above
    what is Erudi's in it, ``parts``. Each folder is known by its identity as
    by its name, so one renamed since ``parts`` was read is still what it is."""
    hidden, above = set(), {""}
    hidden_ids, above_ids = set(), set()
    for part in (*parts.own, *parts.links):
        place = Path(cow._abs(folder, part))
        above_ids.update(_identity(p) for p in place.parents)
        if part in parts.own:
            hidden_ids.add(_identity(place))
            hidden.add(part)
        while part := cow._parent(part):
            above.add(part)
    hidden_ids.discard(None)
    above_ids.discard(None)

    made = Composed()
    seen: set = set()
    stack = [""]
    while stack:
        level = stack.pop()
        here = _identity(cow._abs(folder, level))
        if here is not None and here in seen:  # a folder mounted at two places
            made.left_out.append(level)
            continue
        seen.add(here)
        made.levels.append(level)
        try:
            names = os.listdir(cow._abs(folder, level))
        except OSError:
            made.left_out.append(level)
            if level:
                os.rmdir(cow._abs(base, level))
                _closed(cow._abs(base, level))
            continue
        for name in names:
            rel = f"{level}/{name}" if level else name
            if rel in hidden or (not level and name.startswith(cow.RESERVED_PREFIX)):
                continue
            source, target = cow._abs(folder, rel), cow._abs(base, rel)
            try:
                st = os.lstat(source)
            except FileNotFoundError:
                continue  # deleted since it was listed
            except OSError:
                made.left_out.append(rel)
                continue
            kind = cow._kind(st.st_mode)
            if kind is None or cow._is_junction(st) or _of(st) in hidden_ids:
                continue
            if kind == "d" and (rel in above or _of(st) in above_ids):
                os.mkdir(target)
                stack.append(rel)
            elif kind == "d":
                _closed(target)
                if cow.online_only(st) or not _nameable(rel) or not _opens(source):
                    made.left_out.append(rel)
                else:
                    made.mounts.append((rel, Path(folder, *rel.split("/"))))
            elif kind == "l":
                try:
                    os.symlink(os.readlink(source), target)
                except OSError:
                    made.left_out.append(rel)
            elif cow.online_only(st):
                cow._stand_in(target)
                made.left_out.append(rel)
            elif not _copy(source, target):
                made.left_out.append(rel)
    made.levels.sort()
    made.left_out.sort()
    return made


def make_room(count: int) -> None:
    """Let the process open ``count`` more folders: a graphical macOS app
    starts with a limit of 256 open files. Raises ``TooManyFolders``."""
    if os.name == "nt":
        return  # no such limit
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        opened = len(os.listdir("/dev/fd"))
    except OSError:  # Listing them opens one: the limit is reached.
        opened = soft
    needed = opened + count + _FILES_KEPT
    if soft == resource.RLIM_INFINITY or needed <= soft:
        return
    asked = max(needed, _FILES_ASKED)
    if hard != resource.RLIM_INFINITY:
        asked = min(asked, hard)
    if asked < needed:
        raise TooManyFolders(f"{needed} open files needed, {hard} allowed")
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (asked, hard))
    except (OSError, ValueError) as exc:
        raise TooManyFolders(f"{needed} open files needed: {exc}") from exc
