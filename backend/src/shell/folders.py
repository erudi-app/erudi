"""The folder of the computer a conversation works in (#541).

The user chooses it when the conversation is created, and it never changes.
The backend validates it itself (``check_folder``), whatever the interface
sent: the path is resolved first (links, case, Unicode, short names), so a
refused folder has no other spelling. Refused, each with its reason:

* the root of the computer's disk (``root``) and the system's folders
  (``system``);
* Erudi's data and log folders, the interface's own (Electron's) and the
  agent's home, what they hold (``erudi``), and the folders that hold them (``holds_erudi``), except the
  user's home folder: chosen whole, it is allowed, and Erudi's own folders in
  it are kept out of the agent's reach (``erudi_parts``).

A network folder or a removable volume is allowed, its root included.

**Its state is read, never stored** (``folder_state``): a folder that was
moved, deleted or whose volume is not mounted is ``missing``, and it is found
again as soon as it is back. The conversation keeps the PATH: another folder
put at the same path (a backup restored, a repository cloned again) is the
one the user now has under the name they chose, so the agent works there.
Two things are not that folder: a symbolic link that took its place, which
could lead anywhere, and the empty mount point a volume leaves behind
(``volume`` is the mount point recorded at creation).

Nothing here creates, changes or deletes the user's folder.

Blocking (file system, and a network folder may answer late): call it from a
thread; ``look``, ``reachable`` and ``missing_among`` bound the wait, and
leave at most one stuck thread per folder.
"""

from __future__ import annotations

import os
import stat
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from src.launcher.runtime_paths import ensure_runtime_paths_initialized, home_dir
from src.utils.delete_tree import plain_path

REFUSED_INVALID = "invalid"
REFUSED_NOT_FOUND = "not_found"
REFUSED_NOT_A_FOLDER = "not_a_folder"
REFUSED_UNREADABLE = "unreadable"
REFUSED_ROOT = "root"
REFUSED_SYSTEM = "system"
REFUSED_ERUDI = "erudi"
REFUSED_HOLDS_ERUDI = "holds_erudi"
# Every reason, held to the interface's sentences (tests/test_shell_folders.py).
REFUSALS = (
    REFUSED_INVALID,
    REFUSED_NOT_FOUND,
    REFUSED_NOT_A_FOLDER,
    REFUSED_UNREADABLE,
    REFUSED_ROOT,
    REFUSED_SYSTEM,
    REFUSED_ERUDI,
    REFUSED_HOLDS_ERUDI,
)

STATE_OK = "ok"
STATE_MISSING = "missing"

# How long a folder may take to answer before it counts as missing (a network
# folder whose server is gone).
REACH_TIMEOUT_S = 3.0


class FolderRefused(Exception):
    """The folder cannot be worked in; ``reason`` is one of ``REFUSALS``."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ChosenFolder:
    """A folder ``check_folder`` accepted: its one path, and the mount point
    of the volume that holds it."""

    path: Path
    volume: str


# --------------------------------------------------------------------------- paths


def canonical(path: Path | str) -> Path:
    """The one path of an existing file or folder: links resolved, and the
    case and the Unicode form the volume stores. Raises ``OSError``."""
    resolved = os.path.realpath(path, strict=True)
    if sys.platform == "darwin":
        import fcntl

        # realpath keeps the case and the accents as typed; the volume, which
        # takes any of them, gives back the stored ones (F_GETPATH). O_EVTONLY
        # opens for the name alone.
        fd = os.open(resolved, 0x8000)
        try:
            raw = fcntl.fcntl(fd, 50, bytes(1024))
        finally:
            os.close(fd)
        resolved = os.fsdecode(raw.split(b"\0", 1)[0]) or resolved
    elif os.name == "nt" and resolved.startswith("\\\\?\\"):
        plain = resolved[4:]
        resolved = "\\\\" + plain[4:] if plain.startswith("UNC\\") else plain
    return Path(resolved)


def _identity(path: Path) -> Optional[tuple]:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _spelling(path: Path) -> str:
    text = unicodedata.normalize("NFC", os.path.normpath(str(path)))
    return text if sys.platform.startswith("linux") else text.casefold()


def same_folder(a: Path, b: Path) -> bool:
    """Whether two paths name one folder, by identity when both exist."""
    if _spelling(a) == _spelling(b):
        return True
    ia, ib = _identity(a), _identity(b)
    return ia is not None and ia == ib


def _holds(folder: str, path: str) -> bool:
    """Whether ``path`` is ``folder`` or in it, both as ``_spelling`` writes them."""
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def names_inside(path: Path, folder: Path) -> bool:
    """``is_inside`` by the paths alone, whether or not they are there."""
    return _holds(_spelling(folder), _spelling(path))


def is_inside(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or anything in it."""
    return any(same_folder(p, folder) for p in (path, *path.parents))


def mount_point(path: Path) -> str:
    """The mount point (or the drive) of the volume that holds ``path``."""
    for p in (path, *path.parents):
        if os.path.ismount(p):
            return str(p)
    return path.anchor


# --------------------------------------------------------------------------- refused places


def _user_home() -> Optional[Path]:
    """The user's home folder; None where it cannot be determined, and then
    no folder is allowed for being it or in it."""
    try:
        return Path.home()
    except RuntimeError:
        return None


def _stored(path: Path) -> Path:
    """``canonical`` of what exists of ``path``, then the rest as written."""
    rest: list[str] = []
    while True:
        try:
            return canonical(path).joinpath(*reversed(rest))
        except OSError:
            if path.parent == path:
                return path.joinpath(*reversed(rest))
            rest.append(path.name)
            path = path.parent


def _erudi_written() -> list[Path]:
    """Where Erudi keeps its own data, as the app writes the paths."""
    paths = ensure_runtime_paths_initialized()
    return [paths.data_dir, paths.log_dir, home_dir(), *paths.electron_dirs]


def _is_link(path: Path) -> bool:
    return os.path.islink(path) or os.path.isjunction(path)


def _way(path: Path) -> tuple[list[Path], Path]:
    """The links met on the way of ``path``, one component at a time, each at
    its real place, and where the path ends, whether or not that is there."""
    ahead, links = list(reversed(path.parts[1:])), []
    here = Path(path.anchor)
    while ahead:
        name = ahead.pop()
        if name == "..":
            here = here.parent
            continue
        step = here / name
        try:
            target = os.readlink(step) if _is_link(step) else None
        except OSError:
            target = None
        if target is None or step in links:  # no link, or a loop
            here = step
            continue
        links.append(step)
        to = Path(plain_path(target))
        ahead += reversed(to.parts[1:] if to.is_absolute() else to.parts)
        here = Path(to.anchor) if to.is_absolute() else here
    return links, here


# Erudi's folders as they were resolved since the process started, by the
# paths they come from: what was hidden once stays hidden, whatever becomes
# of the links that led there.
_resolved: dict = {}


def _erudi_places() -> tuple[list[Path], list[Path]]:
    """``(folders, links)``: the folders that hold Erudi's own data, never
    worked in, as the volume names them (macOS may keep ``Logs/Erudi`` where
    the backend writes ``Logs/erudi``); and every link on the way to one,
    without which the app would no longer find it."""
    written = _erudi_written()
    known = _resolved.setdefault(tuple(written), {})
    links = {}
    for path in written:
        met, end = _way(path)
        known[_stored(end)] = None
        links.update((_stored(link.parent) / link.name, None) for link in met)
    return list(known), list(links)


def remember_erudi_folders() -> None:
    """At the start, before any command runs: see ``_resolved``."""
    _erudi_places()


@dataclass(frozen=True)
class ErudiParts:
    """What is Erudi's inside a chosen folder, relative to it: its ``own``
    folders, which the agent never sees nor touches, and the ``links`` that
    lead there, which it sees and never moves, deletes nor replaces."""

    own: frozenset = frozenset()
    links: frozenset = frozenset()

    def __bool__(self) -> bool:
        return bool(self.own or self.links)


def _system_folders() -> tuple[list[Path], list[Path]]:
    """``(whole, alone)``: the system's folders refused with all they hold,
    and the ones refused for themselves only (what they hold is the
    user's: ``/Volumes``, ``C:\\Users``)."""
    if os.name == "nt":
        import ctypes

        buffer = ctypes.create_unicode_buffer(260)
        ctypes.windll.kernel32.GetSystemWindowsDirectoryW(buffer, len(buffer))
        windows = Path(buffer.value or "C:\\Windows")
        drive = Path(windows.anchor)
        whole = [windows]
        whole += [drive / "Windows", drive / "Program Files", drive / "Program Files (x86)"]
        whole += [drive / "ProgramData", drive / "Recovery"]
        return whole, [drive / "Users"]
    if sys.platform == "darwin":
        whole = ["/System", "/Library", "/Applications", "/usr", "/bin", "/sbin", "/dev"]
        whole += ["/private/etc", "/private/var", "/cores", "/Network"]
        alone = ["/Users", "/Volumes", "/private", "/private/tmp", "/opt"]
    else:
        whole = ["/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/libx32", "/proc"]
        whole += ["/root", "/run", "/sbin", "/snap", "/sys", "/usr", "/var", "/lost+found"]
        alone = ["/home", "/media", "/mnt", "/opt", "/srv", "/tmp"]
    return [Path(p) for p in whole], [Path(p) for p in alone]


# Folders the system keeps at the root of a volume (Windows).
_VOLUME_SYSTEM_NAMES = {"$recycle.bin", "system volume information"}


def _users_places() -> list[Path]:
    """What is the user's although a system folder holds it: their home (at
    ``/var/home`` or ``/root`` on some Linux systems), the temporary folders,
    a volume the desktop mounts."""
    home = _user_home()
    places = [home] if home is not None else []
    if sys.platform == "darwin":
        places.append(Path("/private/var/folders"))
    elif os.name != "nt":
        places += [Path("/run/media"), Path("/var/tmp")]
    return places


def _is_disk_root(path: Path) -> bool:
    """The root of the computer's disk. The root of a removable volume or of
    a network share is a folder like another."""
    if path.parent != path:
        return False
    if os.name != "nt" or path.drive.startswith("\\\\"):
        return os.name != "nt"
    import ctypes

    removable, remote, optical = 2, 4, 5
    kind = ctypes.windll.kernel32.GetDriveTypeW(str(path))
    return kind not in (removable, remote, optical)


def _refusal(path: Path) -> Optional[str]:
    if _is_disk_root(path):
        return REFUSED_ROOT
    erudi, links = _erudi_places()
    if any(is_inside(path, folder) for folder in erudi):
        return REFUSED_ERUDI
    home = _user_home()
    if home is not None and same_folder(path, home):
        return None
    whole, alone = _system_folders()
    if any(same_folder(path, folder) for folder in [*whole, *alone]):
        return REFUSED_SYSTEM
    if any(is_inside(place, path) for place in [*erudi, *(link.parent for link in links)]):
        return REFUSED_HOLDS_ERUDI
    if os.name == "nt" and any(p.casefold() in _VOLUME_SYSTEM_NAMES for p in path.parts):
        return REFUSED_SYSTEM
    if any(is_inside(path, place) for place in _users_places()):
        return None
    if any(is_inside(path, folder) for folder in whole):
        return REFUSED_SYSTEM
    return None


def check_folder(raw: str) -> ChosenFolder:
    """The folder ``raw`` names, resolved and accepted, or ``FolderRefused``."""
    if not isinstance(raw, str) or not raw.strip() or "\0" in raw or not os.path.isabs(raw):
        raise FolderRefused(REFUSED_INVALID)
    try:
        path = canonical(raw)
        mode = os.stat(path).st_mode
    except PermissionError as exc:
        raise FolderRefused(REFUSED_UNREADABLE) from exc
    except (OSError, ValueError) as exc:
        raise FolderRefused(REFUSED_NOT_FOUND) from exc
    if not stat.S_ISDIR(mode):
        raise FolderRefused(REFUSED_NOT_A_FOLDER)
    reason = _refusal(path)
    if reason is not None:
        raise FolderRefused(reason)
    try:
        with os.scandir(path) as entries:
            next(entries, None)
    except OSError as exc:
        raise FolderRefused(REFUSED_UNREADABLE) from exc
    return ChosenFolder(path, mount_point(path))


def erudi_parts(folder: Path) -> ErudiParts:
    """What is Erudi's inside ``folder`` (the user's home folder, chosen whole)."""
    spelling, identity = _spelling(folder), _identity(folder)

    def inside(places: list) -> set:
        parts = set()
        for place in places:
            for p in place.parents:
                if _spelling(p) == spelling or (identity is not None and _identity(p) == identity):
                    parts.add(place.relative_to(p).as_posix())
                    break
        return parts

    def under(part: str, tops: set) -> bool:
        return any(part.startswith(top + "/") for top in tops)

    folders, links = map(inside, _erudi_places())
    return ErudiParts(
        frozenset(p for p in folders if not under(p, folders)),
        frozenset(p for p in links if not under(p, folders)),
    )


# --------------------------------------------------------------------------- state


def _present(path: Path, volume: Optional[str]) -> bool:
    if volume and not os.path.ismount(volume):
        return False
    try:
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode) or os.path.isjunction(path):
            return False
        # A link that took the place of the folder, or of one above it, could
        # lead anywhere: only the path the user chose counts.
        return same_folder(Path(os.path.realpath(path)), path) and _spelling(
            Path(os.path.realpath(path))
        ) == _spelling(path)
    except OSError:
        return False


def folder_state(path: Path, volume: Optional[str]) -> str:
    """Whether the conversation's folder is there now (see the module)."""
    return (
        STATE_OK
        if _present(Path(path), volume) and _refusal(Path(path)) is None
        else (STATE_MISSING)
    )


class _Question:
    """What a folder answers, asked in a thread of its own (a daemon): None
    when it is missing, else what is Erudi's in it (``erudi_parts``)."""

    # The one question under way per folder: whoever asks meanwhile waits for
    # its answer, so a folder that never answers holds one thread, and is
    # waited for once: the wait counts from the question.
    _asked: dict = {}
    _lock = threading.Lock()

    def __init__(self):
        self.parts: Optional[ErudiParts] = None
        self.done = threading.Event()
        self.asked_at = time.monotonic()

    @classmethod
    def of(cls, path: Path, volume: Optional[str]) -> "_Question":
        key = (str(path), volume)
        with cls._lock:
            question = cls._asked.get(key)
            if question is None:
                question = cls._asked[key] = cls()
                threading.Thread(target=question._ask, args=key, daemon=True).start()
        return question

    def _ask(self, path: str, volume: Optional[str]) -> None:
        try:
            if folder_state(Path(path), volume) == STATE_OK:
                self.parts = erudi_parts(Path(path))
        finally:
            with self._lock:
                del self._asked[(path, volume)]
            self.done.set()

    def answer(self, timeout: float) -> Optional[ErudiParts]:
        left = self.asked_at + timeout - time.monotonic()
        return self.parts if self.done.wait(max(0.0, left)) else None


def look(
    path: Path, volume: Optional[str], timeout: Optional[float] = None
) -> Optional[ErudiParts]:
    """The folder, if ``folder_state`` is ``ok`` within ``timeout`` seconds
    (``REACH_TIMEOUT_S``):
    what is Erudi's in it (``erudi_parts``); else None. A network folder
    whose server is gone can hold a system call for minutes: it counts as
    missing."""
    return _Question.of(path, volume).answer(REACH_TIMEOUT_S if timeout is None else timeout)


def reachable(path: Path, volume: Optional[str], timeout: Optional[float] = None) -> bool:
    """Whether ``look`` finds the folder."""
    return look(path, volume, timeout) is not None


def missing_among(
    folders: Iterable[tuple[Path, Optional[str]]], timeout: Optional[float] = None
) -> list[int]:
    """The indexes of the folders that are missing, all asked at once and
    waited for ``timeout`` seconds together."""
    questions = [_Question.of(path, volume) for path, volume in folders]
    limit = REACH_TIMEOUT_S if timeout is None else timeout
    answers = [question.answer(limit) for question in questions]
    return [i for i, parts in enumerate(answers) if parts is None]


# --------------------------------------------------------------------------- display


def display(path: Path) -> dict:
    """How the interface names the folder: its name, and where it is, the
    user's home written ``~``."""
    path = Path(path)
    home = _user_home()
    if path == home:
        return {"name": path.name or str(path), "parent": str(path.parent)}
    parent = path.parent
    if home is not None and (parent == home or home in parent.parents):
        rel = parent.relative_to(home)
        shown = "~" if str(rel) == "." else "~" + os.sep + str(rel)
    else:
        shown = "" if parent == path else str(parent)
    return {"name": path.name or str(path), "parent": shown}


# --------------------------------------------------------------------------- one at a time


class FolderTurn:
    """One command at a time in a folder of the user's, whatever the
    conversation: two that work in the same folder, or in one that holds the
    other, take their turn from the measure to the apply. ``async with``; a
    cancelled wait takes nothing. Every turn runs on the backend's one event
    loop."""

    _held: list = []
    _waiters: list = []

    def __init__(self, folder: Path):
        self._key = _spelling(Path(folder))
        self._after = None

    def _free(self) -> bool:
        return not any(_holds(k, self._key) or _holds(self._key, k) for k in self._held)

    async def __aenter__(self) -> "FolderTurn":
        import asyncio

        while not self._free():
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await waiter
            finally:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
        self._held.append(self._key)
        return self

    def release_after(self, task) -> None:
        """Keep the folder until ``task`` ends: a stopped command that acts
        on the folder itself goes on until it returns."""
        self._after = task

    def _release(self) -> None:
        self._held.remove(self._key)
        for waiter in list(self._waiters):
            if not waiter.done():
                waiter.set_result(None)

    async def __aexit__(self, *_exc) -> None:
        if self._after is not None and not self._after.done():
            self._after.add_done_callback(lambda _task: self._release())
        else:
            self._release()
