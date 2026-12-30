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
thread; ``reachable`` bounds the wait.
"""

from __future__ import annotations

import os
import stat
import sys
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from src.launcher.runtime_paths import ensure_runtime_paths_initialized, home_dir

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


def _user_home() -> Path:
    return Path.home()


def _erudi_folders() -> list[Path]:
    """The folders that hold Erudi's own data: never worked in."""
    paths = ensure_runtime_paths_initialized()
    folders = [paths.data_dir, paths.log_dir, home_dir(), *paths.electron_dirs]
    return [Path(os.path.realpath(f)) for f in folders]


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
    places = [_user_home()]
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
    erudi = _erudi_folders()
    if any(is_inside(path, folder) for folder in erudi):
        return REFUSED_ERUDI
    home = _user_home()
    if same_folder(path, home):
        return None
    whole, alone = _system_folders()
    if any(same_folder(path, folder) for folder in [*whole, *alone]):
        return REFUSED_SYSTEM
    if any(is_inside(folder, path) for folder in erudi):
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


def erudi_parts(folder: Path) -> frozenset:
    """Erudi's own folders inside ``folder`` (the user's home folder, chosen
    whole), relative to it: the agent never sees nor touches them."""
    parts = set()
    for own in _erudi_folders():
        for p in (own, *own.parents):
            if p != own and same_folder(p, folder):
                parts.add(own.relative_to(p).as_posix())
                break
    return frozenset(p for p in parts if not any(p != q and p.startswith(q + "/") for q in parts))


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


def reachable(path: Path, volume: Optional[str], timeout: float = REACH_TIMEOUT_S) -> bool:
    """``folder_state`` is ``ok`` within ``timeout`` seconds. A network
    folder whose server is gone can hold a system call for minutes: that
    thread is left behind (a daemon) and the folder counts as missing."""
    return missing_among([(path, volume)], timeout) == []


def missing_among(
    folders: Iterable[tuple[Path, Optional[str]]], timeout: float = REACH_TIMEOUT_S
) -> list[int]:
    """The indexes of the folders that are missing, all asked at once and
    waited for ``timeout`` seconds together."""
    import time

    items = list(folders)
    states: dict[int, str] = {}

    def ask(index: int, path: Path, volume: Optional[str]) -> None:
        states[index] = folder_state(path, volume)

    threads = [
        threading.Thread(target=ask, args=(i, Path(p), v), daemon=True)
        for i, (p, v) in enumerate(items)
    ]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return [i for i in range(len(items)) if states.get(i) != STATE_OK]


# --------------------------------------------------------------------------- display


def display(path: Path) -> dict:
    """How the interface names the folder: its name, and where it is, the
    user's home written ``~``."""
    path = Path(path)
    home = _user_home()
    if path == home:
        return {"name": path.name or str(path), "parent": str(path.parent)}
    parent = path.parent
    if parent == home or home in parent.parents:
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
