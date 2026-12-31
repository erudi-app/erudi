"""What is attached to a conversation, copied into its work folder (#890).

``<home>/conversations/<workdir_id>/attachments`` holds one copy of each file
and image the conversation's messages carry, whatever folder it works in. The
agent reads them there again at any time, read-only (``/erudi/attachments``,
``src.shell.readonly``), and a message names its copy: a file the user moves,
changes or deletes afterwards takes nothing away from the conversation.

* **Copied when the message is sent** (``AttachmentKeeper``), before its text
  is read, so what the model reads is the copy. A clone where the disk makes
  them (APFS), else a copy: never a hard link, which would follow the edits of
  the original and lend it the copy's rights. A clone is compared with its
  original (size, both ends) before it is taken for a copy. An image is
  written from the bytes the model is sent.
* **Bounded**: ``MAX_FILE_BYTES``, ``MAX_CONVERSATION_BYTES``, and
  ``MIN_FREE_BYTES`` left on the disk. Past one of them, or when the disk
  refuses, the message keeps the path of the original and the user is told
  why (``AttachmentKeeper.not_kept``).
* **Named** after the original (``stored_name``); another content under a name
  already taken gets a number (``report-2.pdf``), the same content is the copy
  already there.
* **Gone** with the conversation's work folder, or at the next message sent
  from the composer when no message names it any more (``tidy``). Not when a
  message is taken back, nor at any other turn: the composer may hold it with
  its copies, and these may be all that is left of the files.

Blocking (file system): call from a thread.
"""

from __future__ import annotations

import base64
import binascii
import errno
import itertools
import os
import shutil
import stat
import threading
import unicodedata
import uuid
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Sequence

from src.core.logging import logger
from src.domains.conversations.workdirs import ensure_workdir, workdir_path
from src.launcher.runtime_paths import home_dir
from src.shell import attributes, cow
from src.utils.delete_tree import unlock
from src.utils.image_files import IMAGE_EXTENSIONS, read_image_data_url, sniff_image_type

ATTACHMENTS_FOLDER = "attachments"

MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_CONVERSATION_BYTES = 1024 * 1024 * 1024
# What stays free: the database is usually on the same disk.
MIN_FREE_BYTES = 1024 * 1024 * 1024

MAX_NAME_CHARS = 100
MAX_NAME_BYTES = 200
_DRAFT_PREFIX = ".part-"
# How much of each end of a clone is compared with its original.
_END_BYTES = 64 * 1024
# What Windows refuses in a name, what a double-quoted word of the shell would
# read as something else, and what frames a document in a question.
_REPLACED = {**dict.fromkeys('\\/:*?"<>|$`', "_"), "[": "(", "]": ")"}
_DEVICES = frozenset(
    {"con", "prn", "aux", "nul"} | {f"{port}{n}" for port in ("com", "lpt") for n in range(1, 10)}
)
_IMAGE_SUFFIX = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
}
_PASTED_PREFIX = "paste-"

# Held to choose a name and to rename, hold or delete under it: never while a
# file is copied or compared, and never on the event loop.
_lock = threading.Lock()
# The sends in flight: a message not written yet names no copy, and ``tidy``
# must leave its own (``AttachmentKeeper._keys``).
_sending: set = set()


class _NotKept(Exception):
    """No copy is made; ``reason``, a key of ``attachment_utils.REASON_TEXT``."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def attachments_folder(workdir_id: str) -> Path:
    return workdir_path(workdir_id) / ATTACHMENTS_FOLDER


def stored_name(name: str) -> str:
    """``name`` as its copy is called: composed (NFC), without control or
    formatting characters, safe on the three systems and between double quotes
    in the shell, ``MAX_NAME_CHARS`` long at most, its extension kept."""
    text = unicodedata.normalize("NFC", name)
    text = "".join(
        "_" if unicodedata.category(c) in ("Cc", "Cs", "Zl", "Zp") else _REPLACED.get(c, c)
        for c in text
        if unicodedata.category(c) != "Cf"
    )
    text = text.lstrip(". ").rstrip(". ") or "file"
    if text.startswith("-"):  # an option, for a command
        text = "_" + text[1:]
    # Windows takes the superscript digits for digits there (COM1).
    if unicodedata.normalize("NFKC", text.split(".")[0]).rstrip().casefold() in _DEVICES:
        text = "_" + text
    return _cut(text)


def _cut(name: str, suffix: str = "") -> str:
    """``name`` with ``suffix`` before its extension, within the bounds."""
    stem, extension = os.path.splitext(name)
    if len(extension) > 20:
        stem, extension = name, ""
    end = suffix + extension
    while len(stem + end) > MAX_NAME_CHARS or len((stem + end).encode()) > MAX_NAME_BYTES:
        stem = stem[:-1]
    return stem + end


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(path))


class AttachmentKeeper:
    """The copies one turn makes. ``release`` once its messages are written,
    or never will be."""

    def __init__(self, workdir_id: str, *, ephemeral: bool):
        self.workdir_id = workdir_id
        self._ephemeral = ephemeral
        self.folder = attachments_folder(workdir_id)
        self._keys: set = set()
        # Where the images copied came from.
        self.copied_images: List[str] = []
        # ``(name, reason)`` of what could not be copied.
        self.not_kept: List[tuple] = []
        _sending.add(self)

    def files(self, paths: Sequence[Path]) -> List[Path]:
        """The copy of each file; the path itself when it is no file there is
        to copy (the reader says why) or could not be copied."""
        return [self._file(Path(path)) for path in paths]

    def images(self, images: Sequence[str], paths: Sequence[str]) -> List[str]:
        """The copy of each image, written from its data URL; ``paths``: where
        each came from (``""``: unknown), kept when no copy is made."""
        return [
            self._image(url, paths[i] if i < len(paths) else "") for i, url in enumerate(images)
        ]

    def stored_images(self, paths: Sequence[str]) -> List[str]:
        """The copy of each image named by its path alone; one that cannot be
        read keeps it (whoever reads it next says why)."""
        kept = []
        for path in paths:
            url = None
            if path and not self._own(Path(path)):
                url, _reason = read_image_data_url(path)
            kept.append(self._image(url, path) if url else path)
        return kept

    def release(self) -> None:
        """Without the lock: called on the event loop."""
        _sending.discard(self)

    # ------------------------------------------------------------ one of them

    def _file(self, path: Path) -> Path:
        if self._own(path):
            return path
        try:
            st = path.stat()
        except OSError:
            return path
        if not stat.S_ISREG(st.st_mode):
            return path
        kept = self._keep(
            path.name,
            st.st_size,
            same=lambda there: _same_content(path, there),
            write=lambda draft: _copy_file(path, draft),
        )
        return kept or path

    def _image(self, url: str, path: str) -> str:
        if path and self._own(Path(path)):
            return path
        data = _image_bytes(url)
        kind = sniff_image_type(data[:16])
        if kind is None:
            return path
        name = Path(path).name if path else "image"
        if name.startswith(_PASTED_PREFIX):
            name = "pasted-image"
        if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            name += _IMAGE_SUFFIX[kind]
        kept = self._keep(
            name,
            len(data),
            same=lambda there: there.read_bytes() == data,
            write=lambda draft: _write_synced(draft, data),
        )
        if kept is None:
            return path
        try:
            _sync_folders(self.folder)
        except OSError as exc:
            # The copy is there; the pasted image stays as well.
            logger.warning(f"A copied image is not known to be on the disk: {type(exc).__name__}")
            return str(kept)
        if path:
            self.copied_images.append(path)
        return str(kept)

    def _own(self, path: Path) -> bool:
        """Whether ``path`` is a copy of this conversation already (a message
        edited or sent again); held if so."""
        return _key(path.parent) == _key(self.folder) and self._hold(path)

    def _hold(self, path: Path) -> bool:
        """Keep ``tidy`` from ``path``; False when it is not there."""
        with _lock:
            if not path.is_file():
                return False
            self._keys.add(_key(path))
            return True

    def _keep(
        self, name: str, size: int, *, same: Callable, write: Callable[[Path], object]
    ) -> Optional[Path]:
        draft = self.folder / f"{_DRAFT_PREFIX}{uuid.uuid4().hex}"
        try:
            stored = stored_name(name)
            kept = self._already(stored, size, same)
            if kept is None:
                self._check_room(size)
                ensure_workdir(self.workdir_id, ephemeral=self._ephemeral)
                self.folder.mkdir(exist_ok=True)
                self._keys.add(_key(draft))
                write(draft)
                os.chmod(draft, 0o444)
                kept = self._name(draft, stored)
            return kept
        except _NotKept as exc:
            reason = exc.reason
            logger.info(f"Attachment not copied in the conversation's folder: {reason}")
        except OSError as exc:
            reason = "disk_full" if exc.errno in (errno.ENOSPC, errno.EDQUOT) else "not_saved"
            logger.warning(
                f"Attachment not copied in the conversation's folder: {type(exc).__name__}",
                exc_info=True,
            )
        _unlink(draft)
        self.not_kept.append((name, reason))
        return None

    def _names(self) -> dict:
        """The names in the folder, by what a disk that ignores case, or the
        composition of a letter, takes them for."""
        if not self.folder.is_dir():
            return {}
        return {unicodedata.normalize("NFC", n).casefold(): n for n in os.listdir(self.folder)}

    def _already(self, name: str, size: int, same: Callable) -> Optional[Path]:
        """The copy of this very content under ``name`` or one of its
        numbers, held; None when there is none."""
        taken = self._names()
        for candidate in _numbered(name):
            there = taken.get(candidate.casefold())
            if there is None:
                return None
            path = self.folder / there
            if there == candidate and path.stat().st_size == size and self._hold(path):
                if same(path):
                    return path

    def _name(self, draft: Path, name: str) -> Path:
        """``draft`` under ``name``, or the first of its numbers that is free."""
        with _lock:
            taken = self._names()
            target = self.folder / next(n for n in _numbered(name) if n.casefold() not in taken)
            os.replace(draft, target)
            self._keys.add(_key(target))
        return target

    def _check_room(self, size: int) -> None:
        if size > MAX_FILE_BYTES:
            raise _NotKept("too_large")
        used = sum(e.stat().st_size for e in _entries(self.folder))
        if used + size > MAX_CONVERSATION_BYTES:
            raise _NotKept("conversation_full")
        home = home_dir()
        while not home.exists():
            home = home.parent
        if shutil.disk_usage(home).free - size < MIN_FREE_BYTES:
            raise _NotKept("disk_full")


def _numbered(name: str) -> Iterator[str]:
    yield name
    for number in itertools.count(2):
        yield _cut(name, f"-{number}")


def _entries(folder: Path) -> list:
    if not folder.is_dir():
        return []
    with os.scandir(folder) as entries:
        return [entry for entry in entries if entry.is_file(follow_symlinks=False)]


def _image_bytes(url: str) -> bytes:
    header, _sep, payload = (url or "").partition(",")
    if not header.startswith("data:") or not header.endswith(";base64"):
        return b""
    try:
        return base64.b64decode(payload, validate=True)
    except binascii.Error:
        return b""


def _same_content(one: Path, other: Path) -> bool:
    with open(one, "rb") as a, open(other, "rb") as b:
        while True:
            left, right = a.read(1 << 20), b.read(1 << 20)
            if left != right:
                return False
            if not left:
                return True


def _copy_file(source: Path, target: Path) -> None:
    """A clone, which takes no room, else the bytes, ``MAX_FILE_BYTES`` at
    most (a file may grow meanwhile)."""
    real = os.path.realpath(source)
    if _cloned(real, str(target)):
        return
    try:
        reading = open(real, "rb")
    except OSError:
        raise _NotKept("no_access") from None
    with reading, open(target, "xb") as writing:
        left = MAX_FILE_BYTES
        while chunk := _read(reading):
            left -= len(chunk)
            if left < 0:
                raise _NotKept("too_large")
            writing.write(chunk)


def _read(reading) -> bytes:
    try:
        return reading.read(1 << 20)
    except OSError:  # its disk went, or a file only online that cannot come
        raise _NotKept("no_access") from None


def _cloned(real: str, target: str) -> bool:
    """Whether ``target`` is now a clone of ``real`` that reads the same. A
    clone carries the locks of its original, taken off here, and its access
    list, which could keep it from being deleted: such a file is copied. Its
    other flags say how its content is stored (compressed): they stay."""
    if cow.clonefile is None or attributes.may_have_access_list(real):
        return False
    try:
        cow.clonefile(real, target)
        unlock(target)
        if _same_ends(real, target):
            return True
        logger.warning("A clone did not read as its original; the bytes are copied")
    except OSError:
        pass  # another disk, or one that makes no clones: the bytes are copied
    _unlink(target)
    return False


def _same_ends(one: str, other: str) -> bool:
    """Whether two files have one size, one beginning and one end."""
    with open(one, "rb") as a, open(other, "rb") as b:
        size = os.fstat(a.fileno()).st_size
        if os.fstat(b.fileno()).st_size != size:
            return False
        for start in (0, max(0, size - _END_BYTES)):
            a.seek(start)
            b.seek(start)
            left = a.read(_END_BYTES)
            if left != b.read(_END_BYTES) or len(left) != min(size, _END_BYTES):
                return False
    return True


def _write_synced(target: Path, data: bytes) -> None:
    with open(target, "xb") as writing:
        writing.write(data)
        writing.flush()
        os.fsync(writing.fileno())


def _sync_folders(folder: Path) -> None:
    """The names down to ``folder``'s files, on the disk: the pasted image a
    copy stands for is deleted next. Windows syncs no folder."""
    if os.name == "nt":
        return
    for path in (folder.parent.parent, folder.parent, folder):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _unlink(path) -> bool:
    try:
        if os.name == "nt":  # a read-only file is not deleted there
            os.chmod(path, stat.S_IWRITE)
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.warning(f"A copied attachment could not be deleted: {type(exc).__name__}")
        return False


def tidy(workdir_id: str, named: Iterable[str]) -> int:
    """Delete the copies that no message names (``named``: every path the
    conversation's messages hold) and no send in flight holds; how many."""
    folder = attachments_folder(workdir_id)
    if not folder.is_dir():
        return 0
    wanted = {_key(path) for path in named if path}
    with _lock:
        held = set().union(*(tuple(keeper._keys) for keeper in tuple(_sending)))
        removed = sum(
            _unlink(entry.path)
            for entry in _entries(folder)
            if _key(entry.path) not in wanted | held
        )
    if removed:
        logger.info(f"Attachments no message names any more deleted: {removed}")
    return removed


def names_of(workdir_id: str, paths: Iterable[str]) -> List[str]:
    """The names of the copies among ``paths`` that are there, in order."""
    there = {_key(entry.path): entry.name for entry in _entries(attachments_folder(workdir_id))}
    return sorted({there[_key(path)] for path in paths if path and _key(path) in there})
