"""What is attached to a conversation, copied into its work folder (#890).

``<home>/conversations/<workdir_id>/attachments`` holds one copy of each file
and image the conversation's messages carry, whatever folder it works in. The
agent reads them there again at any time, read-only (``/erudi/attachments``,
``src.shell.readonly``), and a message names its copy: a file the user moves,
changes or deletes afterwards takes nothing away from the conversation.

* **Copied when the message is sent** (``AttachmentKeeper``), before its text
  is read, so what the model reads is the copy. A clone where the disk makes
  them (APFS), else a copy: never a hard link, which would follow the edits of
  the original and lend it the copy's rights. An image is written from the
  bytes the model is sent.
* **Bounded**: ``MAX_FILE_BYTES``, ``MAX_CONVERSATION_BYTES``, and
  ``MIN_FREE_BYTES`` left on the disk. Past one of them, or when the disk
  refuses, the message keeps the path of the original and the user is told
  (``AttachmentKeeper.not_kept``).
* **Named** after the original (``stored_name``); another content under a name
  already taken gets a number (``report-2.pdf``), the same content is the copy
  already there.
* **Gone** with the conversation's work folder, or when a turn starts and no
  message names it any more (``tidy``). Not when a message is taken back: the
  composer gets it with its copies and may send it again.

Blocking (file system): call from a thread.
"""

from __future__ import annotations

import base64
import binascii
import os
import shutil
import stat
import threading
import unicodedata
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

from src.core.logging import logger
from src.domains.conversations.workdirs import ensure_workdir, workdir_path
from src.launcher.runtime_paths import home_dir
from src.shell import attributes, cow
from src.utils.image_files import IMAGE_EXTENSIONS, read_image_data_url, sniff_image_type

ATTACHMENTS_FOLDER = "attachments"

MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_CONVERSATION_BYTES = 1024 * 1024 * 1024
# What stays free: the database is usually on the same disk.
MIN_FREE_BYTES = 1024 * 1024 * 1024

MAX_NAME_CHARS = 100
MAX_NAME_BYTES = 200
_DRAFT_PREFIX = ".part-"
# What Windows refuses in a name, and what a double-quoted word of the shell
# would read as something else.
_REPLACED = frozenset('\\/:*?"<>|$`')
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

# One writer at a time, and the copies of the sends in flight: a message not
# written yet names no copy, and ``tidy`` must leave its own.
_lock = threading.Lock()
_held: Counter = Counter()


class _TooLarge(Exception):
    """A bound of the module is reached."""


def attachments_folder(workdir_id: str) -> Path:
    return workdir_path(workdir_id) / ATTACHMENTS_FOLDER


def stored_name(name: str) -> str:
    """``name`` as its copy is called: composed (NFC), without control or
    formatting characters, safe on the three systems and between double quotes
    in the shell, ``MAX_NAME_CHARS`` long at most, its extension kept."""
    text = unicodedata.normalize("NFC", name)
    text = "".join(
        "_" if c in _REPLACED or unicodedata.category(c) in ("Cc", "Cs") else c
        for c in text
        if unicodedata.category(c) != "Cf"
    )
    text = text.lstrip(". ").rstrip(". ") or "file"
    if text.startswith("-"):  # an option, for a command
        text = "_" + text[1:]
    if text.split(".")[0].rstrip().casefold() in _DEVICES:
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
        self._keys: List[str] = []
        # Where the images copied came from.
        self.copied_images: List[str] = []
        # The names of what could not be copied.
        self.not_kept: List[str] = []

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
        with _lock:
            _held.subtract(self._keys)
            for key in self._keys:
                if _held[key] <= 0:
                    del _held[key]
            self._keys = []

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
            write=lambda draft: draft.write_bytes(data),
        )
        if kept is None:
            return path
        if path:
            self.copied_images.append(path)
        return str(kept)

    def _own(self, path: Path) -> bool:
        """Whether ``path`` is a copy of this conversation already (a message
        edited or sent again); held if so."""
        with _lock:
            if _key(path.parent) != _key(self.folder) or not path.is_file():
                return False
            self._hold(path)
            return True

    def _hold(self, path: Path) -> None:
        self._keys.append(_key(path))
        _held[_key(path)] += 1

    def _keep(
        self, name: str, size: int, *, same: Callable, write: Callable[[Path], object]
    ) -> Optional[Path]:
        with _lock:
            draft = self.folder / f"{_DRAFT_PREFIX}{uuid.uuid4().hex}"
            try:
                target, there = self._place(stored_name(name), size, same)
                if not there:
                    self._check_room(size)
                    ensure_workdir(self.workdir_id, ephemeral=self._ephemeral)
                    self.folder.mkdir(exist_ok=True)
                    write(draft)
                    os.chmod(draft, 0o444)
                    os.replace(draft, target)
            except _TooLarge as exc:
                logger.info(f"Attachment not copied in the conversation's folder: {exc}")
            except OSError as exc:
                logger.warning(
                    f"Attachment not copied in the conversation's folder: {type(exc).__name__}",
                    exc_info=True,
                )
                _unlink(draft)
            else:
                self._hold(target)
                return target
        self.not_kept.append(name)
        return None

    def _place(self, name: str, size: int, same: Callable) -> tuple:
        """``(path, whether the same content is there)`` for ``name``: the
        first number whose name is free, or holds this very content."""
        taken = {}
        if self.folder.is_dir():
            taken = {unicodedata.normalize("NFC", n).casefold(): n for n in os.listdir(self.folder)}
        number = 1
        while True:
            candidate = name if number == 1 else _cut(name, f"-{number}")
            there = taken.get(candidate.casefold())
            if there is None:
                return self.folder / candidate, False
            path = self.folder / there
            if there == candidate and path.stat().st_size == size and same(path):
                return path, True
            number += 1

    def _check_room(self, size: int) -> None:
        if size > MAX_FILE_BYTES:
            raise _TooLarge(f"{size} bytes, over the bound of a file")
        used = sum(e.stat().st_size for e in _entries(self.folder))
        if used + size > MAX_CONVERSATION_BYTES:
            raise _TooLarge(f"{used + size} bytes, over the bound of a conversation")
        home = home_dir()
        while not home.exists():
            home = home.parent
        if shutil.disk_usage(home).free - size < MIN_FREE_BYTES:
            raise _TooLarge("the disk is nearly full")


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
    most (a file may grow meanwhile). A clone carries the access list and the
    lock of its original, which could keep it from being deleted."""
    real = os.path.realpath(source)
    if cow.clonefile is not None and not attributes.may_have_access_list(real):
        try:
            cow.clonefile(real, str(target))
        except OSError:
            pass  # another disk, or one that makes no clones: the bytes are copied
        else:
            os.chflags(target, 0)
            return
    with open(real, "rb") as reading, open(target, "xb") as writing:
        left = MAX_FILE_BYTES
        while chunk := reading.read(1 << 20):
            left -= len(chunk)
            if left < 0:
                raise OSError("the file grew past the bound while it was copied")
            writing.write(chunk)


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
        removed = sum(
            _unlink(entry.path)
            for entry in _entries(folder)
            if _key(entry.path) not in wanted and not _held[_key(entry.path)]
        )
    if removed:
        logger.info(f"Attachments no message names any more deleted: {removed}")
    return removed


def listing(workdir_id: str) -> List[str]:
    """The names of the copies, in order."""
    names = [entry.name for entry in _entries(attachments_folder(workdir_id))]
    return sorted(name for name in names if not name.startswith(_DRAFT_PREFIX))
