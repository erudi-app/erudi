"""The files of a memory folder: list, read, add, replace, forget (#578).

One memory is one ``<id>.md`` file: its first line is the title, the rest the
detail. The user may write, edit, rename or delete these files with any
editor, while Erudi runs, so:

* an id never builds a path: it is looked for among the folder's entries
  (``_entry``), and only a regular, visible ``.md`` file is a memory (never a
  link, a pipe or a folder). A file the user adds is a memory under its name;
* a file is read as it comes: UTF-8 with or without a byte order mark, any
  line ending, UTF-16 with its mark, else Windows' own encoding. A
  listing reads the first ``HEAD_BYTES`` of a file, never the whole of it;
* a write is a draft beside the file, flushed, then renamed over it. An edit
  carries the ``revision`` it started from: a file saved meanwhile is
  ``ChangedMeanwhile`` and is left as it is;
* what is forgotten goes to the Trash.

Titles and details are the user's: nothing here logs them, and the ids
``new_id`` makes say nothing of them. Blocking: call it from a thread.
"""

from __future__ import annotations

import codecs
import hashlib
import os
import re
import secrets
import stat
import threading
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.core.logging import logger
from src.shell.cow import rename_noreplace
from src.utils import trash

SUFFIX = ".md"
# What a listing reads of a file: its title is in there.
HEAD_BYTES = 4096
# Past this a file is listed but not opened in the app.
MAX_FILE_BYTES = 256 * 1024
MAX_TITLE_CHARS = 200
MAX_DETAIL_BYTES = 128 * 1024
# No vowel (no word, no Windows device name), no capital, no look-alike.
_ALPHABET = "bcdfghjkmnpqrstvwxz23456789"
ID_PATTERN = re.compile(rf"[{_ALPHABET}]{{6}}")
_DRAFT_PREFIX = ".erudi-draft-"

# One writer at a time in this process, whichever folder it writes.
_lock = threading.Lock()


class UnknownMemory(Exception):
    """No memory of that id in the folder."""


class ChangedMeanwhile(Exception):
    """The file is not the version the edit started from."""


class NotEditable(Exception):
    """The file cannot be opened in the app: too large, not a text, or this
    account may not read it."""


class InvalidMemory(ValueError):
    """A title or a detail Erudi does not write."""


class NoTrash(Exception):
    """The disk's Trash would delete the file for good."""


@dataclass(frozen=True)
class Entry:
    id: str
    path: Path
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class Memory:
    id: str
    title: str
    detail: str
    revision: str
    mtime_ns: int


def new_id() -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(6))


def one_line(text: str) -> str:
    """``text`` on one line: control and format characters gone, every run of
    spaces one space."""
    kept = "".join(
        " " if c.isspace() or unicodedata.category(c) in ("Cc", "Zl", "Zp") else c
        for c in text
        if unicodedata.category(c) not in ("Cf", "Cs")
    )
    return " ".join(kept.split())


def _is_memory_name(name: str) -> bool:
    return (
        name.endswith(SUFFIX)
        and not name.startswith(".")
        and len(name) > len(SUFFIX)
        and not any(unicodedata.category(c) in ("Cc", "Cf", "Cs", "Zl", "Zp") for c in name)
    )


def _scan(folder: Path) -> list:
    found = []
    try:
        with os.scandir(folder) as it:
            for item in it:
                if not _is_memory_name(item.name):
                    continue
                try:
                    st = os.lstat(item.path)
                except OSError:
                    continue  # gone since it was listed
                if stat.S_ISREG(st.st_mode):
                    name = item.name[: -len(SUFFIX)]
                    found.append(Entry(name, Path(item.path), st.st_size, st.st_mtime_ns))
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError:
        # A folder this account cannot list holds no memory for a turn.
        logger.warning(f"Memory folder not read: {folder.name}", exc_info=True)
        return []
    found.sort(key=lambda e: (-e.mtime_ns, e.id))
    return found


def entries(folder: Path, search: str = "") -> list:
    """The folder's memories, the last changed first; ``search``: only those
    whose title or detail holds it, whatever the case and the accents. An
    absent folder holds none."""
    found = _scan(folder)
    wanted = _folded(search)
    if not wanted:
        return found
    return [e for e in found if wanted in _folded(_beginning(e, MAX_FILE_BYTES))]


def _folded(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).casefold()
    return " ".join("".join(c for c in plain if not unicodedata.combining(c)).split())


def find(folder: Path, memory_id: str) -> Optional[Entry]:
    """The memory named exactly ``memory_id`` (macOS may spell its accents
    otherwise than the caller), or None."""
    wanted = unicodedata.normalize("NFC", memory_id)
    for entry in _scan(folder):
        if unicodedata.normalize("NFC", entry.id) == wanted:
            return entry
    return None


def _entry(folder: Path, memory_id: str) -> Entry:
    entry = find(folder, memory_id)
    if entry is None:
        raise UnknownMemory(memory_id)
    return entry


def _bytes(path: Path, limit: int) -> bytes:
    """At most ``limit`` bytes of a file. ``OSError`` when it cannot be read,
    or became something else than a file since it was listed."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with open(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise OSError("not a file")
        return f.read(limit)


def _text(data: bytes, *, whole: bool) -> Optional[str]:
    """A file's text; None when it is none. ``whole`` False: ``data`` is only
    its beginning, which may end inside a character."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data[: len(data) // 2 * 2].decode("utf-16", errors="replace")
    elif b"\0" in data:
        return None
    else:
        try:
            text = codecs.getincrementaldecoder("utf-8-sig")().decode(data, final=whole)
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _beginning(entry: Entry, limit: int) -> str:
    """What a listing reads of a file: nothing of one that cannot be read."""
    try:
        return _text(_bytes(entry.path, limit), whole=entry.size <= limit) or ""
    except OSError:
        return ""


def _split(text: str) -> tuple:
    title, _, detail = text.lstrip("\n \t").partition("\n")
    return one_line(re.sub(r"^#+\s+", "", title)), detail.strip("\n").rstrip()


def title_of(entry: Entry) -> str:
    """The title of a listed memory; its file's name when it has none."""
    title, _detail = _split(_beginning(entry, HEAD_BYTES))
    return title[:MAX_TITLE_CHARS] or one_line(entry.id)


def _load(entry: Entry) -> Memory:
    if entry.size > MAX_FILE_BYTES:
        raise NotEditable(entry.id)
    try:
        data = _bytes(entry.path, MAX_FILE_BYTES)
    except OSError as exc:
        raise NotEditable(entry.id) from exc
    text = _text(data, whole=True)
    if text is None:
        raise NotEditable(entry.id)
    title, detail = _split(text)
    return Memory(entry.id, title or one_line(entry.id), detail, _revision(data), entry.mtime_ns)


def _revision(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def read(folder: Path, memory_id: str) -> Memory:
    return _load(_entry(folder, memory_id))


def checked(title: str, detail: str) -> tuple:
    """``(title, detail)`` as they are written; ``InvalidMemory`` says what is
    wrong, for the model or the user."""
    title = one_line(title)
    detail = detail.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    detail = detail.strip("\n").rstrip()
    if not title:
        raise InvalidMemory("the title is empty")
    if len(title) > MAX_TITLE_CHARS:
        raise InvalidMemory(f"the title is longer than {MAX_TITLE_CHARS} characters")
    if len(detail.encode("utf-8", errors="replace")) > MAX_DETAIL_BYTES:
        raise InvalidMemory(f"the detail is larger than {MAX_DETAIL_BYTES // 1024} KB")
    return title, detail


def _write(folder: Path, title: str, detail: str, put) -> None:
    """Write the text to a draft of ``folder``, then ``put`` the draft in place."""
    draft = folder / f"{_DRAFT_PREFIX}{uuid.uuid4().hex}"
    text = f"{title}\n{detail}\n" if detail else f"{title}\n"
    try:
        with open(draft, "wb") as f:
            f.write(text.encode("utf-8", errors="replace"))
            f.flush()
            os.fsync(f.fileno())
        put(draft)
    except BaseException:
        draft.unlink(missing_ok=True)
        raise


def add(folder: Path, title: str, detail: str, wanted: Optional[str] = None) -> str:
    """Write a new memory (the folder is made with the first one); its id:
    ``wanted`` (one of ``new_id``) unless a file has it by now."""
    title, detail = checked(title, detail)
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        while True:
            memory_id, wanted = wanted or new_id(), None
            target = folder / f"{memory_id}{SUFFIX}"
            try:
                _write(folder, title, detail, lambda d: rename_noreplace(str(d), str(target)))
            except FileExistsError:
                continue
            return memory_id


def replace(folder: Path, memory_id: str, title: str, detail: str, revision: str) -> Memory:
    """Write the user's edit of the version ``revision`` names."""
    with _lock:
        entry = _entry(folder, memory_id)
        if _load(entry).revision != revision:
            raise ChangedMeanwhile(memory_id)
        title, detail = checked(title, detail)
        _write(folder, title, detail, lambda draft: os.replace(draft, entry.path))
        return _load(_entry(folder, memory_id))


def forget(folder: Path, memory_id: str) -> str:
    """Send a memory to the Trash; its title."""
    with _lock:
        entry = _entry(folder, memory_id)
        title = title_of(entry)
        if not trash.keeps(folder, entry.size):
            raise NoTrash(memory_id)
        trash.send_to_trash(entry.path)
        return title


def forget_all(folder: Path) -> tuple:
    """Send every memory of the folder to the Trash; ``(sent, left)``: one
    that cannot go there stays."""
    sent = left = 0
    with _lock:
        for entry in _scan(folder):
            try:
                if not trash.keeps(folder, entry.size):
                    raise OSError("the Trash of this disk keeps nothing")
                trash.send_to_trash(entry.path)
                sent += 1
            except OSError:
                left += 1
                logger.warning("A memory could not go to the Trash", exc_info=True)
    return sent, left
