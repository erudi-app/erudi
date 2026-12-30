"""The files of a memory folder: list, read, add, replace, forget (#578).

One memory is one ``<id>.md`` file: its first line is the title, the rest the
detail. The user may write, edit, rename or delete these files with any
editor, while Erudi runs, so:

* an id never builds a path: it is looked for among the folder's entries
  (``find``), and only a regular, visible ``.md`` file is a memory (never a
  link, a pipe or a folder). A file the user adds is a memory under its name;
* a listing reads the first ``HEAD_BYTES`` of a file, never the whole of it;
* an edit changes what the user changed and nothing else: the byte order
  mark, the ``#`` and the blank lines around the title, the line endings, the
  file's mode and an unchanged title stay as they are (``_Parts``). A file
  that could not be written back exactly (not UTF-8, two kinds of line
  endings, larger than ``MAX_FILE_BYTES``) is read, never written;
* a write is a draft beside the file, flushed, then renamed over it. An edit
  carries the ``revision`` it started from: a file saved meanwhile is
  ``ChangedMeanwhile`` and is left as it is;
* what is forgotten goes to the Trash.

Titles, details and the names of the user's own files are theirs: nothing
here logs them. Blocking: call it from a thread.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
import threading
import unicodedata
import uuid
from dataclasses import dataclass, replace as with_changes
from pathlib import Path
from typing import Optional

from src.core.logging import logger
from src.shell.cow import rename_noreplace
from src.utils import trash

SUFFIX = ".md"
# What a listing reads of a file: its title is in there.
HEAD_BYTES = 4096
# Past this a file is listed, not opened nor written by the app.
MAX_FILE_BYTES = 256 * 1024
MAX_TITLE_CHARS = 200
# No vowel (no word, no Windows device name), no capital, no look-alike.
_ALPHABET = "bcdfghjkmnpqrstvwxz23456789"
ID_PATTERN = re.compile(rf"[{_ALPHABET}]{{6}}")
_DRAFT_PREFIX = ".erudi-draft-"
# The joiners some scripts and emoji are written with: the only format
# characters that show.
_JOINERS = "\u200c\u200d"

# One writer at a time in this process, whichever folder it writes.
_lock = threading.Lock()
# The folders already said unreadable, once each.
_unread: set = set()


class UnknownMemory(Exception):
    """No memory of that id in the folder."""


class ChangedMeanwhile(Exception):
    """The file is not the version the edit started from."""


class NotEditable(Exception):
    """The app could not write the file back as it is: it only reads it."""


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
    editable: bool = True


def new_id() -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(6))


def loggable_id(memory_id: str) -> str:
    """An id for a log line: the name the user gave a file is theirs."""
    return memory_id if ID_PATTERN.fullmatch(memory_id) else "(a file of the user's)"


# ------------------------------------------------------------ text


def one_line(text: str) -> str:
    """``text`` on one line: control characters gone, every run of spaces one."""
    return " ".join(
        "".join(" " if unicodedata.category(c) in ("Cc", "Zl", "Zp") else c for c in text).split()
    )


def visible(text: str) -> str:
    """``text`` without what does not show: control characters (a new line
    and a tab aside), bidi and other format characters, the variation
    selectors that carry hidden text. What the agent writes goes through it,
    so a card shows all of what is kept."""
    return "".join(
        c
        for c in text
        if c in "\n\t"
        or c in _JOINERS
        or not (unicodedata.category(c) in ("Cc", "Cf", "Cs") or "\U000e0100" <= c <= "\U000e01ef")
    )


@dataclass(frozen=True)
class _Parts:
    """A file cut so that it can be written back exactly: what is ``before``
    the title (a mark, blank lines, a ``#``), the title's own line, what is
    ``between`` it and the detail, the detail, and the end."""

    before: str
    title: str
    between: str
    detail: str
    after: str
    newline: str = "\n"

    def text(self) -> str:
        whole = f"{self.before}{self.title}{self.between}{self.detail}{self.after}"
        return whole.replace("\n", self.newline)


_HEAD = re.compile(r"(\ufeff?\s*(?:#+[ \t]+)?)([^\n]*)(\n*)")


def _parts(text: str) -> _Parts:
    newline = "\r\n" if "\r\n" in text else "\n"
    text = text.replace("\r\n", "\n")
    head = _HEAD.match(text)
    rest = text[head.end() :]
    detail = rest.rstrip("\n")
    return _Parts(*head.groups(), detail, rest[len(detail) :], newline)


def _shown(data: bytes) -> str:
    """A file's text to show, whatever its bytes; nothing of one that is no text."""
    if b"\0" in data:
        return ""
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def _exact(data: bytes) -> Optional[_Parts]:
    """The parts of a file the app can write back as it is, or None."""
    if b"\0" in data:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    parts = _parts(text)
    same = parts.text() == text and "\r" not in parts.text().replace("\r\n", "")
    return parts if same else None


# ------------------------------------------------------------ reading


def _is_memory_name(name: str) -> bool:
    return (
        name.lower().endswith(SUFFIX)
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
        # A folder this account cannot list holds no memory for a turn; every
        # question would say so again.
        if folder not in _unread:
            _unread.add(folder)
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


def _beginning(entry: Entry, limit: int) -> str:
    """What a listing reads of a file: nothing of one that cannot be read."""
    try:
        return _shown(_bytes(entry.path, limit))
    except OSError:
        return ""


def title_of(entry: Entry) -> str:
    """The title of a listed memory; its file's name when it has none."""
    title = one_line(_parts(_beginning(entry, HEAD_BYTES)).title)
    return title[:MAX_TITLE_CHARS] or one_line(entry.id)


def _load(entry: Entry) -> tuple:
    """``(memory, parts)``; ``parts`` None: the file is only read."""
    data = None
    if entry.size <= MAX_FILE_BYTES:
        try:
            data = _bytes(entry.path, MAX_FILE_BYTES)
        except OSError:
            pass  # this account may not read it: shown by its name alone
    if data is None:
        revision = f"{entry.size}-{entry.mtime_ns}"
        return Memory(entry.id, title_of(entry), "", revision, entry.mtime_ns, False), None
    exact = _exact(data)
    parts = exact or _parts(_shown(data))
    memory = Memory(
        entry.id,
        one_line(parts.title) or one_line(entry.id),
        parts.detail,
        hashlib.sha256(data).hexdigest()[:32],
        entry.mtime_ns,
        exact is not None,
    )
    return memory, exact


def read(folder: Path, memory_id: str) -> Memory:
    return _load(_entry(folder, memory_id))[0]


# ------------------------------------------------------------ writing


def checked_title(title: str) -> str:
    """A title as it is written; ``InvalidMemory`` says what is wrong, for the
    model or the user."""
    title = one_line(title)
    if not title:
        raise InvalidMemory("the title is empty")
    if len(title) > MAX_TITLE_CHARS:
        raise InvalidMemory(f"the title is longer than {MAX_TITLE_CHARS} characters")
    return title


def _write(folder: Path, parts: _Parts, put, mode: Optional[int] = None) -> None:
    """Write the text to a draft of ``folder``, then ``put`` the draft in place."""
    data = parts.text().encode("utf-8", errors="replace")
    if len(data) > MAX_FILE_BYTES:
        raise InvalidMemory(f"the detail is larger than {MAX_FILE_BYTES // 1024} KB")
    draft = folder / f"{_DRAFT_PREFIX}{uuid.uuid4().hex}"
    try:
        with open(draft, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if mode is not None:
            os.chmod(draft, mode)
        put(draft)
    except BaseException:
        draft.unlink(missing_ok=True)
        raise


def add(folder: Path, title: str, detail: str, wanted: Optional[str] = None) -> str:
    """Write a new memory (the folder is made with the first one); its id:
    ``wanted`` (one of ``new_id``) unless a file has it by now."""
    detail = detail.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    parts = _Parts("", checked_title(title), "\n" if detail else "", detail, "\n")
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        while True:
            memory_id, wanted = wanted or new_id(), None
            target = folder / f"{memory_id}{SUFFIX}"
            try:
                _write(folder, parts, lambda d: rename_noreplace(str(d), str(target)))
            except FileExistsError:
                continue
            return memory_id


def replace(folder: Path, memory_id: str, title: str, detail: str, revision: str) -> Memory:
    """Write the user's edit of the version ``revision`` names: what they
    changed, the rest of the file as it is."""
    with _lock:
        entry = _entry(folder, memory_id)
        seen, parts = _load(entry)
        if seen.revision != revision:
            raise ChangedMeanwhile(memory_id)
        if parts is None:
            raise NotEditable(memory_id)
        if title != seen.title:
            parts = with_changes(parts, title=checked_title(title))
        if detail != seen.detail:
            detail = detail.replace("\r\n", "\n").replace("\0", "")
            between = parts.between or ("\n" if detail else "")
            parts = with_changes(parts, detail=detail, between=between)
        mode = stat.S_IMODE(entry.path.stat().st_mode)
        _write(folder, parts, lambda draft: os.replace(draft, entry.path), mode)
        return _load(_entry(folder, memory_id))[0]


def _to_trash(folder: Path, entry: Entry) -> None:
    if not trash.keeps(folder, entry.size):
        raise NoTrash(entry.id)
    trash.send_to_trash(entry.path)


def forget(folder: Path, memory_id: str, revision: Optional[str] = None) -> None:
    """Send a memory to the Trash; ``revision``: only that version of it."""
    with _lock:
        entry = _entry(folder, memory_id)
        if revision is not None and _load(entry)[0].revision != revision:
            raise ChangedMeanwhile(memory_id)
        _to_trash(folder, entry)


def forget_all(folder: Path) -> tuple:
    """Send every memory of the folder to the Trash; ``(sent, left)``: one
    that cannot go there stays."""
    sent = left = 0
    with _lock:
        for entry in _scan(folder):
            try:
                _to_trash(folder, entry)
                sent += 1
            except (OSError, NoTrash) as exc:
                left += 1
                logger.warning(f"A memory could not go to the Trash: {type(exc).__name__}")
    return sent, left
