"""A skill to install, read whole from a folder or a zip (#542).

What is installed is exactly what was read here: plain files by their path,
held in memory, so nothing on the way can change them. The source is not the
user's own work (a skill found on the web), so it is refused whole when a path
leaves its folder, when an entry is a link, when a name cannot exist on every
disk, or when it goes past the bounds, which hold on what is read, never on
what an archive says of itself. Nothing in it is run.

The files systems and tools leave behind are not part of a skill. Its root is
where its ``SKILL.md`` is, however deep a zip nests it.
"""

from __future__ import annotations

import hashlib
import os
import stat
import struct
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from src.skills.manifest import read_manifest
from src.skills.names import folded, is_device, made_from, mixes_alphabets, problem_of

MANIFEST = "SKILL.md"
MAX_FILES = 500
MAX_BYTES = 20 * 1024 * 1024
MAX_SKILL_BYTES = 256 * 1024
MAX_DEPTH = 8
MAX_PATH_CHARS = 200
# Past this ratio an archive is made to fill a disk; small ones may exceed it.
MAX_RATIO = 100
_RATIO_FROM = 1024 * 1024
# A zip's own list of its files: ``MAX_FILES`` long names and the junk beside.
_MAX_DIRECTORY_BYTES = 512 * 1024

_LEFT_BEHIND = frozenset(
    {"__macosx", ".ds_store", "thumbs.db", "desktop.ini", ".git", "__pycache__"}
)
_FORBIDDEN = frozenset('<>:"|?*\\')
_SCRIPTS = (".sh", ".bash", ".py", ".js", ".mjs", ".ts", ".rb", ".pl", ".ps1", ".bat", ".cmd")


class InvalidPackage(Exception):
    """``reason``: a code (``no_skill_md``, ``too_large``...), what the
    interface translates."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Package:
    """A skill's name, description and files (path -> bytes, ``SKILL.md`` in)."""

    name: str
    description: str
    files: dict
    described: bool = True

    def fingerprint(self) -> str:
        digest = hashlib.sha256(self.name.encode())
        for path in sorted(self.files):
            digest.update(f"\0{path}\0{len(self.files[path])}\0".encode())
            digest.update(self.files[path])
        return digest.hexdigest()


def left_behind(name: str) -> bool:
    """Whether a file or a folder of this name is a system's, never a skill's."""
    return name.casefold() in _LEFT_BEHIND or name.startswith("._")


def is_script(path: str) -> bool:
    return path.lower().endswith(_SCRIPTS)


def is_manifest(name: str) -> bool:
    return name.lower() == MANIFEST.lower()


def _checked_path(path: str) -> Optional[str]:
    """The path of an entry, whatever system wrote it; None for one to leave out."""
    parts = unicodedata.normalize("NFC", path.replace("\\", "/")).split("/")
    if any(left_behind(part) for part in parts):
        return None
    for part in parts:
        if (
            part in ("", ".", "..")
            or part[-1] in ". "
            or is_device(part)
            or any(c in _FORBIDDEN or unicodedata.category(c) in ("Cc", "Cf", "Cs") for c in part)
        ):
            raise InvalidPackage("path")
    if len(parts) > MAX_DEPTH or len(path) > MAX_PATH_CHARS:
        raise InvalidPackage("path")
    return "/".join(parts)


class _Reader:
    """The files read so far, and the bounds they are held to."""

    def __init__(self):
        self.files: dict = {}
        self._seen: set = set()
        self._size = 0

    def add(self, path: str, read) -> None:
        """``read(limit)``: the entry's bytes, ``limit`` at most."""
        checked = _checked_path(path)
        if checked is None:
            return
        if len(self.files) >= MAX_FILES:
            raise InvalidPackage("too_many_files")
        key = folded(checked)
        if key in self._seen:
            raise InvalidPackage("duplicate")
        self._seen.add(key)
        data = read(MAX_BYTES - self._size + 1)
        self._size += len(data)
        if self._size > MAX_BYTES:
            raise InvalidPackage("too_large")
        self.files[checked] = data

    def whole(self) -> dict:
        for path in self._seen:
            parts = path.split("/")
            if any("/".join(parts[:i]) in self._seen for i in range(1, len(parts))):
                raise InvalidPackage("duplicate")  # a file and a folder of one name
        return self.files


def _read_file(path: str, limit: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with open(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise InvalidPackage("link")
        return f.read(limit)


def _entries(folder: Path, inside: str = "", depth: int = 1) -> Iterator[tuple]:
    """``(path in the folder, path on the disk)`` of every file; a link or a
    special file is refused, never followed."""
    with os.scandir(folder) as it:
        for item in it:
            if left_behind(item.name):
                continue
            path = f"{inside}{item.name}"
            if item.is_symlink() or getattr(item, "is_junction", bool)():
                raise InvalidPackage("link")
            if item.is_dir(follow_symlinks=False):
                if depth >= MAX_DEPTH:
                    raise InvalidPackage("path")
                yield from _entries(item.path, f"{path}/", depth + 1)
            elif item.is_file(follow_symlinks=False):
                yield path, item.path
            else:
                raise InvalidPackage("link")


def _from_folder(folder: Path) -> dict:
    reader = _Reader()
    for path, place in _entries(folder):
        reader.add(path, lambda limit, place=place: _read_file(place, limit))
    return reader.whole()


def _check_directory(source: Path) -> None:
    """Refuse a zip whose list of files is longer than any skill's, before
    ``zipfile`` builds it."""
    with open(source, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - 65_557))
        tail = f.read()
    at = tail.rfind(b"PK\x05\x06")
    # A zip64 record before it would be read instead; no skill needs one.
    if at < 0 or len(tail) < at + 22 or tail[max(0, at - 20) :].startswith(b"PK\x06\x07"):
        raise InvalidPackage("damaged")
    (listed,) = struct.unpack("<I", tail[at + 12 : at + 16])
    if listed > _MAX_DIRECTORY_BYTES:
        raise InvalidPackage("too_many_files")


def _from_zip(source: Path) -> dict:
    size = source.stat().st_size
    if size > MAX_BYTES:
        raise InvalidPackage("too_large")
    _check_directory(source)
    allowed = max(_RATIO_FROM, size * MAX_RATIO)
    reader = _Reader()
    try:
        with zipfile.ZipFile(source) as archive:
            for entry in archive.infolist():
                kind = stat.S_IFMT(entry.external_attr >> 16)
                if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise InvalidPackage("link")
                if entry.is_dir():
                    _checked_path(entry.filename.rstrip("/"))
                    continue
                if entry.flag_bits & 1:
                    raise InvalidPackage("encrypted")
                if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise InvalidPackage("damaged")

                def read(limit, entry=entry):
                    nonlocal allowed
                    with archive.open(entry) as f:
                        data = f.read(min(limit, allowed + 1))
                    allowed -= len(data)
                    if allowed < 0:
                        raise InvalidPackage("compressed")
                    return data

                reader.add(entry.orig_filename, read)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, ValueError) as exc:
        raise InvalidPackage("damaged") from exc
    return reader.whole()


def _at_root(files: dict) -> dict:
    """The files from the folder of the ``SKILL.md`` on; what is beside it is
    not the skill's."""
    found = [path for path in files if is_manifest(path.rsplit("/", 1)[-1])]
    if not found:
        raise InvalidPackage("no_skill_md")
    shallowest = min(path.count("/") for path in found)
    roots = [path for path in found if path.count("/") == shallowest]
    if len(roots) > 1:
        raise InvalidPackage("several")
    root, manifest = roots[0].rpartition("/")[0], roots[0]
    prefix = f"{root}/" if root else ""
    return {
        MANIFEST if path == manifest else path[len(prefix) :]: data
        for path, data in files.items()
        if path.startswith(prefix)
    }


def checked(files: dict, fallback_name: str) -> Package:
    """The skill ``files`` hold, named by its ``SKILL.md``, else ``fallback_name``."""
    files = _at_root(files)
    text = files[MANIFEST]
    if len(text) > MAX_SKILL_BYTES:
        raise InvalidPackage("too_large")
    manifest = read_manifest(text.decode("utf-8", errors="replace"))
    name = made_from(manifest.name) or made_from(fallback_name)
    problem = "name" if mixes_alphabets(name) else problem_of(name)
    problem = problem or (None if manifest.description else "no_description")
    if problem:
        raise InvalidPackage(problem)
    return Package(name, manifest.description, files, manifest.described)


def read_path(source: Path) -> Package:
    """The skill at ``source``, a folder or a zip. Blocking; every failure is
    an ``InvalidPackage``."""
    source = Path(source)
    try:
        if source.is_dir():
            return checked(_from_folder(source), source.name)
        return checked(_from_zip(source), source.stem)
    except OSError as exc:
        raise InvalidPackage("unreadable") from exc
