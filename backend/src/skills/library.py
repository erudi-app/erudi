"""The skills folder: what it holds, installing and removing (#542).

A skill is a folder of ``<home>/skills`` with a ``SKILL.md``; the folder's name
is the skill's. The user may add, edit or delete these folders with any tool
while Erudi runs, so each reading starts from the disk, and a folder that is
no skill is listed with its ``problem`` instead of failing anything. A name
never builds a path: it is looked for among the folder's entries.

The built-in skill is read from the app itself, never copied here: updating
the app updates it, and nothing of the user's is ever merged or overwritten. A
skill of the same name in the folder takes its place.

What is not in the files is in the database (``State``: whether it is switched
on, where it came from); a skill without a state was added by hand, and is on.

Blocking: call it from a thread.
"""

from __future__ import annotations

import os
import stat
import tempfile
import threading
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from src.core import config
from src.core.logging import logger
from src.launcher.runtime_paths import home_dir
from src.skills.manifest import Manifest, read_manifest
from src.skills.names import folded, problem_of
from src.skills.package import (
    MANIFEST,
    MAX_FILES,
    MAX_SKILL_BYTES,
    Package,
    _read_file,
    is_manifest,
    is_script,
    left_behind,
    InvalidPackage,
)
from src.utils import trash
from src.utils.delete_tree import delete_tree, long_path

SKILLS_FOLDER = "skills"
BUNDLED = config.ROOT_DIR / "src" / "skills" / "bundled"

# Where a skill came from.
BUILT_IN = "built_in"
IMPORTED = "imported"
CONVERSATION = "conversation"
ADDED = "added"

# Past this many folders the others are not read, nor one more installed: someone else's folder, not a list of skills.
MAX_SKILLS = 200
_DRAFT_PREFIX = ".erudi-draft-"
# Where the skill being replaced waits; unlike a draft, never deleted.
_ASIDE_PREFIX = ".erudi-old-"

# One writer at a time in this process.
_lock = threading.Lock()


class UnknownSkill(Exception):
    """No skill of that name in the folder."""


class AlreadyInstalled(Exception):
    """There is a skill of that ``name``: one of the folder (``ADDED``), or the
    built-in one (``origin``)."""

    def __init__(self, name: str, origin: str):
        super().__init__(name)
        self.name = name
        self.origin = origin


class NoTrash(Exception):
    """The disk's Trash would delete the folder for good."""


@dataclass(frozen=True)
class State:
    enabled: bool = True
    origin: str = ADDED


@dataclass(frozen=True)
class Skill:
    """``file``: its ``SKILL.md`` as the disk spells it. ``problem``: why it
    is no skill the agent can use, or None. ``size``: of that file, in bytes."""

    name: str
    folder: Path
    description: str = ""
    origin: str = ADDED
    enabled: bool = True
    problem: Optional[str] = None
    file: str = MANIFEST
    size: int = 0

    @property
    def usable(self) -> bool:
        return self.enabled and self.problem is None


def skills_folder() -> Path:
    return home_dir() / SKILLS_FOLDER


def _manifest_of(folder: Path) -> tuple:
    """``(file name, size, manifest)``; ``InvalidPackage`` says what is wrong."""
    try:
        name = next((n for n in sorted(os.listdir(folder)) if is_manifest(n)), None)
        if name is None:
            raise InvalidPackage("no_skill_md")
        data = _read_file(str(folder / name), MAX_SKILL_BYTES + 1)
    except OSError as exc:
        raise InvalidPackage("unreadable") from exc
    if len(data) > MAX_SKILL_BYTES:
        raise InvalidPackage("too_large")
    return name, len(data), read_manifest(data.decode("utf-8", errors="replace"))


def _skill(name: str, folder: Path, state: State) -> Skill:
    try:
        problem = problem_of(name)
        if problem:
            raise InvalidPackage(problem)
        file, size, manifest = _manifest_of(folder)
        if not manifest.description:
            raise InvalidPackage("no_description")
    except InvalidPackage as exc:
        return Skill(name, folder, "", state.origin, state.enabled, exc.reason)
    return Skill(
        name, folder, manifest.description, state.origin, state.enabled, file=file, size=size
    )


def _folders(folder: Path) -> list:
    """``(name, path, whether it is a link)`` of the folders in the skills folder."""
    found = []
    try:
        with os.scandir(folder) as it:
            for item in it:
                if item.name.startswith(".") or not item.is_dir():
                    continue
                linked = item.is_symlink() or getattr(item, "is_junction", bool)()
                found.append((unicodedata.normalize("NFC", item.name), Path(item.path), linked))
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as exc:
        logger.warning(f"Skills folder not read: {type(exc).__name__}")
        return []
    found.sort(key=lambda entry: (folded(entry[0]), entry[0]))
    return found


def _read(name: str, place: Path, linked: bool, state: State) -> Skill:
    """A skill of the user's."""
    if state.origin == BUILT_IN:  # the one it takes the place of
        state = State(state.enabled)
    if linked:
        return Skill(name, place, "", state.origin, state.enabled, "link")
    return _skill(name, place, state)


def _built_in(states: Mapping[str, State]) -> list:
    return [
        _skill(name, place, State(states.get(name, State()).enabled, BUILT_IN))
        for name, place, _linked in _folders(BUNDLED)
    ]


def skills(states: Mapping[str, State], *, folder: Optional[Path] = None) -> list:
    """Every skill, the built-in one first, then by name, the folders that are
    no skill among them. ``states``: by name, what the database holds."""
    there = _folders(folder or skills_folder())
    if len(there) > MAX_SKILLS:
        logger.warning(f"Skills folder: only {MAX_SKILLS} of its {len(there)} folders are read")
    taken = {folded(name) for name, _place, _linked in there}
    return [skill for skill in _built_in(states) if folded(skill.name) not in taken] + [
        _read(*entry, states.get(entry[0], State())) for entry in there[:MAX_SKILLS]
    ]


def lookup(
    name: str, states: Mapping[str, State], *, folder: Optional[Path] = None
) -> Optional[Skill]:
    """One skill by its name, whatever the case and however many there are."""
    entry = _existing(folder or skills_folder(), name)
    if entry is not None:
        return _read(*entry, states.get(entry[0], State()))
    return find(_built_in(states), name)


def find(found: list, name: str) -> Optional[Skill]:
    """The skill the user calls ``name``, whatever the case."""
    wanted = folded(name)
    return next((skill for skill in found if folded(skill.name) == wanted), None)


def body(skill: Skill) -> Manifest:
    """The ``SKILL.md`` of a skill, read now; ``InvalidPackage`` when it cannot be."""
    return _manifest_of(skill.folder)[2]


def count_files(folder: Path) -> tuple:
    """``(files, scripts)`` of a skill, counted up to the import's own bound."""
    files = scripts = 0
    for _root, folders, names in os.walk(folder):
        folders[:] = [name for name in folders if not left_behind(name)]
        for name in names:
            if left_behind(name):
                continue
            files += 1
            scripts += is_script(name)
            if files >= MAX_FILES:
                return files, scripts
    return files, scripts


def _size(folder: Path) -> int:
    if folder.is_symlink() or folder.is_junction():
        return 0  # the link goes, never what it leads to
    return sum(
        os.lstat(os.path.join(root, name)).st_size
        for root, _folders, names in os.walk(folder)
        for name in names
    )


def _existing(folder: Path, name: str) -> Optional[tuple]:
    wanted = folded(name)
    return next((entry for entry in _folders(folder) if folded(entry[0]) == wanted), None)


def installed(name: str, *, folder: Optional[Path] = None) -> Optional[str]:
    """What a skill installed under ``name`` takes the place of: a skill of the
    user's (``ADDED``), the built-in one (``BUILT_IN``), or nothing (None)."""
    if _existing(folder or skills_folder(), name) is not None:
        return ADDED
    return BUILT_IN if _existing(BUNDLED, name) is not None else None


def _check_trash(place: Path) -> None:
    if not trash.keeps(place.parent, _size(place)):
        raise NoTrash(place.name)


def _put_in_place(draft: Path, place: Path) -> None:
    """``draft`` at ``place``, and what was there to the Trash, under its own
    name; both as they were when one of the two fails."""
    aside = Path(tempfile.mkdtemp(prefix=_ASIDE_PREFIX, dir=place.parent))
    old = aside / place.name
    try:
        os.rename(place, old)
        try:
            os.rename(draft, place)
            try:
                trash.send_to_trash(old)
            except BaseException:
                os.rename(place, draft)
                raise
        except BaseException:
            os.rename(old, place)
            raise
    finally:
        try:
            aside.rmdir()
        except OSError as exc:  # never emptied by force: it may hold the old one
            logger.warning(f"Skills folder: {aside.name} is left there: {type(exc).__name__}")


def install(package: Package, *, folder: Optional[Path] = None, over: Optional[str] = None) -> str:
    """Write the package's files as a skill, whole or not at all; the name it
    has. ``over``: what it may take the place of (``installed``); anything else
    of that name is ``AlreadyInstalled``. A skill of the user's it replaces goes
    to the Trash. No file is made executable."""
    folder = folder or skills_folder()
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        for left in folder.glob(f"{_DRAFT_PREFIX}*"):  # a crash's
            delete_tree(left)
        name, existing = package.name, _existing(folder, package.name)
        there = installed(name, folder=folder)
        if there not in (None, over):
            raise AlreadyInstalled(existing[0] if existing else name, there)
        if existing is not None:
            name = existing[0]
            _check_trash(existing[1])
        elif os.path.lexists(folder / name):
            raise InvalidPackage("file_there")
        elif len(_folders(folder)) >= MAX_SKILLS:
            raise InvalidPackage("too_many_skills")
        # Its deepest path may be longer than Windows takes without this form.
        draft = Path(long_path(folder / f"{_DRAFT_PREFIX}{uuid.uuid4().hex[:8]}"))
        try:
            for path, data in package.files.items():
                target = draft.joinpath(*path.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "xb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                target.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
            if existing is not None:
                _put_in_place(draft, existing[1])
            else:
                os.rename(draft, folder / name)
        except BaseException:
            delete_tree(draft, ignore_errors=True)
            raise
        return name


def remove(name: str, *, folder: Optional[Path] = None) -> str:
    """Send a skill of the user's to the Trash (the link itself, for one that
    is a link); the name it had."""
    with _lock:
        existing = _existing(folder or skills_folder(), name)
        if existing is None:
            raise UnknownSkill(name)
        _check_trash(existing[1])
        trash.send_to_trash(existing[1])
        return existing[0]
