"""The skills in the agent's shell (#542).

**Reading.** Each skill in use is a folder of its own, mounted read-only at
``/erudi/skills/<name>``: one that is switched off, or that is no skill, is not
there at all.

**Installing.** ``install-skill <folder>`` writes nothing (``src.shell.recorder``):
it reads the folder as an import does (``src.skills.package``) and records the
skill it holds. The rule key ``skill.install`` asks in every mode, and what is
written once the card is allowed is what was read, byte for byte.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from sqlalchemy.exc import SQLAlchemyError

from src.core.logging import logger
from src.shell.places import on_disk
from src.shell.readonly import Shown
from src.shell.recorder import ALONE, Recorder, failed, operands
from src.skills import library
from src.skills.index import SKILLS_MOUNT
from src.skills.package import InvalidPackage, Package, is_manifest, read_path

SKILL_INSTALL = "skill.install"
INSTALL = "install-skill"
SKILL_COMMANDS = frozenset({INSTALL})
# Each is held whole in memory until its card is answered.
MAX_INSTALLS = 3
# What a card, and its row, list of a skill's files.
MAX_SHOWN_FILES = 100
MAX_SHOWN_DESCRIPTION = 1024

USAGE = f"{INSTALL}: usage: {INSTALL} <folder> (the folder that holds SKILL.md)\n"
TOO_MANY = f"{INSTALL}: at most {MAX_INSTALLS} skills in one command\n"
# What the model reads of a refusal.
_REASONS = {
    "no_skill_md": "the folder holds no SKILL.md",
    "several": "it holds several skills; install them one by one",
    "no_description": (
        "SKILL.md has no description; it must start with a frontmatter: a line ---, then "
        "name: and description: lines, then a line ---"
    ),
    "name": "the name in SKILL.md must be small letters, digits and hyphens",
    "reserved_name": "the name in SKILL.md is a command of the app; choose another",
    "path": "a file's name or path cannot exist on every computer, or is too long",
    "duplicate": "two files have the same name",
    "link": "it holds a link or a special file",
    "too_many_files": "it holds too many files",
    "too_large": "it is too large",
    "compressed": "the zip unpacks to far more than its size; unzip it in /workspace and install the folder",
    "file_there": "the skills folder holds a file of that name",
    "too_many_skills": "too many skills are installed",
    "encrypted": "the zip is protected by a password",
    "damaged": "not a folder nor a zip that can be read",
    "unreadable": "it cannot be read",
}


@dataclass(frozen=True)
class Install:
    """A skill a command installs. ``instead_of``: the origin of the installed
    skill it takes the place of, or None."""

    package: Package
    instead_of: Optional[str] = None
    key: str = SKILL_INSTALL

    def fingerprint(self) -> str:
        return f"{self.instead_of or ''}:{self.package.fingerprint()}"

    def sentence(self) -> dict:
        name = {None: "installs_skill", library.BUILT_IN: "overrides_skill"}.get(
            self.instead_of, "replaces_skill"
        )
        return {"key": name, "params": {"name": self.package.name}}


SENTENCE_KEYS = ("installs_skill", "replaces_skill", "overrides_skill")


def sentences_of(changes: Iterable) -> list:
    return [change.sentence() for change in changes if isinstance(change, Install)]


def shown(changes: Iterable) -> list:
    """What the card shows of each skill: its name, its description and its
    files (``more``: how many are not listed)."""
    out = []
    for change in changes:
        if not isinstance(change, Install):
            continue
        files = sorted(change.package.files.items())
        said = change.package.description
        if len(said) > MAX_SHOWN_DESCRIPTION:
            said = said[: MAX_SHOWN_DESCRIPTION - 3] + "..."
        item = {
            "name": change.package.name,
            "description": said,
            "files": [{"path": p, "size": len(data)} for p, data in files[:MAX_SHOWN_FILES]],
        }
        more = len(files) - MAX_SHOWN_FILES
        out.append({**item, "more": more} if more > 0 else item)
    return out


class SkillShelf(Recorder):
    """The skills of one conversation, in its shell. ``skills``: every one the
    library holds, read as the turn starts. ``on_installed(name)`` records where
    an installed skill comes from."""

    keys = frozenset({SKILL_INSTALL})
    instead = (
        (
            SKILLS_MOUNT,
            f"To make or change a skill: write its folder (SKILL.md and its files) in /workspace, "
            f"then {INSTALL} <folder>",
        ),
    )

    def __init__(self, skills: Iterable[library.Skill], *, on_installed: Callable[[str], None]):
        super().__init__()
        self.skills = tuple(skills)
        self._on_installed = on_installed

    def folders(self) -> tuple:
        return tuple(
            Shown(f"skills/{skill.name}", skill.folder) for skill in self.skills if skill.usable
        )

    def builtins(self) -> dict:
        return {INSTALL: self._install}

    async def _install(self, context):
        changes = self._changes
        if changes is None:
            return failed(ALONE.format(name=INSTALL))
        folders = operands(context.argv)
        if folders is None or len(folders) != 1:
            return failed(USAGE)
        if len(changes) >= MAX_INSTALLS:
            return failed(TOO_MANY)
        asked = folders[0]
        _mounted, source = on_disk(asked, context.cwd, self.places)
        if source is not None and is_manifest(source.name):
            source = source.parent
        if source is None or not source.exists():
            return failed(f"{INSTALL}: {asked}: no such folder in /workspace\n")
        try:
            package = await asyncio.to_thread(read_path, source)
            if not package.described:
                raise InvalidPackage("no_description")
        except InvalidPackage as exc:
            return failed(f"{INSTALL}: {asked}: {_REASONS[exc.reason]}\n")
        existing = await asyncio.to_thread(library.installed, package.name)
        changes.append(Install(package, existing))
        return ""  # what is installed is said once it is (``apply``)

    def apply(self, changes: Iterable[Install]) -> list:
        said = []
        for change in changes:
            wanted = change.package.name
            try:
                name = library.install(change.package, over=change.instead_of)
            except library.AlreadyInstalled:
                said.append(f"Not installed: a skill {wanted} was installed meanwhile")
            except InvalidPackage as exc:
                said.append(f"Not installed: {_REASONS[exc.reason]}")
            except (OSError, library.NoTrash) as exc:
                logger.warning(f"Skill {wanted!r} not installed: {type(exc).__name__}")
                said.append(f"Not installed ({type(exc).__name__}): {wanted}")
            else:
                logger.info(f"Skill installed from a conversation: {name!r}")
                try:
                    self._on_installed(name)
                except SQLAlchemyError as exc:
                    # It is there and works: its origin alone is lost.
                    logger.warning(f"Skill {name!r}: origin not kept: {type(exc).__name__}")
                said.append(
                    f"Installed: the skill {name}. It can be used from the user's next message "
                    f"on; they can also start a message with /{name}"
                )
        return said
