"""What a skill may be called: the name of its folder, of its place in the
shell and of the ``/name`` that forces it."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

MAX_NAME_CHARS = 64
# The composer's own commands (``frontend/src/utils/slashCommands.js``): they
# win, so no skill may have their name. ``tests/fixtures/slash_commands.json``
# holds both lists together.
BUILT_IN_COMMANDS = frozenset(
    {"compact", "config", "context", "effort", "export", "mcp", "memory", "model", "permissions"}
)
_NAME = re.compile(rf"\w[\w.-]{{0,{MAX_NAME_CHARS - 1}}}")
_BETWEEN = re.compile(r"[^\w.]+")
# Alphabets whose letters look alike: a name written in two of them passes for
# another.
_LOOKALIKES = frozenset({"LATIN", "CYRILLIC", "GREEK"})
# Names Windows gives to devices, whatever follows their first dot.
_DEVICE = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)


def folded(name: str) -> str:
    """What two names share when a disk, or the user, takes them for one."""
    return unicodedata.normalize("NFC", name).casefold()


def is_device(name: str) -> bool:
    return bool(_DEVICE.fullmatch(name))


def mixes_alphabets(name: str) -> bool:
    return len({unicodedata.name(c, "").split(" ")[0] for c in name} & _LOOKALIKES) > 1


def problem_of(name: str) -> Optional[str]:
    """Why a folder of this name is no skill: ``name``, ``reserved_name``, or None."""
    if not _NAME.fullmatch(name) or name.endswith(".") or is_device(name):
        return "name"
    return "reserved_name" if folded(name) in BUILT_IN_COMMANDS else None


def made_from(text: str) -> str:
    """The name a skill installed as ``text`` gets: small letters, hyphens
    between words, one form for each letter. Empty when nothing of it can be a name."""
    text = _BETWEEN.sub("-", unicodedata.normalize("NFKC", text).lower())
    return text[:MAX_NAME_CHARS].strip("-._")
