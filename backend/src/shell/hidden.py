"""Commands that name a folder Erudi keeps at the top of a work folder (#578).

On a copy the folder is left out, and whatever a command puts at its place is
refused before it is applied, under any spelling (``cow._protected``). Where no
copy is possible the command acts on the folder itself: one that names it is
refused before it runs. A disk may take several spellings for one name
(``Notes``), so they are compared as such a disk does (``ignores_case``).

A command whose words are all known is judged on the paths it names; one that
computes some (a variable, a substitution, ``python3``) on every word of its
text.
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from src.shell.fallback import _relative
from src.shell.places import absolute

_BETWEEN_WORDS = re.compile(r"[\s/'\"=;|&<>(){}$`,:\[\]]+")


def ignores_case(folder: Path) -> bool:
    """Whether the disk of ``folder`` takes two cases for one name."""
    try:
        return os.path.samefile(folder, folder.with_name(folder.name.swapcase()))
    except OSError:
        return False


def _folded(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).casefold()
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def _names(command: str, analysis, pwd: str) -> Iterable[str]:
    words = [w for s in analysis.commands for w in (s.name, *s.args)]
    words += [r.path for r in analysis.redirects]
    if (
        analysis.is_opaque
        or analysis.has_dynamic_commands
        or analysis.has_interpreter_reentry
        or analysis.has_command_substitution
        or analysis.truncated
        or analysis.functions
        or any(s.assignments or s.name.startswith("python") for s in analysis.commands)
        or not all(isinstance(w, str) for w in words)
    ):
        return _BETWEEN_WORDS.split(command)
    pwds = [pwd]
    for simple in analysis.commands:
        if simple.name == "cd" and simple.args:
            pwds += [str(absolute(simple.args[-1], p)) for p in pwds]
    paths = [_relative(absolute(word, p)) for word in words for p in pwds]
    return [path.split("/")[0] for path in paths if path]


def names_one(command: str, analysis, pwd: str, hidden: Iterable[str], any_case: bool) -> bool:
    """Whether ``command`` names one of the ``hidden`` folders."""
    found = set(_names(command, analysis, pwd))
    if any_case:
        return bool({_folded(n) for n in found} & {_folded(h) for h in hidden})
    return bool(found & set(hidden))
