"""The shell's fallback mode: no mirror is possible (#541).

When the work folder's volume has neither clones nor hard links (FAT,
exFAT, some network shares), a command cannot be measured before it acts:
it runs on the folder itself. Erudi then decides from the command's text,
by its own rule, before it runs (``classify``):

* a command proven harmless runs under ``files.read`` (only commands that
  read) or ``files.create`` (they add: ``mkdir``, or a redirect into a path
  that does not exist yet);
* anything else -- a command outside the list, a write to an existing or
  unknown path, an opaque or dynamic script, and embedded Python always --
  "may overwrite or delete": it falls under both keys and the rules decide,
  with a card that says Erudi cannot foresee its effects.

The analysis is bashkit's (``Bash.analyze``), which reports a computed word
as unknown, never as safe.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Optional

from src.shell.effects import FILES_CREATE, FILES_READ

# Commands that only read (with their options: none of them writes a file).
READ_ONLY_COMMANDS = frozenset(
    {
        "basename", "cat", "cd", "column", "comm", "cut", "date", "diff", "dirname", "du",
        "echo", "expr", "false", "file", "grep", "head", "jq", "ls", "md5sum",
        "nl", "od", "printf", "pwd", "readlink", "realpath", "rg", "seq", "sha1sum",
        "sha256sum", "sort", "stat", "tail", "test", "tr", "tree", "true", "uniq",
        "wc", "which", "xxd", "[",
    }
)  # fmt: skip
# ``sort -o`` and ``uniq IN OUT`` write: refused by name below.
_WRITING_FORMS = {"sort": ("-o", "--output"), "uniq": ()}
# Commands that only add.
CREATE_COMMANDS = frozenset({"mkdir"})
_GLOB = set("*?[{")


# ``classify``'s answer for a command that names a path Erudi reserves at the
# top of the work folder (its marker, its apply folders): refused whole, like
# the mirror's ``cow.ReservedName``, so no command can forge a journal.
RESERVED = "reserved"
_RESERVED_PREFIX = ".erudi-"
_WORKSPACE = "/workspace"


def _absolute(path: str, pwd: str) -> PurePosixPath:
    """``path`` against ``pwd``, ``.`` and ``..`` folded (the VFS root stops ``..``)."""
    p = PurePosixPath(path if path.startswith("/") else f"{pwd}/{path}")
    parts: list = []
    for part in p.parts[1:]:
        if part == "..":
            if parts:
                parts.pop()
        elif part not in (".", ""):
            parts.append(part)
    return PurePosixPath("/", *parts)


def _relative(path: PurePosixPath) -> Optional[str]:
    """A VFS path as a path of the work folder, or None outside it."""
    parts = path.parts[1:]
    if parts[:1] != ("workspace",):
        return None
    return "/".join(parts[1:])


def _names_reserved(word: str, pwds) -> bool:
    if _RESERVED_PREFIX in word:
        for pwd in pwds:
            rel = _relative(_absolute(word, pwd))
            if rel is None or rel.split("/")[0].startswith(_RESERVED_PREFIX):
                return True
    return False


def classify(analysis, exists, pwd: str = _WORKSPACE) -> Optional[str]:
    """``files.read`` or ``files.create`` for a command proven harmless,
    ``RESERVED`` for one that names a path Erudi reserves, None for one that
    may overwrite or delete. ``analysis`` is bashkit's ``ScriptAnalysis``;
    ``exists(relative path)`` tells whether a path of the work folder exists;
    ``pwd`` is where the shell stands when the command starts (a ``cd`` of an
    earlier call of the run lasts).

    A ``cd`` inside the command moves where its redirects land, and the
    analysis does not say which redirect comes after which ``cd``: a
    redirect is a creation only when its target exists from none of the
    places the command can stand in. A ``cd`` to a computed or missing
    place, ``pushd`` and ``popd`` make the command unprovable."""
    words = [
        word
        for command in analysis.commands
        for word in [command.name, *command.args]
        if isinstance(word, str)
    ] + [r.path for r in analysis.redirects if isinstance(r.path, str)]
    pwds = [pwd]
    for command in analysis.commands:
        if command.name in ("pushd", "popd"):
            return None
        if command.name == "cd":
            targets = [a for a in command.args if a is None or not a.startswith("-")]
            if len(targets) != 1 or targets[0] is None:
                return None
            pwds = pwds + [str(_absolute(targets[0], p)) for p in pwds]
    if any(_names_reserved(word, pwds) for word in words):
        return RESERVED
    if analysis.is_opaque or analysis.has_dynamic_commands or analysis.has_interpreter_reentry:
        return None
    creates = False
    for command in analysis.commands:
        if command.is_assignment_only:
            continue
        name = command.name
        if name is None or any(arg is None for arg in command.args):
            return None
        if name in CREATE_COMMANDS:
            creates = True
            continue
        if name not in READ_ONLY_COMMANDS:
            return None
        if name == "uniq" and len([a for a in command.args if not a.startswith("-")]) > 1:
            return None
        if name in _WRITING_FORMS and any(
            a.startswith(form) for a in command.args for form in _WRITING_FORMS[name]
        ):
            return None
    for redirect in analysis.redirects:
        if not redirect.is_write:
            continue
        path = redirect.path
        if path in ("/dev/null", "/dev/stdout", "/dev/stderr"):
            continue
        if path is None or _GLOB & set(path) or redirect.mode == "append":
            return None
        for place in pwds:
            relative = _relative(_absolute(path, place))
            if not relative or exists(relative):
                return None
        creates = True
    return FILES_CREATE if creates else FILES_READ
