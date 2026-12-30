"""The shell's fallback mode: no mirror is possible (#541).

When the work folder's volume has neither clones nor hard links (FAT,
exFAT, some network shares), a command cannot be measured before it acts:
it runs on the folder itself. Erudi then decides from the command's text,
before it runs (``classify``), by a strict allowlist:

* a command runs under ``files.read`` only when bashkit's analysis parses
  it whole and every simple command in it is one of ``READ_ONLY_COMMANDS``,
  with no option known to write, no redirection of any kind (``>``, ``>>``,
  ``>&``, ``2>``, ``<``, a here-document or here-string, a process
  substitution), no ``<`` or ``>`` anywhere in its text (quoted ones
  included), no brace or glob character (``{ } * ? [``) outside quotes (bash
  expands them after the check, so what they produce cannot be proven), no
  function definition, no variable assignment, no command substitution, and a
  ``cd`` only to a literal plain relative path;
* everything else -- a write, a new file or folder included, a command
  outside the list, an opaque or dynamic script, embedded Python always --
  may create, move, overwrite or delete: it falls under those four keys and
  the rules decide, with a card that says Erudi cannot foresee its effects.

The session adds what the text cannot show (``ShellSession.measure``): once
a command that is not a proven read ran in the instance (it may have defined
a function or an alias, or set a variable such as ``CDPATH``), or when the
instance holds an alias, nothing is proven any more and every command goes
to the rules. Where the shell stands is bashkit's own (``shell_state().cwd``),
never a ``pwd`` a function can shadow.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Optional

from src.memory.shelf import MEMORY_COMMANDS
from src.shell.effects import FILES_READ
from src.shell.reads import DOCUMENT_COMMANDS

# Commands that only read, whatever their options (bashkit's own builtins: no
# external program). ``printf`` only without an option (``-v`` assigns). The
# memory commands write no file (``src.memory.shelf``), nor do ``doc`` and
# ``look`` (``src.shell.documents``).
READ_ONLY_COMMANDS = frozenset(
    {
        "basename", "cat", "cd", "cut", "dirname", "du", "echo", "false", "grep", "head",
        "ls", "md5sum", "nl", "printf", "pwd", "readlink", "realpath", "sha1sum", "sha256sum",
        "stat", "tail", "test", "tr", "true", "wc",
    }
) | MEMORY_COMMANDS | DOCUMENT_COMMANDS  # fmt: skip
# Characters bash expands into other words (brace expansion, globs) after the
# check: refused outside quotes.
_EXPANDING = set("{}*?[]")
# Characters a redirection, a here-document or a process substitution needs:
# refused anywhere in the text, quoted or not (bashkit's analysis does not
# report every form, ``>&word`` among them).
_REDIRECTION = set("<>")
# A ``cd`` target: a literal relative path, nothing the shell would expand.
_PLAIN_RELATIVE = re.compile(r"[^\s*?\[\]{}~$`\\!'\"&|;<>()]+")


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


def _expands_unquoted(command: str) -> bool:
    """Whether ``command`` holds a brace or glob character outside quotes
    (single, double, ``$'...'``) and not escaped by a backslash."""
    quote = None
    i = 0
    while i < len(command):
        c = command[i]
        if quote is None:
            if c == "\\":
                i += 2
                continue
            if c == "'" or c == '"':
                quote = c
            elif c == "$" and command[i + 1 : i + 2] == "'":
                quote = "$'"
                i += 1
            elif c in _EXPANDING:
                return True
        elif quote == "'":
            if c == "'":
                quote = None
        elif c == "\\":
            i += 2
            continue
        elif (quote == '"' and c == '"') or (quote == "$'" and c == "'"):
            quote = None
        i += 1
    return False


def _plain_relative(target: str) -> bool:
    return bool(_PLAIN_RELATIVE.fullmatch(target)) and not target.startswith(("/", "-"))


def classify(command: str, analysis, pwd: str = _WORKSPACE) -> Optional[str]:
    """``files.read`` for a command proven to only read, ``RESERVED`` for one
    that names a path Erudi reserves, None for any other (it may overwrite or
    delete: the rules decide). ``command`` is the command's text,
    ``analysis`` bashkit's ``ScriptAnalysis`` of it, ``pwd`` where the shell
    stands when it starts."""
    words = [
        word
        for simple in analysis.commands
        for word in [simple.name, *simple.args]
        if isinstance(word, str)
    ] + [r.path for r in analysis.redirects if isinstance(r.path, str)]
    pwds = [pwd]
    for simple in analysis.commands:
        if simple.name == "cd":
            targets = [a for a in simple.args if a is None or not a.startswith("-")]
            if len(targets) == 1 and targets[0] is not None:
                pwds = pwds + [str(_absolute(targets[0], p)) for p in pwds]
    if any(_names_reserved(word, pwds) for word in words):
        return RESERVED
    if (
        analysis.is_opaque
        or analysis.has_dynamic_commands
        or analysis.has_interpreter_reentry
        or analysis.has_command_substitution
        or analysis.truncated
        or analysis.functions
        or analysis.redirects
        or _REDIRECTION & set(command)
        or _expands_unquoted(command)
        or not analysis.commands
    ):
        return None
    for simple in analysis.commands:
        name = simple.name
        if simple.is_assignment_only or simple.assignments:
            return None
        if name not in READ_ONLY_COMMANDS or any(arg is None for arg in simple.args):
            return None
        if name == "printf" and any(arg.startswith("-") for arg in simple.args):
            return None  # ``printf -v PATH ...`` assigns a variable
        if name == "cd":
            if len(simple.args) != 1 or not _plain_relative(simple.args[0]):
                return None
    return FILES_READ
