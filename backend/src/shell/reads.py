"""Which commands may run on the user's folder itself, mounted read-only (#541).

In a folder the user chose, a command that only reads does not need a copy of
the folder: it runs on the folder mounted READ-ONLY, whose every write bashkit
refuses at the file system. That mount is the protection; ``reads_only`` only
saves the copy, by recognising the usual reads from the command's text. A
command it takes for a read and that writes fails on its first write
(``refused_a_write``), having changed nothing, and runs again as any other. A
glob may expand into an option that writes (a file named ``-delete``): with
its errors sent elsewhere, such a command could hide that refusal and pass
for done, so it is not taken for a read (``_could_hide_a_refusal``).

``reads_widely`` tells the reads that open whatever the folder holds (a
recursive search, a glob): in a folder with files that are only online, one
of those would download them all.
"""

from __future__ import annotations

import re

from src.memory.shelf import MEMORY_COMMANDS
from src.skills.shelf import SKILL_COMMANDS

# What the shell reads that is no plain text (``src.shell.documents``).
DOC, LOOK = "doc", "look"
DOCUMENT_COMMANDS = frozenset({DOC, LOOK})
# What ``doc`` prints of a file: ``5``, ``5-9``, ``5-``.
DOC_RANGE = re.compile(r"(\d{1,9})(?:(-)(\d{0,9}))?")
# What asks for a change and writes none (``src.shell.recorder``).
RECORDING_COMMANDS = MEMORY_COMMANDS | SKILL_COMMANDS
# Commands that read files or compute on their input.
_READERS = frozenset(
    {
        ".", "[", "awk", "base64", "basename", "cat", "cd", "cksum", "cmp", "column", "comm",
        "cut", "date", "df", "diff", "dirname", "du", "echo", "egrep", "expand", "expr", "false",
        "fgrep", "file", "find", "fmt", "fold", "gawk", "grep", "head", "hexdump", "jq", "join",
        "less", "ls", "md5sum", "more", "nl", "numfmt", "od", "paste", "printf", "pwd",
        "readlink", "realpath", "rev", "rg", "sed", "seq", "sha1sum", "sha256sum", "sha512sum",
        "shasum", "sort", "stat", "strings", "tac", "tail", "test", "tr", "tree", "true", "tsort",
        "uniq", "wc", "which", "xxd", "yq",
    }
) - {"."} | RECORDING_COMMANDS | DOCUMENT_COMMANDS  # fmt: skip
# The ones that open none of the files they are given: names, dates, sizes,
# and the memory commands (they write no file: ``src.memory.shelf``).
_NAMES_ALONE = frozenset(
    {
        "[", "basename", "cd", "date", "dirname", "du", "echo", "expr", "false", "find", "ls",
        "printf", "pwd", "readlink", "realpath", "seq", "stat", "test", "tree", "true", "which",
    }
) | MEMORY_COMMANDS  # fmt: skip
# What makes ``grep`` and ``diff`` open a whole folder (``-d recurse``).
_WHOLE_FOLDER = re.compile(r"--recursive|--dereference-recursive|--directories.*|-[a-zA-Z]*[rRd].*")
# What makes one of them write.
_WRITING_OPTION = {
    "find": re.compile(r"-(delete|exec|execdir|ok|okdir|fls|fprint0?|fprintf)"),
    "sed": re.compile(r"--in-place.*|-[a-zA-Z]*i.*"),
    "sort": re.compile(r"--output.*|-[a-zA-Z]*o.*"),
    "yq": re.compile(r"--inplace|-[a-zA-Z]*i.*"),
}
# A redirection that writes no file: to nowhere, or one stream onto another.
_HARMLESS_REDIRECT = re.compile(r"(?:[012&]?>>?\s*/dev/null|[012]?>&[012])(?=[\s;|&)]|$)")
# The errors of a command sent anywhere but where they are read.
_ERRORS_ELSEWHERE = re.compile(r"2>|&>|\|&|>&")
_GLOB = set("*?[{")
_QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"|\\.")

# What bashkit answers to any write in a read-only mount
# (tests/test_shell_bashkit.py holds it).
READONLY_ERROR = "mounted readonly"


def _unquoted(command: str) -> str:
    return _QUOTED.sub("q", command)


def hides_errors(command: str) -> bool:
    return bool(_ERRORS_ELSEWHERE.search(_unquoted(command)))


def _could_hide_a_refusal(command: str, analysis) -> bool:
    return (
        bool(_GLOB & set(_unquoted(command)))
        and hides_errors(command)
        and any(
            _GLOB & set(arg or "")
            for simple in analysis.commands
            if simple.name in _WRITING_OPTION
            for arg in simple.args
        )
    )


def reads_only(command: str, analysis) -> bool:
    """Whether ``command`` looks like one that only reads."""
    if (
        analysis.is_opaque
        or analysis.has_dynamic_commands
        or analysis.has_interpreter_reentry
        or analysis.has_command_substitution
        or analysis.truncated
        or analysis.functions
        or not analysis.commands
        or set("<>") & set(_HARMLESS_REDIRECT.sub("", _unquoted(command)))
        or _could_hide_a_refusal(command, analysis)
    ):
        return False
    for simple in analysis.commands:
        if simple.is_assignment_only or simple.assignments or simple.name not in _READERS:
            return False
        if any(arg is None for arg in simple.args):
            return False
        writing = _WRITING_OPTION.get(simple.name)
        if writing is not None and any(writing.fullmatch(arg) for arg in simple.args):
            return False
        if simple.name == "printf" and any(arg.startswith("-") for arg in simple.args):
            return False  # ``printf -v NAME`` sets a variable
    return True


def reads_widely(command: str, analysis) -> bool:
    """Whether a command that only reads opens files it does not name."""
    globs = bool(_GLOB & set(_unquoted(command)))
    for simple in analysis.commands:
        args = [a or "" for a in simple.args]
        if simple.name == "rg" or any(a.startswith("--files0-from") for a in args):
            return True
        if simple.name in ("grep", "egrep", "fgrep", "diff"):
            if any(_WHOLE_FOLDER.fullmatch(a) for a in args):
                return True
        if globs and simple.name not in _NAMES_ALONE and any(_GLOB & set(a) for a in args):
            return True
    return False


def refused_a_write(stderr: str) -> bool:
    return READONLY_ERROR in (stderr or "")
