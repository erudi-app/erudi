"""A command of the shell called as if it were a tool.

``remember``, ``doc`` and the like are commands of ``bash``. A small model calls
them as tools all the same (Qwen3.5 4B: ``remember {"title": ..., "detail":
...}``); refused, what it wanted to keep is lost, and it tells the user it is
kept. ``command_of`` writes the command such a call means, its texts quoted, so
that the call goes on as the ``bash`` call it stands for
(``src.agents.tool_call_bound``): the rules, the card and the history know no
other. It guesses nothing: only arguments of a known name make a command
(``_TAKES``), and else the model reads how to call it (``not_a_tool``).
"""

from __future__ import annotations

import re
import shlex
from typing import Any, Optional

from src.memory.index import NOTES_MOUNT, SHARED_MOUNT
from src.memory.shelf import FORGET, NOTE, REMEMBER
from src.shell.reads import DOC, DOC_RANGE, LOOK
from src.skills.shelf import INSTALL

# How the model writes each one.
HOW = {
    REMEMBER: 'remember "title" "detail"',
    NOTE: 'note "title" "detail"',
    FORGET: "forget <id>",
    DOC: "doc <file> [5-9]",
    LOOK: "look <image>",
    INSTALL: "install-skill <folder>",
}
# A tool's name often takes no hyphen.
_NAMED = {**{name: name for name in HOW}, INSTALL.replace("-", "_"): INSTALL}
CALLED_AS_TOOLS = frozenset(_NAMED)

_NOT_A_TOOL = (
    "Error: {name} is not a tool, it is a command of the tool bash. Nothing was done. "
    "Call bash with this command: {how}"
)
# Where a memory's error sends the model that wanted to read, not to write.
_LISTED = {REMEMBER: SHARED_MOUNT, NOTE: NOTES_MOUNT}
_LIST_THEM = " What is kept is read there too: ls {mount}"

# The argument that holds the command line, or what follows the name in it.
_COMMAND_LINE = frozenset({"command", "cmd"})
# The names an argument may have, for each text a command takes, in its order.
_TITLE = frozenset({"title", "name", "subject", "topic", "heading"})
_DETAIL = frozenset({"detail", "details", "content", "text", "body", "description"})
_FILE = frozenset({"file", "path", "filename", "file_path", "document"})
_RANGE = frozenset({"range", "pages", "page", "lines", "line"})
_TAKES = {
    REMEMBER: (_TITLE, _DETAIL),
    NOTE: (_TITLE, _DETAIL),
    FORGET: (frozenset({"id", "memory_id", "memory"}),),
    DOC: (_FILE, _RANGE),
    LOOK: (_FILE | {"image", "images"},),
    INSTALL: (frozenset({"folder", "path", "directory"}),),
}


def not_a_tool(name: str) -> str:
    """What the model reads of a call that makes no command."""
    command = _NAMED[name]
    said = _NOT_A_TOOL.format(name=name, how=HOW[command])
    mount = _LISTED.get(command)
    return said + _LIST_THEM.format(mount=mount) if mount else said


def command_of(name: str, args: dict) -> Optional[str]:
    """The command a call of ``name`` (one of ``CALLED_AS_TOOLS``) with
    ``args`` means, None when they do not say: an argument of another name
    than the ones above always leaves it unsaid."""
    command = _NAMED[name]
    given = {k: v for k, v in args.items() if v not in (None, "", [])}
    if len(given) == 1 and given.keys() <= _COMMAND_LINE:
        return _from_a_line(command, *given.values())
    if command == DOC and not given.keys() & _FILE:
        return None
    texts = []
    for names in _TAKES[command]:
        found = [given.pop(key) for key in given.keys() & names]
        if len(found) > 1:
            return None
        texts += found
    if given or not texts:
        return None
    if command == LOOK and isinstance(texts[0], list):
        texts = texts[0]
    if any(isinstance(t, bool) or not isinstance(t, (str, int)) for t in texts):
        return None
    return _written(command, [str(t) for t in texts])


def _from_a_line(command: str, line: Any) -> Optional[str]:
    """The command of an argument named ``command``: the whole line, or what
    follows the name in it. An option is no text, and the unquoted words of a
    memory could be another command (``ls /erudi/memory``)."""
    if not isinstance(line, str):
        return None
    try:
        words = shlex.split(line)
    except ValueError:  # quotes that do not close
        words = []
    if words[:1] == [command]:
        return line
    if line.split()[:1] == [command] or any(w.startswith("-") for w in words):
        return None
    if line.lstrip().startswith(("'", '"')):
        return _written(command, words)
    if command in (REMEMBER, NOTE):
        return None
    file, _, last = line.rpartition(" ")
    if command == DOC and file and DOC_RANGE.fullmatch(last):
        return _written(command, [file, last])
    return _written(command, [line])


def _written(command: str, texts: list) -> Optional[str]:
    """The command with ``texts`` quoted, None when it does not take them."""
    memory = command in (REMEMBER, NOTE)
    if (
        not texts
        or any("\0" in t for t in texts)
        or (len(texts) > len(_TAKES[command]) and command != LOOK)
        or (command == DOC and len(texts) == 2 and not DOC_RANGE.fullmatch(texts[1]))
        # An option rather than all there is to keep.
        or (memory and len(texts) == 1 and texts[0].startswith("-"))
    ):
        return None
    if any(t.startswith("-") for t in texts):
        if memory or command == FORGET:
            command = f"{command} --"
        else:  # a path
            texts = [re.sub("^-", "./-", t) for t in texts]
    return " ".join([command, *map(shlex.quote, texts)])
