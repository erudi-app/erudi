"""A command of the shell called as if it were a tool.

``remember``, ``doc`` and the like are commands of ``bash``. A small model calls
them as tools all the same (Qwen3.5 4B: ``remember {"title": ..., "detail":
...}``); refused, what it wanted to keep is lost, and it tells the user it is
kept. ``command_of`` writes the command such a call means, its texts quoted, so
that the call goes on as the ``bash`` call it stands for
(``src.agents.tool_call_bound``): the rules, the card and the history know no
other. It guesses nothing: arguments that could make two commands make none,
and the model reads how to call it (``not_a_tool``).
"""

from __future__ import annotations

import re
import shlex
from typing import Any, Optional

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
# The arguments that hold the command line, or what follows the name in it.
_COMMAND_LINE = frozenset({"command", "cmd"})
_TITLE = frozenset({"title", "name", "subject", "topic", "key", "heading"})
_DETAIL = frozenset(
    {"detail", "details", "content", "text", "body", "description", "value", "note", "memory"}
)


def not_a_tool(name: str) -> str:
    """What the model reads of a call that makes no command."""
    command = _NAMED[name]
    return _NOT_A_TOOL.format(name=name, how=HOW[command])


def command_of(name: str, args: dict) -> Optional[str]:
    """The command a call of ``name`` (one of ``CALLED_AS_TOOLS``) with
    ``args`` means, None when they do not say."""
    command = _NAMED[name]
    filled = {k: v for k, v in args.items() if v not in (None, "", [])}
    given = {str(k).casefold(): v for k, v in filled.items()}
    if len(given) < len(filled):
        return None
    if len(given) == 1:
        ((key, value),) = given.items()
        if key in _COMMAND_LINE and isinstance(value, str):
            words = _split(value)
            if words and words[0] == command:
                return value
            texts = _after_the_name(command, value, words)
        else:
            texts = value if isinstance(value, list) else [value]
    else:
        texts = _in_order(command, given)
    if not texts or any(isinstance(t, bool) or not isinstance(t, (str, int)) for t in texts):
        return None
    texts = [str(t) for t in texts]
    if any("\0" in t for t in texts) or not _fits(command, texts):
        return None
    return _written(command, texts)


def _split(line: str) -> list:
    try:
        return shlex.split(line)
    except ValueError:  # an apostrophe: a text, not a command line
        return []


def _after_the_name(command: str, value: str, words: list) -> list:
    if words and value.lstrip()[:1] in ("'", '"'):
        return words
    if command == DOC:
        file, _, last = value.rpartition(" ")
        if file and DOC_RANGE.fullmatch(last):
            return [file, last]
    return [value]


def _in_order(command: str, given: dict) -> Optional[list]:
    """Two arguments in the order of ``command``, by their names for a memory,
    by what they hold for a document."""
    if len(given) != 2:
        return None
    if command in (REMEMBER, NOTE):
        titles, details = given.keys() & _TITLE, given.keys() & _DETAIL
        if len(titles) > 1 or len(details) > 1 or not titles | details:
            return None
        first = min(titles) if titles else min(given.keys() - details)
        return [given[first], *(v for k, v in given.items() if k != first)]
    if command == DOC:
        return sorted(given.values(), key=_is_range)
    return None


def _is_range(value: Any) -> bool:
    return DOC_RANGE.fullmatch(str(value)) is not None


def _fits(command: str, texts: list) -> bool:
    if command in (REMEMBER, NOTE):
        return len(texts) <= 2
    if command == DOC:
        return [_is_range(t) for t in texts] in ([False], [False, True])
    return command == LOOK or len(texts) == 1


def _written(command: str, texts: list) -> str:
    dashed = any(t.startswith("-") for t in texts)
    if dashed and command in (REMEMBER, NOTE, FORGET):
        command = f"{command} --"
    elif dashed:  # a path
        texts = [re.sub("^-", "./-", t) for t in texts]
    return " ".join([command, *map(shlex.quote, texts)])
