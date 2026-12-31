"""Text somebody else wrote, made fit for the prompt.

A title of a memory, the description of a skill or of an MCP tool: Erudi puts them in
the instructions the model reads, so they must open neither a line, a section nor a turn there.
What an MCP tool answers keeps its lines, and opens no turn either.
"""

from __future__ import annotations

import re

from src.memory.files import visible

# The characters the chat templates build their markers from.
_MARKERS = str.maketrans({"<": "(", ">": ")", "[": "(", "]": ")", "|": "/", "`": "'"})
# The markers themselves, in a text whose brackets mean something: ``<|im_end|>`` (and its
# full-width bars), ``<start_of_turn>``, ``</s>``, ``[INST]``.
_MARKER = re.compile(
    r"<[|\uff5c]|[|\uff5c]>|</?\w{1,40}_\w{1,40}>|</?(?:s|bos|eos|pad|unk|think)>"
    r"|\[/?[A-Z]+(?:_[A-Z]+)*\]"
)


def one_line(text: str, limit: int) -> str:
    """``text`` on one line of ``limit`` characters at most, what does not show
    left out and the templates' markers replaced."""
    text = " ".join(visible(text).split()).translate(_MARKERS)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def without_markers(text: str) -> str:
    """``text`` with its lines, its brackets and its code, what does not show left
    out and the brackets of a template's marker replaced."""
    return _MARKER.sub(lambda found: found[0].translate(_MARKERS), visible(text))


def is_plain(name: str) -> bool:
    """Whether a name can be shown to the model as it is."""
    return without_markers(name) == name and "\n" not in name and "\t" not in name
