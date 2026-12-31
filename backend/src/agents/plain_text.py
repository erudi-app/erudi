"""Text somebody else wrote, made fit for the prompt.

A title of a memory, the description of a skill or of an MCP tool: Erudi puts them in
the instructions the model reads, so they must open neither a line, a section nor a turn there.
"""

from __future__ import annotations

from src.memory.files import visible

# The characters the chat templates build their markers from.
_MARKERS = str.maketrans({"<": "(", ">": ")", "[": "(", "]": ")", "|": "/", "`": "'"})


def one_line(text: str, limit: int) -> str:
    """``text`` on one line of ``limit`` characters at most, what does not show
    left out and the templates' markers replaced."""
    text = " ".join(visible(text).split()).translate(_MARKERS)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."
