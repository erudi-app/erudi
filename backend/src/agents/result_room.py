"""What a tool's result may take of what the window has left.

The results of a turn's own steps are never summarized while it runs: a model
that reads a long document part after part fills its window with them, and the
turn ended on an overflow, all its work lost. A result that would leave less than
``answer_reserve`` of the window is cut in its middle, and says so, so the model
still answers from what it read. Its end always stays: how a command ended, what
it changed, how to read on, the instruction lines of a search.

Used by the compaction middleware (``src.agents.runner``), which knows the
window, the request's fixed part and what a compaction could still free.
"""

from __future__ import annotations

from typing import Any

from src.agents.output_budget import OUTPUT_BUDGET_FLOOR_TOKENS
from src.agents.token_accounting import APPROX_CHARS_PER_TOKEN

# The end of a result, kept whatever the room: longer than the instruction
# lines a search result ends with (``src.agents.tools``).
KEPT_TAIL_CHARS = 800
CUT_NOTE = (
    "\n[... {count} characters left out here: this conversation's context window is nearly "
    "full. Do not read more: answer from what you have, and say what you could not read ...]\n"
)


def answer_reserve(window: int) -> int:
    """The tokens of ``window`` left for the answer and its next calls."""
    return max(2 * OUTPUT_BUDGET_FLOOR_TOKENS, window // 8)


def cut_to_room(text: str, room: int, weight: float) -> str:
    """``text`` within ``room`` tokens, at ``weight`` real tokens per chars/4;
    never under ``KEPT_TAIL_CHARS`` and the note."""
    chars = max(0, int(room * APPROX_CHARS_PER_TOKEN / weight))
    if len(text) <= max(chars, KEPT_TAIL_CHARS + len(CUT_NOTE)):
        return text
    head = max(0, chars - KEPT_TAIL_CHARS - len(CUT_NOTE))
    left_out = len(text) - head - KEPT_TAIL_CHARS
    return f"{text[:head]}{CUT_NOTE.format(count=left_out)}{text[-KEPT_TAIL_CHARS:]}"


def with_text(content: Any, cut) -> Any:
    """``content`` with ``cut`` applied to its text, its images untouched."""
    if isinstance(content, str):
        return cut(content)
    return [
        {**part, "text": cut(part["text"])}
        if isinstance(part, dict) and part.get("type") == "text"
        else part
        for part in content
    ]
