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
from src.agents.token_accounting import APPROX_CHARS_PER_TOKEN, counter_weight
from src.shell.effects import CHANGED_CHARS, IN_THE_TRASH

# The end of a result, kept whatever the room: what a command says last (the
# list of its changes with the words around its names, the note on the Trash, its
# exit code), longer than the instruction lines a search ends with.
KEPT_TAIL_CHARS = CHANGED_CHARS + len(IN_THE_TRASH) + 200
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


def within_room(content: Any, room: int, measured: float) -> Any:
    """A result's ``content`` within ``room`` tokens, shared between its texts;
    its images are left as they are. ``measured``: the real tokens per chars/4
    of the last request (0: not known), when a text's own estimate is lower."""
    from langchain_core.messages import HumanMessage

    if isinstance(content, str):
        return cut_to_room(content, room, max(measured, counter_weight(HumanMessage(content))))
    texts = [i for i, part in enumerate(content) if _is_text(part)]
    return [
        {**part, "text": within_room(part["text"], room // len(texts), measured)}
        if i in texts
        else part
        for i, part in enumerate(content)
    ]


def _is_text(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "text"
