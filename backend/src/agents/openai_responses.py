"""The Responses API of the OpenAI protocol, in the shape of a chat answer.

A host of ``src.cloud.model.RESPONSES_HOSTS`` is asked through it. LangChain
writes the request; its events are read here, one chunk of the shape every
model gives for each: text as a string, tool call chunks, the reasoning's
summary in ``additional_kwargs["reasoning_content"]``, a ``finish_reason``.

Nothing is stored at the provider (``store: false``), so what the model thought
comes back encrypted, whole, in ``additional_kwargs[REASONING_ITEMS]``. The API
wants it again with the results of the tools it called (``give_items_back``).
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from src.agents.mid_turn import bounds_a_turn
from src.agents.reasoning_stream import REASONING_KWARG
from src.cloud.failures import Refusal_Answer

# The encrypted reasoning of an answer: ``[{"from": <model>, "item": <item>}]``.
REASONING_ITEMS = "reasoning_items"

_INCOMPLETE = {"max_output_tokens": "length", "content_filter": "content_filter"}


class Events:
    """The events of one answer, read into chunks of message."""

    def __init__(self, origin: str):
        self.origin = origin
        self._called = False
        self._refused = False
        self._summaries = 0

    def read(self, event: Any) -> Optional[dict]:
        """The fields of the chunk ``event`` makes, None for one that says
        nothing new; an error it carries is raised."""
        kind = event.type
        if kind == "response.output_text.delta":
            return {"content": event.delta}
        if kind == "response.refusal.delta":
            self._refused = True
            return {"content": event.delta}
        if kind == "response.reasoning_summary_part.added":
            self._summaries += 1
            return _thought("\n\n") if self._summaries > 1 else None
        if kind == "response.reasoning_summary_text.delta":
            return _thought(event.delta)
        if kind == "response.output_item.added" and event.item.type == "function_call":
            self._called = True
            return _call(event.output_index, name=event.item.name, id=event.item.call_id, args="")
        if kind == "response.function_call_arguments.delta":
            return _call(event.output_index, args=event.delta)
        if kind == "response.output_item.done" and event.item.type == "reasoning":
            item = event.item.model_dump(exclude_none=True, mode="json")
            if not item.get("encrypted_content"):
                return None
            return {"additional_kwargs": {REASONING_ITEMS: [{"from": self.origin, "item": item}]}}
        if kind in ("response.completed", "response.incomplete"):
            return self._end(event.response)
        if kind == "response.failed":
            error = event.response.error
            raise Refusal_Answer(None, error.model_dump() if error else {"code": "server_error"})
        if kind == "error":
            raise Refusal_Answer(
                None,
                {"code": event.code or "server_error", "message": event.message},
            )
        return None

    def _end(self, response: Any) -> dict:
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None)
        if reason:
            finish = _INCOMPLETE.get(reason, "length")
        elif self._refused:
            finish = "content_filter"
        else:
            finish = "tool_calls" if self._called else "stop"
        return {
            "content": "",
            "response_metadata": {"finish_reason": finish},
            "usage_metadata": _usage(response.usage),
            "chunk_position": "last",
        }


def _thought(text: str) -> dict:
    return {"additional_kwargs": {REASONING_KWARG: text}}


def _call(index: int, **fields: Any) -> dict:
    return {
        "tool_call_chunks": [
            {"type": "tool_call_chunk", "name": None, "id": None, "index": index, **fields}
        ]
    }


def _usage(usage: Any) -> Optional[dict]:
    if usage is None:
        return None
    read = getattr(usage.input_tokens_details, "cached_tokens", 0) or 0
    thought = getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "input_token_details": {"cache_read": read},
        "output_token_details": {"reasoning": thought},
    }


def items_to_give_back(messages: list, origin: str) -> list[tuple[str, list]]:
    """The encrypted reasoning the answer under way needs: for each message of
    ``origin`` that called tools since the user's last question, the id of its
    first call and its items. What came before that question is not sent: an
    edit, a compaction or another model may have changed what it was about."""
    start = max((i for i, m in enumerate(messages) if bounds_a_turn(m)), default=-1)
    found = []
    for message in messages[start + 1 :]:
        kept = getattr(message, "additional_kwargs", {}).get(REASONING_ITEMS) or []
        items = [entry["item"] for entry in kept if entry.get("from") == origin]
        calls = getattr(message, "tool_calls", None)
        if items and calls:
            found.append((calls[0]["id"], items))
    return found


def give_items_back(request_input: list, found: Iterable[tuple[str, list]]) -> None:
    """Put them where they were written: before the text and the calls of
    their message."""
    for call_id, items in found:
        for at, entry in enumerate(request_input):
            if entry.get("type") == "function_call" and entry.get("call_id") == call_id:
                before = request_input[at - 1] if at else {}
                at -= before.get("role") == "assistant"
                request_input[at:at] = items
                break


def frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)
