"""Bound what one completion may do with tool calls, while it streams.

A model can write a valid call and go on with the next one, in the same
completion, without end: llama-server's tool grammar allows only another call
(or the end of the turn) after a call, so a model that would have written prose
there repeats its call instead. Measured on Qwen2.5 14B: two queries
alternating until the client leaves. The tools run when the completion ends, so
nothing runs, and the turn's recursion limit never applies: it is one model call.

``ToolCallBound`` sits between the server's stream and LangChain
(``Erudi_Chat_OpenAI._astream``). It holds each call back until its arguments
parse as JSON, then releases it whole, and asks for the stream to be cut on:

- a call already made in this completion (same tool, same arguments): the tools
  only read, so running it twice brings nothing;
- a call past ``MAX_CALLS_PER_COMPLETION``: what is dropped is not lost, the
  model reads the results next and can call again;
- arguments past the tool's bound without closing (``TOOL_ARGUMENT_CHARS``,
  ``MAX_ARGUMENT_CHARS`` for a tool with none): the call is dropped, never
  released. LangChain repairs partial JSON into a runnable call, which is
  why the bound never releases a call it cut.

A call whose arguments do not parse is still released as written when the
server itself moves past it: the next call starts, or the completion ends (its
length cap reached). That is the stock client's behaviour, LangChain repairing
or rejecting the arguments, but for one repair: arguments whose only fault is
a backslash JSON does not know (``\\(``, ``\\$``) are released as the JSON they
stand for (``src.core.json_escapes``), or the whole call would be lost.

A server that reports its calls once the generation is over (all of them in one
chunk, or with the finish reason: mlx_vlm.server, whose calls carry an
``index``) has nothing left to stop. The excess is dropped the same way and the
stream is read to its end, usage included.

The first call of a completion is named as soon as its name arrives (the
narration before it is then known not to be the answer), and its arguments
follow in a second chunk that LangChain merges with the first by ``index``.
LangChain's OpenAI client drops a streamed call that has no ``index`` key, so
every call that reaches the bound carries one; a call whose ``index`` is null
is released whole, in one chunk, since nothing would join its two halves.

It also recovers one call written as TEXT. Qwen2.5 sometimes opens its call with
another token than ``<tool_call>``; the server then sees prose, and the raw JSON
was the answer. Only an answer that OPENS with such a call, naming a tool this
request offers, closed by ``</tool_call>`` (the stream is then cut) or ending the
completion, is read as one; any other text goes through untouched. The answer is
held back only while it may still be such a call: once the value of its
``"name"`` cannot be an offered tool's, it streams. A JSON answer naming an
offered tool (``{"name": "web_search", "description": ...}``) is held to its end
or to that tool's bound, and a Stop during that hold loses it.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Iterable, Optional

from src.core.json_escapes import loads_with_shell_escapes

MAX_CALLS_PER_COMPLETION = 5
#: Most tools take a query or an expression; about a thousand tokens is far past
#: both, and half a minute of decoding on a slow machine.
MAX_ARGUMENT_CHARS = 4000
#: The shell's command holds the file it writes (``cat > file <<EOF``): about
#: 5,000 tokens, some 400 lines. A longer call could not be answered from
#: anyway: it stays in the turn's history, and would fill half of the 12,000-token
#: window a 4B model gets on a 16 GB computer.
TOOL_ARGUMENT_CHARS = {"bash": 20_000}

CUT_DUPLICATE = "duplicate call"
CUT_TOO_MANY = "too many calls"
CUT_ARGUMENTS = "arguments never closed"
CUT_WRITTEN_AS_TEXT = "call written as text"

_CLOSING_TAG = "</tool_call>"
# What an answer may open with and still be a call written as text: the token
# Qwen2.5 writes for ``<tool_call>``, then an object whose first key is
# ``"name"`` (its braces doubled as in #721), or the start of one. Any other
# JSON (an answer the user asked for in JSON) goes out as it streams.
_MAYBE_CALL = re.compile(
    r'\s*\u9046?\s*(?:\{\{?\s*(?:"(?:n(?:a(?:m(?:e(?:".*)?)?)?)?)?)?)?', re.DOTALL
)
_OPENING = re.compile(r"\s*\u9046?\s*")
# The value of that ``"name"`` so far: a string (closed or not), else anything
# that cannot open one.
_NAME_VALUE = re.compile(
    r'\s*\u9046?\s*\{\{?\s*"name"\s*:\s*(?:"((?:[^"\\]|\\.)*)(")?|(?=[^\s"]))', re.DOTALL
)


def offered_tool_names(tools: Optional[Iterable[Any]]) -> frozenset:
    """The names of a request's OpenAI-shaped ``tools``."""
    functions = (t.get("function") for t in tools or () if isinstance(t, dict))
    return frozenset(f["name"] for f in functions if isinstance(f, dict) and f.get("name"))


def _argument_bound(name: str) -> int:
    return TOOL_ARGUMENT_CHARS.get(name, MAX_ARGUMENT_CHARS)


def _json_object(raw: str) -> Optional[dict]:
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _repaired_object(raw: str) -> Optional[dict]:
    """``_json_object``, reading a backslash JSON does not know as itself: for
    a call that is over, never for one still being written."""
    try:
        value = loads_with_shell_escapes(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _text_bound(text: str) -> int:
    """How long an answer that opens like a call may be held back."""
    named = _NAME_VALUE.match(text)
    return _argument_bound(named.group(1) if named and named.group(2) else "")


def _names_no_offered_tool(text: str, names: frozenset) -> bool:
    """Whether ``text``, opening like a call, already names no offered tool."""
    named = _NAME_VALUE.match(text)
    if named is None:
        return False
    value = named.group(1)
    if value is None:
        return True
    if named.group(2):
        return value not in names
    return not any(name.startswith(value) for name in names)


def _call_in_text(text: str, names: frozenset) -> Optional[tuple]:
    """``(name, arguments)`` of the call ``text`` opens with, or ``None``."""
    body = _OPENING.sub("", text.split(_CLOSING_TAG, 1)[0], count=1).strip()
    call = _repaired_object(body)
    if call is None and body.startswith("{{") and body.endswith("}}"):
        # The doubled braces Qwen2.5's own template shows (#721).
        call = _repaired_object(body[1:-1]) or _repaired_object(body[1:])
    if call is None or call.get("name") not in names:
        return None
    arguments = call.get("arguments")
    return (call["name"], arguments) if isinstance(arguments, dict) else None


class _Call:
    def __init__(self, index: Any) -> None:
        self.index = index
        self.name = ""
        self.id: Optional[str] = None
        self.args = ""
        self.announced = False  # its name went out, its arguments did not
        self.settled = False  # released whole, or dropped

    def signature(self) -> str:
        parsed = _json_object(self.args)
        args = self.args if parsed is None else json.dumps(parsed, sort_keys=True)
        return " ".join(f"{self.name} {args}".casefold().split())


class ToolCallBound:
    """The state of one completion. ``feed`` every chunk; stop reading once
    ``cut`` is set, then emit ``closing()``. At a normal end, emit ``finish()``."""

    def __init__(self, tool_names: frozenset = frozenset()) -> None:
        self.cut: Optional[str] = None
        self.kept = 0
        self.dropped = 0
        # A call written as text was read as one.
        self.recovered = False
        self._names = tool_names
        self._calls: dict = {}
        self._current: Optional[_Call] = None
        self._last_key: Any = None
        self._seen: set = set()
        self._opening: Optional[list] = [] if tool_names else None
        self._opening_text = ""

    def feed(self, chunk: Any) -> list:
        """The chunks to emit for this one, in order."""
        message = getattr(chunk, "message", None)
        if message is None:
            return [chunk]
        if self._opening is None:
            return self._feed_calls(chunk)
        self._opening.append(chunk)
        self._opening_text += message.text
        ended = bool((chunk.generation_info or {}).get("finish_reason"))
        if _CLOSING_TAG in self._opening_text or ended:
            call = _call_in_text(self._opening_text, self._names)
            if call is not None:
                self._opening = None
                return self._recover(*call, ending=chunk if ended else None)
        if (
            _CLOSING_TAG not in self._opening_text
            and not message.tool_call_chunks
            and not ended
            and len(self._opening_text) <= _text_bound(self._opening_text)
            and _MAYBE_CALL.fullmatch(self._opening_text)
            and not _names_no_offered_tool(self._opening_text, self._names)
        ):
            # Blank so far (a role delta, reasoning): nothing to hold back.
            return [] if self._opening_text.strip() else self._release_opening()
        out = self._release_opening()
        self._opening = None
        return out

    def finish(self) -> list:
        """What a stream that ended by itself still owes."""
        if self._opening:
            call = _call_in_text(self._opening_text, self._names)
            if call is not None:
                self._opening = None
                return self._recover(*call, ending=self._chunk())
        out = self._release_opening() if self._opening else []
        return out + self._settle(self._current)

    def closing(self) -> list:
        """The end of a cut completion whose complete calls will run. Without
        one there is nothing to run, and the caller raises instead."""
        return [self._chunk(finish_reason="tool_calls")]

    def _release_opening(self) -> list:
        held, self._opening = self._opening or [], []
        return [out for chunk in held for out in self._feed_calls(chunk)]

    def _recover(self, name: str, arguments: dict, ending: Any = None) -> list:
        """The call written as text, then: the stream cut when it goes on, or
        ``ending`` (the chunk that ended it) without its text."""
        self.recovered = True
        call = _Call(0)
        call.name, call.id, call.args = name, uuid.uuid4().hex, json.dumps(arguments)
        out = self._settle(call)
        if ending is None:
            self.cut = CUT_WRITTEN_AS_TEXT
            return out
        message = ending.message.model_copy(update={"content": ""})
        info = {**(ending.generation_info or {}), "finish_reason": "tool_calls"}
        return out + [ending.model_copy(update={"message": message, "generation_info": info})]

    def _feed_calls(self, chunk: Any) -> list:
        fragments = chunk.message.tool_call_chunks
        ended = bool((chunk.generation_info or {}).get("finish_reason"))
        if not fragments:
            return (self._settle(self._current) if ended else []) + [chunk]
        out: list = []
        message = chunk.message
        if ended or message.content or message.additional_kwargs or message.usage_metadata:
            # The rest of the chunk goes out without its calls.
            bare = {"tool_call_chunks": [], "tool_calls": [], "invalid_tool_calls": []}
            out.append(chunk.model_copy(update={"message": message.model_copy(update=bare)}))
        generating = not ended and len(fragments) == 1
        for fragment in fragments:
            out += self._feed_fragment(fragment, generating)
            if self.cut:
                break
        if ended:
            out += self._settle(self._current)
        return out

    def _feed_fragment(self, fragment: dict, generating: bool) -> list:
        out: list = []
        index = fragment.get("index")
        # A server that numbers no call still gives each its own id.
        key = index if index is not None else fragment.get("id") or self._last_key
        self._last_key = key
        call = self._calls.get(key)
        if call is None:
            out += self._settle(self._current)
            call = self._calls[key] = self._current = _Call(index)
            if self.kept >= MAX_CALLS_PER_COMPLETION:
                self._drop(call, CUT_TOO_MANY, generating)
        call.name = call.name or fragment.get("name") or ""
        call.id = call.id or fragment.get("id")
        call.args += fragment.get("args") or ""
        if (
            not call.settled
            and "}" in (fragment.get("args") or "")
            and (_json_object(call.args) is not None)
        ):
            return out + self._settle(call, generating)
        if generating and len(call.args) > _argument_bound(call.name):
            self._drop(call, CUT_ARGUMENTS, generating)
        elif (
            not call.settled
            and not self._seen
            and call.name
            and not call.announced
            and call.index is not None
        ):
            # The first call is named at once: what the model wrote before it
            # is then known to be narration, not the answer.
            out.append(self._chunk(call))
            call.announced = True
        return out

    def _settle(self, call: Optional[_Call], generating: bool = False) -> list:
        """Release ``call`` whole, or drop it if it was already made."""
        if call is None or call.settled:
            return []
        if _json_object(call.args) is None:
            repaired = _repaired_object(call.args)
            if repaired is not None:
                call.args = json.dumps(repaired, ensure_ascii=False)
        signature = call.signature()
        if signature in self._seen:
            self._drop(call, CUT_DUPLICATE, generating)
            return []
        self._seen.add(signature)
        self.kept += 1
        call.settled = True
        return [self._chunk(call, args=call.args)]

    def _drop(self, call: _Call, reason: str, generating: bool) -> None:
        if not call.settled:
            # A call already released was counted as kept: it runs.
            call.settled = True
            self.dropped += 1
        if generating:
            self.cut = reason

    def _chunk(self, call: Optional[_Call] = None, args: str = "", finish_reason: str = "") -> Any:
        from langchain_core.messages import AIMessageChunk
        from langchain_core.messages.tool import tool_call_chunk
        from langchain_core.outputs import ChatGenerationChunk

        fragments = []
        if call is not None:
            fragments = [
                tool_call_chunk(
                    # LangChain concatenates what it merges: named once.
                    name=None if call.announced else call.name,
                    id=None if call.announced else call.id,
                    args=args,
                    index=call.index,
                )
            ]
        return ChatGenerationChunk(
            message=AIMessageChunk(content="", tool_call_chunks=fragments),
            generation_info={"finish_reason": finish_reason} if finish_reason else None,
        )
