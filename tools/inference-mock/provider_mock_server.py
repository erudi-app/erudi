#!/usr/bin/env python3
"""A provider of cloud models that is not one: both protocols, on this computer.

    python3 provider_mock_server.py --port-file /tmp/provider.port [--journal requests.ndjson]

The OpenAI-compatible API is under ``/v1`` (base URL ``http://127.0.0.1:<port>/v1``;
chat completions, and the Responses API of OpenAI's own service),
the Anthropic-compatible one under ``/anthropic`` (base URL ``.../anthropic``). It is as
strict as the services it stands for: an unknown field, a sampling setting on the
Anthropic side, a ``thinking`` block, a message list that does not alternate, a tool
result without its call are a 400, so a request that passes here has the documented shape.

It answers ``KEY`` and nothing else (``--no-key``: a server without keys). The last user
message steers it with ``[CLOUD:name]`` or ``[CLOUD:name=value]``:

    tokens=N         the answer is ``tok1 ... tokN`` (default 5)
    think            some reasoning first
    tool=<name>      calls that tool; the call's arguments are args=<json>
    args=<json>      see ``tool``
    echo             the answer is the request, as JSON
    hold             writes one word, then waits for the client to leave
    status=N         HTTP N instead of an answer (429, 529...); code=<text> its error code
    cut              the connection drops after two words
    late=<type>      an error of that type after two words (``response.failed`` in
                     the Responses API, with that code)
    notools          HTTP 400 when the request has tools, as a model without them
    declined         the same, after two words
    long             the answer stops at the longest the model may write
    end              the connection closes cleanly after two words, the answer unfinished
    page             a login page in place of an answer
    effort=<level>   HTTP 400 for any other reasoning effort asked for
    decline          the provider's safety system declines, without a word

Stdlib only: the end-to-end launcher runs it with any Python. See README.md.
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import threading
import time
from pathlib import Path
from typing import Any, Optional

KEY = "sk-mock-provider-key-0000"
_DIRECTIVE = re.compile(r"\[CLOUD:([a-z]+)(?:=(\{.*?\}|[^\]]*))?\]", re.DOTALL)
_WINDOW = 32_000

# id, name, created, and what it is strict about.
MODELS = [
    {"id": "mock-large", "name": "Mock Large", "created": 1_790_000_600},
    {"id": "mock-small", "name": "Mock Small", "created": 1_790_000_500},
    # Refuses the optional fields, as older compatible servers do.
    {"id": "mock-strict", "name": "Mock Strict", "created": 1_790_000_400},
    # Wants its reasoning back on every assistant message, as DeepSeek does.
    {"id": "mock-reasoner", "name": "Mock Reasoner", "created": 1_790_000_300},
    # Reads no image, and says so only when it is sent one.
    {"id": "mock-blind", "name": "Mock Blind", "created": 1_790_000_200},
    {"id": "mock-old", "name": "Mock Old", "created": 1_790_000_100},
    {"id": "text-embedding-mock", "name": "Mock Embedding", "created": 1_790_000_900},
]
_KNOWN = {model["id"] for model in MODELS}
_OPTIONAL_OPENAI = {"stream_options", "reasoning_effort", "temperature", "top_p"}
_OPENAI_FIELDS = {"model", "messages", "stream", "tools", "tool_choice", "max_tokens"}
_ANTHROPIC_FIELDS = {
    "model",
    "max_tokens",
    "messages",
    "system",
    "stream",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
    "cache_control",
}


class Refusal(Exception):
    def __init__(self, status: int, message: str, *, type: str = "", code: str = "", param=None):
        super().__init__(message)
        self.status = status
        self.error = {
            "message": message,
            "type": type or "invalid_request_error",
            "code": code or None,
            "param": param,
        }


def directives(text: str) -> dict:
    return {name: value for name, value in _DIRECTIVE.findall(text)}


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text") or "" for part in content or [] if part.get("type") == "text")


def _has_image(messages: list) -> bool:
    return any(
        part.get("type") in ("image", "image_url")
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


# ------------------------------------------------------------------ the checks


def check_openai(body: dict) -> None:
    model = body.get("model")
    if model not in _KNOWN:
        raise Refusal(404, f"The model `{model}` does not exist", code="model_not_found")
    for field in body:
        if field in _OPTIONAL_OPENAI and model == "mock-strict":
            raise Refusal(400, f"Unsupported parameter: '{field}'", param=field)
        if field not in _OPENAI_FIELDS | _OPTIONAL_OPENAI:
            raise Refusal(400, f"Unknown parameter: '{field}'", param=field)
    if not body.get("stream"):
        raise Refusal(400, "This mock only streams")
    messages = body.get("messages") or []
    offered = {tool["function"]["name"] for tool in body.get("tools") or []}
    calls: set = set()
    for index, message in enumerate(messages):
        extra = set(message) - {"role", "content", "tool_calls", "tool_call_id", "name"}
        if model == "mock-reasoner":
            extra -= {"reasoning_content"}
            if message["role"] == "assistant" and "reasoning_content" not in message and offered:
                raise Refusal(
                    400, "The `reasoning_content` in the thinking mode must be passed back"
                )
        if extra:
            raise Refusal(400, f"messages[{index}]: unknown field {sorted(extra)}")
        calls |= {call["id"] for call in message.get("tool_calls") or []}
        if message["role"] == "tool" and _has_image([message]):
            raise Refusal(400, "Image URLs are only allowed for messages with role 'user'")
        if message["role"] == "tool" and message.get("tool_call_id") not in calls:
            raise Refusal(400, f"messages[{index}]: a tool result without its call")
    if model == "mock-blind" and _has_image(messages):
        raise Refusal(400, "This model does not support image input")


def check_anthropic(body: dict) -> None:
    for field in body:
        if field in ("temperature", "top_p", "top_k"):
            raise Refusal(400, f"{field}: not supported on this API version")
        if field not in _ANTHROPIC_FIELDS:
            raise Refusal(400, f"{field}: Extra inputs are not permitted")
    if body.get("model") not in _KNOWN:
        raise Refusal(404, f"model: {body.get('model')}", type="not_found_error")
    if not isinstance(body.get("max_tokens"), int) or body["max_tokens"] < 1:
        raise Refusal(400, "max_tokens: Field required")
    if not body.get("stream"):
        raise Refusal(400, "This mock only streams")
    if body["model"] == "mock-strict" and "cache_control" in body:
        raise Refusal(400, "cache_control: Extra inputs are not permitted")
    messages = body.get("messages") or []
    if not messages or messages[0]["role"] != "user":
        raise Refusal(400, "messages: first message must use the user role")
    open_calls: set = set()
    for index, message in enumerate(messages):
        if index and message["role"] == messages[index - 1]["role"]:
            raise Refusal(400, f"messages.{index}: roles must alternate")
        content = message["content"]
        if not content:
            raise Refusal(400, f"messages.{index}: all messages must have non-empty content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        results = {b["tool_use_id"] for b in blocks if b["type"] == "tool_result"}
        if results != open_calls:
            raise Refusal(400, f"messages.{index}: tool_use ids without their tool_result")
        open_calls = {b["id"] for b in blocks if b["type"] == "tool_use"}
        for block in blocks:
            if block["type"] in ("thinking", "redacted_thinking"):
                raise Refusal(
                    400,
                    f"messages.{index}: Invalid `signature` in `thinking` block. "
                    "The block is bound to a different conversation.",
                )
            if block["type"] == "text" and not block["text"].strip():
                raise Refusal(400, f"messages.{index}: text content blocks must be non-empty")
    if body["model"] == "mock-blind" and _has_image(messages):
        raise Refusal(400, "This model does not support image input")


_RESPONSES_FIELDS = {
    "model",
    "input",
    "stream",
    "store",
    "include",
    "reasoning",
    "tools",
    "tool_choice",
    "max_output_tokens",
    "temperature",
    "top_p",
}


def _sealed(model: str) -> str:
    return f"sealed-for-{model}"


def check_openai_rules(body: dict) -> None:
    """What OpenAI's own chat completions refuse of its recent models."""
    if body.get("tools") and body.get("reasoning_effort") != "none":
        raise Refusal(
            400,
            f"Function tools with reasoning_effort are not supported for {body['model']} in "
            "/v1/chat/completions. Please use /v1/responses instead.",
            param="reasoning_effort",
        )


def check_responses(body: dict) -> None:
    model = body.get("model")
    if model not in _KNOWN:
        raise Refusal(404, f"The model `{model}` does not exist", code="model_not_found")
    for field in body:
        if field not in _RESPONSES_FIELDS:
            raise Refusal(400, f"Unknown parameter: '{field}'", param=field)
        if model == "mock-strict" and field in ("reasoning", "include"):
            raise Refusal(400, f"Unsupported parameter: '{field}'", param=field)
    if not body.get("stream"):
        raise Refusal(400, "This mock only streams")
    if body.get("store") is not False:
        raise Refusal(400, "This mock keeps nothing: store must be false")
    if (body.get("reasoning") or {}).get("effort") == "none":
        raise Refusal(
            400,
            f"Unsupported value: 'none' is not supported with the '{model}' model.",
            code="unsupported_value",
            param="reasoning.effort",
        )
    for tool in body.get("tools") or []:
        if "name" not in tool or tool.get("strict") is not False:
            raise Refusal(400, "tools: a flat, not strict function is expected")
    items = body.get("input") or []
    parts = [p for i in items if isinstance(i.get("content"), list) for p in i["content"]]
    if model == "mock-blind" and any(part.get("type") == "input_image" for part in parts):
        raise Refusal(400, "This model does not support image input")
    calls: dict = {}
    thought = False
    for index, item in enumerate(items):
        kind = item.get("type")
        if kind == "reasoning":
            if item.get("encrypted_content") != _sealed(model):
                raise Refusal(
                    400,
                    "The encrypted content could not be verified.",
                    code="invalid_encrypted_content",
                )
            thought = True
        elif kind == "function_call":
            # The mock gives this id to a call it reasoned before.
            if item["call_id"].startswith("call_thought") and not thought:
                raise Refusal(400, f"input[{index}]: a function_call without its reasoning item")
            calls[item["call_id"]] = True
        elif kind == "function_call_output":
            if item["call_id"] not in calls:
                raise Refusal(400, f"input[{index}]: a tool result without its call")
            thought = False
        elif kind != "message" or item["role"] not in ("system", "developer", "user", "assistant"):
            raise Refusal(400, f"input[{index}]: unexpected item {kind}")


def _as_messages(items: list) -> list:
    """The items of a Responses request as chat messages, for ``plan_of``."""
    messages = []
    for item in items:
        content = item.get("content") or ""
        if isinstance(content, list):
            content = [{"type": "text", "text": part.get("text") or ""} for part in content]
        messages.append({"role": item.get("role") or item["type"], "content": content})
    return messages


# ------------------------------------------------------------------ the answer


def plan_of(body: dict) -> dict:
    """What to write, from the last message the user wrote."""
    messages = body["messages"]
    last = max(i for i, m in enumerate(messages) if m["role"] == "user" and _text_of(m["content"]))
    asked = directives(_text_of(messages[last]["content"]))
    status = asked.get("status")
    if status:
        raise Refusal(
            int(status),
            "Mock refusal",
            code=asked.get("code") or "",
            type={"429": "rate_limit_error", "529": "overloaded_error"}.get(status, "mock_error"),
        )
    if "notools" in asked and body.get("tools"):
        raise Refusal(400, f"{body['model']} does not support tools")
    effort = body.get("reasoning_effort") or (body.get("reasoning") or {}).get("effort")
    if "effort" in asked and effort not in (None, asked["effort"]):
        raise Refusal(
            400,
            f"Unsupported value: '{effort}' is not supported with the '{body['model']}' model. "
            f"Supported values are: '{asked['effort']}'.",
            code="unsupported_value",
            param="reasoning.effort" if "reasoning" in body else "reasoning_effort",
        )
    answered = len(messages) > last + 1
    words = [f"tok{n + 1}" for n in range(int(asked.get("tokens") or 5))]
    if "echo" in asked:
        words = json.dumps(body, ensure_ascii=False, sort_keys=True).split(" ")
    tool = asked.get("tool") if not answered else None
    return {
        "reasoning": ["Mock ", "reasoning."] if "think" in asked else [],
        "tool": tool,
        "args": asked.get("args") or "{}",
        "words": words[:2] if "declined" in asked else [] if tool or "decline" in asked else words,
        "hold": "hold" in asked,
        "cut": "cut" in asked,
        "late": asked.get("late"),
        "decline": "decline" in asked or "declined" in asked,
        "long": "long" in asked,
        "end": "end" in asked,
        "page": "page" in asked,
        "prompt_tokens": max(1, len(json.dumps(body)) // 4),
    }


def openai_chunks(body: dict, plan: dict):
    base = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": 1}
    base["model"] = body["model"]

    def chunk(delta: dict, finish: Optional[str] = None) -> dict:
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    for part in plan["reasoning"]:
        yield chunk({"reasoning_content": part})
    for index, word in enumerate(plan["words"]):
        yield chunk({"content": word if index == 0 else f" {word}"})
    finish = "stop"
    if plan["tool"]:
        finish = "tool_calls"
        call = {"index": 0, "id": f"call_{len(body['messages'])}", "type": "function"}
        yield chunk({"tool_calls": [{**call, "function": {"name": plan["tool"], "arguments": ""}}]})
        yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": plan["args"]}}]})
    if plan["decline"]:
        finish = "content_filter"
    if plan["long"]:
        finish = "length"
    yield chunk({}, finish)
    if (body.get("stream_options") or {}).get("include_usage"):
        usage = {"prompt_tokens": plan["prompt_tokens"], "completion_tokens": 5}
        usage["total_tokens"] = usage["prompt_tokens"] + 5
        yield {**base, "choices": [], "usage": usage}


def anthropic_events(body: dict, plan: dict):
    usage = {"input_tokens": plan["prompt_tokens"], "output_tokens": 1}
    message = {"id": "msg_mock", "type": "message", "role": "assistant", "model": body["model"]}
    message.update(content=[], stop_reason=None, stop_sequence=None, usage=usage)
    yield {"type": "message_start", "message": message}
    index = 0

    def block(start: dict, deltas: list):
        nonlocal index
        yield {"type": "content_block_start", "index": index, "content_block": start}
        for delta in deltas:
            yield {"type": "content_block_delta", "index": index, "delta": delta}
        yield {"type": "content_block_stop", "index": index}
        index += 1

    if plan["reasoning"]:
        deltas = [{"type": "thinking_delta", "thinking": part} for part in plan["reasoning"]]
        deltas.append({"type": "signature_delta", "signature": "c2lnbmF0dXJl"})
        yield from block({"type": "thinking", "thinking": "", "signature": ""}, deltas)
    if plan["words"]:
        words = [w if i == 0 else f" {w}" for i, w in enumerate(plan["words"])]
        yield from block(
            {"type": "text", "text": ""}, [{"type": "text_delta", "text": w} for w in words]
        )
    stop = "end_turn"
    if plan["tool"]:
        stop = "tool_use"
        call = {"type": "tool_use", "id": f"toolu_{len(body['messages'])}", "name": plan["tool"]}
        yield from block(
            {**call, "input": {}}, [{"type": "input_json_delta", "partial_json": plan["args"]}]
        )
    if plan["decline"]:
        stop = "refusal"
    if plan["long"]:
        stop = "max_tokens"
    delta = {"stop_reason": stop, "stop_sequence": None}
    yield {"type": "message_delta", "delta": delta, "usage": {**usage, "output_tokens": 5}}
    yield {"type": "message_stop"}


def responses_events(body: dict, plan: dict):
    response = {"id": "resp_mock", "object": "response", "created_at": 1, "model": body["model"]}
    response.update(status="in_progress", output=[], parallel_tool_calls=True, tools=[])
    response.update(tool_choice="auto")
    number = 0

    def event(kind: str, **fields: Any) -> dict:
        nonlocal number
        number += 1
        return {"type": kind, "sequence_number": number, **fields}

    yield event("response.created", response=response)
    index = 0
    if plan["reasoning"]:
        item = {"type": "reasoning", "id": "rs_mock", "summary": []}
        where = {"item_id": "rs_mock", "output_index": index, "summary_index": 0}
        yield event("response.output_item.added", output_index=index, item=item)
        part = {"type": "summary_text", "text": ""}
        yield event("response.reasoning_summary_part.added", part=part, **where)
        for text in plan["reasoning"]:
            yield event("response.reasoning_summary_text.delta", delta=text, **where)
        item = {
            **item,
            "summary": [{"type": "summary_text", "text": "".join(plan["reasoning"])}],
            "encrypted_content": _sealed(body["model"]),
        }
        yield event("response.output_item.done", output_index=index, item=item)
        index += 1
    if plan["words"]:
        where = {"item_id": "msg_mock", "output_index": index, "content_index": 0}
        item = {"type": "message", "id": "msg_mock", "role": "assistant", "content": []}
        item["status"] = "in_progress"
        yield event("response.output_item.added", output_index=index, item=item)
        for at, word in enumerate(plan["words"]):
            delta = word if at == 0 else f" {word}"
            yield event("response.output_text.delta", delta=delta, logprobs=[], **where)
        index += 1
    if plan["tool"]:
        kind = "thought" if plan["reasoning"] else "plain"
        call = {"type": "function_call", "id": "fc_mock", "name": plan["tool"], "arguments": ""}
        call["call_id"] = f"call_{kind}_{len(body['input'])}"
        yield event("response.output_item.added", output_index=index, item=call)
        where = {"item_id": "fc_mock", "output_index": index}
        yield event("response.function_call_arguments.delta", delta=plan["args"], **where)
    if plan["decline"]:
        where = {"item_id": "msg_mock", "output_index": index, "content_index": 0}
        yield event("response.refusal.delta", delta=" I cannot help with that.", **where)
    usage = {"input_tokens": plan["prompt_tokens"], "output_tokens": 5}
    usage["total_tokens"] = usage["input_tokens"] + 5
    usage["input_tokens_details"] = {"cached_tokens": 0, "cache_write_tokens": 0}
    usage["output_tokens_details"] = {"reasoning_tokens": 0}
    status = "incomplete" if plan["long"] else "completed"
    details = {"reason": "max_output_tokens"} if plan["long"] else None
    ended = {**response, "status": status, "usage": usage, "incomplete_details": details}
    yield event(f"response.{status}", response=ended)


def _is_word(event: dict) -> bool:
    if event.get("type") == "response.output_text.delta":
        return True
    if event.get("type") == "content_block_delta":
        return event["delta"]["type"] == "text_delta"
    choices = event.get("choices") or [{}]
    return bool((choices[0].get("delta") or {}).get("content"))


# ------------------------------------------------------------------ the server


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "Provider_Mock"

    def log_message(self, *args) -> None:
        pass

    def address_string(self) -> str:
        return self.client_address[0]

    def do_GET(self) -> None:
        self._note("GET", None)
        path, _, query = self.path.partition("?")
        anthropic = path.startswith("/anthropic")
        if path not in ("/v1/models", "/anthropic/v1/models") or not self.server.lists:
            return self._json(404, {"error": {"message": "Not found", "type": "not_found_error"}})
        if not self._authorized(anthropic):
            return self._refuse(
                Refusal(401, "Incorrect API key", code="invalid_api_key"), anthropic
            )
        if self.server.redirect_to:
            self.send_response(302)
            self.send_header("Location", self.server.redirect_to)
            self.send_header("Content-Length", "0")
            return self.end_headers()
        # Two pages, so that a reader that stops at the first one is seen.
        half = 4
        second = "after" in query
        page = MODELS[half:] if second else MODELS[:half]
        entries = [_anthropic_model(m) if anthropic else _openai_model(m) for m in page]
        body = {"object": "list", "data": entries, "has_more": not second}
        self._json(200, {**body, "last_id": entries[-1]["id"]})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw)
        self._note("POST", body)
        anthropic = self.path == "/anthropic/v1/messages"
        responses = self.path == "/v1/responses"
        try:
            if not (anthropic or responses or self.path == "/v1/chat/completions"):
                raise Refusal(404, "Not found", type="not_found_error")
            if not self._authorized(anthropic):
                raise Refusal(401, f"Incorrect API key provided: {self._key()}")
            if responses:
                check_responses(body)
                plan = plan_of({**body, "messages": _as_messages(body["input"])})
            else:
                (check_anthropic if anthropic else check_openai)(body)
                if self.server.openai_rules and not anthropic:
                    check_openai_rules(body)
                plan = plan_of(body)
        except Refusal as refusal:
            return self._refuse(refusal, anthropic)
        if plan["page"]:
            return self._page()
        write = responses_events if responses else anthropic_events if anthropic else openai_chunks
        self._stream(write(body, plan), plan, anthropic or responses)

    def _page(self) -> None:
        raw = b"<html><body>Sign in to this network</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _stream(self, events, plan: dict, named: bool) -> None:
        """``named``: each event has its name, as on Anthropic's side and in
        the Responses API; chat completions end on ``[DONE]`` instead."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        # Chunked, so that a connection that drops is not a normal end.
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        words = 0
        try:
            for event in events:
                self._event(event, named)
                words += _is_word(event)
                if words == 1 and plan["hold"]:
                    self._until_the_client_leaves()
                    return
                if words == 2 and plan["cut"]:
                    return
                if words == 2 and plan["end"]:
                    break
                if words == 2 and plan["late"]:
                    error = {"type": plan["late"], "message": "Mock failure midway"}
                    late = {"type": "error", "error": error} if named else {"error": error}
                    if self.path == "/v1/responses":
                        error = {"code": plan["late"], "message": error["message"]}
                        failed = {"id": "resp_mock", "status": "failed", "error": error}
                        late = {"type": "response.failed", "response": failed}
                    self._event(late, named)
                    break
            else:
                if not named:
                    self._chunk(b"data: [DONE]\n\n")
            self._chunk(b"")
        except ConnectionError:  # which one depends on the system
            self.server.left.set()

    def _until_the_client_leaves(self) -> None:
        for _ in range(600):
            time.sleep(0.05)
            self._chunk(b": still here\n\n")

    def _event(self, event: dict, named: bool) -> None:
        name = f"event: {event['type']}\n" if named else ""
        self._chunk(f"{name}data: {json.dumps(event)}\n\n".encode())

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def _key(self) -> str:
        return (self.headers.get("Authorization") or "").removeprefix("Bearer ")

    def _authorized(self, anthropic: bool) -> bool:
        if self.server.key is None:
            return True
        # A gateway that reads only this header is common on that side.
        sent = self.headers.get("x-api-key") if anthropic else self._key()
        return sent == self.server.key

    def _refuse(self, refusal: Refusal, anthropic: bool) -> None:
        error = refusal.error
        if anthropic:
            kinds = {401: "authentication_error", 402: "billing_error"}
            error = {"type": kinds.get(refusal.status, error["type"]), "message": error["message"]}
            return self._json(refusal.status, {"type": "error", "error": error})
        self._json(refusal.status, {"error": error})

    def _json(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        # The clients retry a 429 and a 5xx: not twice in every test.
        self.send_header("x-should-retry", "false")
        self.end_headers()
        self.wfile.write(raw)

    def _note(self, method: str, body: Optional[dict]) -> None:
        self.server.note(
            {"method": method, "path": self.path, "headers": dict(self.headers), "body": body}
        )


def _openai_model(model: dict) -> dict:
    return {"id": model["id"], "object": "model", "created": model["created"], "owned_by": "mock"}


def _anthropic_model(model: dict) -> dict:
    yes, no = {"supported": True}, {"supported": False}
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(model["created"]))
    levels = {level: yes for level in ("low", "medium", "high", "max")}
    return {
        "type": "model",
        "id": model["id"],
        "display_name": model["name"],
        "created_at": created,
        "max_input_tokens": _WINDOW,
        "max_tokens": 8_000,
        "capabilities": {
            "image_input": no if model["id"] == "mock-small" else yes,
            "effort": {"supported": True, **levels, "xhigh": no},
            "thinking": {"supported": True, "types": {"adaptive": yes, "disabled": no}},
        },
    }


class Provider_Mock(http.server.ThreadingHTTPServer):
    """The server. ``requests`` is everything it was asked; ``left`` is set
    when a client closed an answer it was still being sent."""

    daemon_threads = True

    def server_bind(self) -> None:
        # No reverse DNS lookup (HTTPServer names itself with socket.getfqdn,
        # about 30 s on GitHub's hosted macOS runners): the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def __init__(self, port: int = 0, *, key: Optional[str] = KEY, journal: Optional[Path] = None):
        super().__init__(("127.0.0.1", port), Handler)
        self.key = key
        self.journal = journal
        self.requests: list = []
        self.left = threading.Event()
        # For the tests: a provider without a list, one that redirects, one that
        # refuses what OpenAI's chat completions do.
        self.openai_rules = False
        self.lists = True
        self.redirect_to: Optional[str] = None

    @property
    def openai_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"

    @property
    def anthropic_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/anthropic"

    def note(self, request: dict) -> None:
        self.requests.append(request)
        if self.journal is not None:
            shown = {k: v for k, v in request.items() if k != "headers"}
            with self.journal.open("a", encoding="utf-8") as file:
                file.write(json.dumps(shown, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", type=Path, help="written once the server listens")
    parser.add_argument("--journal", type=Path, help="one JSON line per request, no header")
    parser.add_argument("--no-key", action="store_true")
    args = parser.parse_args()
    server = Provider_Mock(args.port, key=None if args.no_key else KEY, journal=args.journal)
    if args.port_file:
        args.port_file.write_text(str(server.server_port), encoding="utf-8")
    server.serve_forever()


if __name__ == "__main__":
    main()
