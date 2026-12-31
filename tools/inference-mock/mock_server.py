"""The inference mock: a scripted stand-in for ``llama-server`` and ``mlx_vlm.server``.

The end-to-end suites drive the packaged app with its inference children
replaced by this process (plan #739, layer 1). Only the child is replaced: the
backend, the engine, the probes, the SSE parser, the generation lock, the
persistence and the UI run for real. The seams that start it live in the
backend (``src/seams``, smoke builds only); this file is test tooling and is
never shipped in a release.

Standard library only: in a frozen smoke build the MLX child runs this file
with ``runpy``, against the modules the PYZ carries (``backend/
pyi_build_flags.py`` hidden-imports what this file imports).

Modes, chosen by the argv the seam hands over (``README.md``):

* **llama** (``-m <gguf>``): ``ERUDI_MOCK_INFERENCE_ARGV`` puts this file in
  place of ``llama-server``; the argv is ``_full_spawn_argv``'s, flag for flag.
  ``GET /health`` is public, every other route needs the ``--api-key``.
* **mlx** (``--model <dir>``): ``ERUDI_MOCK_MLX_SERVER``; the argv is
  ``MLX_Engine._spawn_child``'s plus the runner's ``--erudi-*`` parameters.
  Every route needs the key, ``/health`` included.
* **mlx-embeddings** (``--embedding-model <dir>``): ``ERUDI_MOCK_MLX_EMBEDDER``;
  ``POST /v1/embeddings`` served by the existing embeddings double
  (``backend/tests/fixtures/fake_llama_embedding_server.py``).
* **list-devices** (``--list-devices`` alone): what the CUDA engine runs
  before a Windows spawn; prints one device and exits 0.

An argv flag this file does not know exits 2: a change to the real spawn argv
fails here first.

What a chat turn answers is scripted by directives written in the user's
message, ``[MOCK:name]`` or ``[MOCK:name=value]``. The turn's message (the
"carrier") is the last ``user`` message that carries a directive; a message
sent while the model answers (a slipped message) never carries one, by the
convention of the specs. The mock keeps no state between requests: the same
request always gets the same answer, so a regenerate replays its holds and a
restarted mock has no phantom hold.
"""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import importlib.util
import itertools
import json
import math
import os
import re
import select
import socket
import socketserver
import struct
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

# --------------------------------------------------------------------------
# Constants shared with the backend (held to it by backend/tests/test_inference_mock.py)
# --------------------------------------------------------------------------

#: The variable naming the control directory of the token holds.
CONTROL_DIR_ENV = "ERUDI_MOCK_CONTROL_DIR"

#: How long an unreleased hold waits before it cuts the connection. Well
#: below Erudi's first-chunk watchdog floor (``chat_model.FIRST_CHUNK_FLOOR_S``,
#: 120 s, counted from before the request is sent), so a forgotten hold always
#: ends as a cut connection, never as the watchdog's timeout turn.
HOLD_TIMEOUT_S = 90.0

#: The readiness probe's chat-ping and the MLX barrier send exactly this
#: (``BaseChatServerEngine._probe_ready``, ``MLX_Engine._send_barrier``):
#: answered at once, directives never read.
PING_MESSAGES = [{"role": "user", "content": "ping"}]
PING_MAX_TOKENS = 1

#: How a directive is written in an answer that reproduces the request
#: (``echo-history``, the summaries): inert, so an echo never scripts a turn.
INERT_DIRECTIVE = "[mock:"

#: Bounded retries of a file operation Windows refuses for a moment
#: (``PermissionError`` while another process has the file open).
FILE_RETRY_ATTEMPTS = 40
FILE_RETRY_DELAY_S = 0.025

#: What a client that went away looks like on a socket, on every OS.
_DISCONNECT_ERRNOS = {
    code
    for code in (
        errno.EPIPE,
        errno.ECONNRESET,
        errno.ECONNABORTED,
        errno.ENOTCONN,
        getattr(errno, "ESHUTDOWN", None),
        getattr(errno, "WSAECONNRESET", None),
        getattr(errno, "WSAECONNABORTED", None),
        getattr(errno, "WSAESHUTDOWN", None),
    )
    if code is not None
}
_DISCONNECT_WINERRORS = {10053, 10054, 10058}

#: The two title templates (``ConversationService._build_title_prompt_text``).
TITLE_MARKERS = ("You are a very-short-title generator", "You are a TITLE generator")

#: The compaction request's opening sentence (``runner.SUMMARY_PROMPT``) and
#: the line that introduces the summarized pool.
SUMMARY_SIGNAL = "Summarize the conversation below for the assistant's own memory."
SUMMARY_POOL_MARKER = "\nConversation:\n"

#: The summary a compaction leaves in the history, as a user-role message
#: (``runner.SUMMARY_MESSAGE_PREFIX``): never a carrier.
SUMMARY_MESSAGE_PREFIX = "Here is a summary of the conversation to date:\n\n"

#: How the note the backend adds after a slipped message opens
#: (``mid_turn.PENDING_NOTE_OPENING``): it quotes the turn's messages, their
#: directives included, and scripts nothing.
PENDING_NOTE_OPENING = "[You have not answered my earlier messages yet."

#: The answer to a title request.
TITLE_TEXT = "Mock Title"

#: How an image part is written in an echo (``echo-history``, ``echo-summary``).
IMAGE_ECHO = "<image_url>"

#: llama.cpp's Qwen-VL projectors (``clip.cpp``): merge size, and the tokens
#: an image costs at least and at most. Held to the backend's own table
#: (``src.engines.image_tokens``) by ``backend/tests/test_inference_mock.py``.
QWEN_PROJECTORS = {
    "qwen2vl_merger": (2, 8, 4096),
    "qwen2.5vl_merger": (2, 8, 4096),
    "qwen3vl_merger": (2, 8, 4096),
}

#: The model types mlx-vlm serves one image per request (its
#: ``prompt_utils.SINGLE_IMAGE_ONLY_MODELS``, which raises on a second image):
#: held to the installed mlx-vlm by ``backend/tests/test_inference_mock.py``
#: where mlx-vlm is installed (macOS).
SINGLE_IMAGE_MODEL_TYPES = frozenset(
    {
        "bunny-llama",
        "falcon_ocr",
        "llava-qwen2",
        "llava_next",
        "mllama",
        "multi_modality",
        "paligemma",
    }
)

#: The tool ``tool-hold`` calls when the message names none with ``tool=``.
DEFAULT_HOLD_TOOL = "calculator"

#: Tokens of a text answer without ``[MOCK:tokens=N]``.
DEFAULT_TOKENS = 8

#: The reasoning ``[MOCK:think]`` streams before the answer.
THINK_CHUNKS = ("Mock", " reasoning", " before", " the", " answer.")

#: The text ``[MOCK:narrate]`` writes before the call of a tool hop, as
#: content: what a model says before it calls a tool.
NARRATE_CHUNKS = ("Mock", " narration", " before", " the", " call.")

#: llama-server's fallback template when the GGUF carries none (ChatML).
CHATML_TEMPLATE = (
    "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + "
    "message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

#: What ``--list-devices`` prints: llama-server's format, one CUDA device.
#: The engine parses the ``CUDA0`` line (``cuda_memory.list_devices_memory_mib``).
LIST_DEVICES_OUTPUT = (
    "Available devices:\n  CUDA0: Erudi inference mock (8192 MiB, 8192 MiB free)\n"
)

_DIRECTIVE_RE = re.compile(r"\[MOCK:([^\]]*)\]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]+")
_TOOL_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DELAY_RE = re.compile(r"(\d+)ms")
_ID_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
#: The existing embeddings double, reused by the mlx-embeddings mode.
EMBEDDINGS_DOUBLE = _REPO / "backend" / "tests" / "fixtures" / "fake_llama_embedding_server.py"
#: e5 vectors recorded from the real MLX embedding child.
MLX_EMBEDDING_REFERENCE = _REPO / "backend" / "tests" / "fixtures" / "e5_reference_vectors.json"


class UsageError(Exception):
    """An argv this mock does not accept (exit 2)."""


class DirectiveError(Exception):
    """A directive this mock does not understand (HTTP 400)."""


# --------------------------------------------------------------------------
# Directives and the reading rule (pure: no I/O)
# --------------------------------------------------------------------------


def content_text(content: Any) -> str:
    """The text of a message's ``content``: a string, or the text parts of a
    list joined by newlines; any other part contributes nothing."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(t for t in texts if isinstance(t, str))
    return ""


def sent_text(message: Dict[str, Any]) -> str:
    """The text of ``message`` as it was sent: without the note the backend
    adds after a slipped message."""
    text, note, _ = content_text(message.get("content")).partition(PENDING_NOTE_OPENING)
    return text.rstrip() if note else text


def is_summary_message(message: Dict[str, Any]) -> bool:
    """The summary a compaction left in the history (a ``user`` message)."""
    return SUMMARY_MESSAGE_PREFIX in content_text(message.get("content"))


def select_carrier(messages: List[Dict[str, Any]]) -> Optional[int]:
    """The index of the turn's message: the last ``user`` message carrying a
    ``[MOCK:`` directive (a compaction summary and the note after a slipped
    message never count), or ``None``."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "user" or is_summary_message(message):
            continue
        if "[MOCK:" in sent_text(message):
            return index
    return None


_FLAG_DIRECTIVES = ("think", "echo-history", "echo-summary", "tool-loop", "narrate")
#: ``[MOCK:error=...]``: ``oom`` (a 500, no real equivalent) and ``overflow``
#: (llama-server's ``exceed_context_size_error``).
ERRORS = ("oom", "overflow")
_VALUE_DIRECTIVES = ("tokens", "delay", "error", "tool", "tool-hold", "answer-hold")


def parse_directives(text: str) -> Dict[str, Any]:
    """Every directive in ``text``, by name, with its validated value.

    ``tokens`` -> int, ``delay`` -> seconds (float), ``error`` -> ``"oom"``,
    ``tool`` -> a tool name, ``tool-hold``/``answer-hold`` -> a token, and the
    flags (``think``, ``echo-history``, ``echo-summary``, ``tool-loop``, ``narrate``) ->
    ``True``. An unknown name, a bad value or a repeated name raises ``DirectiveError``.
    """
    found: Dict[str, Any] = {}
    for match in _DIRECTIVE_RE.finditer(text):
        body = match.group(1)
        name, sep, value = body.partition("=")
        if name in found:
            raise DirectiveError(f"directive {name!r} given twice")
        if name in _FLAG_DIRECTIVES:
            if sep:
                raise DirectiveError(f"directive {name!r} takes no value")
            found[name] = True
            continue
        if name not in _VALUE_DIRECTIVES:
            raise DirectiveError(f"unknown directive [MOCK:{body}]")
        if not sep or not value:
            raise DirectiveError(f"directive {name!r} needs a value")
        if name == "tokens":
            if not value.isdigit():
                raise DirectiveError(f"tokens={value!r} is not a count")
            found[name] = int(value)
        elif name == "delay":
            delay = _DELAY_RE.fullmatch(value)
            if delay is None:
                raise DirectiveError(f"delay={value!r} is not <N>ms")
            found[name] = int(delay.group(1)) / 1000.0
        elif name == "error":
            if value not in ERRORS:
                raise DirectiveError(f"error={value!r}: the errors are {', '.join(ERRORS)}")
            found[name] = value
        elif name == "tool":
            if not _TOOL_NAME_RE.fullmatch(value):
                raise DirectiveError(f"tool={value!r} is not a tool name")
            found[name] = value
        else:
            if not _TOKEN_RE.fullmatch(value):
                raise DirectiveError(f"{name}={value!r}: a token is [A-Za-z0-9_-]+")
            found[name] = value
    if "tool-hold" in found and found.get("tool-hold") == found.get("answer-hold"):
        raise DirectiveError("tool-hold and answer-hold need distinct tokens")
    if "tool-loop" in found and not {"tool", "tool-hold"} & set(found):
        raise DirectiveError("tool-loop needs tool= or tool-hold=")
    if "narrate" in found and not {"tool", "tool-hold"} & set(found):
        raise DirectiveError("narrate needs tool= or tool-hold=")
    return found


def inert(text: str) -> str:
    """``text`` with every directive written inert (``[mock:``)."""
    return text.replace("[MOCK:", INERT_DIRECTIVE)


def strip_directives(text: str) -> str:
    return " ".join(_DIRECTIVE_RE.sub(" ", text).split())


def _directive_segment(text: str) -> str:
    """The paragraph of ``text`` that holds the first directive, without the
    directives: the user's own words even when the system prompt was folded
    into the message or a knowledge-base block merged with it."""
    for segment in text.split("\n\n"):
        if "[MOCK:" in segment:
            return strip_directives(segment)
    return strip_directives(text)


def tool_call_id(messages: List[Dict[str, Any]], carrier_text: str) -> str:
    """Nine alphanumeric characters (the strict templates' rule), the same
    for the same request."""
    digest = hashlib.sha256(f"{len(messages)}:{carrier_text}".encode("utf-8")).digest()
    return "".join(_ID_ALPHABET[b % len(_ID_ALPHABET)] for b in digest[:9])


def tool_arguments(tool: Dict[str, Any], query: str) -> Dict[str, Any]:
    """Arguments for ``tool`` from its JSON schema: ``expression`` gets a
    computable one, every other string the user's words, numbers 1, booleans
    true. Only the required properties when the schema names some."""
    parameters = tool.get("parameters") or {}
    properties = parameters.get("properties") or {}
    required = parameters.get("required") or sorted(properties)
    arguments: Dict[str, Any] = {}
    for name in sorted(required):
        kind = (properties.get(name) or {}).get("type")
        if name == "expression":
            arguments[name] = "6*7"
        elif kind == "string":
            arguments[name] = query or "mock query"
        elif kind in ("integer", "number"):
            arguments[name] = 1
        elif kind == "boolean":
            arguments[name] = True
        else:
            arguments[name] = None
    return arguments


def _content_repr(content: Any) -> str:
    if isinstance(content, str):
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, list):
        parts = []
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else type(part).__name__
            if kind == "text":
                parts.append(json.dumps(part.get("text", ""), ensure_ascii=False))
            else:
                parts.append(f"<{kind}>")  # an image part reads IMAGE_ECHO
        return " + ".join(parts) if parts else "[]"
    return json.dumps(content, ensure_ascii=False)


def echo_history(body: Dict[str, Any]) -> str:
    """The request as the mock received it, one line per message: role,
    content (JSON-quoted, so a newline stays on its line), tool calls and
    their ids. Deterministic: the same request, the same text."""
    tools = body.get("tools") or []
    names = [((t.get("function") or {}).get("name") or "?") for t in tools]
    lines = ["[echo-history]", "tools: " + (", ".join(names) if names else "none")]
    for index, message in enumerate(body.get("messages") or []):
        role = message.get("role")
        line = f"#{index} {role}"
        if role == "tool":
            line += f" id={message.get('tool_call_id')}"
        line += ": " + _content_repr(message.get("content"))
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            line += (
                f" tool_call={function.get('name')} {function.get('arguments')} id={call.get('id')}"
            )
        lines.append(line)
    return inert("\n".join(lines))


def summary_pool(prompt: str) -> str:
    """The summarized messages of a compaction request."""
    _, sep, pool = prompt.partition(SUMMARY_POOL_MARKER)
    return pool if sep else prompt


def summary_text(content: Any) -> str:
    """A compaction request as the summarizer reads it: its text, then each
    image part written ``<image_url>`` on its own line, in the order sent
    (the transcript names each image ``[image N]`` on its message's line)."""
    if not isinstance(content, list):
        return content_text(content)
    pieces = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            pieces.append(part["text"])
        elif part.get("type") in ("image_url", "image"):
            pieces.append("\n" + IMAGE_ECHO)
    return "".join(pieces)


def default_summary(pool: str) -> str:
    """A summary that stands for the pool it read: one line per message."""
    lines = [line.strip() for line in pool.splitlines() if line.strip()]
    return inert(
        "Mock summary of the conversation:\n" + "\n".join(f"- {line[:120]}" for line in lines)
    )


def image_size(url: Any) -> Optional[Tuple[int, int]]:
    """``(width, height)`` of a PNG or JPEG data URL, from its header; ``None``
    for anything else."""
    if not isinstance(url, str) or not url.startswith("data:") or "," not in url:
        return None
    try:
        data = base64.b64decode(url.split(",", 1)[1], validate=False)
    except (binascii.Error, ValueError):
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:2] == b"\xff\xd8":
        at = 2
        while at + 9 <= len(data):
            if data[at] != 0xFF:
                return None
            marker = data[at + 1]
            (length,) = struct.unpack(">H", data[at + 2 : at + 4])
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height, width = struct.unpack(">HH", data[at + 5 : at + 9])
                return width, height
            at += 2 + length
    return None


@dataclass(frozen=True)
class ImageModel:
    """What the served model does with images: llama mode's projector, when
    it is a Qwen-VL one (``factor``: pixels per token side; ``low``/``high``:
    the tokens an image costs at least and at most), and mlx mode's model
    type (``single_image``: mlx-vlm serves it one image per request)."""

    factor: int = 0
    low: int = 0
    high: int = 0
    model_type: str = ""
    single_image: bool = False

    def tokens(self, width: int, height: int) -> int:
        """llama.cpp's Qwen-VL count (``clip.cpp``): the image resized to a
        multiple of ``factor`` keeping its ratio (half away from zero, at
        least one cell), within ``[low, high]`` cells; 0 without a Qwen
        projector."""
        f = self.factor
        if f <= 0 or width <= 0 or height <= 0:
            return 0
        w_bar = max(f, int(math.floor(width / f + 0.5)) * f)
        h_bar = max(f, int(math.floor(height / f + 0.5)) * f)
        max_pixels, min_pixels = self.high * f * f, self.low * f * f
        if w_bar * h_bar > max_pixels:
            beta = math.sqrt(width * height / max_pixels)
            w_bar = max(f, math.floor(width / beta / f) * f)
            h_bar = max(f, math.floor(height / beta / f) * f)
        elif w_bar * h_bar < min_pixels:
            beta = math.sqrt(min_pixels / (width * height))
            w_bar = math.ceil(width * beta / f) * f
            h_bar = math.ceil(height * beta / f) * f
        return (w_bar // f) * (h_bar // f)


def image_model(config: "Config") -> ImageModel:
    """The ``ImageModel`` of the served model: the ``--mmproj`` projector's
    header in llama mode, the snapshot's ``config.json`` in mlx mode."""
    if config.mode == "llama" and config.flags.get("--mmproj"):
        try:
            fields = read_gguf_metadata(Path(config.flags["--mmproj"] or ""))
        except (OSError, ValueError, KeyError, struct.error):
            return ImageModel()
        projector = fields.get("clip.vision.projector_type") or fields.get("clip.projector_type")
        patch = fields.get("clip.vision.patch_size")
        if projector in QWEN_PROJECTORS and isinstance(patch, int) and patch > 0:
            merge, low, high = QWEN_PROJECTORS[projector]
            merge = fields.get("clip.vision.spatial_merge_size") or merge
            return ImageModel(factor=patch * merge, low=low, high=high)
        return ImageModel()
    if config.mode == "mlx" and config.flags.get("--model"):
        try:
            snapshot = json.loads(
                (Path(config.flags["--model"] or "") / "config.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return ImageModel()
        model_type = str(snapshot.get("model_type") or "").lower()
        return ImageModel(
            model_type=model_type, single_image=model_type in SINGLE_IMAGE_MODEL_TYPES
        )
    return ImageModel()


def image_urls(body: Dict[str, Any]) -> List[str]:
    """The URL of every image part of a request, in order."""
    urls = []
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") == "image_url":
                value = part.get("image_url")
                urls.append(value.get("url") if isinstance(value, dict) else value)
    return urls


def usage_for(
    body: Dict[str, Any], completion_tokens: int, images: Optional[ImageModel] = None
) -> Dict[str, int]:
    """Deterministic usage: per message ``ceil(chars / 4) + 4`` of its text,
    plus ``ceil(chars / 4)`` of the tool schemas, plus each image at the
    served model's formula (``ImageModel.tokens``, on the size its header
    gives), as the prompt; the completion is the number of chunks the answer
    streamed."""
    prompt = 0
    for url in image_urls(body) if images is not None else []:
        size = image_size(url)
        prompt += images.tokens(*size) if size else 0
    for message in body.get("messages") or []:
        prompt += math.ceil(len(content_text(message.get("content"))) / 4) + 4
    tools = body.get("tools")
    if tools:
        prompt += math.ceil(len(json.dumps(tools, sort_keys=True)) / 4)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt + completion_tokens,
    }


@dataclass
class Plan:
    """What the mock answers to one request."""

    kind: str  # ping | title | summary | error | oom | overflow | tool_call | text
    # A tool_call's content is the text written before its call (``narrate``).
    content: List[str] = field(default_factory=list)
    reasoning: List[str] = field(default_factory=list)
    tool_name: Optional[str] = None
    tool_arguments: Optional[str] = None
    tool_id: Optional[str] = None
    hold: Optional[str] = None
    loop: bool = False  # tool_call: the call repeats until the client leaves
    delay_s: float = 0.0
    status: int = 200
    message: str = ""

    @property
    def completion_tokens(self) -> int:
        if self.kind == "tool_call":
            call = math.ceil(len((self.tool_name or "") + (self.tool_arguments or "")) / 4)
            return call + len(self.content)
        return len(self.content) + len(self.reasoning)


def _is_single_user(messages: List[Dict[str, Any]]) -> bool:
    return len(messages) == 1 and messages[0].get("role") == "user"


def _lines(text: str) -> List[str]:
    return [line + "\n" for line in text.split("\n")[:-1]] + [text.split("\n")[-1]]


def plan_request(body: Dict[str, Any], images: Optional[ImageModel] = None) -> Plan:
    """The answer to a ``/v1/chat/completions`` body for a model that does
    ``images`` with images. Pure: the same body always gets the same plan."""
    messages = [m for m in (body.get("messages") or []) if isinstance(m, dict)]
    if body.get("max_tokens") == PING_MAX_TOKENS and messages == PING_MESSAGES:
        return Plan("ping", content=["ok"])
    if any(m.get("role") != "user" and image_urls({"messages": [m]}) for m in messages):
        # mlx-vlm reads the images of user messages alone and drops any other
        # without a word: refused here, so no test takes it for seen.
        return Plan("error", status=400, message="mock: an image outside a user message")
    if images is not None and images.single_image and len(image_urls(body)) > 1:
        # mlx-vlm's MessageFormatter, word for word.
        return Plan(
            "error",
            status=400,
            message=f"Model {images.model_type} does not support multi-image chat. "
            f"Please only use 1 image.",
        )
    if _is_single_user(messages):
        text = content_text(messages[0].get("content"))
        if any(marker in text for marker in TITLE_MARKERS):
            return Plan("title", content=[TITLE_TEXT])
        if SUMMARY_SIGNAL in text:
            # A previous summary in the pool has its directives written
            # inert: echo-summary counts only where the user wrote it. The
            # pool is read with its images, after the transcript.
            pool = summary_pool(summary_text(messages[0].get("content")))
            if "[MOCK:echo-summary]" in pool:
                return Plan("summary", content=_lines(inert("[echo-summary]\n" + pool)))
            return Plan("summary", content=_lines(default_summary(pool)))
    carrier = select_carrier(messages)
    carrier_text = sent_text(messages[carrier]) if carrier is not None else ""
    try:
        directives = parse_directives(carrier_text)
    except DirectiveError as exc:
        return Plan("error", status=400, message=f"mock: {exc}")
    if directives.get("error") == "oom":
        return Plan("oom", status=500, message="mock: out of memory ([MOCK:error=oom])")
    if directives.get("error") == "overflow":
        return Plan("overflow", status=400)
    delay = directives.get("delay", 0.0)
    tool_name = directives.get("tool") or (DEFAULT_HOLD_TOOL if "tool-hold" in directives else None)
    tool_follows = carrier is not None and any(
        m.get("role") == "tool" for m in messages[carrier + 1 :]
    )
    if tool_name and not tool_follows:
        offered = {
            (t.get("function") or {}).get("name"): (t.get("function") or {})
            for t in body.get("tools") or []
            if isinstance(t, dict)
        }
        if tool_name not in offered:
            return Plan("error", status=400, message=f"mock: tool {tool_name!r} is not offered")
        arguments = tool_arguments(offered[tool_name], _directive_segment(carrier_text))
        return Plan(
            "tool_call",
            content=list(NARRATE_CHUNKS) if directives.get("narrate") else [],
            tool_name=tool_name,
            tool_arguments=json.dumps(arguments, sort_keys=True, ensure_ascii=False),
            tool_id=tool_call_id(messages, carrier_text),
            hold=directives.get("tool-hold"),
            loop=directives.get("tool-loop", False),
            delay_s=delay,
        )
    if directives.get("echo-history"):
        content = _lines(echo_history(body))
    else:
        count = directives.get("tokens", DEFAULT_TOKENS)
        content = [f"tok{i}" if i == 1 else f" tok{i}" for i in range(1, count + 1)]
    return Plan(
        "text",
        content=content,
        reasoning=list(THINK_CHUNKS) if directives.get("think") else [],
        hold=directives.get("answer-hold"),
        delay_s=delay,
    )


# --------------------------------------------------------------------------
# The argv
# --------------------------------------------------------------------------

# Flag -> takes a value. llama: ``BaseLlamaCppEngine._full_spawn_argv``.
LLAMA_FLAGS = {
    "-m": True,
    "--host": True,
    "--port": True,
    "--alias": True,
    "-c": True,
    "-ngl": True,
    "-fitt": True,
    "--jinja": False,
    "--mmproj": True,
    "--api-key": True,
    "--no-slots": False,
    "--no-webui": False,
    "-np": True,
    "--cache-ram": True,
    "--no-cache-idle-slots": False,
}
_LLAMA_INTS = ("--port", "-c", "-ngl", "-fitt", "-np", "--cache-ram")

# mlx: ``MLX_Engine._spawn_child`` and ``mlx_embedder.spawn``, then the
# runner's parameters each spawn sets (``src.seams.mlx.erudi_flags``). The
# embedding child leaves the prefix cache and the token wait at mlx-vlm's
# defaults, so it never passes their two flags.
_MLX_COMMON = {
    "--host": True,
    "--port": True,
    "--log-level": True,
    "--api-key": True,
    "--erudi-watch-parent": True,
}
MLX_CHAT_FLAGS = {
    **_MLX_COMMON,
    "--model": True,
    "--enable-thinking": False,
    "--prefill-step-size": True,
    "--max-kv-size": True,
    "--erudi-apc-num-blocks": True,
    "--erudi-token-queue-timeout-s": True,
}
MLX_EMBEDDING_FLAGS = {**_MLX_COMMON, "--embedding-model": True}
_MLX_INTS = ("--port", "--prefill-step-size", "--max-kv-size", "--erudi-apc-num-blocks")

# The mock's own options, accepted in every mode (README.md).
MOCK_FLAGS = {"--mock-loading-ms": True, "--mock-hold-timeout-s": True}


@dataclass
class Config:
    mode: str  # llama | mlx | mlx-embeddings | list-devices
    flags: Dict[str, Optional[str]] = field(default_factory=dict)
    port: int = 0
    api_key: Optional[str] = None
    loading_s: float = 0.0
    hold_timeout_s: float = HOLD_TIMEOUT_S
    argv: List[str] = field(default_factory=list)


def _parse_flags(args: List[str], allowed: Dict[str, bool]) -> Dict[str, Optional[str]]:
    flags: Dict[str, Optional[str]] = {}
    index = 0
    while index < len(args):
        flag = args[index]
        if flag not in allowed:
            raise UsageError(f"unknown argument: {flag}")
        if flag in flags:
            raise UsageError(f"argument given twice: {flag}")
        if allowed[flag]:
            if index + 1 >= len(args):
                raise UsageError(f"{flag} expects a value")
            flags[flag] = args[index + 1]
            index += 2
        else:
            flags[flag] = None
            index += 1
    return flags


def _int(flags: Dict[str, Optional[str]], name: str) -> None:
    value = flags.get(name)
    if value is not None:
        try:
            int(value)
        except ValueError:
            raise UsageError(f"{name} expects an integer, got {value!r}") from None


def parse_argv(args: List[str]) -> Config:
    """The mode and its validated flags; ``UsageError`` on anything else."""
    if args == ["--list-devices"]:
        return Config(mode="list-devices", argv=list(args))
    if "-m" in args:
        mode, allowed, ints = "llama", LLAMA_FLAGS, _LLAMA_INTS
    elif "--embedding-model" in args:
        mode, allowed, ints = "mlx-embeddings", MLX_EMBEDDING_FLAGS, ("--port",)
    elif "--model" in args:
        mode, allowed, ints = "mlx", MLX_CHAT_FLAGS, _MLX_INTS
    else:
        raise UsageError("no mode: expected -m (llama), --model or --embedding-model (mlx)")
    flags = _parse_flags(args, {**allowed, **MOCK_FLAGS})
    for name in ints:
        _int(flags, name)
    if flags.get("--port") is None:
        raise UsageError("--port is required")
    # Every real spawn closes the port with a per-spawn key, and llama-server
    # with its slots and web UI off: an argv without them is not Erudi's.
    required = ["--api-key"] + (["--no-slots", "--no-webui"] if mode == "llama" else [])
    for name in required:
        if name not in flags:
            raise UsageError(f"{name} is required (every real spawn passes it)")
    if not flags["--api-key"]:
        raise UsageError("--api-key is empty")
    host = flags.get("--host", "127.0.0.1")
    if host != "127.0.0.1":
        raise UsageError(f"--host {host}: the mock listens on 127.0.0.1 only")
    try:
        loading_s = int(flags.get("--mock-loading-ms") or 0) / 1000.0
        hold_timeout_s = float(flags.get("--mock-hold-timeout-s") or HOLD_TIMEOUT_S)
    except ValueError:
        raise UsageError("--mock-* options expect numbers") from None
    return Config(
        mode=mode,
        flags=flags,
        port=int(flags["--port"]),
        api_key=flags.get("--api-key"),
        loading_s=loading_s,
        hold_timeout_s=hold_timeout_s,
        argv=list(args),
    )


def redacted_argv(argv: List[str]) -> List[str]:
    """``argv`` with the value of ``--api-key`` hidden."""
    out = list(argv)
    for index, item in enumerate(out[:-1]):
        if item == "--api-key":
            out[index + 1] = "<redacted>"
    return out


# --------------------------------------------------------------------------
# GGUF metadata (llama mode's /props)
# --------------------------------------------------------------------------

_GGUF_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


def read_gguf_metadata(path: Path) -> Dict[str, Any]:
    """The scalar and string values of a GGUF's KV header (arrays skipped)."""
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:4] != b"GGUF":
        raise ValueError("no GGUF magic")
    offset = 8
    _tensors, kv_count = struct.unpack_from("<QQ", data, offset)
    offset += 16

    def read_string(at: int) -> Tuple[str, int]:
        (length,) = struct.unpack_from("<Q", data, at)
        at += 8
        return data[at : at + length].decode("utf-8", "replace"), at + length

    def skip_value(kind: int, at: int) -> Tuple[Any, int]:
        if kind == 8:
            return read_string(at)
        if kind == 9:
            item_kind, count = struct.unpack_from("<IQ", data, at)
            at += 12
            for _ in range(count):
                _, at = skip_value(item_kind, at)
            return None, at
        fmt = "<" + _GGUF_SCALARS[kind]
        return struct.unpack_from(fmt, data, at)[0], at + struct.calcsize(fmt)

    fields: Dict[str, Any] = {}
    for _ in range(kv_count):
        key, offset = read_string(offset)
        (kind,) = struct.unpack_from("<I", data, offset)
        offset += 4
        value, offset = skip_value(kind, offset)
        if value is not None:
            fields[key] = value
    return fields


def props_for(config: Config) -> Dict[str, Any]:
    """llama-server's ``GET /props``: the allocated window (``-c`` padded to
    a multiple of 256, else the GGUF's trained window), the template and its
    capabilities (read from the template's text)."""
    fields: Dict[str, Any] = {}
    try:
        fields = read_gguf_metadata(Path(config.flags["-m"] or ""))
    except (OSError, ValueError, KeyError, struct.error):
        fields = {}
    passed = config.flags.get("-c")
    if passed is not None:
        n_ctx = math.ceil(int(passed) / 256) * 256
    else:
        arch = fields.get("general.architecture", "")
        n_ctx = fields.get(f"{arch}.context_length") or 4096
    template = fields.get("tokenizer.chat_template") or CHATML_TEMPLATE
    return {
        "default_generation_settings": {"n_ctx": int(n_ctx)},
        "total_slots": 1,
        "model_path": config.flags.get("-m"),
        "chat_template": template,
        "chat_template_caps": {
            "supports_tools": "tools" in template,
            "supports_tool_calls": "tool_calls" in template,
            "supports_system_role": True,
            "supports_parallel_tool_calls": False,
            "supports_preserve_reasoning": False,
            "supports_reasoning_effort": "reasoning_effort" in template,
            "supports_string_content": True,
            "supports_typed_content": False,
            "supports_object_arguments": False,
        },
        "build_info": "erudi-inference-mock",
    }


# --------------------------------------------------------------------------
# Control directory and journal
# --------------------------------------------------------------------------


def control_dir() -> Optional[Path]:
    value = os.environ.get(CONTROL_DIR_ENV, "")
    return Path(value) if value else None


class Journal:
    """One NDJSON file per spawn in the control directory (none without it):
    the argv (key hidden), each request and its plan, each hold transition.
    Each record is one write of one encoded line, under a lock; a reader may
    still see a last line the writer has not finished."""

    def __init__(self, mode: str):
        directory = control_dir()
        self.path = directory / f"journal-{mode}-{os.getpid()}.ndjson" if directory else None
        self._lock = threading.Lock()

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        record = {"t": round(time.time(), 3), "event": event, **fields}
        line = (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "ab", buffering=0) as handle:
                    handle.write(line)
            except OSError as exc:
                # The journal is a diagnostic: losing it must not fail a turn.
                print(f"inference mock: journal not written ({exc})", file=sys.stderr, flush=True)


def _retrying(action):
    """``action()``, retried while Windows refuses it with ``PermissionError``
    (another process has the file open), ``FILE_RETRY_ATTEMPTS`` times."""
    for attempt in range(FILE_RETRY_ATTEMPTS):
        try:
            return action()
        except PermissionError:
            if attempt == FILE_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(FILE_RETRY_DELAY_S)


def _replace(source: Path, target: Path) -> None:
    _retrying(lambda: os.replace(source, target))


def clear_stale_holds(directory: Optional[Path]) -> None:
    """A starting chat mock removes every ``held-``/``release-`` file: no hold
    survives a restart, and no old release frees a new hold."""
    if directory is None or not directory.is_dir():
        return
    for path in directory.iterdir():
        if path.name.startswith(("held-", "release-")):
            _unlink(path)


def _unlink(path: Path) -> bool:
    """Delete ``path``; False when it was not there."""

    def action() -> bool:
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False

    return _retrying(action)


def is_disconnect(exc: BaseException) -> bool:
    """Whether ``exc`` is the client going away, not a fault of the mock."""
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return True
    if not isinstance(exc, OSError):
        return False
    return exc.errno in _DISCONNECT_ERRNOS or getattr(exc, "winerror", None) in (
        _DISCONNECT_WINERRORS
    )


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


class MockServer(ThreadingHTTPServer):
    """One thread per connection, so ``/health`` answers during a hold."""

    daemon_threads = True

    def server_bind(self):
        # No reverse DNS lookup (HTTPServer names itself with socket.getfqdn,
        # about 30 s on GitHub's hosted macOS runners): the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def __init__(self, config: Config, journal: Optional[Journal] = None):
        self.config = config
        self.journal = journal or Journal(config.mode)
        #: What the served model does with images (its projector, its type).
        self.images = image_model(config)
        self.started = time.monotonic()
        self.max_kv_size: Optional[int] = (
            int(config.flags["--max-kv-size"]) if config.flags.get("--max-kv-size") else None
        )
        self.embedder: Optional[_Embedder] = (
            _Embedder() if config.mode == "mlx-embeddings" else None
        )
        #: One chat completion at a time, like ``-np 1`` and mlx_vlm.
        self.chat_lock = threading.Lock()
        super().__init__(("127.0.0.1", config.port), Handler)

    def loading(self) -> bool:
        """llama-server answers 503 on every route while it loads."""
        return (
            self.config.mode == "llama" and time.monotonic() - self.started < self.config.loading_s
        )

    def handle_error(self, request, client_address):  # noqa: D401 - socketserver contract
        exc = sys.exc_info()[1]
        cause = f"{type(exc).__name__}: {exc}"
        if exc is not None and is_disconnect(exc):
            # The client went away mid-answer (a Stop): journaled, not an error.
            self.journal.write("client_disconnected", cause=cause)
            return
        # Anything else is the mock's own fault: journaled with its cause, and
        # its traceback goes to stderr.
        self.journal.write("handler_error", cause=cause)
        super().handle_error(request, client_address)


class _Embedder:
    """The mlx-embeddings mode: the existing embeddings double's tokenizer,
    window and fallback vectors, with the vectors recorded from the MLX child."""

    def __init__(self) -> None:
        spec = importlib.util.spec_from_file_location("erudi_embeddings_double", EMBEDDINGS_DOUBLE)
        double = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(double)
        self.double = double
        self.tokenizer = double._load_tokenizer()
        self.golden: Dict[str, List[float]] = {}
        if MLX_EMBEDDING_REFERENCE.is_file():
            payload = json.loads(MLX_EMBEDDING_REFERENCE.read_text(encoding="utf-8"))
            self.golden = {e["text"]: e["embedding"] for e in payload["texts"]}

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids) + 2

    def vector(self, text: str) -> List[float]:
        return self.golden.get(text) or self.double._fallback_vector(text)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: MockServer

    # ---- plumbing -------------------------------------------------------

    def log_message(self, fmt, *args):  # noqa: D401 - http.server contract
        print(f"inference mock: {fmt % args}", file=sys.stderr, flush=True)

    def _body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {"_unparsed": True}
        return parsed if isinstance(parsed, dict) else {"_unparsed": True}

    def _json(self, status: int, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str, kind: str) -> None:
        self._json(status, {"error": {"code": status, "message": message, "type": kind}})

    def _authorized(self) -> bool:
        key = self.server.config.api_key
        # No key never means "no check": the argv requires one.
        return bool(key) and self.headers.get("Authorization") == f"Bearer {key}"

    def _gate(self, public: bool = False) -> bool:
        """True when the request may go on; else a 401 was sent."""
        if public or self._authorized():
            return True
        self._error(401, "Invalid API Key", "authentication_error")
        return False

    def client_closed(self) -> bool:
        """Whether the client closed its end (EOF, or a reset)."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def cut(self) -> None:
        """Close the connection at once (a reset where the platform allows
        it): a stream cut mid-body, which the client reads as an error."""
        linger = struct.pack("HH" if os.name == "nt" else "ii", 1, 0)
        try:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
        except OSError:
            pass  # Best effort: without it the close is a plain FIN, still mid-body.
        try:
            self.connection.close()
        except OSError:
            pass  # Already closed by the client.
        self.close_connection = True

    # ---- routes ---------------------------------------------------------

    def _refuse_while_loading(self) -> bool:
        """True when a 503 ``Loading model`` was sent (every route, first)."""
        if not self.server.loading():
            return False
        self._error(503, "Loading model", "unavailable_error")
        return True

    def do_GET(self):  # noqa: N802 - http.server contract
        config = self.server.config
        mode = config.mode
        if self._refuse_while_loading():
            return
        if self.path == "/health":
            if not self._gate(public=mode == "llama"):
                return
            self._json(200, {"status": "ok" if mode == "llama" else "healthy"})
            return
        if not self._gate():
            return
        if mode == "llama" and self.path == "/props":
            self._json(200, props_for(config))
            return
        if mode == "mlx" and self.path == "/v1/settings":
            self._json(200, {"current": {"max_kv_size": self.server.max_kv_size}})
            return
        self._error(404, "File Not Found", "not_found_error")

    def do_PATCH(self):  # noqa: N802 - http.server contract
        body = self._body()
        if self._refuse_while_loading() or not self._gate():
            return
        if self.server.config.mode == "mlx" and self.path == "/v1/settings":
            value = body.get("max_kv_size")
            if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
                self._error(400, "max_kv_size must be a positive integer", "invalid_request_error")
                return
            self.server.max_kv_size = value
            self.server.journal.write("settings", max_kv_size=value)
            self._json(200, {"applied": {"max_kv_size": value}, "current": {"max_kv_size": value}})
            return
        self._error(404, "File Not Found", "not_found_error")

    def do_POST(self):  # noqa: N802 - http.server contract
        body = self._body()
        if self._refuse_while_loading() or not self._gate():
            return
        mode = self.server.config.mode
        if mode == "mlx" and self.path == "/v1/cache/reset":
            self.server.journal.write("cache_reset")
            self._json(200, {"status": "ok"})
            return
        if mode == "mlx-embeddings" and self.path == "/v1/embeddings":
            self._embeddings(body)
            return
        if mode in ("llama", "mlx") and self.path == "/v1/chat/completions":
            self._chat(body)
            return
        self._error(404, "File Not Found", "not_found_error")

    # ---- embeddings -----------------------------------------------------

    def _embeddings(self, body: Dict[str, Any]) -> None:
        embedder = self.server.embedder
        if not body.get("model"):
            # mlx_vlm pops the preload variable: a request without a model fails.
            self._error(400, "model is required", "invalid_request_error")
            return
        inputs = body.get("input", [])
        if isinstance(inputs, str):
            inputs = [inputs]
        for text in inputs:
            if embedder.count(text) > embedder.double.WINDOW:
                self._error(500, "input is too large to process", "server_error")
                return
        data = [
            {"object": "embedding", "index": i, "embedding": embedder.vector(text)}
            for i, text in enumerate(inputs)
        ]
        self.server.journal.write("embeddings", inputs=len(inputs))
        self._json(200, {"object": "list", "data": data, "model": body.get("model")})

    # ---- chat -----------------------------------------------------------

    def _chat(self, body: Dict[str, Any]) -> None:
        """One chat completion, after the one before it has ended (the lock
        is released however this one ends: answered, cut, or abandoned)."""
        lock = self.server.chat_lock
        while not lock.acquire(timeout=0.05):
            if self.client_closed():
                self.server.journal.write("client_closed", plan="queued")
                self.close_connection = True
                return
        try:
            self._chat_locked(body)
        finally:
            lock.release()

    def _chat_locked(self, body: Dict[str, Any]) -> None:
        journal = self.server.journal
        mode = self.server.config.mode
        if body.get("_unparsed"):
            self._error(400, "invalid JSON body", "invalid_request_error")
            return
        if mode == "mlx" and not body.get("model"):
            self._error(400, "model is required", "invalid_request_error")
            return
        plan = plan_request(body, self.server.images)
        journal.write("request", path=self.path, body=body, plan=plan.kind, hold=plan.hold)
        if plan.kind in ("error", "oom"):
            kind = "invalid_request_error" if plan.status == 400 else "server_error"
            self._error(plan.status, plan.message, kind)
            journal.write("response", plan=plan.kind, status=plan.status, message=plan.message)
            return
        if plan.kind == "overflow":
            self._overflow(body)
            return
        if plan.hold is not None and control_dir() is None:
            message = f"mock: a hold needs {CONTROL_DIR_ENV}"
            self._error(500, message, "server_error")
            journal.write("response", plan=plan.kind, status=500, message=message)
            return
        model = body.get("model") or "mock"
        if not body.get("stream"):
            if plan.hold is not None and self._hold(plan.hold) != "released":
                self.cut()
                return
            self._complete(body, plan, model)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if plan.hold is not None:
            outcome = self._hold(plan.hold)
            if outcome == "timeout":
                self.cut()
                return
            if outcome == "closed":
                self.close_connection = True
                return
        if not self._stream(body, plan, model):
            journal.write("client_closed", plan=plan.kind)
            self.close_connection = True
            return
        journal.write("response", plan=plan.kind, status=200, text="".join(plan.content))

    def _overflow(self, body: Dict[str, Any]) -> None:
        """llama-server's refusal of a prompt over its window
        (``exceed_context_size_error``, which ``src.agents.overflow`` parses):
        the window of /props and a prompt one token past it at least.
        mlx_vlm reports an overflow as a text detail instead: llama mode only."""
        journal = self.server.journal
        if self.server.config.mode != "llama":
            message = "mock: [MOCK:error=overflow] is llama-server's error: llama mode only"
            self._error(400, message, "invalid_request_error")
            journal.write("response", plan="overflow", status=400, message=message)
            return
        n_ctx = props_for(self.server.config)["default_generation_settings"]["n_ctx"]
        n_prompt = max(usage_for(body, 0, self.server.images)["prompt_tokens"], n_ctx + 1)
        message = (
            f"request ({n_prompt} tokens) exceeds the available context size "
            f"({n_ctx} tokens), try increasing it"
        )
        error = {
            "code": 400,
            "message": message,
            "type": "exceed_context_size_error",
            "n_prompt_tokens": n_prompt,
            "n_ctx": n_ctx,
        }
        self._json(400, {"error": error})
        journal.write("response", plan="overflow", status=400, message=message)

    def _hold(self, token: str) -> str:
        """Hold the turn on ``token``: ``held-<token>`` is written on entry and
        removed at the end; a ``release-<token>`` file releases it and is
        consumed. ``released``, ``closed`` (the client went away) or
        ``timeout`` (``--mock-hold-timeout-s``, 90 s by default)."""
        directory = control_dir()
        directory.mkdir(parents=True, exist_ok=True)
        held, release = directory / f"held-{token}", directory / f"release-{token}"
        # A release written for an earlier hold of this token never frees this one.
        _unlink(release)
        # A fresh id per hold: a harness that saw an earlier ``held-`` file of
        # the same token (a regenerate) tells this one from it.
        request = uuid.uuid4().hex
        partial = directory / f".held-{token}.{os.getpid()}.{threading.get_ident()}"
        partial.write_text(
            json.dumps({"pid": os.getpid(), "token": token, "request": request}),
            encoding="utf-8",
        )
        _replace(partial, held)
        journal = self.server.journal
        journal.write("hold", token=token, state="held", request=request)
        deadline = time.monotonic() + self.server.config.hold_timeout_s
        outcome = "timeout"
        while time.monotonic() < deadline:
            if _unlink(release):
                outcome = "released"
                break
            if self.client_closed():
                outcome = "closed"
                break
            time.sleep(0.05)
        _unlink(held)
        journal.write("hold", token=token, state=outcome, request=request)
        return outcome

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

    def _event(self, payload: Any) -> None:
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        self._chunk(f"data: {text}\n\n".encode("utf-8"))

    def _delta(self, model: str, delta: Dict[str, Any], finish: Optional[str] = None) -> Dict:
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    def _reasoning_delta(self, text: str) -> Dict[str, str]:
        # llama-server streams ``reasoning_content``; mlx_vlm both names.
        if self.server.config.mode == "mlx":
            return {"reasoning_content": text, "reasoning": text}
        return {"reasoning_content": text}

    def _call_deltas(self, plan: Plan) -> Iterator[Dict[str, Any]]:
        """The call of ``plan``, two deltas each time it is written: once, or
        without end (``tool-loop``) under a new index and id, as llama-server
        streams a model that cannot stop calling."""
        for index in itertools.count() if plan.loop else range(1):
            function = {"name": plan.tool_name, "arguments": ""}
            call_id = f"{plan.tool_id}{index or ''}"
            head = {"index": index, "id": call_id, "type": "function", "function": function}
            yield {"tool_calls": [head]}
            arguments = {"arguments": plan.tool_arguments}
            yield {"tool_calls": [{"index": index, "function": arguments}]}

    def _stream(self, body: Dict[str, Any], plan: Plan, model: str) -> bool:
        """Stream ``plan`` as SSE; False when the client closed its end."""
        try:
            self._event(self._delta(model, {"role": "assistant", "content": None}))
            pieces: Iterable[Dict[str, Any]] = [self._reasoning_delta(t) for t in plan.reasoning]
            pieces = itertools.chain(pieces, ({"content": text} for text in plan.content))
            if plan.kind == "tool_call":
                pieces = itertools.chain(pieces, self._call_deltas(plan))
            for piece in pieces:
                if plan.delay_s:
                    time.sleep(plan.delay_s)
                if self.client_closed():
                    return False
                self._event(self._delta(model, piece))
            finish = "tool_calls" if plan.kind == "tool_call" else "stop"
            self._event(self._delta(model, {}, finish))
            if (body.get("stream_options") or {}).get("include_usage"):
                self._event(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": model,
                        "choices": [],
                        "usage": usage_for(body, plan.completion_tokens, self.server.images),
                    }
                )
            self._event("[DONE]")
            self.wfile.write(b"0\r\n\r\n")
            return True
        except (BrokenPipeError, ConnectionError):
            return False

    def _complete(self, body: Dict[str, Any], plan: Plan, model: str) -> None:
        message: Dict[str, Any] = {"role": "assistant", "content": "".join(plan.content)}
        finish = "stop"
        if plan.reasoning:
            message["reasoning_content"] = "".join(plan.reasoning)
        if plan.kind == "tool_call":
            message["content"] = "".join(plan.content) or None
            message["tool_calls"] = [
                {
                    "id": plan.tool_id,
                    "type": "function",
                    "function": {"name": plan.tool_name, "arguments": plan.tool_arguments},
                }
            ]
            finish = "tool_calls"
        self._json(
            200,
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage_for(body, plan.completion_tokens, self.server.images),
            },
        )
        self.server.journal.write("response", plan=plan.kind, status=200, stream=False)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def make_server(config: Config) -> MockServer:
    """Bind the server for ``config`` (port 0: any free port, for tests)."""
    journal = Journal(config.mode)
    if config.mode in ("llama", "mlx"):
        clear_stale_holds(control_dir())
    server = MockServer(config, journal)
    journal.write(
        "spawn",
        mode=config.mode,
        pid=os.getpid(),
        port=server.server_address[1],
        argv=redacted_argv(config.argv),
    )
    return server


def _model_problem(config: Config) -> Optional[str]:
    """Why the model the argv names cannot load, as the real server would
    refuse it (exit 1), or ``None``."""
    if config.mode == "llama":
        path = Path(config.flags["-m"] or "")
        try:
            with open(path, "rb") as handle:
                if handle.read(4) != b"GGUF":
                    return f"{path}: not a GGUF file"
        except OSError as exc:
            return f"{path}: {exc}"
        return None
    path = Path(config.flags.get("--model") or config.flags.get("--embedding-model") or "")
    if not path.is_dir():
        return f"{path}: no such model directory"
    return None


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        config = parse_argv(args)
    except UsageError as exc:
        print(f"inference mock: {exc}", file=sys.stderr, flush=True)
        return 2
    if config.mode == "list-devices":
        sys.stdout.write(LIST_DEVICES_OUTPUT)
        sys.stdout.flush()
        return 0
    problem = _model_problem(config)
    if problem is not None:
        print(f"inference mock: failed to load model: {problem}", file=sys.stderr, flush=True)
        return 1
    server = make_server(config)
    print(
        f"inference mock ({config.mode}) listening on 127.0.0.1:{server.server_address[1]}",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass  # The engine's polite stop (SIGINT): exit cleanly.
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
