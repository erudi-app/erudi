"""Tiny GGUF models for the end-to-end suites: generated, never downloaded.

Each variant is a model folder (what Erudi's ``llm.link`` points at) holding a
GGUF v3 file under 1 MB. The header is complete enough for every check Erudi
runs on a GGUF before it spawns ``llama-server`` (``gguf_header``, the window
sizing of ``gguf_memory``, the integrity gate, the capability probes); the
weights are zeros, since only the inference mock ever "loads" them.

* ``template``: a Qwen2.5 (ChatML) chat template that declares tools, so the
  model reads as tool-capable (``compute_supports_tools``) and, on llama.cpp,
  wire-capable (template present);
* ``no-template``: no chat template, so tools are off;
* ``mistral``: the strict Mistral v0.3 template: it refuses two user messages
  in a row (the runner then inserts an empty assistant message) and any
  tool-call id that is not 9 characters;
* ``vision``: the ``template`` model plus an ``mmproj-*.gguf`` projector
  beside it, so the model reads as vision-capable; the projector declares a
  Qwen2-VL projector type and its patch size (``PROJECTOR_TYPE``,
  ``PATCH_SIZE``), so an image costs the exact tokens of llama.cpp's Qwen
  formula (``image_tokens.rule_from_mmproj`` in the backend, ``usage`` in the
  mock), never the unknown fallback.

Standard library only (the ``gguf`` package is not installed everywhere the
suites run), and deterministic: the same bytes on every run and every OS.

Usage: ``python make_fixture_gguf.py <out-dir> [variant ...]`` writes
``<out-dir>/<variant>/``, every variant when none is named.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

VARIANTS = ("template", "no-template", "mistral", "vision")

#: The vision projector's type and patch size (``clip.*``): llama.cpp's Qwen2-VL
#: merger, 14-pixel patches merged 2 x 2 (its default), so one token per
#: 28 x 28 cell, 8 to 4096 tokens per image.
PROJECTOR_TYPE = "qwen2vl_merger"
PATCH_SIZE = 14

ARCHITECTURE = "qwen2"
CONTEXT_LENGTH = 4096
EMBEDDING_LENGTH = 64
BLOCK_COUNT = 2
ALIGNMENT = 32

# GGUF value types (gguf.constants.GGUFValueType).
_UINT32, _INT32, _FLOAT32, _BOOL, _STRING, _ARRAY = 4, 5, 6, 7, 8, 9
# GGML tensor type and llama.cpp file type (LLAMA_FTYPE_MOSTLY_F16).
_GGML_F16 = 1
_FILE_TYPE_F16 = 1

#: Qwen2.5-Instruct's template: tools declared in a system block, calls in
#: ``<tool_call>`` tags (mlx-vlm maps it to its ``json_tools`` parser).
QWEN_TEMPLATE = """{%- if tools %}
    {{- '<|im_start|>system\\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {{- "\\n\\n# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}
    {%- for tool in tools %}
        {{- "\\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}}\\n</tool_call><|im_end|>\\n" }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}
    {%- else %}
        {{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role }}
        {%- if message.content %}
            {{- '\\n' + message.content }}
        {%- endif %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '\\n<tool_call>\\n{"name": "' }}
            {{- tool_call.name }}
            {{- '", "arguments": ' }}
            {{- tool_call.arguments | tojson }}
            {{- '}\\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' }}
        {{- message.content }}
        {{- '\\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
{%- endif %}
"""

#: Mistral-7B-Instruct-v0.3's template: strict user/assistant alternation and
#: 9-character tool-call ids, both enforced with ``raise_exception``.
MISTRAL_V03_TEMPLATE = """{%- if messages[0]["role"] == "system" %}
    {%- set system_message = messages[0]["content"] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}
{%- set user_messages = loop_messages | selectattr("role", "equalto", "user") | list %}

{#- This block checks for alternating user/assistant messages, skipping tool calling messages #}
{%- set ns = namespace() %}
{%- set ns.index = 0 %}
{%- for message in loop_messages %}
    {%- if not (message.role == "tool" or message.role == "tool_results" or (message.tool_calls is defined and message.tool_calls is not none)) %}
        {%- if (message["role"] == "user") != (ns.index % 2 == 0) %}
            {{- raise_exception("After the optional system message, conversation roles must alternate user/assistant/user/assistant/...") }}
        {%- endif %}
        {%- set ns.index = ns.index + 1 %}
    {%- endif %}
{%- endfor %}

{{- bos_token }}
{%- for message in loop_messages %}
    {%- if message["role"] == "user" %}
        {%- if tools is not none and (message == user_messages[-1]) %}
            {{- "[AVAILABLE_TOOLS] [" }}
            {%- for tool in tools %}
                {%- set tool = tool.function %}
                {{- '{"type": "function", "function": {' }}
                {%- for key, val in tool.items() if key != "return" %}
                    {%- if val is string %}
                        {{- '"' + key + '": "' + val + '"' }}
                    {%- else %}
                        {{- '"' + key + '": ' + val|tojson }}
                    {%- endif %}
                    {%- if not loop.last %}
                        {{- ", " }}
                    {%- endif %}
                {%- endfor %}
                {{- "}}" }}
                {%- if not loop.last %}
                    {{- ", " }}
                {%- else %}
                    {{- "]" }}
                {%- endif %}
            {%- endfor %}
            {{- "[/AVAILABLE_TOOLS]" }}
            {%- endif %}
        {%- if loop.last and system_message is defined %}
            {{- "[INST] " + system_message + "\\n\\n" + message["content"] + "[/INST]" }}
        {%- else %}
            {{- "[INST] " + message["content"] + "[/INST]" }}
        {%- endif %}
    {%- elif message.tool_calls is defined and message.tool_calls is not none %}
        {{- "[TOOL_CALLS] [" }}
        {%- for tool_call in message.tool_calls %}
            {%- set out = tool_call.function|tojson %}
            {{- out[:-1] }}
            {%- if not tool_call.id is defined or tool_call.id|length != 9 %}
                {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}
            {%- endif %}
            {{- ', "id": "' + tool_call.id + '"}' }}
            {%- if not loop.last %}
                {{- ", " }}
            {%- else %}
                {{- "]" + eos_token }}
            {%- endif %}
        {%- endfor %}
    {%- elif message["role"] == "assistant" %}
        {{- " " + message["content"]|trim + eos_token}}
    {%- elif message["role"] == "tool_results" or message["role"] == "tool" %}
        {%- if message.content is defined and message.content.content is defined %}
            {%- set content = message.content.content %}
        {%- else %}
            {%- set content = message.content %}
        {%- endif %}
        {{- '[TOOL_RESULTS] {"content": ' + content|string + ", " }}
        {%- if not message.tool_call_id is defined or message.tool_call_id|length != 9 %}
            {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}
        {%- endif %}
        {{- '"call_id": "' + message.tool_call_id + '"}[/TOOL_RESULTS]' }}
    {%- else %}
        {{- raise_exception("Only user and assistant roles are supported, with the exception of an initial optional system message!") }}
    {%- endif %}
{%- endfor %}
"""

#: The vocabularies: the special tokens each template uses, then a few words.
_WORDS = ["hello", "world", "the", "mock", "answer", "tok", "a", "b", "c", "d"]
QWEN_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    *_WORDS,
]
MISTRAL_TOKENS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", *_WORDS]

KV = Tuple[str, int, object]


def _string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _value(kind: int, value) -> bytes:
    if kind == _STRING:
        return _string(value)
    if kind == _UINT32:
        return struct.pack("<I", value)
    if kind == _INT32:
        return struct.pack("<i", value)
    if kind == _FLOAT32:
        return struct.pack("<f", value)
    if kind == _BOOL:
        return struct.pack("<?", value)
    if kind == _ARRAY:
        item_kind, items = value
        return struct.pack("<IQ", item_kind, len(items)) + b"".join(
            _value(item_kind, item) for item in items
        )
    raise ValueError(f"unsupported GGUF value type {kind}")


def _pad(data: bytes) -> bytes:
    return data + b"\x00" * (-len(data) % ALIGNMENT)


def gguf_bytes(kvs: Sequence[KV], tensors: Sequence[Tuple[str, Sequence[int]]]) -> bytes:
    """A GGUF v3 file: ``kvs`` as (key, type, value), and float16 zero
    tensors as (name, dims), each aligned to 32 bytes."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for key, kind, value in kvs:
        out += _string(key) + struct.pack("<I", kind) + _value(kind, value)
    offset = 0
    blobs: List[bytes] = []
    for name, dims in tensors:
        count = 1
        for dim in dims:
            count *= dim
        out += _string(name) + struct.pack("<I", len(dims))
        out += b"".join(struct.pack("<Q", dim) for dim in dims)
        out += struct.pack("<IQ", _GGML_F16, offset)
        blob = _pad(b"\x00" * (2 * count))
        blobs.append(blob)
        offset += len(blob)
    return _pad(bytes(out)) + b"".join(blobs)


def model_kvs(variant: str) -> List[KV]:
    """The KV header of the language model of ``variant``."""
    strict = variant == "mistral"
    tokens = MISTRAL_TOKENS if strict else QWEN_TOKENS
    arch = ARCHITECTURE
    kvs: List[KV] = [
        ("general.architecture", _STRING, arch),
        ("general.name", _STRING, f"Erudi fixture ({variant})"),
        ("general.file_type", _UINT32, _FILE_TYPE_F16),
        (f"{arch}.block_count", _UINT32, BLOCK_COUNT),
        (f"{arch}.context_length", _UINT32, CONTEXT_LENGTH),
        (f"{arch}.embedding_length", _UINT32, EMBEDDING_LENGTH),
        (f"{arch}.feed_forward_length", _UINT32, 2 * EMBEDDING_LENGTH),
        (f"{arch}.attention.head_count", _UINT32, 4),
        (f"{arch}.attention.head_count_kv", _UINT32, 2),
        (f"{arch}.attention.layer_norm_rms_epsilon", _FLOAT32, 1e-6),
        (f"{arch}.rope.freq_base", _FLOAT32, 1000000.0),
        ("tokenizer.ggml.model", _STRING, "llama" if strict else "gpt2"),
        ("tokenizer.ggml.tokens", _ARRAY, (_STRING, tokens)),
        ("tokenizer.ggml.token_type", _ARRAY, (_INT32, [3] * 3 + [1] * (len(tokens) - 3))),
        ("tokenizer.ggml.bos_token_id", _UINT32, 1 if strict else 0),
        ("tokenizer.ggml.eos_token_id", _UINT32, 2),
    ]
    if variant in ("template", "vision"):
        kvs.append(("tokenizer.chat_template", _STRING, QWEN_TEMPLATE))
    elif strict:
        kvs.append(("tokenizer.chat_template", _STRING, MISTRAL_V03_TEMPLATE))
    return kvs


def model_tensors(variant: str) -> List[Tuple[str, Sequence[int]]]:
    vocab = len(MISTRAL_TOKENS if variant == "mistral" else QWEN_TOKENS)
    tensors: List[Tuple[str, Sequence[int]]] = [("token_embd.weight", (EMBEDDING_LENGTH, vocab))]
    for block in range(BLOCK_COUNT):
        tensors.append((f"blk.{block}.attn_norm.weight", (EMBEDDING_LENGTH,)))
    tensors.append(("output_norm.weight", (EMBEDDING_LENGTH,)))
    return tensors


def projector_bytes() -> bytes:
    """The vision projector: a CLIP GGUF with the ``clip.*`` metadata that
    picks the image formula (its projector type and patch size)."""
    kvs: List[KV] = [
        ("general.architecture", _STRING, "clip"),
        ("general.name", _STRING, "Erudi fixture (projector)"),
        ("general.file_type", _UINT32, _FILE_TYPE_F16),
        ("clip.has_vision_encoder", _BOOL, True),
        ("clip.projector_type", _STRING, PROJECTOR_TYPE),
        ("clip.vision.patch_size", _UINT32, PATCH_SIZE),
    ]
    return gguf_bytes(kvs, [("v.patch_embd.weight", (16, 16))])


def build(variant: str, out_dir) -> Path:
    """Write the ``variant`` model folder under ``out_dir``; return it."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}: one of {', '.join(VARIANTS)}")
    folder = Path(out_dir) / variant
    folder.mkdir(parents=True, exist_ok=True)
    stem = "erudi-fixture-" + variant
    (folder / f"{stem}-f16.gguf").write_bytes(
        gguf_bytes(model_kvs(variant), model_tensors(variant))
    )
    if variant == "vision":
        (folder / f"mmproj-{stem}-f16.gguf").write_bytes(projector_bytes())
    return folder


def main(argv: Iterable[str]) -> int:
    args = list(argv)
    if not args:
        print("usage: python make_fixture_gguf.py <out-dir> [variant ...]", file=sys.stderr)
        return 2
    out_dir, variants = Path(args[0]), args[1:] or list(VARIANTS)
    for variant in variants:
        print(build(variant, out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
