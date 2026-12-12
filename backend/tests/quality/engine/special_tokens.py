"""The special tokens a model must never leak into an answer (R2).

R2 looks for a fixed list of the chat-template markers of every family the app
ships, plus the model's own control tokens, read from its weights: the
`CONTROL` entries of a GGUF vocabulary, or the special `added_tokens` of an MLX
snapshot's `tokenizer.json`.

The GGUF reader is the engine's own (the engine imports nothing outside the
standard library). It walks the header's key/value pairs only as far as the two
tokenizer arrays and never reads the tensor data. A hostile file costs bounded
memory and no recursion: every length and count is checked against the bytes
left before it is read, an array count above llama.cpp's own bound is refused,
nested arrays are refused (no vocabulary uses them), the decoded strings stay
under `MAX_DECODED_BYTES` and the kept array items under `MAX_KEPT_ITEMS`, the
bounds of the app's reader (`src/engines/gguf_header.py`). Every failure,
an unreadable path included, is a `SpecialTokenError`.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import BinaryIO

FIXED_SPECIAL_TOKENS = frozenset(
    {
        "<|im_end|>",
        "<|im_start|>",
        "<end_of_turn>",
        "<start_of_turn>",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|start_header_id|>",
        "<end_of_utterance>",
        "</s>",
        "[INST]",
        "<|end|>",
        "<|endoftext|>",
    }
)

TOKENS_KEY = "tokenizer.ggml.tokens"
TOKEN_TYPES_KEY = "tokenizer.ggml.token_type"
CONTROL = 3  # llama.cpp's LLAMA_TOKEN_TYPE_CONTROL

MAX_ARRAY_ITEMS = 1 << 30  # llama.cpp's GGUF_MAX_ARRAY_ELEMENTS
MAX_DECODED_BYTES = 64 * 1024 * 1024  # keys and kept strings, decoded, together
MAX_KEPT_ITEMS = 1 << 20  # items of the two tokenizer arrays, together

# GGUF value types: fixed sizes, plus STRING (8) and ARRAY (9).
_FIXED = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_TOKEN_TYPE_ITEMS = (4, 5)  # int32, written as uint32 by some converters


class SpecialTokenError(ValueError):
    """The file is not something the readers can take the special tokens from."""


class _Reader:
    def __init__(self, handle: BinaryIO, size: int, path: Path):
        self.handle = handle
        self.size = size
        self.path = path
        self.decoded = 0
        self.kept = 0

    def fail(self, why: str):
        raise SpecialTokenError(f"{self.path.name}: {why}")

    def left(self) -> int:
        return self.size - self.handle.tell()

    def take(self, count: int) -> bytes:
        if count < 0 or count > self.left():
            self.fail("truncated or corrupt GGUF header")
        return self.handle.read(count)

    def skip(self, count: int) -> None:
        if count < 0 or count > self.left():
            self.fail("truncated or corrupt GGUF header")
        self.handle.seek(count, os.SEEK_CUR)

    def scalar(self, fmt: str):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        raw = self.take(self.scalar("Q"))
        self.decoded += len(raw)
        if self.decoded > MAX_DECODED_BYTES:
            self.fail(f"more than {MAX_DECODED_BYTES} bytes of decoded strings")
        return raw.decode("utf-8", errors="replace")

    def array_header(self) -> tuple[int, int]:
        item_type, count = self.scalar("I"), self.scalar("Q")
        if item_type == _ARRAY:
            self.fail("nested arrays are not read")
        if item_type != _STRING and item_type not in _FIXED:
            self.fail(f"unknown GGUF array item type {item_type}")
        # Every item takes at least one byte: a count beyond the bytes left is corrupt.
        if count > MAX_ARRAY_ITEMS or count > self.left():
            self.fail(f"array of {count} items")
        return item_type, count

    def skip_value(self, vtype: int) -> None:
        if vtype in _FIXED:
            self.skip(struct.calcsize(_FIXED[vtype]))
        elif vtype == _STRING:
            self.skip(self.scalar("Q"))
        elif vtype == _ARRAY:
            item_type, count = self.array_header()
            if item_type == _STRING:
                for _ in range(count):
                    self.skip(self.scalar("Q"))
            else:
                self.skip(count * struct.calcsize(_FIXED[item_type]))
        else:
            self.fail(f"unknown GGUF value type {vtype}")

    def kept_array(self, accepted: tuple[int, ...]) -> list:
        item_type, count = self.array_header()
        if item_type not in accepted:
            self.fail("unexpected tokenizer array type")
        self.kept += count
        if self.kept > MAX_KEPT_ITEMS:
            self.fail(f"more than {MAX_KEPT_ITEMS} tokenizer items")
        if item_type == _STRING:
            return [self.string() for _ in range(count)]
        fmt = _FIXED[item_type]
        raw = self.take(count * struct.calcsize(fmt))
        return list(struct.unpack(f"<{count}{fmt}", raw))


def _read_vocabulary(reader: _Reader) -> tuple[list | None, list | None]:
    if reader.take(4) != b"GGUF":
        reader.fail("not a GGUF file")
    version = reader.scalar("I")
    if version not in (2, 3):
        reader.fail(f"GGUF version {version} is not read")
    reader.scalar("Q")  # tensor count
    kv_count = reader.scalar("Q")
    if kv_count > reader.left():
        reader.fail(f"{kv_count} key/value pairs")
    tokens = types = None
    for _ in range(kv_count):
        key = reader.string()
        vtype = reader.scalar("I")
        if key == TOKENS_KEY and vtype == _ARRAY:
            tokens = reader.kept_array((_STRING,))
        elif key == TOKEN_TYPES_KEY and vtype == _ARRAY:
            types = reader.kept_array(_TOKEN_TYPE_ITEMS)
        else:
            reader.skip_value(vtype)
        if tokens is not None and types is not None:
            break
    return tokens, types


def read_gguf_control_tokens(path: Path | str) -> frozenset[str]:
    """The non-blank `CONTROL` tokens of a GGUF file's vocabulary (header v2 or v3)."""
    path = Path(path)
    try:
        with path.open("rb") as handle:
            reader = _Reader(handle, os.fstat(handle.fileno()).st_size, path)
            tokens, types = _read_vocabulary(reader)
    except SpecialTokenError:
        raise
    except (OSError, struct.error, ValueError, OverflowError, MemoryError) as exc:
        raise SpecialTokenError(f"{path.name}: unreadable ({type(exc).__name__}: {exc})") from exc
    if tokens is None or types is None or len(tokens) != len(types):
        raise SpecialTokenError(f"{path.name}: no tokenizer vocabulary in the GGUF header")
    return frozenset(tok for tok, kind in zip(tokens, types) if kind == CONTROL and tok.strip())


def read_tokenizer_special_tokens(path: Path | str) -> frozenset[str]:
    """The non-blank special `added_tokens` of a `tokenizer.json` (MLX snapshots)."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpecialTokenError(f"{path.name}: unreadable ({type(exc).__name__}: {exc})") from exc
    added = data.get("added_tokens") if isinstance(data, dict) else None
    if not isinstance(added, list):
        raise SpecialTokenError(f"{path.name}: no added_tokens")
    return frozenset(
        str(entry["content"])
        for entry in added
        if isinstance(entry, dict)
        and entry.get("special")
        and str(entry.get("content", "")).strip()
    )
