"""The special tokens a model must never leak into an answer (R2).

R2 looks for a fixed list of the chat-template markers of every family the app
ships, plus the model's own control tokens, read from its weights: the
`CONTROL` entries of a GGUF vocabulary, or the special `added_tokens` of an MLX
snapshot's `tokenizer.json`.

The GGUF reader is the engine's own (the engine imports nothing outside the
standard library). It walks the header's key/value pairs only as far as the two
tokenizer arrays, checks every length against the file before reading it, and
never reads the tensor data.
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

# GGUF value types: fixed sizes, plus STRING (8) and ARRAY (9).
_FIXED = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9


class SpecialTokenError(ValueError):
    """The file is not something the readers can take the special tokens from."""


class _Reader:
    def __init__(self, handle: BinaryIO, size: int, path: Path):
        self.handle = handle
        self.size = size
        self.path = path

    def _left(self) -> int:
        return self.size - self.handle.tell()

    def take(self, count: int) -> bytes:
        if count < 0 or count > self._left():
            raise SpecialTokenError(f"{self.path.name}: truncated or corrupt GGUF header")
        return self.handle.read(count)

    def skip(self, count: int) -> None:
        if count < 0 or count > self._left():
            raise SpecialTokenError(f"{self.path.name}: truncated or corrupt GGUF header")
        self.handle.seek(count, os.SEEK_CUR)

    def scalar(self, fmt: str):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.scalar("Q")).decode("utf-8", errors="replace")

    def skip_value(self, vtype: int) -> None:
        if vtype in _FIXED:
            self.skip(struct.calcsize(_FIXED[vtype]))
        elif vtype == _STRING:
            self.skip(self.scalar("Q"))
        elif vtype == _ARRAY:
            item_type, count = self.scalar("I"), self.scalar("Q")
            if item_type in _FIXED:
                self.skip(count * struct.calcsize(_FIXED[item_type]))
            else:
                self.check_count(count)
                for _ in range(count):
                    self.skip_value(item_type)
        else:
            raise SpecialTokenError(f"{self.path.name}: unknown GGUF value type {vtype}")

    def check_count(self, count: int) -> None:
        # Every item takes at least one byte: a count beyond the bytes left is corrupt.
        if count > self._left():
            raise SpecialTokenError(f"{self.path.name}: truncated or corrupt GGUF header")

    def array(self, expected_item: int) -> list:
        item_type, count = self.scalar("I"), self.scalar("Q")
        if item_type != expected_item and not (
            expected_item == 5 and item_type in (4, 5)  # token types: int32, seen as uint32 too
        ):
            raise SpecialTokenError(f"{self.path.name}: unexpected tokenizer array type")
        self.check_count(count)
        if item_type == _STRING:
            return [self.string() for _ in range(count)]
        fmt = _FIXED[item_type]
        raw = self.take(count * struct.calcsize(fmt))
        return list(struct.unpack(f"<{count}{fmt}", raw))


def read_gguf_control_tokens(path: Path | str) -> frozenset[str]:
    """The non-blank `CONTROL` tokens of a GGUF file's vocabulary (header v2 or v3)."""
    path = Path(path)
    with path.open("rb") as handle:
        reader = _Reader(handle, os.fstat(handle.fileno()).st_size, path)
        if reader.take(4) != b"GGUF":
            raise SpecialTokenError(f"{path.name}: not a GGUF file")
        version = reader.scalar("I")
        if version not in (2, 3):
            raise SpecialTokenError(f"{path.name}: GGUF version {version} is not read")
        reader.scalar("Q")  # tensor count
        kv_count = reader.scalar("Q")
        reader.check_count(kv_count)
        tokens = types = None
        for _ in range(kv_count):
            key = reader.string()
            vtype = reader.scalar("I")
            if key == TOKENS_KEY and vtype == _ARRAY:
                tokens = reader.array(_STRING)
            elif key == TOKEN_TYPES_KEY and vtype == _ARRAY:
                types = reader.array(5)
            else:
                reader.skip_value(vtype)
            if tokens is not None and types is not None:
                break
    if tokens is None or types is None or len(tokens) != len(types):
        raise SpecialTokenError(f"{path.name}: no tokenizer vocabulary in the GGUF header")
    return frozenset(tok for tok, kind in zip(tokens, types) if kind == CONTROL and tok.strip())


def read_tokenizer_special_tokens(path: Path | str) -> frozenset[str]:
    """The non-blank special `added_tokens` of a `tokenizer.json` (MLX snapshots)."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SpecialTokenError(f"{path.name}: not JSON ({exc})") from exc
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
