"""A GGUF file's header, read without its tokenizer arrays, and cached (#823).

Every fact Erudi takes from a GGUF lives in its header: the shape the window
is sized from (``gguf_memory.read_shape``), the tensor sizes the CUDA engine
classifies a placement with (``gguf_memory.read_tensor_bytes``), the chat
template and the bos/eos tokens the capability probes render
(``gguf_chat_template``). ``gguf.GGUFReader`` builds one or two numpy views per
element of every array on its way to the tensor index, and the tokenizer
arrays (tokens, scores, token types, merges) are the bulk of a header: on a
262,144-token vocabulary one pass took 3.5 s on an M4 and about 7 s on a
Windows PC, with a transient 670 MiB and the event loop starved through the
GIL. Nothing Erudi reads is in those arrays but the two vocabulary entries at
the bos and eos ids.

This module walks the format itself (GGUF v2 and v3, little-endian):

    magic "GGUF", version u32, tensor_count u64, kv_count u64
    kv_count x (key: u64 length + bytes, type u32, value)
    tensor_count x (name, n_dims u32, n_dims x u64, ggml type u32, offset u64)

A value is a scalar, a string (u64 length + bytes) or an array (item type u32,
count u64, items). Arrays of at most ``KEPT_ARRAY_MAX_ITEMS`` items are kept
(the per-layer lists); a longer one is stepped over -- in O(1) for fixed-size
items, by its length prefixes for strings -- and stands in the fields as a
``SkippedArray``.

What a damaged or hostile file can cost is bounded in memory, not in time.
Every length is checked against the bytes left in the file before it is
followed, and every count against what those bytes can hold, so no read and
no allocation is sized by a declared number alone; the strings decoded
together stay under ``MAX_DECODED_BYTES`` and the items of the kept arrays
together under ``MAX_KEPT_ITEMS``, so the objects built stay small whatever
the file holds. Past a bound the read is a ``GgufHeaderError``. The time is
not bounded beyond the file's size: the reader walks string arrays by their
length prefixes and the KV pairs and tensor infos one by one, so a file made
of millions of tiny entries costs a loop proportional to its size. Version 1
(u32 lengths), a big-endian file, nested arrays, more than four dimensions and
a tensor name of 64 bytes or more -- what llama.cpp's own reader
(``ggml/src/gguf.cpp``) refuses -- are refused too.

The file is memory-mapped for the read and closed before the function
returns, on success and on failure: an open handle or a live map locks the
file on Windows, and would keep a model from being deleted.

``read_header`` caches the result per (resolved path, device, inode, size,
``mtime_ns``), so a load, a respawn, the probes and the ``/context`` gauge read
a file once while it does not change; a per-key lock makes two concurrent
readers of the same file (a detached load and the gauge, #818) parse it once.
A failure is never cached: the next caller reads again.
"""

from __future__ import annotations

import mmap
import os
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
# Longer arrays are skipped, never built: no per-layer list comes near it,
# every vocabulary-sized array is far above it.
KEPT_ARRAY_MAX_ITEMS = 4096
# llama.cpp's bound on an array's count (GGUF_MAX_ARRAY_ELEMENTS).
MAX_ARRAY_ITEMS = 1 << 30
# The bytes of every string the reader decodes (keys, string values, kept
# string arrays, tensor names), together: a real header holds a few hundred
# KiB of them once its large arrays are skipped.
MAX_DECODED_BYTES = 64 * 1024 * 1024
# The items of every kept array, together: a real header keeps a few per-layer
# lists (hundreds of items); many arrays just under ``KEPT_ARRAY_MAX_ITEMS``
# would otherwise build several times the file's size in Python objects.
MAX_KEPT_ITEMS = 1 << 20
# llama.cpp's GGML_MAX_DIMS and GGML_MAX_NAME.
MAX_TENSOR_DIMS = 4
MAX_TENSOR_NAME_BYTES = 64
# Distinct file versions the cache keeps (a model is one to a few parts).
CACHE_MAX_ENTRIES = 32

_TOKENS_KEY = "tokenizer.ggml.tokens"
_BOS_ID_KEY = "tokenizer.ggml.bos_token_id"
_EOS_ID_KEY = "tokenizer.ggml.eos_token_id"

# GGUF value types (gguf.constants.GGUFValueType).
_STRING = 8
_ARRAY = 9
# Fixed-size types: struct format of one item.
_SCALAR_FORMATS = {
    0: "B",  # UINT8
    1: "b",  # INT8
    2: "H",  # UINT16
    3: "h",  # INT16
    4: "I",  # UINT32
    5: "i",  # INT32
    6: "f",  # FLOAT32
    7: "?",  # BOOL
    10: "Q",  # UINT64
    11: "q",  # INT64
    12: "d",  # FLOAT64
}
_SCALARS = {kind: struct.Struct("<" + fmt) for kind, fmt in _SCALAR_FORMATS.items()}
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_PREAMBLE = struct.Struct("<4sIQQ")
# The smallest a KV (empty key, a 1-byte value) and a tensor info (empty name,
# no dimension) can be: counts beyond what the file can hold are refused.
_MIN_KV_BYTES = 8 + 4 + 1
_MIN_TENSOR_INFO_BYTES = 8 + 4 + 4 + 8
# The mapped file, or bytes (the parser reads either).
_Buffer = Union[mmap.mmap, bytes]


class GgufHeaderError(ValueError):
    """The file is not a GGUF header this reader can read."""


@dataclass(frozen=True)
class SkippedArray:
    """An array longer than ``KEPT_ARRAY_MAX_ITEMS``: its item type and count
    only."""

    item_type: int
    count: int


@dataclass(frozen=True)
class GgufTensorInfo:
    """One entry of the tensor index."""

    name: str
    n_elements: int
    # The raw GGML type id (``gguf.constants.GGMLQuantizationType``).
    ggml_type: int


@dataclass(frozen=True)
class GgufHeader:
    """What a GGUF header holds, minus its large arrays."""

    version: int
    # Every KV: str, int, float, bool, a tuple for a kept array, a
    # ``SkippedArray`` for a long one. Read-only.
    fields: Mapping[str, Any]
    tensors: Tuple[GgufTensorInfo, ...]
    # The vocabulary entries at the bos and eos ids; "" when the header
    # names no id or the id is out of the vocabulary.
    bos_token: str
    eos_token: str


def tensor_n_bytes(tensor: GgufTensorInfo) -> int:
    """The bytes of ``tensor``'s data, from the GGML type table of the
    ``gguf`` package (imported here only: the shape and the template need no
    package). Raises ``ValueError`` on a type the package does not know or
    does not size, ``ImportError`` without the package."""
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    try:
        block_size, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(tensor.ggml_type)]
    except KeyError as exc:
        raise ValueError(f"no size for GGML type {tensor.ggml_type}") from exc
    return tensor.n_elements * type_size // block_size


class _Cursor:
    """Bounds-checked little-endian reads over the header's bytes."""

    def __init__(self, view: _Buffer) -> None:
        self.view = view
        self.size = len(view)
        self.pos = 0
        self.decoded = 0
        self.kept_items = 0

    def keep(self, count: int, key: str) -> None:
        """Count ``count`` more kept array items against ``MAX_KEPT_ITEMS``."""
        self.kept_items += count
        if self.kept_items > MAX_KEPT_ITEMS:
            raise GgufHeaderError(f"the kept arrays exceed the items budget at {key}")

    def remaining(self) -> int:
        return self.size - self.pos

    def need(self, count: int, what: str) -> None:
        if count < 0 or count > self.size - self.pos:
            raise GgufHeaderError(f"{what} runs past the end of the file")

    def unpack(self, packer: struct.Struct, what: str) -> Any:
        self.need(packer.size, what)
        (value,) = packer.unpack_from(self.view, self.pos)
        self.pos += packer.size
        return value

    def string(self, what: str, max_bytes: Optional[int] = None) -> str:
        length = self.unpack(_U64, what)
        if max_bytes is not None and length > max_bytes:
            raise GgufHeaderError(f"{what} is longer than {max_bytes} bytes")
        self.need(length, what)
        self.decoded += length
        if self.decoded > MAX_DECODED_BYTES:
            raise GgufHeaderError("the header's strings exceed the decoding budget")
        raw = self.view[self.pos : self.pos + length]
        self.pos += length
        return raw.decode("utf-8", errors="replace")

    def skip_strings(self, count: int) -> None:
        """Step over ``count`` strings by their length prefixes."""
        view, pos, size = self.view, self.pos, self.size
        unpack = _U64.unpack_from
        for _ in range(count):
            if pos + 8 > size:
                raise GgufHeaderError("a string array runs past the end of the file")
            pos += 8 + unpack(view, pos)[0]
        if pos > size:
            raise GgufHeaderError("a string array runs past the end of the file")
        self.pos = pos


def _value(cursor: _Cursor, kind: int, key: str) -> Any:
    if kind == _STRING:
        return cursor.string(f"the value of {key}")
    packer = _SCALARS.get(kind)
    if packer is not None:
        return cursor.unpack(packer, f"the value of {key}")
    if kind != _ARRAY:
        raise GgufHeaderError(f"unknown value type {kind} for {key}")
    item_kind = cursor.unpack(_U32, f"the array type of {key}")
    count = cursor.unpack(_U64, f"the array count of {key}")
    if count > MAX_ARRAY_ITEMS:
        raise GgufHeaderError(f"the array {key} declares {count} items")
    if item_kind == _STRING:
        cursor.need(count * 8, f"the array {key}")
        if count > KEPT_ARRAY_MAX_ITEMS:
            cursor.skip_strings(count)
            return SkippedArray(item_type=_STRING, count=count)
        cursor.keep(count, key)
        return tuple(cursor.string(f"an item of {key}") for _ in range(count))
    packer = _SCALARS.get(item_kind)
    if packer is None:
        kind_name = "nested array" if item_kind == _ARRAY else f"unknown item type {item_kind}"
        raise GgufHeaderError(f"{kind_name} in {key}")
    span = count * packer.size
    cursor.need(span, f"the array {key}")
    if count > KEPT_ARRAY_MAX_ITEMS:
        cursor.pos += span
        return SkippedArray(item_type=item_kind, count=count)
    cursor.keep(count, key)
    values = struct.unpack_from(f"<{count}{_SCALAR_FORMATS[item_kind]}", cursor.view, cursor.pos)
    cursor.pos += span
    return values


def _token_at(cursor: _Cursor, tokens: Any, start: Optional[int], ident: Any) -> str:
    """The vocabulary entry at ``ident``: from the kept tuple, or by walking
    the skipped string array from ``start``. "" when it cannot be had -- a
    token array that is not strings, an id outside it, a walk or a decode
    that fails -- so bos and eos never cost the shape or the template."""
    if isinstance(ident, bool) or not isinstance(ident, int) or ident < 0:
        return ""
    if isinstance(tokens, tuple):
        value = tokens[ident] if ident < len(tokens) else ""
        return value if isinstance(value, str) else ""
    if (
        not isinstance(tokens, SkippedArray)
        or tokens.item_type != _STRING
        or start is None
        or ident >= tokens.count
    ):
        return ""
    cursor.pos = start
    try:
        cursor.skip_strings(ident)
        return cursor.string(f"token {ident}")
    except GgufHeaderError:
        # The rest of the header is read: only this entry is lost.
        return ""


def _parse(view: _Buffer) -> GgufHeader:
    cursor = _Cursor(view)
    if cursor.size < _PREAMBLE.size:
        raise GgufHeaderError("the file is shorter than a GGUF header")
    magic, version, tensor_count, kv_count = _PREAMBLE.unpack_from(view, 0)
    if magic != GGUF_MAGIC:
        raise GgufHeaderError("no GGUF magic")
    if version & 0xFFFF == 0:
        raise GgufHeaderError("a big-endian GGUF")
    if version not in SUPPORTED_VERSIONS:
        raise GgufHeaderError(f"GGUF version {version}")
    cursor.pos = _PREAMBLE.size
    if kv_count > cursor.remaining() // _MIN_KV_BYTES:
        raise GgufHeaderError(f"{kv_count} KV pairs cannot fit in the file")
    fields: Dict[str, Any] = {}
    tokens_start: Optional[int] = None
    for _ in range(kv_count):
        key = cursor.string("a key")
        if key in fields:
            raise GgufHeaderError(f"duplicate key {key}")
        kind = cursor.unpack(_U32, f"the type of {key}")
        if key == _TOKENS_KEY:
            # The first item, past the array's item type and count.
            tokens_start = cursor.pos + _U32.size + _U64.size
        fields[key] = _value(cursor, kind, key)
    if tensor_count > cursor.remaining() // _MIN_TENSOR_INFO_BYTES:
        raise GgufHeaderError(f"{tensor_count} tensors cannot fit in the file")
    tensors: List[GgufTensorInfo] = []
    names = set()
    for _ in range(tensor_count):
        name = cursor.string("a tensor name", max_bytes=MAX_TENSOR_NAME_BYTES - 1)
        if name in names:
            raise GgufHeaderError(f"duplicate tensor {name}")
        names.add(name)
        n_dims = cursor.unpack(_U32, f"the dimensions of {name}")
        if n_dims > MAX_TENSOR_DIMS:
            raise GgufHeaderError(f"{n_dims} dimensions for {name}")
        n_elements = 1
        for _ in range(n_dims):
            n_elements *= cursor.unpack(_U64, f"a dimension of {name}")
        if n_elements >= 1 << 63:
            raise GgufHeaderError(f"{name} has too many elements")
        ggml_type = cursor.unpack(_U32, f"the type of {name}")
        cursor.unpack(_U64, f"the offset of {name}")
        tensors.append(GgufTensorInfo(name=name, n_elements=n_elements, ggml_type=ggml_type))
    vocabulary = fields.get(_TOKENS_KEY)
    bos = _token_at(cursor, vocabulary, tokens_start, fields.get(_BOS_ID_KEY))
    eos = _token_at(cursor, vocabulary, tokens_start, fields.get(_EOS_ID_KEY))
    return GgufHeader(
        version=version,
        fields=MappingProxyType(fields),
        tensors=tuple(tensors),
        bos_token=bos,
        eos_token=eos,
    )


def parse_header(path: Union[str, Path]) -> GgufHeader:
    """Read the header of the GGUF at ``path``, uncached. The file is closed
    before this returns. Raises ``GgufHeaderError`` on a file this reader
    refuses, ``OSError`` when it cannot be opened."""
    with open(path, "rb") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            raise GgufHeaderError("the file is empty")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
            try:
                return _parse(view)
            except struct.error as exc:
                # Defensive: every read is bounds-checked before it is made.
                raise GgufHeaderError(f"a malformed header ({exc})") from exc


# (resolved path, device, inode, size, mtime_ns)
_CacheKey = Tuple[str, int, int, int, int]
_cache: "OrderedDict[_CacheKey, GgufHeader]" = OrderedDict()
_key_locks: Dict[_CacheKey, Any] = {}
_cache_lock = threading.Lock()
# The per-file lock's type (a test spies on it).
_new_key_lock = threading.Lock


def read_header(path: Union[str, Path]) -> GgufHeader:
    """The header of the GGUF at ``path``, parsed once per version of the
    file: the cache keys on the resolved path, the device and inode (another
    file moved over the path), the size and ``mtime_ns``. Concurrent callers
    for the same file wait for one parse; callers for other files do not
    wait. Raises like ``parse_header``; a failure is not cached."""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    key: _CacheKey = (
        str(resolved),
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
    )
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
        lock = _key_locks.get(key)
        if lock is None:
            lock = _key_locks[key] = _new_key_lock()
    try:
        with lock:
            with _cache_lock:
                cached = _cache.get(key)
            if cached is not None:
                return cached
            header = parse_header(resolved)
            with _cache_lock:
                # An older version of the same file is stale for good.
                for stale in [k for k in _cache if k[0] == key[0]]:
                    del _cache[stale]
                _cache[key] = header
                while len(_cache) > CACHE_MAX_ENTRIES:
                    _cache.popitem(last=False)
            return header
    finally:
        with _cache_lock:
            if _key_locks.get(key) is lock:
                del _key_locks[key]


def clear_cache() -> None:
    """Forget every cached header."""
    with _cache_lock:
        _cache.clear()
