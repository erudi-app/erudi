"""The special-token readers behind R2: the GGUF header and tokenizer.json."""

import json
import struct

import pytest

from tests.quality.engine import special_tokens as special_tokens_module
from tests.quality.engine import (
    FIXED_SPECIAL_TOKENS,
    SpecialTokenError,
    read_gguf_control_tokens,
    read_tokenizer_special_tokens,
)

# GGUF value types (ggml/docs/gguf.md)
UINT32, INT32, STRING, ARRAY, UINT64, FLOAT32, BOOL = 4, 5, 8, 9, 10, 6, 7
NORMAL, CONTROL, USER_DEFINED = 1, 3, 4


def _str(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv(key, vtype, payload):
    return _str(key) + struct.pack("<I", vtype) + payload


def _array(item_type, items, pack):
    return struct.pack("<IQ", item_type, len(items)) + b"".join(pack(i) for i in items)


def gguf_bytes(tokens, types, *, version=3, extra_before=True, extra_kvs=()):
    kvs = []
    if extra_before:
        kvs.append(_kv("general.architecture", STRING, _str("qwen3")))
        kvs.append(_kv("qwen3.context_length", UINT32, struct.pack("<I", 40960)))
        kvs.append(_kv("general.flag", BOOL, struct.pack("<?", True)))
        kvs.append(_kv("general.scale", FLOAT32, struct.pack("<f", 1.5)))
        kvs.append(_kv("general.size", UINT64, struct.pack("<Q", 7)))
        kvs.append(_kv("tokenizer.ggml.merges", ARRAY, _array(STRING, ["a b", "c d"], _str)))
        kvs.append(
            _kv("general.ids", ARRAY, _array(UINT32, [1, 2, 3], lambda v: struct.pack("<I", v)))
        )
    kvs.extend(extra_kvs)
    kvs.append(_kv("tokenizer.ggml.tokens", ARRAY, _array(STRING, tokens, _str)))
    kvs.append(
        _kv(
            "tokenizer.ggml.token_type", ARRAY, _array(INT32, types, lambda v: struct.pack("<i", v))
        )
    )
    header = b"GGUF" + struct.pack("<IQQ", version, 0, len(kvs))
    return header + b"".join(kvs)


@pytest.mark.unit
def test_reads_the_control_tokens(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(
        gguf_bytes(
            ["hello", "<|im_end|>", "<|channel|>", "<think>", "world", " "],
            [NORMAL, CONTROL, CONTROL, USER_DEFINED, NORMAL, CONTROL],
        )
    )
    assert read_gguf_control_tokens(path) == frozenset({"<|im_end|>", "<|channel|>"})


@pytest.mark.unit
def test_reads_a_version_2_header(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf_bytes(["<eos>"], [CONTROL], version=2, extra_before=False))
    assert read_gguf_control_tokens(path) == frozenset({"<eos>"})


@pytest.mark.unit
@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: b"GGML" + raw[4:],  # wrong magic
        lambda raw: raw[:4] + struct.pack("<I", 1) + raw[8:],  # version 1 is not read
        lambda raw: raw[:-3],  # truncated
        # the first key's length (right after the 24-byte header) beyond the file
        lambda raw: raw[:24] + struct.pack("<Q", 2**40) + raw[32:],
    ],
    ids=["magic", "version", "truncated", "oversized-length"],
)
def test_malformed_headers_are_refused(tmp_path, mutate):
    path = tmp_path / "m.gguf"
    path.write_bytes(mutate(gguf_bytes(["<eos>"], [CONTROL])))
    with pytest.raises(SpecialTokenError):
        read_gguf_control_tokens(path)


@pytest.mark.unit
def test_a_header_without_tokenizer_is_refused(tmp_path):
    raw = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _kv("general.architecture", STRING, _str("x"))
    path = tmp_path / "m.gguf"
    path.write_bytes(raw)
    with pytest.raises(SpecialTokenError):
        read_gguf_control_tokens(path)


@pytest.mark.unit
def test_reads_the_special_added_tokens_of_tokenizer_json(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 1, "content": "<|im_end|>", "special": True},
                    {"id": 2, "content": "<tool_call>", "special": False},
                    {"id": 3, "content": "<end_of_turn>", "special": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert read_tokenizer_special_tokens(path) == frozenset({"<|im_end|>", "<end_of_turn>"})


@pytest.mark.unit
def test_tokenizer_json_without_added_tokens_is_refused(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SpecialTokenError):
        read_tokenizer_special_tokens(path)


@pytest.mark.unit
def test_the_fixed_list_is_the_plans():
    assert FIXED_SPECIAL_TOKENS == frozenset(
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


def nested_array(depth):
    """An array of arrays `depth` levels deep around one uint32, built without recursion."""
    payload = _array(UINT32, [7], lambda v: struct.pack("<I", v))
    for _ in range(depth):
        payload = struct.pack("<IQ", ARRAY, 1) + payload
    return payload


@pytest.mark.unit
@pytest.mark.parametrize("depth", [1, 5000])
def test_nested_arrays_are_refused_without_recursion(tmp_path, depth):
    path = tmp_path / "m.gguf"
    path.write_bytes(
        gguf_bytes(
            ["<eos>"], [CONTROL], extra_kvs=[_kv("general.nested", ARRAY, nested_array(depth))]
        )
    )
    with pytest.raises(SpecialTokenError, match="nested"):
        read_gguf_control_tokens(path)


@pytest.mark.unit
def test_decoded_strings_are_capped(tmp_path, monkeypatch):
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf_bytes(["<eos>"] + ["x" * 100] * 20, [CONTROL] + [NORMAL] * 20))
    assert read_gguf_control_tokens(path) == frozenset({"<eos>"})
    monkeypatch.setattr(special_tokens_module, "MAX_DECODED_BYTES", 1024)
    with pytest.raises(SpecialTokenError, match="decoded"):
        read_gguf_control_tokens(path)


@pytest.mark.unit
def test_kept_items_are_capped(tmp_path, monkeypatch):
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf_bytes(["<eos>"] * 50, [CONTROL] * 50))
    monkeypatch.setattr(special_tokens_module, "MAX_KEPT_ITEMS", 64)
    with pytest.raises(SpecialTokenError, match="items"):
        read_gguf_control_tokens(path)


@pytest.mark.unit
def test_an_array_count_beyond_llama_cpp_bound_is_refused(tmp_path):
    huge = struct.pack("<IQ", UINT32, (1 << 30) + 1)
    path = tmp_path / "m.gguf"
    path.write_bytes(gguf_bytes(["<eos>"], [CONTROL], extra_kvs=[_kv("general.big", ARRAY, huge)]))
    with pytest.raises(SpecialTokenError):
        read_gguf_control_tokens(path)


@pytest.mark.unit
def test_an_unreadable_path_is_a_special_token_error(tmp_path):
    with pytest.raises(SpecialTokenError):
        read_gguf_control_tokens(tmp_path / "absent.gguf")
    with pytest.raises(SpecialTokenError):
        read_gguf_control_tokens(tmp_path)  # a folder
    with pytest.raises(SpecialTokenError):
        read_tokenizer_special_tokens(tmp_path / "absent.json")
    bad = tmp_path / "tokenizer.json"
    bad.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(SpecialTokenError):
        read_tokenizer_special_tokens(bad)
