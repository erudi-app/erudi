"""The GGUF header reader Erudi owns (#823): ``src.engines.gguf_header``.

``gguf.GGUFReader`` decodes every element of the tokenizer arrays (tokens,
scores, token types, merges) into numpy views: seconds and hundreds of MiB per
read on a 262k vocabulary. Erudi's reader walks the same format, keeps the
small values, skips the large arrays without building them, and closes the
file before it returns. These tests hold it to ``GGUFReader`` on files written
by ``gguf.GGUFWriter`` (parity), to clean errors on damaged files, and to its
cache (one read per file version, one read for two concurrent callers).
"""

from __future__ import annotations

import logging
import os
import struct
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

from src.engines import gguf_header, gguf_memory
from src.engines.gguf_chat_template import load_gguf_chat_template
from src.engines.gguf_header import GgufHeaderError, SkippedArray

pytestmark = pytest.mark.unit

TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m.role }}\n"
    "{{ m.content }}<end_of_turn>\n{% endfor %}"
)


@pytest.fixture(autouse=True)
def _fresh_cache():
    gguf_header.clear_cache()
    yield
    gguf_header.clear_cache()


def _write_model(
    path: Path,
    *,
    arch: str = "gemma3",
    vocab: int = 0,
    merges: int = 0,
    template: str | None = None,
    bos: int | None = None,
    eos: int | None = None,
    kv_lora_rank: int | None = None,
    tensors=(("token_embd.weight", 64), ("blk.0.attn_q.weight", 32)),
    split: tuple[int, int] | None = None,
) -> Path:
    gguf = pytest.importorskip("gguf")
    import numpy as np

    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_block_count(2)
    writer.add_context_length(32_768)
    writer.add_embedding_length(640)
    writer.add_head_count(4)
    writer.add_head_count_kv([1, 1])
    writer.add_key_length(256)
    writer.add_value_length(256)
    writer.add_sliding_window(512)
    writer.add_sliding_window_pattern([True, False])
    writer.add_max_alibi_bias(8.0)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_string("general.name", "Parity Model é")
    writer.add_bool("general.flag", True)
    writer.add_int64("general.signed", -7)
    writer.add_float64("general.double", 0.125)
    if kv_lora_rank is not None:
        writer.add_kv_lora_rank(kv_lora_rank)
    if split is not None:
        writer.add_uint16("split.no", split[0])
        writer.add_uint16("split.count", split[1])
    if vocab:
        writer.add_tokenizer_model("llama")
        writer.add_token_list([f"<tok{i}>" for i in range(vocab)])
        writer.add_token_scores([float(i) / 3 for i in range(vocab)])
        writer.add_token_types([1] * vocab)
    if merges:
        writer.add_token_merges([f"a{i} b{i}" for i in range(merges)])
    if bos is not None:
        writer.add_bos_token_id(bos)
    if eos is not None:
        writer.add_eos_token_id(eos)
    if template is not None:
        writer.add_chat_template(template)
    for name, count in tensors:
        writer.add_tensor(name, np.zeros(count, dtype=np.float32))
    writer.add_tensor("blk.0.ffn_up_exps.weight", np.zeros(16, dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _reference(path: Path):
    """What ``GGUFReader`` reads: every KV, every tensor's (elements, type,
    bytes), and the vocabulary entries at the bos/eos ids. Its memmap is
    closed before it returns."""
    gguf = pytest.importorskip("gguf")
    reader = gguf.GGUFReader(str(path))
    try:
        fields = {
            name: field.contents()
            for name, field in reader.fields.items()
            if not name.startswith("GGUF.")
        }
        tensors = {
            t.name: (int(t.n_elements), int(t.tensor_type), int(t.n_bytes)) for t in reader.tensors
        }
        tokens = reader.fields.get("tokenizer.ggml.tokens")

        def token(key):
            ident = fields.get(key)
            if tokens is None or ident is None:
                return ""
            return tokens.contents(int(ident))

        return (
            fields,
            tensors,
            token("tokenizer.ggml.bos_token_id"),
            token("tokenizer.ggml.eos_token_id"),
        )
    finally:
        reader.data._mmap.close()


def _reference_shape(fields):
    """The shape built from ``GGUFReader``'s fields, with ``gguf``'s own key
    names."""
    from gguf.constants import Keys

    arch = fields.get(Keys.General.ARCHITECTURE)
    keys = {
        "block_count": Keys.LLM.BLOCK_COUNT,
        "context_length": Keys.LLM.CONTEXT_LENGTH,
        "embedding_length": Keys.LLM.EMBEDDING_LENGTH,
        "head_count": Keys.Attention.HEAD_COUNT,
        "head_count_kv": Keys.Attention.HEAD_COUNT_KV,
        "key_length": Keys.Attention.KEY_LENGTH,
        "value_length": Keys.Attention.VALUE_LENGTH,
        "sliding_window": Keys.Attention.SLIDING_WINDOW,
        "kv_lora_rank": Keys.Attention.KV_LORA_RANK,
        "sliding_window_pattern": Keys.Attention.SLIDING_WINDOW_PATTERN,
        "max_alibi_bias": Keys.Attention.MAX_ALIBI_BIAS,
    }
    values = {name: fields.get(key.format(arch=arch)) for name, key in keys.items()}
    return gguf_memory.shape_from_fields({"architecture": arch, **values})


def _assert_parity(path: Path, *, family=None):
    fields, tensors, bos, eos = _reference(path)
    header = gguf_header.read_header(path)
    assert set(header.fields) == set(fields)
    for name, expected in fields.items():
        mine = header.fields[name]
        if isinstance(mine, SkippedArray):
            assert len(expected) == mine.count > gguf_header.KEPT_ARRAY_MAX_ITEMS, name
        elif isinstance(mine, tuple):
            assert list(mine) == expected, name
        else:
            assert mine == expected and type(mine) is type(expected), name
    assert {
        t.name: (t.n_elements, t.ggml_type, gguf_header.tensor_n_bytes(t)) for t in header.tensors
    } == tensors
    assert gguf_memory.read_shape(path) == _reference_shape(fields)
    template = load_gguf_chat_template(path)
    if "tokenizer.chat_template" in fields:
        assert template.chat_template == fields["tokenizer.chat_template"]
        assert (template.bos_token, template.eos_token) == (bos, eos)
    else:
        assert template is None
    # The tensor bytes, over the family when there is one.
    tok_embd = exps = 0
    for part in family or [path]:
        _, part_tensors, _, _ = _reference(part)
        for name, (_, _, n_bytes) in part_tensors.items():
            if name == "token_embd.weight":
                tok_embd += n_bytes
            elif gguf_memory._EXPS_TENSOR_RE.match(name):
                exps += n_bytes
    assert gguf_memory.read_tensor_bytes(path) == gguf_memory.TensorBytes(
        tok_embd_bytes=tok_embd, exps_bytes=exps
    )


# ===================== parity with GGUFReader =====================


def test_parity_on_a_large_vocabulary_with_a_template(tmp_path):
    path = _write_model(
        tmp_path / "m.gguf", vocab=10_000, merges=9_000, template=TEMPLATE, bos=2, eos=9_998
    )
    _assert_parity(path)
    header = gguf_header.read_header(path)
    # The tokenizer arrays are skipped, never built.
    assert header.fields["tokenizer.ggml.tokens"] == SkippedArray(item_type=8, count=10_000)
    assert header.fields["tokenizer.ggml.merges"].count == 9_000
    assert (header.bos_token, header.eos_token) == ("<tok2>", "<tok9998>")


def test_parity_on_a_small_vocabulary_kept_whole(tmp_path):
    path = _write_model(tmp_path / "m.gguf", vocab=300, template=TEMPLATE, bos=1, eos=299)
    _assert_parity(path)


def test_parity_on_a_version_2_file(tmp_path):
    path = _write_model(tmp_path / "m.gguf", vocab=5_000, template=TEMPLATE, bos=0, eos=4)
    data = bytearray(path.read_bytes())
    assert struct.unpack_from("<I", data, 4)[0] == 3
    struct.pack_into("<I", data, 4, 2)
    path.write_bytes(bytes(data))
    _assert_parity(path)
    assert gguf_header.read_header(path).version == 2


def test_parity_on_an_mla_header(tmp_path):
    path = _write_model(tmp_path / "m.gguf", arch="deepseek2", kv_lora_rank=512)
    _assert_parity(path)
    shape = gguf_memory.read_shape(path)
    assert shape.kv_lora_rank == 512
    assert gguf_memory.kv_bytes_per_token(shape) is None


def test_parity_on_a_split_family(tmp_path):
    first = _write_model(
        tmp_path / "m-00001-of-00002.gguf",
        vocab=6_000,
        template=TEMPLATE,
        bos=2,
        eos=3,
        split=(0, 2),
    )
    second = _write_model(
        tmp_path / "m-00002-of-00002.gguf",
        tensors=(("blk.1.ffn_down_exps.weight", 8),),
        split=(1, 2),
    )
    _assert_parity(first, family=[first, second])
    assert gguf_memory.read_tensor_bytes(first).exps_bytes == (16 + 16) * 2 + 8 * 4


def test_parity_on_a_header_without_a_template(tmp_path):
    path = _write_model(tmp_path / "m.gguf", vocab=100)
    _assert_parity(path)


def test_an_unreadable_header_is_refused_by_both_readers(tmp_path):
    gguf = pytest.importorskip("gguf")
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"GGUF" + struct.pack("<I", 1) + b"\0" * 64)
    with pytest.raises(ValueError):
        gguf.GGUFReader(str(bad))
    with pytest.raises(GgufHeaderError):
        gguf_header.read_header(bad)


def test_the_shape_keys_are_the_gguf_spec_names():
    gguf = pytest.importorskip("gguf")
    keys = gguf.constants.Keys
    assert gguf_memory._ARCHITECTURE_KEY == keys.General.ARCHITECTURE
    assert gguf_memory._SHAPE_KEYS == {
        "block_count": keys.LLM.BLOCK_COUNT,
        "context_length": keys.LLM.CONTEXT_LENGTH,
        "embedding_length": keys.LLM.EMBEDDING_LENGTH,
        "head_count": keys.Attention.HEAD_COUNT,
        "head_count_kv": keys.Attention.HEAD_COUNT_KV,
        "key_length": keys.Attention.KEY_LENGTH,
        "value_length": keys.Attention.VALUE_LENGTH,
        "sliding_window": keys.Attention.SLIDING_WINDOW,
        "kv_lora_rank": keys.Attention.KV_LORA_RANK,
        "sliding_window_pattern": keys.Attention.SLIDING_WINDOW_PATTERN,
        "max_alibi_bias": keys.Attention.MAX_ALIBI_BIAS,
    }


# ===================== the cost: nothing the size of the vocabulary =====================


@pytest.fixture(scope="module")
def big_vocab(tmp_path_factory):
    """A Gemma-sized vocabulary (262,144 tokens, scores, types) plus as many
    merges: one ``GGUFReader`` pass on it takes seconds."""
    path = tmp_path_factory.mktemp("big") / "big.gguf"
    return _write_model(path, vocab=262_144, merges=262_144, template=TEMPLATE, bos=2, eos=262_000)


def test_a_large_vocabulary_is_skipped_without_building_it(big_vocab):
    tracemalloc.start()
    try:
        header = gguf_header.parse_header(big_vocab)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # GGUFReader peaks about 670 MiB above its start on such a header; the
    # header reader holds the small values only.
    assert peak < 4 * 1024**2
    assert header.fields["tokenizer.ggml.tokens"].count == 262_144
    assert header.fields["tokenizer.ggml.scores"].count == 262_144
    assert header.eos_token == "<tok262000>"


def test_a_large_vocabulary_reads_in_well_under_a_second(big_vocab):
    # About 0.1 s on an M4; GGUFReader takes several seconds on this file.
    # The bound leaves a slow CI runner a wide margin.
    started = time.perf_counter()
    gguf_header.parse_header(big_vocab)
    assert time.perf_counter() - started < 2.0


# ===================== damaged files: a clean error, no giant read =====================


def _kv_file(*kvs: bytes, tensor_count: int = 0, kv_count: int | None = None) -> bytes:
    count = len(kvs) if kv_count is None else kv_count
    return b"GGUF" + struct.pack("<IQQ", 3, tensor_count, count) + b"".join(kvs)


def _key(name: str) -> bytes:
    raw = name.encode()
    return struct.pack("<Q", len(raw)) + raw


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"GGU", id="shorter-than-the-magic"),
        pytest.param(b"GGML" + struct.pack("<IQQ", 3, 0, 0), id="wrong-magic"),
        pytest.param(b"GGUF" + struct.pack("<IQQ", 1, 0, 0), id="version-1"),
        pytest.param(b"GGUF" + struct.pack("<IQQ", 4, 0, 0), id="version-4"),
        pytest.param(b"GGUF" + struct.pack(">IQQ", 3, 0, 0), id="big-endian"),
        pytest.param(_kv_file(kv_count=2**62), id="kv-count-beyond-the-file"),
        pytest.param(_kv_file(tensor_count=2**62), id="tensor-count-beyond-the-file"),
        pytest.param(_kv_file(struct.pack("<Q", 2**63) + b"key"), id="key-length-beyond-the-file"),
        pytest.param(
            _kv_file(_key("a") + struct.pack("<IQ", 8, 2**40) + b"x"),
            id="string-length-beyond-the-file",
        ),
        pytest.param(
            _kv_file(_key("a") + struct.pack("<IIQ", 9, 0, 2**40) + b"\0" * 16),
            id="array-count-beyond-the-file",
        ),
        pytest.param(
            _kv_file(_key("a") + struct.pack("<IIQ", 9, 8, 2**31) + b"\0" * 16),
            id="string-array-count-beyond-the-file",
        ),
        pytest.param(_kv_file(_key("a") + struct.pack("<I", 99) + b"\0" * 8), id="unknown-type"),
        pytest.param(
            _kv_file(_key("a") + struct.pack("<IIQ", 9, 99, 1) + b"\0" * 8),
            id="unknown-array-item-type",
        ),
        pytest.param(
            _kv_file(_key("a") + struct.pack("<IIQ", 9, 9, 1) + struct.pack("<IQ", 0, 0)),
            id="nested-array",
        ),
        pytest.param(
            _kv_file(_key("a") + struct.pack("<IB", 0, 1), _key("a") + struct.pack("<IB", 0, 2)),
            id="duplicate-key",
        ),
        pytest.param(
            _kv_file(tensor_count=1)
            + _key("t")
            + struct.pack("<I", 5)
            + struct.pack("<5Q", 1, 1, 1, 1, 1)
            + struct.pack("<IQ", 0, 0),
            id="five-dimensions",
        ),
        pytest.param(
            _kv_file(tensor_count=1) + _key("t" * 64) + struct.pack("<IQIQ", 1, 1, 0, 0),
            id="tensor-name-too-long",
        ),
        pytest.param(
            _kv_file(tensor_count=2) + (_key("t") + struct.pack("<IQIQ", 1, 1, 0, 0)) * 2,
            id="duplicate-tensor",
        ),
    ],
)
def test_a_damaged_header_is_a_clean_error(tmp_path, data):
    path = tmp_path / "bad.gguf"
    path.write_bytes(data)
    with pytest.raises(GgufHeaderError):
        gguf_header.parse_header(path)


def test_a_header_cut_anywhere_is_a_clean_error(tmp_path):
    gguf = pytest.importorskip("gguf")
    path = _write_model(tmp_path / "m.gguf", vocab=50, merges=20, template=TEMPLATE, bos=1, eos=2)
    data = path.read_bytes()
    reader = gguf.GGUFReader(str(path))
    header_end = reader.data_offset - 32  # the alignment padding may be cut harmlessly
    reader.data._mmap.close()
    # Every cut, on the bytes (the parser reads any buffer); a sample of them
    # through a real file.
    for size in range(0, header_end):
        with pytest.raises(GgufHeaderError):
            gguf_header._parse(data[:size])
    cut = tmp_path / "cut.gguf"
    for size in range(0, header_end, max(1, header_end // 25)):
        cut.write_bytes(data[:size])
        with pytest.raises(GgufHeaderError):
            gguf_header.parse_header(cut)


def test_a_missing_file_is_an_os_error(tmp_path):
    with pytest.raises(OSError):
        gguf_header.read_header(tmp_path / "absent.gguf")


def test_the_callers_degrade_on_a_cut_header(tmp_path, caplog):
    path = _write_model(tmp_path / "m.gguf", vocab=50, template=TEMPLATE, bos=1, eos=2)
    path.write_bytes(path.read_bytes()[:200])
    with caplog.at_level(logging.WARNING, logger="erudi"):
        assert gguf_memory.read_sizing_inputs(path) is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        f"GGUF shape unreadable at {path} (GgufHeaderError); "
        f"llama-server sizes the window itself"
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="erudi"):
        assert load_gguf_chat_template(path) is None
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    with pytest.raises(GgufHeaderError):
        gguf_memory.read_tensor_bytes(path)


def test_an_unknown_tensor_type_fails_the_tensor_bytes_only(tmp_path):
    path = _write_model(tmp_path / "m.gguf", template=TEMPLATE)
    data = bytearray(path.read_bytes())
    # Rewrite token_embd's type to one no GGML build defines.
    name = b"token_embd.weight"
    at = data.index(name) + len(name)
    n_dims = struct.unpack_from("<I", data, at)[0]
    struct.pack_into("<I", data, at + 4 + 8 * n_dims, 250)
    path.write_bytes(bytes(data))
    # The index itself still parses: only the bytes of that tensor are unknown.
    (embd,) = [t for t in gguf_header.parse_header(path).tensors if t.name == name.decode()]
    assert embd.ggml_type == 250
    assert gguf_memory.read_shape(path).architecture == "gemma3"
    with pytest.raises(ValueError):
        gguf_memory.read_tensor_bytes(path)


def test_a_type_missing_from_the_size_table_is_a_value_error(monkeypatch):
    gguf = pytest.importorskip("gguf")
    f32 = gguf.constants.GGMLQuantizationType.F32
    monkeypatch.delitem(gguf.constants.GGML_QUANT_SIZES, f32)
    tensor = gguf_header.GgufTensorInfo(name="t", n_elements=4, ggml_type=int(f32))
    with pytest.raises(ValueError):
        gguf_header.tensor_n_bytes(tensor)


def test_many_small_arrays_exceed_the_kept_items_budget(tmp_path):
    # Each array is under the skip threshold; together they would build far
    # more Python objects than a real header holds.
    per_array = gguf_header.KEPT_ARRAY_MAX_ITEMS
    count = gguf_header.MAX_KEPT_ITEMS // per_array + 1
    array = struct.pack("<IIQ", 9, 0, per_array) + b"\0" * per_array
    path = tmp_path / "many.gguf"
    path.write_bytes(_kv_file(*(_key(f"k{i}") + array for i in range(count))))
    with pytest.raises(GgufHeaderError, match="budget"):
        gguf_header.parse_header(path)
    # Just under the budget, the same arrays are kept.
    path.write_bytes(_kv_file(*(_key(f"k{i}") + array for i in range(count - 1))))
    assert len(gguf_header.parse_header(path).fields) == count - 1


def test_a_token_array_that_is_not_strings_loses_bos_and_eos_only(tmp_path):
    vocab = gguf_header.KEPT_ARRAY_MAX_ITEMS + 10
    # u32 items read as string lengths would run far past the end of the file.
    tokens = struct.pack("<IIQ", 9, 4, vocab) + struct.pack(f"<{vocab}I", *([0xFFFFFFFF] * vocab))
    data = _kv_file(
        _key("tokenizer.ggml.tokens") + tokens,
        _key("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, 3),
        _key("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 7),
        _key("tokenizer.chat_template") + struct.pack("<IQ", 8, 6) + b"{{ x }",
    )
    path = tmp_path / "m.gguf"
    path.write_bytes(data)
    header = gguf_header.parse_header(path)
    assert (header.bos_token, header.eos_token) == ("", "")
    assert header.fields["tokenizer.chat_template"] == "{{ x }"


def test_a_token_string_past_the_budget_loses_bos_only(tmp_path, monkeypatch):
    vocab = gguf_header.KEPT_ARRAY_MAX_ITEMS + 1
    long_token = b"x" * 4096
    strings = b"".join(struct.pack("<Q", len(t)) + t for t in [long_token] + [b"t"] * (vocab - 1))
    data = _kv_file(
        _key("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, vocab) + strings,
        _key("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, 0),
        _key("tokenizer.chat_template") + struct.pack("<IQ", 8, 6) + b"{{ x }",
    )
    path = tmp_path / "m.gguf"
    path.write_bytes(data)
    # The decoding budget runs out on the bos token itself.
    monkeypatch.setattr(gguf_header, "MAX_DECODED_BYTES", 4096)
    header = gguf_header.parse_header(path)
    assert header.bos_token == ""
    assert header.fields["tokenizer.chat_template"] == "{{ x }"


# ===================== the file is released =====================


def _open_paths():
    psutil = pytest.importorskip("psutil")
    return {os.path.realpath(f.path) for f in psutil.Process().open_files()}


@pytest.fixture
def maps(monkeypatch):
    """Every map the reader opens: each must be closed when the read returns."""
    import mmap

    opened: list = []

    class SpyMap(mmap.mmap):
        def __new__(cls, *args, **kwargs):
            view = super().__new__(cls, *args, **kwargs)
            opened.append(view)
            return view

    monkeypatch.setattr(gguf_header.mmap, "mmap", SpyMap)
    return opened


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(gguf_header.parse_header, id="parse_header"),
        pytest.param(gguf_memory.read_shape, id="read_shape"),
        pytest.param(gguf_memory.read_tensor_bytes, id="read_tensor_bytes"),
        pytest.param(load_gguf_chat_template, id="load_gguf_chat_template"),
    ],
)
def test_no_handle_stays_open_after_a_read(tmp_path, maps, read):
    """Checked on every OS: no file descriptor open on the model, every map
    closed. The rename and the delete prove it on Windows only, where an
    open handle or a live map refuses both; POSIX allows them anyway."""
    path = _write_model(tmp_path / "m.gguf", vocab=5_000, template=TEMPLATE, bos=1, eos=2)
    assert read(path) is not None
    assert os.path.realpath(path) not in _open_paths()
    assert maps and all(view.closed for view in maps)
    path.rename(tmp_path / "renamed.gguf")
    (tmp_path / "renamed.gguf").unlink()


def test_a_failed_read_releases_the_file(tmp_path, maps):
    path = tmp_path / "bad.gguf"
    path.write_bytes(_kv_file(_key("a") + struct.pack("<I", 99) + b"\0" * 8))
    with pytest.raises(GgufHeaderError):
        gguf_header.read_header(path)
    assert os.path.realpath(path) not in _open_paths()
    assert maps and all(view.closed for view in maps)
    path.unlink()


# ===================== the cache =====================


@pytest.fixture
def parses(monkeypatch):
    """Every real parse of a header, by path."""
    calls: list = []
    real = gguf_header.parse_header

    def counted(path):
        calls.append(Path(path))
        return real(path)

    monkeypatch.setattr(gguf_header, "parse_header", counted)
    return calls


def test_one_parse_serves_every_reader_of_a_file(tmp_path, parses):
    path = _write_model(tmp_path / "m.gguf", vocab=5_000, template=TEMPLATE, bos=1, eos=2)
    # A CUDA load (shape, then tensors), a brake respawn (shape), the probes
    # (template).
    assert gguf_memory.read_sizing_inputs(path) is not None
    gguf_memory.read_tensor_bytes(path)
    gguf_memory.read_shape(path)
    load_gguf_chat_template(path)
    load_gguf_chat_template(path)
    assert len(parses) == 1


def test_the_cache_keys_on_the_resolved_path(tmp_path, parses):
    path = _write_model(tmp_path / "blob.gguf", template=TEMPLATE)
    link = tmp_path / "link.gguf"
    try:
        link.symlink_to(path)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    gguf_header.read_header(path)
    gguf_header.read_header(link)
    assert len(parses) == 1


def test_a_new_mtime_or_size_reads_the_file_again(tmp_path, parses):
    path = _write_model(tmp_path / "m.gguf", template=TEMPLATE)
    first = gguf_header.read_header(path)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    assert gguf_header.read_header(path) == first
    assert len(parses) == 2
    with path.open("ab") as handle:
        handle.write(b"\0" * 32)  # past the tensor data: the header is unchanged
    gguf_header.read_header(path)
    assert len(parses) == 3
    gguf_header.read_header(path)
    assert len(parses) == 3


def test_a_file_replaced_with_the_same_size_and_mtime_is_read_again(tmp_path, parses):
    # Another file moved over the path: same size and mtime, another inode.
    path = _write_model(tmp_path / "m.gguf", template="{{ 'A' }}")
    other = _write_model(tmp_path / "other.gguf", template="{{ 'B' }}")
    assert path.stat().st_size == other.stat().st_size
    assert load_gguf_chat_template(path).chat_template == "{{ 'A' }}"
    stat = path.stat()
    os.utime(other, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(other, path)
    assert load_gguf_chat_template(path).chat_template == "{{ 'B' }}"
    assert len(parses) == 2


def test_a_file_rewritten_at_the_same_path_is_read_again(tmp_path, parses):
    path = _write_model(tmp_path / "m.gguf", template=TEMPLATE)
    assert load_gguf_chat_template(path).chat_template == TEMPLATE
    stat = path.stat()
    _write_model(path, template="{{ messages }}")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    assert load_gguf_chat_template(path).chat_template == "{{ messages }}"


def test_a_failure_is_not_cached(tmp_path, parses):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<I", 1))
    for _ in range(2):
        with pytest.raises(GgufHeaderError):
            gguf_header.read_header(path)
    assert len(parses) == 2
    _write_model(path, template=TEMPLATE)
    assert gguf_header.read_header(path).fields["tokenizer.chat_template"] == TEMPLATE


def test_two_concurrent_readers_of_one_file_parse_it_once(tmp_path, monkeypatch):
    path = _write_model(tmp_path / "m.gguf", template=TEMPLATE)
    real = gguf_header.parse_header
    started, release = threading.Event(), threading.Event()
    calls: list = []

    def slow(p):
        calls.append(p)
        started.set()
        release.wait(5)
        return real(p)

    contended = threading.Event()

    class SpyLock:
        """The per-file lock, reporting a caller that finds it held."""

        def __init__(self):
            self._lock = threading.Lock()

        def __enter__(self):
            if not self._lock.acquire(blocking=False):
                contended.set()
                self._lock.acquire()
            return self

        def __exit__(self, *exc):
            self._lock.release()

    monkeypatch.setattr(gguf_header, "parse_header", slow)
    monkeypatch.setattr(gguf_header, "_new_key_lock", SpyLock)
    results: list = []
    first = threading.Thread(target=lambda: results.append(gguf_header.read_header(path)))
    second = threading.Thread(target=lambda: results.append(gguf_header.read_header(path)))
    first.start()
    assert started.wait(5)
    second.start()
    # The second reader is parked on the first one's lock, not parsing.
    assert contended.wait(5)
    release.set()
    first.join(5)
    second.join(5)
    assert len(calls) == 1
    assert len(results) == 2 and results[0] is results[1]


def test_readers_of_different_files_do_not_wait_for_each_other(tmp_path, monkeypatch):
    slow_path = _write_model(tmp_path / "slow.gguf", template=TEMPLATE)
    fast_path = _write_model(tmp_path / "fast.gguf", template=TEMPLATE)
    real = gguf_header.parse_header
    started, release = threading.Event(), threading.Event()

    def parse(p):
        if Path(p).name == "slow.gguf":
            started.set()
            release.wait(5)
        return real(p)

    monkeypatch.setattr(gguf_header, "parse_header", parse)
    blocked = threading.Thread(target=lambda: gguf_header.read_header(slow_path))
    blocked.start()
    try:
        assert started.wait(5)
        assert gguf_header.read_header(fast_path).fields["tokenizer.chat_template"] == TEMPLATE
    finally:
        release.set()
        blocked.join(5)


def test_the_cache_is_bounded(tmp_path, parses):
    paths = [
        _write_model(tmp_path / f"m{i}.gguf") for i in range(gguf_header.CACHE_MAX_ENTRIES + 1)
    ]
    for path in paths:
        gguf_header.read_header(path)
    gguf_header.read_header(paths[-1])
    assert len(parses) == len(paths)
    gguf_header.read_header(paths[0])  # the oldest was evicted
    assert len(parses) == len(paths) + 1
