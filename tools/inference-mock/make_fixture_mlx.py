"""A tiny MLX model snapshot for the end-to-end suites: generated, never downloaded.

The folder passes every check Erudi runs on an MLX model before it spawns
``mlx_vlm.server`` (here, the inference mock in mlx mode):

* the integrity gate (``integrity.validate_hf_snapshot``): ``config.json``, a
  tokenizer and a ``.safetensors`` weights file, none empty;
* the trained window (``MLX_Engine._trained_window_of``): ``config.json``'s
  ``max_position_embeddings``;
* the capability probes: ``tokenizer.json`` is a real ``tokenizers`` file the
  real ``AutoTokenizer`` loads, and ``tokenizer_config.json`` carries the
  Qwen2.5 template, which declares tools and which mlx-vlm maps to a tool
  parser (``_infer_tool_parser``: ``json_tools``);
* the provenance an MLX repository carries: the model card's
  ``library_name: mlx`` and the weights' ``"format": "mlx"`` metadata.

The weights are zeros: only the mock ever "loads" them. Standard library
only, and deterministic: the same bytes on every run and every OS.

Usage: ``python make_fixture_mlx.py <out-dir>`` writes the snapshot into
``<out-dir>``.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from typing import Iterable

HIDDEN_SIZE = 64
CONTEXT_LENGTH = 4096

_SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"]
_WORDS = ["hello", "world", "the", "mock", "answer", "tok", "a", "b", "c", "d"]
VOCABULARY = [*_SPECIAL, *_WORDS, "<unk>"]


def _qwen_template() -> str:
    """The Qwen2.5 template the GGUF fixtures carry (one source)."""
    path = Path(__file__).resolve().parent / "make_fixture_gguf.py"
    spec = importlib.util.spec_from_file_location("erudi_make_fixture_gguf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.QWEN_TEMPLATE


def _json(payload) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def config() -> dict:
    return {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": 2 * HIDDEN_SIZE,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": CONTEXT_LENGTH,
        "vocab_size": len(VOCABULARY),
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "float32",
        "bos_token_id": VOCABULARY.index("<|endoftext|>"),
        "eos_token_id": VOCABULARY.index("<|im_end|>"),
    }


def tokenizer() -> dict:
    """A word-level ``tokenizers`` file: the special tokens, a few words."""
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": VOCABULARY.index(token),
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for token in _SPECIAL
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {token: index for index, token in enumerate(VOCABULARY)},
            "unk_token": "<unk>",
        },
    }


def tokenizer_config() -> dict:
    return {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": _qwen_template(),
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": "<unk>",
        "model_max_length": CONTEXT_LENGTH,
    }


def safetensors() -> bytes:
    """Zero float32 weights, with the ``"format": "mlx"`` metadata MLX writes."""
    tensors = {
        "model.embed_tokens.weight": (len(VOCABULARY), HIDDEN_SIZE),
        "model.norm.weight": (HIDDEN_SIZE,),
    }
    header: dict = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for name, shape in tensors.items():
        size = 4
        for dim in shape:
            size *= dim
        header[name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + b"\x00" * offset


README = """---
library_name: mlx
pipeline_tag: text-generation
license: apache-2.0
tags:
- mlx
---

# Erudi fixture (MLX)

A generated test model for Erudi's end-to-end suites. Its weights are zeros.
"""


def build(out_dir) -> Path:
    """Write the snapshot into ``out_dir``; return it."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_bytes(_json(config()))
    (folder / "tokenizer.json").write_bytes(_json(tokenizer()))
    (folder / "tokenizer_config.json").write_bytes(_json(tokenizer_config()))
    (folder / "model.safetensors").write_bytes(safetensors())
    (folder / "README.md").write_bytes(README.encode("utf-8"))
    return folder


def main(argv: Iterable[str]) -> int:
    args = list(argv)
    if len(args) != 1:
        print("usage: python make_fixture_mlx.py <out-dir>", file=sys.stderr)
        return 2
    print(build(args[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
