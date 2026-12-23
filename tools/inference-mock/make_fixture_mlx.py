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

Four variants, the MLX counterparts of the GGUF fixtures the macOS suite
needs:

* ``text``, a ``qwen2`` text model;
* ``vision``, the same snapshot declared a Qwen2-VL (``model_type:
  qwen2_vl`` and a ``vision_config`` with 14-pixel patches merged 2 x 2): it
  reads as vision-capable, takes several images per request, and costs an
  image what the GGUF vision fixture's projector does;
* ``one-image``, the same snapshot declared a LLaVA 1.6 (``model_type:
  llava_next`` and a ``vision_config``): vision-capable, and mlx-vlm serves
  that family one image per request (its ``SINGLE_IMAGE_ONLY_MODELS``), which
  the inference mock reproduces;
* ``mistral``, a ``mistral`` model whose tokenizer carries the strict
  Mistral v0.3 template of the GGUF fixture (alternation and 9-character
  tool-call ids enforced), which mlx-vlm maps to its ``mistral`` tool parser.

``build(..., size=N)`` pads the weights to exactly N bytes with one more
zero tensor, so the file stays a valid safetensors (the slow fixture of the
Hugging Face mock).

The weights are zeros: only the mock ever "loads" them. Standard library
only, and deterministic: the same bytes on every run and every OS.

Usage: ``python make_fixture_mlx.py <out-dir> [variant]`` writes the snapshot
(``text`` when no variant is named) into ``<out-dir>``.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from typing import Iterable, Optional

HIDDEN_SIZE = 64
CONTEXT_LENGTH = 4096
VARIANTS = ("text", "vision", "one-image", "mistral")
#: The model type of the ``one-image`` variant: a family mlx-vlm serves one
#: image per request.
ONE_IMAGE_MODEL_TYPE = "llava_next"
#: The model type of the ``vision`` variant: a family mlx-vlm serves several
#: images per request, whose image cost Erudi computes as for the GGUF
#: vision fixture's projector (Qwen2-VL, 14-pixel patches merged 2 x 2).
VISION_MODEL_TYPE = "qwen2_vl"
PATCH_SIZE = 14
MERGE_SIZE = 2

_SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>"]
_WORDS = ["hello", "world", "the", "mock", "answer", "tok", "a", "b", "c", "d"]
VOCABULARY = [*_SPECIAL, *_WORDS, "<unk>"]
_MISTRAL_SPECIAL = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]"]
MISTRAL_VOCABULARY = [*_MISTRAL_SPECIAL, *_WORDS]


def _gguf_builder():
    """The GGUF fixture builder, whose templates the MLX snapshots carry (one source)."""
    path = Path(__file__).resolve().parent / "make_fixture_gguf.py"
    spec = importlib.util.spec_from_file_location("erudi_make_fixture_gguf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _qwen_template() -> str:
    return _gguf_builder().QWEN_TEMPLATE


def _mistral_template() -> str:
    return _gguf_builder().MISTRAL_V03_TEMPLATE


def vocabulary(variant: str = "text") -> list:
    return MISTRAL_VOCABULARY if variant == "mistral" else VOCABULARY


def _json(payload) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def config(variant: str = "text") -> dict:
    if variant == "one-image":
        return {
            **config("text"),
            "architectures": ["LlavaNextForConditionalGeneration"],
            "model_type": ONE_IMAGE_MODEL_TYPE,
            # Its heads divide its width: the real config classes refuse a
            # vision tower whose do not, and the capability probes load them.
            "vision_config": {
                "hidden_size": HIDDEN_SIZE,
                "num_attention_heads": 4,
                "patch_size": 14,
                "image_size": 336,
            },
        }
    if variant == "vision":
        return {
            **config("text"),
            "architectures": ["Qwen2VLForConditionalGeneration"],
            "model_type": VISION_MODEL_TYPE,
            "vision_config": {
                "hidden_size": HIDDEN_SIZE,
                "patch_size": PATCH_SIZE,
                "spatial_merge_size": MERGE_SIZE,
            },
        }
    if variant == "mistral":
        words = MISTRAL_VOCABULARY
        return {
            **config("text"),
            "architectures": ["MistralForCausalLM"],
            "model_type": "mistral",
            "vocab_size": len(words),
            "bos_token_id": words.index("<s>"),
            "eos_token_id": words.index("</s>"),
        }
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


def tokenizer(variant: str = "text") -> dict:
    """A word-level ``tokenizers`` file: the special tokens, a few words."""
    words = vocabulary(variant)
    special = _MISTRAL_SPECIAL if variant == "mistral" else _SPECIAL
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": words.index(token),
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for token in special
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {token: index for index, token in enumerate(words)},
            "unk_token": "<unk>",
        },
    }


def tokenizer_config(variant: str = "text") -> dict:
    if variant == "mistral":
        return {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "chat_template": _mistral_template(),
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "model_max_length": CONTEXT_LENGTH,
        }
    return {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": _qwen_template(),
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": "<unk>",
        "model_max_length": CONTEXT_LENGTH,
    }


def _safetensors(tensors: dict) -> bytes:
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


#: The tensor ``safetensors(size=...)`` adds to reach the size asked.
PADDING_TENSOR = "erudi.padding"


def safetensors(variant: str = "text", size: Optional[int] = None) -> bytes:
    """Zero float32 weights, with the ``"format": "mlx"`` metadata MLX writes;
    exactly ``size`` bytes when given, padded with one more zero tensor."""
    tensors = {
        "model.embed_tokens.weight": (len(vocabulary(variant)), HIDDEN_SIZE),
        "model.norm.weight": (HIDDEN_SIZE,),
    }
    data = _safetensors(tensors)
    if size is None:
        return data
    # The header grows with the padding's shape: settle the element count,
    # then check the file is exactly `size` (a size a float32 count cannot
    # reach is refused, never rounded).
    elements = max(1, (size - len(data)) // 4)
    for _ in range(8):
        padded = _safetensors({**tensors, PADDING_TENSOR: (elements,)})
        if len(padded) == size:
            return padded
        elements += (size - len(padded)) // 4 or 1
    raise ValueError(f"no float32 padding makes the weights exactly {size} bytes")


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


def build(out_dir, variant: str = "text", size: Optional[int] = None) -> Path:
    """Write the ``variant`` snapshot into ``out_dir`` (its weights exactly
    ``size`` bytes when given); return it."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}: one of {', '.join(VARIANTS)}")
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_bytes(_json(config(variant)))
    (folder / "tokenizer.json").write_bytes(_json(tokenizer(variant)))
    (folder / "tokenizer_config.json").write_bytes(_json(tokenizer_config(variant)))
    (folder / "model.safetensors").write_bytes(safetensors(variant, size))
    (folder / "README.md").write_bytes(README.encode("utf-8"))
    return folder


def main(argv: Iterable[str]) -> int:
    args = list(argv)
    if len(args) not in (1, 2) or (len(args) == 2 and args[1] not in VARIANTS):
        print(
            f"usage: python make_fixture_mlx.py <out-dir> [{'|'.join(VARIANTS)}]",
            file=sys.stderr,
        )
        return 2
    print(build(*args))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
