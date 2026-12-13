"""How a model counts an image, read from its own local files.

``src.engines.image_tokens``: the formula per family -- dynamic-resolution
grids (Qwen-VL), rows with break tokens (Pixtral, Mistral Small), fixed counts
(Gemma 3), llama.cpp's own bounds per projector type -- read from an MLX
snapshot's processor configuration or a GGUF projector's header. Fixture
configs only, never a download.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.engines.image_tokens import (
    UNKNOWN_FAMILY_TOKENS,
    UNKNOWN_RULE,
    image_token_rule_for_mlx,
    rule_from_hf_configs,
    rule_from_mmproj,
)

pytestmark = pytest.mark.unit

CONFIGS = json.loads(
    (Path(__file__).parent / "fixtures" / "image_token_configs.json").read_text(encoding="utf-8")
)


def _mlx_rule(name):
    entry = CONFIGS[name]
    return rule_from_hf_configs(
        entry["config"], entry["preprocessor_config"], entry["processor_config"]
    )


QWEN3 = _mlx_rule("qwen3_vl")
GEMMA3 = _mlx_rule("gemma3")


# ===================== the formula, per family, from the local configs =====================


def test_a_phone_photo_after_the_factor_costs_about_2900_tokens_on_qwen3_mlx():
    # 4000 x 3000 photo, read at 2000 x 1500 (src.utils.model_images).
    assert QWEN3.tokens(2000, 1500) == 2914
    # Unreduced, the dive's figure (12 Mpx = 11,750 tokens).
    assert QWEN3.tokens(4000, 3000) == 11_750


def test_qwen3_5_reads_its_bounds_from_the_processor_config():
    assert _mlx_rule("qwen3_5").tokens(2000, 1500) == 2914


def test_qwen2_5_vl_mlx_follows_its_max_pixels():
    assert _mlx_rule("qwen2_5_vl").tokens(4000, 3000) == 15_301


def test_gemma3_costs_256_whatever_the_size():
    assert GEMMA3.tokens(2000, 1500) == 256
    assert GEMMA3.tokens(10, 10) == 256
    assert GEMMA3.tokens(None, None) == 256


def test_pixtral_and_mistral_small_count_a_break_per_row():
    assert _mlx_rule("pixtral").tokens(4000, 3000) == 3120
    assert _mlx_rule("pixtral").tokens(1024, 1024) == 4160
    assert _mlx_rule("mistral3").tokens(4000, 3000) == 2352


def test_an_unknown_family_or_size_falls_back_to_2048():
    assert _mlx_rule("phi3_v") is UNKNOWN_RULE
    assert UNKNOWN_RULE.tokens(2000, 1500) == UNKNOWN_FAMILY_TOKENS == 2048
    assert QWEN3.tokens(None, None) == 2048


def _mmproj(projector, patch, **extra):
    return {"clip.projector_type": projector, "clip.vision.patch_size": patch, **extra}


def test_llama_cpp_bounds_the_qwen_family_to_4096_tokens():
    rule = rule_from_mmproj(
        _mmproj("qwen2.5vl_merger", 14, **{"clip.vision.spatial_merge_size": 2})
    )
    assert rule.tokens(4000, 3000) == 4015
    assert rule.tokens(2000, 1500) == 3834


def test_llama_cpp_gemma3_and_gemma4():
    gemma3 = rule_from_mmproj(_mmproj("gemma3", 14, **{"clip.vision.image_size": 896}))
    assert gemma3.tokens(2000, 1500) == 256
    gemma4 = rule_from_mmproj(_mmproj("gemma4v", 16))
    assert gemma4.tokens(1024, 1024) == 441
    assert gemma4.tokens(4000, 3000) == 1064
    # The smallest image still costs llama.cpp's floor of 70 tokens.
    assert gemma4.tokens(10, 10) >= 70


def test_a_mixed_modality_projector_names_its_vision_type_apart():
    rule = rule_from_mmproj(
        {
            "clip.projector_type": "qwen2.5o",
            "clip.vision.projector_type": "qwen2.5vl_merger",
            "clip.vision.patch_size": 14,
        }
    )
    assert rule.tokens(4000, 3000) == 4015


def test_an_unknown_projector_is_the_unknown_rule():
    assert rule_from_mmproj(_mmproj("mlp", 14)) is UNKNOWN_RULE
    assert rule_from_mmproj({}) is UNKNOWN_RULE


def test_mlx_and_gguf_of_one_model_are_two_families():
    gguf = rule_from_mmproj(_mmproj("qwen3vl_merger", 16))
    assert gguf.family != QWEN3.family
    assert gguf.tokens(4000, 3000) != QWEN3.tokens(4000, 3000)


def test_the_mlx_rule_is_read_from_the_snapshot_directory(tmp_path):
    entry = CONFIGS["qwen3_vl"]
    (tmp_path / "config.json").write_text(json.dumps(entry["config"]))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(entry["preprocessor_config"]))
    assert image_token_rule_for_mlx(tmp_path) == QWEN3


# ===================== the engines read the rule from the artefact =====================


def test_the_mlx_engine_reads_the_snapshot_rule(tmp_path):
    from src.engines.mlx_engine import MLX_Engine

    entry = CONFIGS["gemma3"]
    (tmp_path / "config.json").write_text(json.dumps(entry["config"]))
    (tmp_path / "processor_config.json").write_text(json.dumps(entry["processor_config"]))
    assert MLX_Engine.image_token_rule(tmp_path) == GEMMA3


def test_an_unreadable_mlx_config_is_the_unknown_rule_and_a_warning(tmp_path, caplog):
    import logging

    from src.engines.mlx_engine import MLX_Engine

    (tmp_path / "config.json").write_text("{not json")
    with caplog.at_level(logging.WARNING):
        assert MLX_Engine.image_token_rule(tmp_path) is UNKNOWN_RULE
    assert any("image token rule unreadable" in r.getMessage() for r in caplog.records)


def _write_mmproj(path: Path, projector: str, patch: int, **extra) -> Path:
    gguf = pytest.importorskip("gguf")
    import numpy as np

    writer = gguf.GGUFWriter(str(path), "clip")
    writer.add_string("clip.projector_type", projector)
    writer.add_uint32("clip.vision.patch_size", patch)
    for key, value in extra.items():
        writer.add_uint32(key, value)
    writer.add_tensor("v.patch_embd.weight", np.zeros(4, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_the_llama_cpp_engine_reads_the_projector_rule(tmp_path):
    from src.engines.cpu_engine import CPU_Engine

    (tmp_path / "model-q4_k_m.gguf").write_bytes(b"GGUF")
    _write_mmproj(
        tmp_path / "mmproj-model-f16.gguf",
        "qwen2.5vl_merger",
        14,
        **{"clip.vision.spatial_merge_size": 2},
    )
    rule = CPU_Engine.image_token_rule(tmp_path)
    assert rule.family.startswith("gguf:qwen2.5vl_merger:")
    assert rule.tokens(4000, 3000) == 4015


def test_a_llama_cpp_model_without_a_projector_is_the_unknown_rule(tmp_path):
    from src.engines.cpu_engine import CPU_Engine

    (tmp_path / "model-q4_k_m.gguf").write_bytes(b"GGUF")
    assert CPU_Engine.image_token_rule(tmp_path) is UNKNOWN_RULE


def test_the_base_engine_knows_no_rule():
    from src.engines.base_engine import BaseEngine

    assert BaseEngine.image_token_rule("/anywhere") is UNKNOWN_RULE
