"""How a model counts an image, read from its own local files.

``src.engines.image_tokens``: the formula per family -- dynamic-resolution
grids (Qwen-VL), rows with break tokens (Pixtral, Mistral Small), fixed counts
(Gemma 3), llama.cpp's own bounds per projector type -- read from an MLX
snapshot's processor configuration or a GGUF projector's header; and whether
the server reads one image per request. Fixture configs only, never a
download.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from src.engines.image_tokens import (
    UNKNOWN,
    UNKNOWN_FAMILY_PATCHES,
    UNKNOWN_FAMILY_TOKENS,
    UNKNOWN_RULE,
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
    assert _mlx_rule("phi3_v").kind == UNKNOWN
    assert _mlx_rule("phi3_v").tokens(2000, 1500) == UNKNOWN_FAMILY_TOKENS == 2048
    assert UNKNOWN_RULE.tokens(2000, 1500) == 2048
    assert QWEN3.tokens(None, None) == 2048


def test_an_unknown_family_is_specific_to_its_model():
    """A cost measured under one unknown model is never read as measured by
    another unknown model."""
    phi = _mlx_rule("phi3_v")
    llava = rule_from_hf_configs({"model_type": "llava_next"}, None, None)
    mlp = rule_from_mmproj(_mmproj("mlp", 14))
    assert phi.family == "unknown:mlx:phi3_v"
    assert llava.family == "unknown:mlx:llava_next"
    assert mlp.family == "unknown:gguf:mlp"
    assert len({phi.family, llava.family, mlp.family, UNKNOWN_RULE.family}) == 4


# ===================== the classification follows the model, not the key shapes =====================


def test_a_qwen_config_without_merge_size_takes_qwens_default_merge():
    preprocessor = dict(CONFIGS["qwen3_vl"]["preprocessor_config"])
    del preprocessor["merge_size"]
    rule = rule_from_hf_configs(CONFIGS["qwen3_vl"]["config"], preprocessor, None)
    assert rule.tokens(2000, 1500) == QWEN3.tokens(2000, 1500) == 2914


def test_a_qwen_config_without_min_pixels_takes_mlx_vlm_default():
    preprocessor = dict(CONFIGS["qwen2_5_vl"]["preprocessor_config"])
    del preprocessor["min_pixels"]
    rule = rule_from_hf_configs(CONFIGS["qwen2_5_vl"]["config"], preprocessor, None)
    assert rule.min_pixels == 3136


def test_an_unknown_model_with_qwen_or_pixtral_shaped_keys_stays_unknown():
    """``size.longest_edge`` is an area for Qwen and an edge for Pixtral: the
    model type decides, never the key shape."""
    pixtral_shaped = rule_from_hf_configs(
        {"model_type": "foo_vl"},
        {"patch_size": 14, "size": {"longest_edge": 1024}},
        None,
    )
    assert pixtral_shaped.kind == UNKNOWN
    qwen_shaped = rule_from_hf_configs(
        {"model_type": "glm4v"},
        {"patch_size": 14, "merge_size": 2, "size": {"longest_edge": 9633792}},
        None,
    )
    assert qwen_shaped.kind == UNKNOWN


# ===================== the encoder's work: patches, before any merge =====================


def test_the_encoder_patches_of_each_family():
    assert QWEN3.patches(2000, 1500) == 2914 * 4
    assert GEMMA3.patches(2000, 1500) == (896 // 14) ** 2 == 4096
    assert _mlx_rule("pixtral").patches(4000, 3000) == 48 * 64
    assert _mlx_rule("mistral3").patches(4000, 3000) == 42 * 55 * 4
    gemma3_gguf = rule_from_mmproj(_mmproj("gemma3", 14, **{"clip.vision.image_size": 896}))
    assert gemma3_gguf.patches(2000, 1500) == 4096
    gemma4 = rule_from_mmproj(_mmproj("gemma4v", 16))
    assert gemma4.patches(4000, 3000) == 1064 * 9
    assert _mlx_rule("phi3_v").patches(2000, 1500) == UNKNOWN_FAMILY_PATCHES
    assert QWEN3.patches(None, None) == UNKNOWN_FAMILY_PATCHES


# ===================== cross-checked against the vendored mlx_vlm =====================


def _mlx_vlm_models():
    import sys

    if sys.platform != "darwin":
        pytest.skip("mlx_vlm ships on macOS only")
    return pytest.importorskip("mlx_vlm.models")


_SIZES = [(2000, 1500), (4000, 3000), (1920, 1080), (1080, 1920), (10, 10), (31, 4000), (1023, 17)]


@pytest.mark.parametrize(
    "name,default_patch", [("qwen3_vl", 16), ("qwen3_5", 16), ("qwen2_5_vl", 14)]
)
def test_the_qwen_formula_matches_mlx_vlm(tmp_path, name, default_patch):
    _mlx_vlm_models()
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
        Qwen3VLImageProcessor,
        _qwen_vl_image_kwargs,
    )

    entry = CONFIGS[name]
    for file in ("preprocessor_config", "processor_config"):
        if entry[file] is not None:
            (tmp_path / f"{file}.json").write_text(json.dumps(entry[file]))
    processor = Qwen3VLImageProcessor(**_qwen_vl_image_kwargs(str(tmp_path), default_patch))
    rule = _mlx_rule(name)
    for width, height in _SIZES:
        assert rule.tokens(width, height) == processor.num_image_tokens(height, width), (
            width,
            height,
        )


@pytest.mark.parametrize("name,edge,cell", [("pixtral", 1024, 16), ("mistral3", 1540, 28)])
def test_the_pixtral_formula_matches_mlx_vlm(name, edge, cell):
    _mlx_vlm_models()
    from mlx_vlm.models.pixtral.image_processing_pixtral import get_resize_output_image_size

    rule = _mlx_rule(name)
    for width, height in _SIZES:
        resized_h, resized_w = get_resize_output_image_size((height, width), edge, cell)
        rows, cols = resized_h // cell, resized_w // cell
        # [IMG] per cell, [IMG_BREAK] after every row but the last, [IMG_END].
        assert rule.tokens(width, height) == rows * cols + (rows - 1) + 1, (width, height)


def test_the_gemma3_count_matches_mlx_vlm():
    _mlx_vlm_models()
    import inspect

    from mlx_vlm.models.gemma3.processing_gemma3 import Gemma3Processor

    default = inspect.signature(Gemma3Processor.__init__).parameters["image_seq_length"].default
    assert GEMMA3.tokens(2000, 1500) == default == 256


def _mmproj(projector, patch, **extra):
    return {"clip.projector_type": projector, "clip.vision.patch_size": patch, **extra}


def test_llama_cpp_bounds_the_qwen_family_to_4096_tokens():
    rule = rule_from_mmproj(
        _mmproj("qwen2.5vl_merger", 14, **{"clip.vision.spatial_merge_size": 2})
    )
    assert rule.tokens(4000, 3000) == 4015
    assert rule.tokens(2000, 1500) == 3834
    # Qwen3-VL's projector: llama.cpp's bounds, never the MLX snapshot's count
    # (11,750 tokens for the same photo), and a family of its own.
    qwen3 = rule_from_mmproj(_mmproj("qwen3vl_merger", 16))
    assert qwen3.tokens(4000, 3000) == 4015
    assert qwen3.tokens(2000, 1500) == 2961
    assert qwen3.family != QWEN3.family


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
    assert rule_from_mmproj(_mmproj("mlp", 14)).kind == UNKNOWN
    assert rule_from_mmproj({}).kind == UNKNOWN


# ===================== the engines read the rule from the artefact =====================


def test_the_mlx_engine_reads_the_snapshot_rule(tmp_path):
    """Each of the three files counts: ``preprocessor_config.json`` holds
    Qwen3-VL's bounds, ``processor_config.json`` Qwen3.5's."""
    from src.engines.mlx_engine import MLX_Engine

    for name in ("qwen3_vl", "qwen3_5"):
        snapshot = tmp_path / name
        snapshot.mkdir()
        for file in ("config", "preprocessor_config", "processor_config"):
            if CONFIGS[name][file] is not None:
                (snapshot / f"{file}.json").write_text(json.dumps(CONFIGS[name][file]))
        assert MLX_Engine.image_token_rule(snapshot) == _mlx_rule(name), name


def test_an_unreadable_mlx_config_is_the_unknown_rule_and_a_warning(tmp_path, caplog):
    import logging

    from src.engines.mlx_engine import MLX_Engine

    (tmp_path / "config.json").write_text("{not json")
    with caplog.at_level(logging.WARNING):
        assert MLX_Engine.image_token_rule(tmp_path).kind == UNKNOWN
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
    assert CPU_Engine.image_token_rule(tmp_path).kind == UNKNOWN


# ===================== the families that read one image (mlx-vlm) =====================


def _snapshot(tmp_path, model_type: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": model_type, "vision_config": {"hidden_size": 8}}),
        encoding="utf-8",
    )
    return tmp_path


def test_a_family_reads_one_image_when_mlx_vlm_says_so(tmp_path, monkeypatch):
    """The list is mlx-vlm's own, read from the installed package, never a
    copy: a type it lists reads one image, any other reads them all."""
    from src.engines.mlx_engine import MLX_Engine

    fake = types.ModuleType("mlx_vlm.prompt_utils")
    fake.SINGLE_IMAGE_ONLY_MODELS = {"erudi_one_image"}
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", fake)

    assert MLX_Engine.model_reads_one_image(_snapshot(tmp_path / "a", "erudi_one_image"))
    assert not MLX_Engine.model_reads_one_image(_snapshot(tmp_path / "b", "qwen3_vl"))


def test_an_unreadable_snapshot_reads_every_image(tmp_path):
    from src.engines.mlx_engine import MLX_Engine

    assert MLX_Engine.model_reads_one_image(tmp_path / "missing") is False


def test_the_engines_that_do_not_say_read_every_image():
    from src.engines.base_engine import BaseEngine

    assert BaseEngine.model_reads_one_image("/any/model") is False


def test_llama_3_2_vision_reads_one_image_on_the_installed_mlx_vlm(tmp_path):
    pytest.importorskip("mlx_vlm.prompt_utils")
    from src.engines.mlx_engine import MLX_Engine

    assert MLX_Engine.model_reads_one_image(_snapshot(tmp_path, "mllama"))


def _counted(monkeypatch, types=frozenset({"erudi_one_image"}), failure=None):
    """Count the configuration reads and the mlx-vlm imports of the one-image
    verdict (``failure``: what the import raises)."""
    from src.engines import mlx_engine

    mlx_engine._one_image_verdict.cache_clear()
    reads, imports = [], []
    read = mlx_engine._read_snapshot_config

    def counted_read(model_dir):
        reads.append(model_dir)
        return read(model_dir)

    def counted_import():
        imports.append(1)
        if failure is not None:
            raise failure
        return types

    monkeypatch.setattr(mlx_engine, "_read_snapshot_config", counted_read)
    monkeypatch.setattr(mlx_engine, "_single_image_model_types", counted_import)
    return reads, imports


def test_the_one_image_verdict_is_read_once_per_artefact(tmp_path, monkeypatch):
    """Two turns, a context read and a manual compaction ask again: the
    configuration is read once and mlx-vlm imported once, until the file
    changes."""
    import os
    from types import SimpleNamespace

    from src.agents.runner import _turn_images
    from src.engines.mlx_engine import MLX_Engine

    reads, imports = _counted(monkeypatch)
    snapshot = _snapshot(tmp_path / "s", "erudi_one_image")
    llm = SimpleNamespace(link=str(snapshot))
    for _ in range(2):
        assert _turn_images(MLX_Engine, llm, True).single_image is True
    assert MLX_Engine.model_reads_one_image(snapshot) is True
    assert (len(reads), len(imports)) == (1, 1)

    config = snapshot / "config.json"
    stat = config.stat()
    os.utime(config, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert MLX_Engine.model_reads_one_image(snapshot) is True
    assert (len(reads), len(imports)) == (2, 2)


def test_an_import_that_fails_is_one_warning_per_artefact_then_every_image(
    tmp_path, monkeypatch, caplog
):
    import logging

    from src.engines.mlx_engine import MLX_Engine

    _reads, imports = _counted(monkeypatch, failure=ImportError("no mlx_vlm"))
    snapshot = _snapshot(tmp_path / "s", "erudi_one_image")
    with caplog.at_level(logging.WARNING, logger="erudi"):
        for _ in range(3):
            assert MLX_Engine.model_reads_one_image(snapshot) is False
    warnings = [r for r in caplog.records if "single-image detection" in r.getMessage()]
    assert len(warnings) == 1 and len(imports) == 1


def test_an_unreadable_configuration_is_one_warning_per_artefact(tmp_path, monkeypatch, caplog):
    import logging

    from src.engines.mlx_engine import MLX_Engine

    _counted(monkeypatch)
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="erudi"):
        for _ in range(2):
            assert MLX_Engine.model_reads_one_image(broken) is False
    warnings = [r for r in caplog.records if "single-image detection" in r.getMessage()]
    assert len(warnings) == 1
