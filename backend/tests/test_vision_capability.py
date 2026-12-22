"""Tests for static vision-capability detection (issue #133, bug #4).

``unit``: the pure ``config_declares_vision`` helper that decides, from a
HuggingFace ``config.json`` dict, whether a model accepts image input. It backs
``MLX_Engine.model_supports_vision``; the llama.cpp side keys off an ``mmproj``
file instead and is covered in the engine tests.
"""

from __future__ import annotations

import pytest

from src.engines.vision_capability import config_declares_vision


pytestmark = pytest.mark.unit


def test_vision_signals_are_detected():
    vision_configs = [
        # The near-universal sub-config (Gemma3, Qwen-VL, Llava, Mllama...).
        {
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "vision_config": {"hidden_size": 1152},
        },
        # Llava-style tower and token-index variants.
        {"mm_vision_tower": "openai/clip-vit"},
        {"model_type": "qwen2_vl", "image_token_index": 151655},
        # An explicit vision architecture without any of those keys.
        {"architectures": ["MllamaForConditionalGeneration"]},
        {"architectures": ["LlavaForConditionalGeneration"]},
    ]
    for cfg in vision_configs:
        assert config_declares_vision(cfg) is True, cfg


def test_text_models_and_unreadable_configs_are_not_vision():
    not_vision = [
        {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]},
        # T5 and co. are ForConditionalGeneration but text only: that suffix
        # must not match.
        {"model_type": "t5", "architectures": ["T5ForConditionalGeneration"]},
        {},
        None,
        "nope",
    ]
    for cfg in not_vision:
        assert config_declares_vision(cfg) is False, cfg
