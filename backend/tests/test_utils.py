"""Tests for utility modules (prompt_utils, hf_model_metadata).

Tests cover:
- Prompt utilities (system prompt generation, strategy selection)
- HuggingFace metadata (parameter extraction, size and count formatting,
  measured on-disk size, metadata size rewrite); the API-backed size and its
  estimate fallbacks live in test_hf_model_metadata_gaps.py

The FAISS-era file_processor / kb_utils suites died with the
PostgreSQL/pgvector migration; ingestion and retrieval coverage is rebuilt
with the new pipeline (extraction / chunking / vector-store phases).
"""

import pytest

# Prompt utils
from src.utils.prompt_utils import build_system_prompt, get_prompting_strategy

# HF metadata utils
from src.utils.hf_model_metadata import (
    extract_parameter_pattern,
    measure_dir_size_gb,
    rewrite_size_in_metadata,
    ModelSize,
    ParameterCount,
    ParameterScale,
)


# ============ Prompt Utils Tests ============


class TestPromptUtils:
    """Test suite for prompt_utils.py prompt generation and strategy utilities."""

    def test_build_system_prompt_tiny(self):
        """Test system prompt generation for tiny models (<2B).

        Should generate minimal prompt for tiny models.
        """
        prompt = build_system_prompt(model_name="Test Tiny 1B", size_category="tiny")

        assert isinstance(prompt, str)
        assert len(prompt) > 0
        # Tiny prompts are concise
        assert len(prompt) < 500

    def test_build_system_prompt_small(self):
        """Test system prompt generation for small models (2-4B).

        Should generate brief prompt for small models.
        """
        prompt = build_system_prompt(model_name="Test Small 2B", size_category="small")

        # Its own tier: the depth line the tiny prompt lacks, without the
        # medium tier's caution line.
        assert "enough depth" in prompt
        assert "say so rather than guessing" not in prompt
        assert prompt != build_system_prompt(model_name="Test Small 2B", size_category="tiny")

    def test_build_system_prompt_medium(self):
        """Test system prompt generation for medium models (4-8B).

        Should generate detailed prompt for medium models.
        """
        prompt = build_system_prompt(model_name="Mistral 7B", size_category="medium")

        assert isinstance(prompt, str)
        assert len(prompt) > 0
        # Medium prompts are more detailed
        assert len(prompt) > 200
        # #304: the epistemic caution line reaches the medium tier too - a 4B
        # confidently invented a Nobel laureate during the 2.0.0 QA pass.
        assert "say so rather than guessing" in prompt

    def test_build_system_prompt_large(self):
        """Large tier (8-16B) carries the Erudi persona doctrine (#129 L0-L2):
        no third-person rule sheet, no name-guessed training cutoff (a wrong
        date misleads worse than none), plus the epistemic and stop lines."""
        prompt = build_system_prompt(model_name="Mistral Nemo 12B", size_category="large")

        assert "You are Erudi" in prompt
        assert "say so rather than guessing" in prompt
        assert "a direct answer, not an essay" in prompt
        assert "IT IS CONCISE" not in prompt
        assert "training was last updated" not in prompt
        assert "Mistral Nemo 12B" not in prompt

    def test_build_system_prompt_xlarge_aligns_on_large(self):
        """xlarge (16B+) shares the large prompt: untestable on the reference
        hardware, it aligns on the evaluated doctrine - one voice, every tier."""
        xlarge = build_system_prompt(model_name="Test XLarge 20B", size_category="xlarge")
        large = build_system_prompt(model_name="Other Model 12B", size_category="large")

        assert xlarge == large
        assert "sophisticated AI assistant" not in xlarge

    def test_each_size_gets_its_tier_and_kb_budget(self):
        """The tier and the KB token budget per model size, tier boundaries
        included (a Llama 3.1 8B is "large"). An unmeasured size (#201) and
        zero take the conservative tiny tier. The flat top-k is retired
        (#81): the dict carries exactly these three keys."""
        expected = {
            None: ("tiny", 400),
            0: ("tiny", 400),
            1: ("tiny", 400),
            2: ("tiny", 400),
            3: ("small", 700),
            4: ("small", 700),
            7: ("medium", 1000),
            8: ("large", 1400),
            16: ("large", 1400),
            20: ("xlarge", 2000),
            100: ("xlarge", 2000),
        }
        for param_size, (tier, budget) in expected.items():
            assert get_prompting_strategy(param_size=param_size) == {
                "system_prompt_size_category": tier,
                "use_kb_context": True,
                "kb_token_budget": budget,
            }, param_size


# ============ HF Metadata Utils Tests ============


class TestHFMetadataUtils:
    """Test suite for hf_model_metadata.py HuggingFace metadata utilities."""

    def test_extract_parameter_pattern_1_5b(self):
        """Test parameter extraction from model name (1.5B format).

        Should extract ParameterCount(1.5, BILLION) from model name.
        """
        params = extract_parameter_pattern("Qwen2.5-1.5B")

        assert params is not None
        assert params.count == 1.5
        assert params.scale == ParameterScale.BILLION

    def test_extract_parameter_pattern_million(self):
        """Test parameter extraction for million-scale models.

        Should extract ParameterCount(350, MILLION) from model name.
        """
        params = extract_parameter_pattern("model-350m")

        assert params is not None
        assert params.count == 350.0
        assert params.scale == ParameterScale.MILLION
        # The size estimate counts in billions.
        assert params.total_billions == pytest.approx(0.35)

    def test_model_size_to_string(self):
        """Test ModelSize to_string method.

        Should format size with tilde and range for estimates.
        """
        size = ModelSize(size_gb=4.2, min_gb=4.0, max_gb=4.5, is_estimate=True, source="test")
        assert size.to_string() == "~4.0-4.5 GB"

        size_exact = ModelSize(size_gb=4.2, min_gb=4.2, max_gb=4.2, is_estimate=False, source="api")
        assert size_exact.to_string() == "~4.2 GB"

    def test_parameter_count_to_string(self):
        """Test ParameterCount to_string method.

        Should format with B or M suffix based on scale.
        """
        params_b = ParameterCount(count=7.0, scale=ParameterScale.BILLION, is_estimate=False)
        assert params_b.to_string() == "7B"  # Integer billions don't show decimal

        params_decimal = ParameterCount(count=1.5, scale=ParameterScale.BILLION, is_estimate=False)
        assert params_decimal.to_string() == "1.5B"  # Non-integer billions show decimal

        params_m = ParameterCount(count=350.0, scale=ParameterScale.MILLION, is_estimate=False)
        assert params_m.to_string() == "350M"  # Millions are always integers


# ============ Measured on-disk size + metadata rewrite (#220 helpers) ============


class TestMeasureDirSize:
    """measure_dir_size_gb: real recursive byte count, defensive on missing paths.

    Reported in DECIMAL GB (#316), the same unit the catalog and Hugging Face
    quote, so an artifact does not appear to shrink the moment it lands on disk.
    """

    def test_sums_nested_files(self, tmp_path):
        (tmp_path / "a.bin").write_bytes(b"\x00" * 500_000)  # 0.0005 GB
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "b.bin").write_bytes(b"\x00" * 250_000)  # 0.00025 GB
        assert abs(measure_dir_size_gb(tmp_path) - 0.00075) < 1e-9

    def test_missing_dir_returns_zero(self, tmp_path):
        assert measure_dir_size_gb(tmp_path / "does-not-exist") == 0.0

    def test_single_file_path(self, tmp_path):
        f = tmp_path / "w.bin"
        f.write_bytes(b"\x00" * 500_000)  # 0.0005 GB
        assert abs(measure_dir_size_gb(f) - 0.0005) < 1e-9


class TestRewriteSizeInMetadata:
    """rewrite_size_in_metadata: replace/append Size, add disk_size_gb, keep rest."""

    def test_replaces_existing_size_line(self):
        meta = (
            "Model ID: org/x\nSize: ~117.6 GB\nParameters: 8B\n"
            "Last Modified: 2024-09-25 17:00:57+00:00"
        )
        out = rewrite_size_in_metadata(meta, 1.834)
        lines = out.split("\n")
        assert "Size: ~1.8 GB" in lines
        assert "Disk Size GB: 1.83" in lines
        # The old (wrong) size is gone and not duplicated.
        assert sum(1 for line in lines if line.startswith("Size:")) == 1
        assert "117.6" not in out
        # Other lines (including value-side colons) are preserved verbatim.
        assert "Model ID: org/x" in lines
        assert "Parameters: 8B" in lines
        assert "Last Modified: 2024-09-25 17:00:57+00:00" in lines

    def test_appends_when_size_absent(self):
        out = rewrite_size_in_metadata("Author: foo", 2.0)
        assert out == "Author: foo\nSize: ~2.0 GB\nDisk Size GB: 2.00"

    def test_none_and_empty_metadata(self):
        expected = "Size: ~1.8 GB\nDisk Size GB: 1.83"
        assert rewrite_size_in_metadata(None, 1.834) == expected
        assert rewrite_size_in_metadata("", 1.834) == expected

    def test_idempotent(self):
        meta = "Model ID: org/x\nSize: ~40.2 GB\nParameters: 7B"
        once = rewrite_size_in_metadata(meta, 3.14)
        twice = rewrite_size_in_metadata(once, 3.14)
        assert once == twice


@pytest.mark.parametrize(
    "repo, count, scale",
    [
        # "4bit" is a quantization, not four billion parameters.
        ("mlx-community/SmolLM-135M-Instruct-4bit", 135, "M"),
        ("x/gemma-3-270m-it-4bit", 270, "M"),
        ("mlx-community/Qwen3-4B-4bit", 4, "B"),
        ("x/Llama-3.2-1B-Instruct-8bit", 1, "B"),
    ],
)
def test_a_quantization_suffix_is_not_a_parameter_count(repo, count, scale):
    from src.utils.hf_model_metadata import extract_parameter_pattern

    found = extract_parameter_pattern(repo)
    assert (found.count, found.to_string()[-1]) == (count, scale)
