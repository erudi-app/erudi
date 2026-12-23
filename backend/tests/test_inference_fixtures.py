"""The model fixtures of the end-to-end suites (``tools/inference-mock``).

The suites never download a model: they generate tiny ones. Each fixture must
pass every check Erudi runs on a real model before it spawns a child, so that
the provisioning, the capability detection and the window sizing run their
real code on it:

* ``make_fixture_gguf.py``, four variants: a chat template that declares
  tools (Qwen/ChatML), no template (tools off), the strict Mistral v0.3
  template (alternation enforced, 9-character tool-call ids), and a vision
  model (with an ``mmproj`` projector);
* ``make_fixture_mlx.py``: an MLX snapshot whose tokenizer the real
  ``AutoTokenizer`` loads and whose template mlx-vlm maps to a tool parser.

Both builders are standard library only and write the same bytes every time.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from tests._inference_mock import MAKE_FIXTURE_GGUF, MAKE_FIXTURE_MLX, load

pytestmark = pytest.mark.unit

ONE_MB = 1024 * 1024


@pytest.fixture(scope="module")
def gguf_builder():
    return load(MAKE_FIXTURE_GGUF)


@pytest.fixture(scope="module")
def mlx_builder():
    return load(MAKE_FIXTURE_MLX)


@pytest.fixture(scope="module")
def ggufs(gguf_builder, tmp_path_factory):
    out = tmp_path_factory.mktemp("gguf")
    return {variant: gguf_builder.build(variant, out) for variant in gguf_builder.VARIANTS}


@pytest.fixture(scope="module")
def mlx_dir(mlx_builder, tmp_path_factory):
    return mlx_builder.build(tmp_path_factory.mktemp("mlx"))


def _model(directory: Path) -> Path:
    return next(p for p in directory.glob("*.gguf") if "mmproj" not in p.name)


def _tree(directory: Path) -> dict:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


class TestGgufFixtures:
    def test_each_is_small_and_the_same_every_time(self, gguf_builder, ggufs, tmp_path):
        for variant, directory in ggufs.items():
            again = gguf_builder.build(variant, tmp_path / "again")
            assert _tree(again) == _tree(directory), variant
            assert sum(len(b) for b in _tree(directory).values()) < ONE_MB, variant

    def test_erudis_header_reader_reads_each(self, ggufs):
        from src.engines import gguf_header, gguf_memory

        for variant, directory in ggufs.items():
            header = gguf_header.parse_header(_model(directory))
            assert header.fields["general.architecture"] == "qwen2", variant
            assert header.tensors, variant
            shape = gguf_memory.read_shape(_model(directory))
            assert shape.context_length == 4096 and shape.block_count == 2, variant

    def test_the_gguf_package_reads_each_identically(self, ggufs):
        gguf = pytest.importorskip("gguf")
        from src.engines import gguf_header

        for variant, directory in ggufs.items():
            for path in directory.glob("*.gguf"):
                ours = gguf_header.parse_header(path).fields
                reader = gguf.GGUFReader(str(path))
                for name, field in reader.fields.items():
                    if name.startswith("GGUF.") or name not in ours:
                        continue
                    if isinstance(ours[name], (str, int, float, bool)):
                        assert field.contents() == pytest.approx(ours[name]), (variant, name)
                assert {t.name for t in reader.tensors} == {
                    t.name for t in gguf_header.parse_header(path).tensors
                }

    def test_the_integrity_gate_accepts_each(self, ggufs):
        from src.engines.cpu_engine import CPU_Engine

        for directory in ggufs.values():
            CPU_Engine.validate_local_artifact(directory)

    def test_the_capabilities_follow_the_variant(self, ggufs):
        from src.engines.cpu_engine import CPU_Engine

        expected = {
            "template": (True, True, False),
            "no-template": (False, False, False),
            "mistral": (True, True, False),
            "vision": (True, True, True),
        }
        for variant, (tools, wire, vision) in expected.items():
            directory = ggufs[variant]
            assert CPU_Engine.compute_supports_tools(directory) is tools, variant
            assert CPU_Engine.compute_wire_tools(directory) is wire, variant
            assert CPU_Engine.model_supports_vision(directory) is vision, variant

    def test_the_mistral_template_is_strict(self, ggufs):
        from src.engines.alternation_capability import (
            TOOL_USER,
            USER_USER,
            tokenizer_alternation_rules,
        )
        from src.engines.gguf_chat_template import load_gguf_chat_template

        strict = load_gguf_chat_template(_model(ggufs["mistral"]))
        assert tokenizer_alternation_rules(strict) == {USER_USER, TOOL_USER}
        assert (
            tokenizer_alternation_rules(load_gguf_chat_template(_model(ggufs["template"])))
            == frozenset()
        )

        def render(call_id):
            return strict.apply_chat_template(
                [
                    {"role": "user", "content": "q"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": {"expression": "1"},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": call_id, "content": "1"},
                ],
                add_generation_prompt=True,
            )

        assert "[TOOL_CALLS]" in render("AbCdEf123")
        with pytest.raises(Exception, match="length 9"):
            render("short")

    def test_the_names_say_what_the_files_hold(self, ggufs, caplog):
        """F16 weights, ``general.file_type`` 1 (MOSTLY_F16), ``-f16`` in the
        name: the download's file pick finds a quant it knows (an unknown one
        is a WARNING) and nothing claims a quantization the file lacks. The
        vision variant's one projector is a ``clip`` GGUF."""
        import logging

        from src.domains.llms.services import pick_best_gguf
        from src.engines import gguf_header

        for variant, directory in ggufs.items():
            names = sorted(p.name for p in directory.glob("*.gguf"))
            for name in names:
                assert name.endswith("-f16.gguf"), name
                header = gguf_header.parse_header(directory / name)
                assert header.fields["general.file_type"] == 1, name
                assert {t.ggml_type for t in header.tensors} == {1}, name
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="erudi"):
                assert pick_best_gguf(names) == _model(directory).name, variant
            assert not [r for r in caplog.records if r.levelno >= logging.WARNING], variant
        (projector,) = ggufs["vision"].glob("mmproj-*.gguf")
        assert gguf_header.parse_header(projector).fields["general.architecture"] == "clip"

    def test_the_command_line_builds_every_variant(self, gguf_builder, tmp_path):
        result = subprocess.run(
            [sys.executable, str(MAKE_FIXTURE_GGUF), str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        for variant in gguf_builder.VARIANTS:
            assert list((tmp_path / variant).glob("*.gguf")), variant


class TestMlxFixture:
    def test_small_and_the_same_every_time(self, mlx_builder, mlx_dir, tmp_path):
        again = mlx_builder.build(tmp_path / "again")
        assert _tree(again) == _tree(mlx_dir)
        assert sum(len(b) for b in _tree(mlx_dir).values()) < ONE_MB

    def test_the_integrity_gate_accepts_it(self, mlx_dir):
        from src.engines import integrity

        integrity.validate_hf_snapshot(mlx_dir)

    def test_the_real_auto_tokenizer_loads_it(self, mlx_dir):
        from src.engines.mlx_engine import MLX_Engine

        tokenizer = MLX_Engine._load_capability_tokenizer(mlx_dir)
        assert "<tool_call>" in tokenizer.chat_template
        assert tokenizer.encode("hello world", add_special_tokens=False)
        assert MLX_Engine.compute_supports_tools(mlx_dir) is True

    def test_mlx_vlm_infers_a_tool_parser(self, mlx_dir):
        tool_parsers = pytest.importorskip("mlx_vlm.tool_parsers")
        template = json.loads((mlx_dir / "tokenizer_config.json").read_text("utf-8"))[
            "chat_template"
        ]
        assert tool_parsers._infer_tool_parser(template) == "json_tools"

    def test_the_window_and_vision_come_from_its_config(self, mlx_dir):
        from src.engines.mlx_engine import MLX_Engine

        assert MLX_Engine._trained_window_of(mlx_dir) == 4096
        assert MLX_Engine.model_supports_vision(mlx_dir) is False

    def test_the_weights_are_a_safetensors_file_with_its_provenance(self, mlx_dir):
        raw = (mlx_dir / "model.safetensors").read_bytes()
        (length,) = struct.unpack_from("<Q", raw, 0)
        header = json.loads(raw[8 : 8 + length])
        assert header["__metadata__"]["format"] == "mlx"
        readme = (mlx_dir / "README.md").read_text("utf-8")
        assert readme.startswith("---\n") and "library_name: mlx" in readme

    def test_the_command_line(self, tmp_path):
        result = subprocess.run(
            [sys.executable, str(MAKE_FIXTURE_MLX), str(tmp_path / "out")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "out" / "config.json").is_file()


class TestMlxVariants:
    """The MLX counterparts of the GGUF fixtures: the macOS suite runs the MLX
    engine, which installs MLX snapshots only."""

    def test_each_variant_is_small_and_the_same_every_time(self, mlx_builder, tmp_path):
        for variant in mlx_builder.VARIANTS:
            first = mlx_builder.build(tmp_path / "a" / variant, variant)
            again = mlx_builder.build(tmp_path / "b" / variant, variant)
            assert _tree(again) == _tree(first), variant
            assert sum(len(b) for b in _tree(first).values()) < ONE_MB, variant

    def test_each_variant_passes_the_integrity_gate_and_loads_its_tokenizer(
        self, mlx_builder, tmp_path
    ):
        from src.engines import integrity
        from src.engines.mlx_engine import MLX_Engine

        for variant in mlx_builder.VARIANTS:
            snapshot = mlx_builder.build(tmp_path / variant, variant)
            integrity.validate_hf_snapshot(snapshot)
            tokenizer = MLX_Engine._load_capability_tokenizer(snapshot)
            assert tokenizer.encode("hello world", add_special_tokens=False), variant
            assert MLX_Engine.compute_supports_tools(snapshot) is True, variant
            assert MLX_Engine._trained_window_of(snapshot) == 4096, variant

    def test_the_vision_variant_reads_every_image_at_the_gguf_projectors_cost(
        self, mlx_builder, tmp_path
    ):
        from src.engines.image_tokens import image_token_rule_for_mlx, rule_from_mmproj
        from src.engines.mlx_engine import MLX_Engine

        snapshot = mlx_builder.build(tmp_path / "vision", "vision")
        assert MLX_Engine.model_supports_vision(snapshot) is True
        assert MLX_Engine.model_reads_one_image(snapshot) is False
        # The GGUF vision fixture's projector: Qwen2-VL, 14-pixel patches
        # merged 2 x 2. The specs count an image at one formula on both engines.
        mlx_rule = image_token_rule_for_mlx(snapshot)
        gguf_rule = rule_from_mmproj(
            {"clip.projector_type": "qwen2vl_merger", "clip.vision.patch_size": 14}
        )
        assert (
            (mlx_rule.kind, mlx_rule.factor)
            == (gguf_rule.kind, gguf_rule.factor)
            == (
                gguf_rule.kind,
                28,
            )
        )

    def test_the_mistral_variant_carries_the_gguf_fixtures_strict_template(
        self, mlx_builder, gguf_builder, tmp_path
    ):
        from src.engines.mlx_engine import MLX_Engine

        snapshot = mlx_builder.build(tmp_path / "mistral", "mistral")
        settings = json.loads((snapshot / "tokenizer_config.json").read_text("utf-8"))
        assert settings["chat_template"] == gguf_builder.MISTRAL_V03_TEMPLATE
        assert MLX_Engine.model_supports_vision(snapshot) is False
        tokenizer = MLX_Engine._load_capability_tokenizer(snapshot)
        assert tokenizer.bos_token == "<s>" and tokenizer.eos_token == "</s>"

    @pytest.mark.parametrize(
        ("variant", "parser"),
        [("text", "json_tools"), ("vision", "json_tools"), ("mistral", "mistral")],
    )
    def test_mlx_vlm_infers_each_variants_tool_parser(self, mlx_builder, tmp_path, variant, parser):
        tool_parsers = pytest.importorskip("mlx_vlm.tool_parsers")
        snapshot = mlx_builder.build(tmp_path / variant, variant)
        template = json.loads((snapshot / "tokenizer_config.json").read_text("utf-8"))
        assert tool_parsers._infer_tool_parser(template["chat_template"]) == parser

    def test_padded_weights_are_exactly_the_size_asked_and_still_a_safetensors(
        self, mlx_builder, tmp_path
    ):
        from src.engines import integrity

        size = 12 * ONE_MB
        snapshot = mlx_builder.build(tmp_path / "slow", "text", size)
        raw = (snapshot / "model.safetensors").read_bytes()
        assert len(raw) == size
        (length,) = struct.unpack_from("<Q", raw, 0)
        header = json.loads(raw[8 : 8 + length])
        ends = sorted(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        # The tensors fill the file to its last byte: a valid safetensors.
        assert 8 + length + ends[-1] == size
        assert mlx_builder.PADDING_TENSOR in header
        integrity.validate_hf_snapshot(snapshot)
