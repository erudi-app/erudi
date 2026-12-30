"""Tests for `CPU_Engine` post-migration to `BaseLlamaCppEngine`.

Covers the CPU-specific spawn context (`_prepare_spawn_context`: the window,
no thread count) and the inherited llama-cpp-shared behaviour (`_select_gguf`
quant priority, `_translate_payload_kwargs` rename, the `/props` read). The
exact spawn argv is pinned by `test_inference_seams.py::TestFullSpawnArgv`; the
shared subprocess lifecycle by `test_base_chat_server_engine.py`.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.core.exceptions import EngineException
from src.engines.cpu_engine import CPU_Engine


# =====================================================================
# UNIT — spawn context / argv
# =====================================================================


@pytest.mark.unit
class TestSpawnContextAndArgv:
    def test_an_unreadable_gguf_spawns_without_c_and_one_warning(self, monkeypatch, caplog):
        """The window cannot be sized (no readable GGUF header): no ``-c``,
        llama-server's own fit resolves the window at load."""
        monkeypatch.delenv("ERUDI_CTX", raising=False)
        CPU_Engine._window_memory = {}
        with caplog.at_level(logging.WARNING, logger="erudi"):
            ctx = CPU_Engine._prepare_spawn_context(Path("/m.gguf"), "erudi-7")
        assert ctx["gpu_layers"] == 0
        # No thread count: llama.cpp's own default (physical / performance cores).
        assert "threads" not in ctx
        assert ctx["ctx_size"] is None
        assert "spawn_memory_bound" not in ctx
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1

    def test_prepare_spawn_context_passes_the_computed_window(self, monkeypatch):
        from src.engines import gguf_memory, memory_pressure

        monkeypatch.delenv("ERUDI_CTX", raising=False)
        monkeypatch.setattr(memory_pressure, "effective_total_ram_bytes", lambda: 16 * 1024**3)
        CPU_Engine._window_memory = {
            str(Path("/m.gguf")): {"cap": 20_480, "faulty": None, "at": time.time()}
        }
        seen = {}

        def _spawn_window(path, *, total_ram_bytes, brake_cap=None, mmproj_path=None):
            seen.update(path=path, total=total_ram_bytes, cap=brake_cap, mmproj=mmproj_path)
            return gguf_memory.SpawnWindow(
                window=20_480,
                trained=40_960,
                static_window=40_960,
                memory_bound=False,
                cut_by_estimate=True,
                kv_token_bytes=114_688,
                static_anonymous_bytes=123,
                weights_bytes=456,
            )

        monkeypatch.setattr(gguf_memory, "spawn_window", _spawn_window)
        try:
            ctx = CPU_Engine._prepare_spawn_context(Path("/m.gguf"), "erudi-7")
        finally:
            CPU_Engine._window_memory = {}
        assert seen == {
            "path": Path("/m.gguf"),
            "total": 16 * 1024**3,
            "cap": 20_480,
            "mmproj": None,
        }
        assert ctx["ctx_size"] == 20_480
        assert ctx["trained_context_tokens"] == 40_960
        assert ctx["static_window_tokens"] == 40_960
        assert ctx["kv_token_bytes"] == 114_688
        assert ctx["static_anonymous_bytes"] == 123
        assert ctx["weights_bytes"] == 456
        assert ctx["spawn_memory_bound"] is False
        assert ctx["spawn_cut_by_estimate"] is True
        argv = [
            str(a)
            for a in CPU_Engine._build_spawn_argv(
                llama_server=Path("/bin/llama-server"),
                model_gguf=Path("/m.gguf"),
                alias="erudi-7",
                port=8123,
                **ctx,
            )
        ]
        assert argv[argv.index("-c") + 1] == "20480"

    def test_prepare_spawn_context_honours_erudi_ctx_env(self, monkeypatch):
        from src.engines import gguf_memory

        monkeypatch.setenv("ERUDI_CTX", "8192")
        monkeypatch.setattr(gguf_memory, "spawn_window", lambda *a, **k: pytest.fail("sized"))
        ctx = CPU_Engine._prepare_spawn_context(Path("/m.gguf"), "erudi-7")
        assert ctx["ctx_size"] == 8192

    # The two return paths of ``_prepare_spawn_context``: ERUDI_CTX, and the
    # shared llama.cpp sizing (an unreadable header and a brake respawn take
    # it too; test_an_unreadable_gguf_spawns_without_c_and_one_warning checks
    # the unreadable context).
    @pytest.mark.parametrize("case", ["sized", "pinned"])
    def test_no_spawn_passes_a_thread_count(self, monkeypatch, case):
        """#661: ``--threads`` = every logical CPU collapsed generation on
        an 8C/16T Ryzen with a few idle apps (0.66 tok/s against 17.3 at 8).
        llama-server's own default (``common_cpu_get_num_math``: physical
        cores) applies, at a load and at
        a brake respawn alike."""
        from src.engines import gguf_memory

        monkeypatch.delenv("ERUDI_CTX", raising=False)
        CPU_Engine._window_memory = {}
        if case == "pinned":
            monkeypatch.setenv("ERUDI_CTX", "8192")
        if case == "sized":
            window = SimpleNamespace(
                window=8192,
                trained=40_960,
                static_window=8192,
                kv_token_bytes=114_688,
                static_anonymous_bytes=1,
                weights_bytes=1,
                memory_bound=True,
                cut_by_estimate=False,
            )
            monkeypatch.setattr(gguf_memory, "spawn_window", lambda *a, **kw: window)
        ctx = CPU_Engine._prepare_spawn_context(Path("/m.gguf"), "erudi-7")
        argv = [
            str(x)
            for x in CPU_Engine._build_spawn_argv(
                llama_server=Path("/bin/llama-server"),
                model_gguf=Path("/m.gguf"),
                alias="erudi-7",
                port=8123,
                **ctx,
            )
        ]
        assert "threads" not in ctx
        assert "--threads" not in argv and "-t" not in argv


# =====================================================================
# UNIT — _select_gguf (inherited from BaseLlamaCppEngine)
# =====================================================================


@pytest.mark.unit
class TestSelectGguf:
    def test_explicit_gguf_file_returned_as_is(self, tmp_path):
        f = tmp_path / "model-q4_k_m.gguf"
        f.write_bytes(b"\x00" * 16)
        assert CPU_Engine._select_gguf(f) == f.resolve()

    def test_non_gguf_file_raises(self, tmp_path):
        f = tmp_path / "model.safetensors"
        f.write_bytes(b"\x00" * 16)
        with pytest.raises(EngineException, match=".gguf"):
            CPU_Engine._select_gguf(f)

    def test_directory_picks_q4_k_m_first(self, tmp_path):
        d = tmp_path / "mdl"
        d.mkdir()
        for name in ["model-q8_0.gguf", "model-q4_k_m.gguf", "model-f16.gguf"]:
            (d / name).write_bytes(b"\x00" * 1000)
        picked = CPU_Engine._select_gguf(d)
        assert picked.name == "model-q4_k_m.gguf"

    def test_directory_empty_raises(self, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        with pytest.raises(EngineException, match="No GGUF model file"):
            CPU_Engine._select_gguf(d)


# =====================================================================
# UNIT — _translate_payload_kwargs (HF → llama.cpp wire names)
# =====================================================================


@pytest.mark.unit
class TestTranslatePayloadKwargs:
    def test_repetition_penalty_translated(self):
        out = CPU_Engine._translate_payload_kwargs(
            {
                "repetition_penalty": 1.2,
                "repetition_context_size": 96,
            }
        )
        assert out == {"repeat_penalty": 1.2, "repeat_last_n": 96}

    def test_other_kwargs_passthrough(self):
        out = CPU_Engine._translate_payload_kwargs(
            {
                "top_k": 50,
                "min_p": 0.05,
                "seed": 7,
            }
        )
        assert out == {"top_k": 50, "min_p": 0.05, "seed": 7}

    def test_enable_thinking_becomes_chat_template_kwargs(self):
        # #266: llama-server has no top-level enable_thinking field; it must
        # travel via chat_template_kwargs to reach the Jinja chat template
        # (templates without the kwarg ignore it harmlessly).
        out = CPU_Engine._translate_payload_kwargs(
            {
                "repetition_penalty": 1.1,
                "repetition_context_size": 64,
                "enable_thinking": False,
            }
        )
        assert out == {
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }


# =====================================================================
# UNIT — config attrs
# =====================================================================


@pytest.mark.unit
class TestCpuEngineConfig:
    def test_port_range_starts_in_canonical_block(self):
        # llama.cpp owns 27200–27299 inside Erudi's canonical 271xx–273xx block,
        # clear of the backend (27182–27199) and MLX (27300–27399).
        assert CPU_Engine._port_range_start == 27200
        assert CPU_Engine._port_range_start + CPU_Engine._port_range_count <= 27300


# =====================================================================
# UNIT — _read_server_properties (the allocated window, read after boot)
# =====================================================================


def _props_handle() -> dict:
    return {
        "pid": 1,
        "proc": MagicMock(),
        "port": 27200,
        "base_url": "http://127.0.0.1:27200",
        "alias": "erudi-7",
        "model_path": "/m.gguf",
        "api_key": "spawn-key",
    }


def _props_payload() -> dict:
    """The `/props` shape the pinned b10883 answers (verified on a real spawn
    of the bundled binary against SmolLM2-135M without `-c`)."""
    return {
        "default_generation_settings": {"n_ctx": 40960},
        "chat_template_caps": {
            "supports_reasoning_effort": False,
            "supports_system_role": True,
        },
        "chat_template": "{{ bos_token }}...",
    }


@pytest.mark.unit
class TestReadServerProperties:
    """After the probe, ONE bounded `GET /props` reads what llama-server
    actually allocated: `default_generation_settings.n_ctx` is the window the
    engine's fit resolved (trained window, or less when memory demanded it) —
    the value every percentage, warning and budget downstream must use, which
    the declared ceiling (ERUDI_CTX) cannot substitute for."""

    def test_success_stamps_window_caps_and_template_on_the_handle(self):
        handle = _props_handle()
        resp = MagicMock(status_code=200)
        resp.json.return_value = _props_payload()
        with patch("src.engines.base_llama_cpp_engine.requests.get", return_value=resp) as mock_get:
            CPU_Engine._read_server_properties(handle)
        assert handle["context_tokens"] == 40960
        assert handle["chat_template_caps"] == {
            "supports_reasoning_effort": False,
            "supports_system_role": True,
        }
        assert handle["chat_template"] == "{{ bos_token }}..."
        url = mock_get.call_args.args[0]
        assert url == "http://127.0.0.1:27200/props"
        # The child only answers its own per-spawn key, and a wedged server
        # must not stall the load: the call is authenticated and bounded.
        kwargs = mock_get.call_args.kwargs
        assert kwargs["headers"] == {"Authorization": "Bearer spawn-key"}
        assert 0 < kwargs["timeout"] <= 5.0

    def test_timeout_degrades_to_none_with_one_warning(self, caplog):
        """A /props hiccup costs the window metadata, never the model: every
        failure (a timeout, a refused connection, a body that is not JSON)
        lands in the one guard, which never raises."""
        handle = _props_handle()
        with patch(
            "src.engines.base_llama_cpp_engine.requests.get",
            side_effect=requests.Timeout("no answer"),
        ):
            with caplog.at_level(logging.WARNING):
                CPU_Engine._read_server_properties(handle)
        assert handle["context_tokens"] is None
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1

    def test_http_500_degrades_to_none_with_one_warning(self, caplog):
        handle = _props_handle()
        # A body that would read fine: only the status refuses it.
        resp = MagicMock(status_code=500, text="boom")
        resp.json.return_value = _props_payload()
        with patch("src.engines.base_llama_cpp_engine.requests.get", return_value=resp):
            with caplog.at_level(logging.WARNING):
                CPU_Engine._read_server_properties(handle)
        assert handle["context_tokens"] is None
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1

    def test_missing_n_ctx_degrades_to_none_with_one_warning(self, caplog):
        handle = _props_handle()
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"chat_template": "t"}
        with patch("src.engines.base_llama_cpp_engine.requests.get", return_value=resp):
            with caplog.at_level(logging.WARNING):
                CPU_Engine._read_server_properties(handle)
        assert handle["context_tokens"] is None
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
