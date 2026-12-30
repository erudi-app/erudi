"""Gap coverage for `BaseLlamaCppEngine` shared llama-server plumbing.

Complements `test_base_chat_server_engine.py`, the CPU/CUDA engine files and
the full spawn argv of `test_inference_seams.py` (`TestFullSpawnArgv`): binary
resolution with the cross-flavour fallback, GGUF selection edge cases
(unknown quants, mmproj exclusion), the vision verdict of an unreadable
artifact, the Popen terminate/alive helpers, the spawn handle, the CPU
child's environment and the per-spawn API key.
"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core import child_stop
from src.core.exceptions import EngineException
from src.engines import base_llama_cpp_engine as base_mod
from src.engines.cpu_engine import CPU_Engine
from src.engines.cuda_engine import CUDA_Engine


def _touch(path, size=16):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * size)
    return path


# =====================================================================
# UNIT - llama-server binary resolution
# =====================================================================


@pytest.mark.unit
class TestFindLlamaServer:
    def test_falls_back_to_other_flavour(self, tmp_path, monkeypatch, caplog):
        exe = "llama-server.exe" if os.name == "nt" else "llama-server"
        monkeypatch.setattr(base_mod, "ROOT_DIR", tmp_path)
        cuda_binary = _touch(tmp_path / "artifacts" / "llama-cpp" / "cuda" / "bin" / exe)
        empty_cpu = tmp_path / "artifacts" / "llama-cpp" / "cpu" / "bin"
        empty_cpu.mkdir(parents=True)
        # Same capture as the both-flavours test below, so its "no WARNING"
        # is proven able to see one.
        with caplog.at_level(logging.WARNING, logger="erudi"):
            assert CPU_Engine._find_llama_server(empty_cpu) == cuda_binary
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any(
            f"falling back to the cuda build at {cuda_binary}" in m for m in warnings
        ), warnings

    @pytest.mark.parametrize("engine,flavour", [(CPU_Engine, "cpu"), (CUDA_Engine, "cuda")])
    def test_each_engine_runs_its_own_flavour_when_both_ship(
        self, tmp_path, monkeypatch, caplog, engine, flavour
    ):
        """The CUDA installer ships both builds: no fallback, no WARNING."""
        exe = "llama-server.exe" if os.name == "nt" else "llama-server"
        monkeypatch.setattr(base_mod, "ROOT_DIR", tmp_path)
        for f in ("cpu", "cuda"):
            _touch(tmp_path / "artifacts" / "llama-cpp" / f / "bin" / exe)
        with caplog.at_level(logging.WARNING, logger="erudi"):
            found = engine._find_llama_server()
        assert found == tmp_path / "artifacts" / "llama-cpp" / flavour / "bin" / exe
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_missing_everywhere_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(base_mod, "ROOT_DIR", tmp_path)
        install = tmp_path / "nothing" / "bin"
        install.mkdir(parents=True)
        with pytest.raises(EngineException, match="llama-server binary not found"):
            CPU_Engine._find_llama_server(install)


# =====================================================================
# UNIT - GGUF selection edge cases
# =====================================================================


@pytest.mark.unit
class TestSelectGgufEdgeCases:
    def test_mmproj_files_never_selected(self, tmp_path):
        # The projector carries the preferred quant in its name and the model
        # none: without the mmproj filter the projector would win the quant
        # priority. Left alone, the model is the directory's single GGUF.
        model = _touch(tmp_path / "model-exotic.gguf")
        _touch(tmp_path / "mmproj-model-q4_k_m.gguf")
        assert CPU_Engine._select_gguf(tmp_path) == model

    def test_unknown_quants_pick_the_first_by_name(self, tmp_path):
        # The download's own rule (pick_model_gguf): one picker for both sides.
        first = _touch(tmp_path / "model-alpha.gguf", size=4096)
        _touch(tmp_path / "model-beta.gguf", size=64)
        assert CPU_Engine._select_gguf(tmp_path) == first

    def test_a_split_quant_in_a_sub_folder_loads_from_its_first_part(self, tmp_path, monkeypatch):
        # The download keeps the repo's layout: a quant in a sub-folder, a draft
        # beside it carrying the preferred quant name, the projectors on top.
        from src.core import config

        monkeypatch.setattr(config, "LLM_DIR", tmp_path)
        model_dir = tmp_path / "42"
        sub = model_dir / "UD-Q4_K_M"
        _touch(sub / "M-UD-Q4_K_M-00002-of-00002.gguf")
        first = _touch(sub / "M-UD-Q4_K_M-00001-of-00002.gguf")
        _touch(model_dir / "MTP" / "dflash-M-Q4_K_M.gguf")
        _touch(model_dir / "mmproj-F32.gguf")
        projector = _touch(model_dir / "mmproj-F16.gguf")
        _touch(model_dir / "mmproj-BF16.gguf")
        assert CPU_Engine._select_gguf(model_dir) == first
        # The projector the download kept: F16 before BF16 before F32.
        assert CPU_Engine._find_mmproj(first) == projector

    def test_the_projector_search_stays_in_the_model_folder(self, tmp_path, monkeypatch):
        from src.core import config

        monkeypatch.setattr(config, "LLM_DIR", tmp_path)
        _touch(tmp_path / "mmproj-stray-F16.gguf")  # beside the model folders
        model = _touch(tmp_path / "42" / "x-Q4_K_M.gguf")
        assert CPU_Engine._find_mmproj(model) is None
        # A projector not named mmproj-*, anywhere in the model folder.
        projector = _touch(tmp_path / "42" / "vision" / "x.BF16-mmproj.gguf")
        assert CPU_Engine._find_mmproj(model) == projector

    def test_an_installed_full_model_named_mtp_still_loads(self, tmp_path):
        # Installed by an earlier version: one full model carrying its MTP layers.
        model = _touch(tmp_path / "Qwen3.5-9B-NEO-MAX-MTP-Q4_K_M.gguf")
        assert CPU_Engine._select_gguf(tmp_path) == model

    def test_a_folder_without_a_model_says_so(self, tmp_path):
        _touch(tmp_path / "mmproj-F16.gguf")
        with pytest.raises(EngineException) as caught:
            CPU_Engine._select_gguf(tmp_path)
        assert "Convert" not in str(caught.value.message)


# =====================================================================
# UNIT - vision detection via mmproj (#130)
# =====================================================================


@pytest.mark.unit
class TestVisionDetection:
    def test_find_mmproj_multiple_picks_first(self, tmp_path):
        model = _touch(tmp_path / "model-q4_k_m.gguf")
        _touch(tmp_path / "mmproj-a.gguf")
        _touch(tmp_path / "mmproj-b.gguf")
        found = CPU_Engine._find_mmproj(model)
        assert found is not None
        assert found.name.startswith("mmproj-")

    def test_model_supports_vision_unreadable_is_none(self, tmp_path):
        assert CPU_Engine.model_supports_vision(tmp_path / "missing") is None


# =====================================================================
# UNIT - Popen lifecycle helpers
# =====================================================================


@pytest.mark.unit
class TestProcessHelpers:
    def test_terminate_running_posix_sends_sigint(self):
        import signal as signal_mod

        proc = MagicMock()
        proc.poll.return_value = None
        with patch.object(child_stop.platform, "system", return_value="Linux"):
            CPU_Engine._terminate_process(proc)
        proc.send_signal.assert_called_once_with(signal_mod.SIGINT)
        proc.wait.assert_called_once()
        proc.kill.assert_not_called()

    def test_terminate_running_windows_uses_terminate(self):
        proc = MagicMock()
        proc.poll.return_value = None
        with patch.object(child_stop.platform, "system", return_value="Windows"):
            CPU_Engine._terminate_process(proc)
        proc.terminate.assert_called_once()

    def test_terminate_escalates_to_kill_on_stuck_wait(self):
        proc = MagicMock()
        proc.poll.return_value = None
        proc.wait.side_effect = TimeoutError("still alive")
        with patch.object(child_stop.platform, "system", return_value="Linux"):
            CPU_Engine._terminate_process(proc)
        proc.kill.assert_called_once()

    def test_a_tree_that_outlives_the_stop_is_named_as_such(self, monkeypatch, caplog):
        """The child left; a process it started did not. The record blames
        the tree, never llama-server itself."""
        monkeypatch.setattr(base_mod, "stop_child_tree", lambda proc: child_stop.CHILD_TREE_KILLED)
        with caplog.at_level(logging.WARNING):
            CPU_Engine._terminate_process(SimpleNamespace(pid=77))
        messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(messages) == 1
        assert "processes llama-server pid 77 started" in messages[0]
        assert "did not exit within" not in messages[0]

    def test_a_child_deaf_to_the_stop_is_named(self, monkeypatch, caplog):
        monkeypatch.setattr(base_mod, "stop_child_tree", lambda proc: child_stop.CHILD_KILLED)
        with caplog.at_level(logging.WARNING):
            CPU_Engine._terminate_process(SimpleNamespace(pid=77))
        assert any(
            "llama-server pid 77 did not exit within" in r.getMessage() for r in caplog.records
        )

    def test_terminate_swallows_poll_failure(self):
        proc = MagicMock()
        proc.poll.side_effect = OSError("gone")
        CPU_Engine._terminate_process(proc)  # best effort, no raise

    def test_proc_is_alive_matrix(self):
        assert CPU_Engine._proc_is_alive(None) is False
        running = MagicMock()
        running.poll.return_value = None
        assert CPU_Engine._proc_is_alive(running) is True
        exited = MagicMock()
        exited.poll.return_value = 1
        assert CPU_Engine._proc_is_alive(exited) is False
        broken = MagicMock()
        broken.poll.side_effect = OSError("gone")
        assert CPU_Engine._proc_is_alive(broken) is False


# =====================================================================
# UNIT - spawn-child handle assembly
# =====================================================================


def _spawn_cpu_child(tmp_path, monkeypatch, *, with_mmproj):
    """Run `CPU_Engine._spawn_child` against a fake Popen, capturing the argv."""
    model = _touch(tmp_path / "model-q4_k_m.gguf")
    if with_mmproj:
        _touch(tmp_path / "mmproj-model.gguf")
    server = _touch(tmp_path / "bin" / "llama-server")
    monkeypatch.setattr(CPU_Engine, "_find_llama_server", classmethod(lambda cls, d=None: server))
    captured = {}

    def fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        # `stdout` is part of the Popen contract `_spawn_child` relies on:
        # it creates the child with stdout=PIPE and hands the stream to the
        # output drainer (#361). None here means "this test captures no
        # output", which the drainer accepts as a no-op.
        return SimpleNamespace(pid=4242, stdout=None)

    monkeypatch.setattr(base_mod.subprocess, "Popen", fake_popen)
    handle = CPU_Engine._spawn_child(
        model_path=model,
        alias="erudi-1",
        port=27201,
        **CPU_Engine._prepare_spawn_context(model, "erudi-1"),
    )
    return handle, captured


@pytest.mark.unit
class TestSpawnChild:
    def _spawn(self, tmp_path, monkeypatch, *, with_mmproj):
        return _spawn_cpu_child(tmp_path, monkeypatch, with_mmproj=with_mmproj)

    def test_handle_carries_context_base_url_and_key(self, tmp_path, monkeypatch):
        handle, captured = self._spawn(tmp_path, monkeypatch, with_mmproj=False)
        assert handle["pid"] == 4242
        assert handle["port"] == 27201
        assert handle["base_url"] == "http://127.0.0.1:27201"
        assert handle["alias"] == "erudi-1"
        assert handle["gpu_layers"] == 0  # CPU context preserved for observability
        # No thread count is chosen: llama.cpp's own default applies.
        assert "threads" not in handle
        # The readiness probe and the inference client both authenticate, and
        # reach the child only through the handle: a key kept local to
        # `_spawn_child` would lock Erudi out of its own server.
        argv = captured["argv"]
        assert handle["api_key"] == argv[argv.index("--api-key") + 1]

    def test_the_child_starts_so_its_whole_tree_can_be_stopped(self, tmp_path, monkeypatch):
        """`child_stop.start_child`, which on Windows gives the child a job
        of its own (#910), is what starts it."""
        started = []
        real_start = base_mod.start_child
        monkeypatch.setattr(
            base_mod,
            "start_child",
            lambda argv, **kwargs: started.append(argv) or real_start(argv, **kwargs),
        )
        _, captured = self._spawn(tmp_path, monkeypatch, with_mmproj=False)
        assert started == [captured["argv"]]


# =====================================================================
# UNIT - the processor engine never initialises CUDA (#661)
# =====================================================================


@pytest.mark.unit
class TestCpuChildSeesNoGpu:
    """`CUDA_VISIBLE_DEVICES=-1` in the CPU child's environment, and only there.

    The CUDA installer ships the CPU llama-server for the processor engine,
    and `_find_llama_server` can still fall back to the CUDA build (a dev tree
    with one flavour). `-ngl 0` does not stop the CUDA build from initialising
    the card, which costs VRAM; `-1` masks every device, so even that fallback
    allocates none. The mask lives in the child's env: the backend's own
    environment, and the CUDA engine's pin, are untouched.
    """

    def test_a_user_value_is_overwritten_on_the_cpu_side_only(self, tmp_path, monkeypatch):
        # The child inherits the parent's environment with every GPU masked;
        # the backend's own value (which the next CUDA child reads) is kept.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        _handle, captured = _spawn_cpu_child(tmp_path, monkeypatch, with_mmproj=False)
        assert captured["kwargs"]["env"] == {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


# =====================================================================
# UNIT - local-only hardening of the spawned llama-server
# =====================================================================


@pytest.mark.unit
class TestSpawnHardeningFlags:
    """llama-server must not be left open to everything on the loopback.

    Spawned without `--api-key`, llama-server authenticates NOTHING: every
    endpoint answers any caller that can reach 127.0.0.1. That includes
    `/slots`, enabled by default, which dumps the prompt of every in-flight
    request. So any other local process -- and any web page the user has open,
    since a browser can POST across origins to a loopback port -- can read what
    the user is currently asking the model and submit prompts of its own.
    The flags that close that surface are pinned in the full argv
    (`test_inference_seams.py::TestFullSpawnArgv`); these tests pin the key.
    """

    def test_api_key_never_starts_with_a_dash(self, tmp_path, monkeypatch):
        """A key that starts with "-" is read as an option by the server's
        argument parser, and the child fails to start. Random bytes whose
        first one is 0xF8 begin with "-" in URL-safe base64: the key must not."""
        import secrets

        monkeypatch.setattr(secrets, "token_bytes", lambda n=32: b"\xf8" * n)
        _handle, captured = _spawn_cpu_child(tmp_path, monkeypatch, with_mmproj=False)
        argv = captured["argv"]
        key = argv[argv.index("--api-key") + 1]
        assert not key.startswith("-")
        assert len(key) >= 32

    def test_each_spawn_gets_a_different_key(self, tmp_path, monkeypatch):
        """A key reused across spawns would stay valid after it leaked once.

        Per-spawn generation is what bounds the damage of a disclosure to the
        life of a single child process: swapping models (or a crash-respawn)
        invalidates whatever an attacker scraped.
        """
        _h1, first = _spawn_cpu_child(tmp_path, monkeypatch, with_mmproj=False)
        _h2, second = _spawn_cpu_child(tmp_path, monkeypatch, with_mmproj=False)
        first_argv, second_argv = first["argv"], second["argv"]
        first_key = first_argv[first_argv.index("--api-key") + 1]
        second_key = second_argv[second_argv.index("--api-key") + 1]
        assert first_key != second_key

    def test_the_key_never_reaches_the_logs(self, tmp_path, monkeypatch, caplog):
        """Backend logs are written to a world-readable temp file and shipped
        in bug reports; a key printed there outlives the process that used it
        and re-opens the very hole `--api-key` closes.
        """
        with caplog.at_level(logging.DEBUG):
            handle, _captured = _spawn_cpu_child(tmp_path, monkeypatch, with_mmproj=True)
        key = handle["api_key"]
        assert key
        for record in caplog.records:
            assert key not in record.getMessage()
