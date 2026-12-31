"""Tests for `MLX_Engine` in server-mode (subprocess `mlx_lm.server`).

This file is written **before** the implementation (TDD-RED phase). All tests
target the post-refactor API described in `plan: refactor/mlx-server-subprocess`.
Until Phase 2 lands the new `MLX_Engine` implementation, these tests should
exercise the post-refactor server-mode API (spawn / probe / cleanup / swap)
and the regressions now run over the live ChatOpenAI path.

Test sections:
    - **Unit** (`@pytest.mark.unit`): fully mocked, no MLX dependency, no
      subprocess spawn. Runs on Linux CI.
    - **Integration engine** (`@pytest.mark.mlx_only`): spawns a real
      `mlx_lm.server` subprocess against a small downloaded model. Skipped
      on Linux CI via the `mlx_test_model_path` fixture.
    - **Thinking model regression** (`@pytest.mark.mlx_only`, opt-in via
      `ERUDI_TEST_THINKING=1`): two layers (#554) — the raw-SSE test pins the
      server contract (thinking ACTIVATES via `--enable-thinking` and arrives
      in the dedicated `delta.reasoning` field, no `<think>` markers leaking
      into `delta.content`), and the runner test pins that thinking flows as
      `thinking` events without leaking into the `answer` stream.
    - **Gemma EOS regression** (`@pytest.mark.mlx_only`, opt-in via
      `ERUDI_TEST_GEMMA=1`): validates the audit's GAP #15 (Gemma
      `<end_of_turn>` may not be in `eos_token_ids` natively). If it fails,
      Phase 2 must wire a per-family `stop` fallback.
    - **E2E full-stack** (`@pytest.mark.e2e @pytest.mark.mlx_only`): drives
      the new engine through the actual FastAPI endpoints
      (`POST /erudi/conversations/{id}/query`, ...) to confirm no
      observable contract regression downstream of the engine.

Patch targets (Phase 2 module shape assumed):
    - `src.engines.mlx_engine.mp` — `multiprocessing as mp`, used as `mp.Process(...)`.
    - `src.engines.base_chat_server_engine.requests` — http client (same pattern as
      `cpu_engine.py:25`).
    - `src.engines.base_chat_server_engine.socket` — module-level import for `_pick_free_port`.

Run examples:
    pytest backend/tests/test_mlx_engine_server.py -m unit          # CI-friendly
    pytest backend/tests/test_mlx_engine_server.py -m mlx_only      # local Mac
    ERUDI_TEST_THINKING=1 pytest ... -k thinking                    # opt-in
"""

from __future__ import annotations

import json
import os
import logging
import socket as _stdlib_socket
import time
from pathlib import Path
from typing import Iterator, List
from unittest.mock import MagicMock, Mock, patch

import pytest

from src.engines.mlx_engine import MLX_Engine
from tests._helpers import is_mlx_platform, isolate_mlx_runner


# =====================================================================
# Helpers shared by unit tests
# =====================================================================


def _sse_bytes(payloads: List[dict | str]) -> Iterator[bytes]:
    """Render a list of payloads as raw SSE bytes chunks.

    Mirrors what `requests.Response.iter_content(chunk_size=None)` yields when
    streaming from `mlx_lm.server`. Strings are emitted verbatim (used to
    inject `[DONE]` and corrupted lines). Dicts are JSON-encoded.
    """
    for p in payloads:
        if isinstance(p, str):
            yield f"data: {p}\n\n".encode("utf-8")
        else:
            yield f"data: {json.dumps(p)}\n\n".encode("utf-8")


def _mock_streaming_post(sse_chunks: List[bytes]):
    """Return a Mock suitable for patching `requests.post(..., stream=True)`.

    Context-manager (`with requests.post(...) as r:`) yields a Response-like
    Mock whose `iter_content` walks the supplied bytes chunks.
    """
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.iter_content.return_value = iter(sse_chunks)
    cm = MagicMock()
    cm.__enter__.return_value = response
    cm.__exit__.return_value = False
    return Mock(return_value=cm)


def _reset_mlx_engine_class_state() -> None:
    """Wipe the shared class-level state of MLX_Engine.

    Required between tests because `MLX_Engine` is a singleton-style class
    with mutable class attributes (`_model`, `_tokenizer`, `_model_id`,
    `_last_used`). Without this, a leaked Mock from one test would be
    interpreted as a cached real model by the next.
    """
    MLX_Engine._model = None
    MLX_Engine._tokenizer = None
    MLX_Engine._model_id = None
    MLX_Engine._last_used = None


@pytest.fixture(autouse=True)
def _mlx_engine_state_reset():
    """Reset MLX_Engine class state around every test in this file.

    Critically, the teardown also attempts `cleanup()` so that any real
    subprocess spawned by an integration test that raised mid-setup is
    terminated before the next test runs. Without this, an exception in
    `get_model_and_tokenizer` between spawn and the test's own `finally:
    cleanup()` would leak the child process.

    That ``cleanup()`` skips its ``gc.collect()``: on the whole suite's heap
    a full collection costs about 0.2 s per test, and no test here asserts
    what it frees. The child is still terminated.
    """
    _reset_mlx_engine_class_state()
    yield
    try:
        with patch("gc.collect"):
            MLX_Engine.cleanup()
    except Exception:
        # cleanup() failures during teardown must not mask the real test
        # error — best-effort only.
        pass
    _reset_mlx_engine_class_state()


# =====================================================================
# NOTE: subprocess pattern unit tests (port pick / probe / start_server /
# atexit) are exercised against the shared base in
# `test_base_chat_server_engine.py`. The MLX-specific tests below cover
# only what MLX_Engine implements directly.


# =====================================================================
# UNIT — _terminate_process (mp.Process API)
# =====================================================================


@pytest.mark.unit
class TestTerminateProcess:
    """Termination must be idempotent, bounded in time, and safe on dead/None."""

    @staticmethod
    def _bounded_join_timeout(proc_mock: MagicMock) -> float:
        """Extract the `timeout=` kwarg passed to proc.join()."""
        assert proc_mock.join.called, "join() was not called"
        call = proc_mock.join.call_args
        timeout = call.kwargs.get("timeout")
        if timeout is None and call.args:
            # Some impls may pass positionally; tolerate either.
            timeout = call.args[0]
        assert timeout is not None, "join() was called without a timeout"
        return float(timeout)

    def test_terminate_then_join_with_bounded_timeout(self):
        """Must call terminate() and join(timeout≤10s) — never a blocking join()."""
        proc = MagicMock()
        proc.is_alive.return_value = True
        MLX_Engine._terminate_process(proc)
        proc.terminate.assert_called_once()
        timeout = self._bounded_join_timeout(proc)
        assert 0 < timeout <= 10, (
            f"join() timeout must be in (0, 10]s to avoid blocking shutdown, " f"got {timeout!r}"
        )

    def test_none_proc_is_safe(self):
        """Passing None must not crash (mirrors cpu_engine.py:228-229)."""
        MLX_Engine._terminate_process(None)  # no exception


@pytest.mark.unit
class TestChildLifecycleLogging:
    """What the engine records about its child, and where those records land.

    Every line here goes through the ``erudi`` logger: the root logger has no
    handler in this app, so a record written there reaches neither
    ``backend.log`` nor the Diagnostics page (docs/logging.md).
    """

    @staticmethod
    def _erudi_records(caplog):
        return [r for r in caplog.records if r.name.startswith("erudi")]

    def test_orderly_stop_is_info(self, caplog):
        proc = MagicMock()
        proc.is_alive.side_effect = [True, False]
        proc.exitcode = -15
        with caplog.at_level(logging.INFO, logger="erudi"):
            MLX_Engine._terminate_process(proc)
        records = [r for r in self._erudi_records(caplog) if "Child terminated" in r.getMessage()]
        assert records, "the exit code was not recorded on the erudi logger"
        assert records[0].levelno == logging.INFO

    def test_sigkill_escalation_is_a_warning(self, caplog):
        proc = MagicMock()
        proc.is_alive.side_effect = [True, True, False]
        proc.exitcode = -9
        with caplog.at_level(logging.INFO, logger="erudi"):
            MLX_Engine._terminate_process(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()  # join() timed out: escalated
        records = [r for r in self._erudi_records(caplog) if "Child terminated" in r.getMessage()]
        assert records and records[0].levelno == logging.WARNING
        assert "SIGKILL" in records[0].getMessage()

    def test_a_child_that_died_on_its_own_is_a_warning(self, caplog):
        """A nonzero exit code from a child nobody asked to stop is the only
        trace of its death; INFO would keep it off the Diagnostics page."""
        proc = MagicMock()
        proc.is_alive.return_value = False
        proc.exitcode = 1
        with caplog.at_level(logging.INFO, logger="erudi"):
            MLX_Engine._terminate_process(proc)
        proc.terminate.assert_not_called()  # already dead: nothing to stop
        records = [r for r in self._erudi_records(caplog) if "Child terminated" in r.getMessage()]
        assert records and records[0].levelno == logging.WARNING
        assert "exitcode=1" in records[0].getMessage()

    def test_a_child_that_exited_cleanly_is_info(self, caplog):
        proc = MagicMock()
        proc.is_alive.return_value = False
        proc.exitcode = 0
        with caplog.at_level(logging.INFO, logger="erudi"):
            MLX_Engine._terminate_process(proc)
        records = [r for r in self._erudi_records(caplog) if "Child terminated" in r.getMessage()]
        assert records and records[0].levelno == logging.INFO

    def test_hardware_probe_failure_reaches_the_erudi_logger(self, caplog, monkeypatch):
        """`_detect_apple_silicon_chip` falls back to None; the reason must be
        readable in backend.log, not written to a handler-less root logger."""
        import subprocess as _subprocess

        def _boom(*args, **kwargs):
            raise _subprocess.SubprocessError("system_profiler is not here")

        monkeypatch.setattr("src.engines.mlx_engine.subprocess.run", _boom)
        with caplog.at_level(logging.WARNING, logger="erudi"):
            assert MLX_Engine._detect_apple_silicon_chip() is None
        assert any(
            "Failed to detect Apple Silicon chip" in r.getMessage()
            for r in self._erudi_records(caplog)
        )

    def test_vision_detection_failure_names_the_error(self, caplog, tmp_path):
        """The verdict is permissive (None) either way, so the record is what
        distinguishes an absent config from a corrupt one."""
        with caplog.at_level(logging.WARNING, logger="erudi"):
            assert MLX_Engine.model_supports_vision(tmp_path / "nope") is None
        messages = [r.getMessage() for r in self._erudi_records(caplog)]
        assert any("vision detection failed" in m for m in messages)
        assert any("Error" in m or "Exception" in m for m in messages)

    def test_spawn_failure_names_the_model_and_the_port(self, tmp_path):
        """`mp.Process.start()` can fail before a child exists (process or fd
        limit). A bare OSError there says nothing about what was spawned."""
        from src.core.exceptions import EngineException

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        proc = MagicMock()
        proc.start.side_effect = OSError("[Errno 35] Resource temporarily unavailable")
        with patch("src.engines.mlx_engine.mp.Process", return_value=proc):
            with pytest.raises(EngineException) as excinfo:
                MLX_Engine._spawn_child(model_path=model_dir, alias="erudi-x", port=9087)
        message = excinfo.value.message
        assert str(model_dir) in message
        assert "9087" in message
        assert "mlx-vlm" in message or "mlx_vlm" in message


@pytest.mark.unit
class TestAppleSiliconChipDetection:
    """`_detect_apple_silicon_chip` must return the exact chip variant.

    Regression coverage for #503: the previous implementation looped over
    `_APPLE_SILICON_SPECS` and returned the first key whose space-stripped
    lowercase form was a *substring* of the profiler's chip name. Since "M4"
    is contained in "Apple M4 Pro", every Pro/Max/Ultra chip was detected as
    its base variant, with the base variant's memory bandwidth and GPU cores.
    """

    @staticmethod
    def _mock_profiler_result(chip_type: str) -> MagicMock:
        result = MagicMock()
        result.returncode = 0
        result.stdout = json.dumps({"SPHardwareDataType": [{"chip_type": chip_type}]})
        return result

    def _patch_profiler(self, monkeypatch, chip_type: str) -> None:
        monkeypatch.setattr(
            "src.engines.mlx_engine.subprocess.run",
            lambda *args, **kwargs: self._mock_profiler_result(chip_type),
        )

    def test_every_table_key_detects_itself(self, monkeypatch):
        """Detection must not depend on the table's insertion order: every
        key, fed back as "Apple <key>", must map to itself."""
        for key in MLX_Engine._APPLE_SILICON_SPECS:
            self._patch_profiler(monkeypatch, f"Apple {key}")
            assert MLX_Engine._detect_apple_silicon_chip() == key

    def test_unknown_variant_returns_none_and_warns(self, monkeypatch, caplog):
        """A chip that parses as Apple Silicon but has no table entry must
        never fall back to a different variant's numbers (#503) -- it
        reports no chip, so the app takes its existing "unknown chip" path."""
        self._patch_profiler(monkeypatch, "Apple M4 Ultra")
        with caplog.at_level(logging.WARNING, logger="erudi"):
            assert MLX_Engine._detect_apple_silicon_chip() is None
        records = [r for r in caplog.records if r.name.startswith("erudi")]
        assert any("M4 Ultra" in r.getMessage() for r in records)

    def test_non_apple_silicon_string_returns_none(self, monkeypatch):
        self._patch_profiler(monkeypatch, "Intel Core i9-9880H")
        assert MLX_Engine._detect_apple_silicon_chip() is None


@pytest.mark.unit
class TestCleanupAndCache:
    """Cleanup must terminate the subprocess; cache must avoid respawn."""

    def test_cleanup_terminates_subprocess(self):
        proc = MagicMock()
        proc.is_alive.return_value = True
        MLX_Engine._model = {
            "pid": 1,
            "proc": proc,
            "port": 9090,
            "base_url": "http://127.0.0.1:9090",
            "alias": "erudi-x",
            "model_path": "/x",
        }
        MLX_Engine._tokenizer = {"type": "remote", "provider": "mlx-vlm-server"}
        MLX_Engine._model_id = "x"

        MLX_Engine.cleanup()

        proc.terminate.assert_called_once()
        assert MLX_Engine._model is None
        assert MLX_Engine._tokenizer is None
        assert MLX_Engine._model_id is None

    def test_get_model_and_tokenizer_returns_cached_when_same_id(self):
        sentinel_model = {"pid": 7, "proc": MagicMock(), "cached": True}
        sentinel_tokenizer = {"type": "remote"}
        MLX_Engine._model = sentinel_model
        MLX_Engine._tokenizer = sentinel_tokenizer
        MLX_Engine._model_id = "abc"

        with (
            patch.object(MLX_Engine, "_start_server") as mock_start,
            patch.object(MLX_Engine, "_proc_is_alive", return_value=True),
        ):
            model, tokenizer = MLX_Engine.get_model_and_tokenizer(
                llm_id="abc",
                llm_local_path="/whatever",
            )

        mock_start.assert_not_called()
        assert model is sentinel_model
        assert tokenizer is sentinel_tokenizer

    def test_get_model_and_tokenizer_kills_old_when_switching(self, tmp_path):
        """Switching to a different llm_id must terminate the previous proc."""
        new_dir = tmp_path / "new"
        new_dir.mkdir()
        # Minimal valid snapshot: the pre-spawn integrity gate (#88) runs before
        # _start_server and rejects an empty model dir.
        (new_dir / "config.json").write_text('{"model_type": "test"}')
        (new_dir / "tokenizer.json").write_text("{}")
        (new_dir / "model.safetensors").write_bytes(b"x")
        resolved_new = new_dir.resolve()

        old_proc = MagicMock()
        old_proc.is_alive.return_value = True
        MLX_Engine._model = {
            "pid": 7,
            "proc": old_proc,
            "port": 9091,
            "base_url": "http://127.0.0.1:9091",
            "alias": "erudi-old",
            "model_path": "/old",
        }
        MLX_Engine._tokenizer = {"type": "remote", "provider": "mlx-vlm-server"}
        MLX_Engine._model_id = "old"

        new_handle = {
            "pid": 8,
            "proc": MagicMock(),
            "port": 9092,
            "base_url": "http://127.0.0.1:9092",
            "alias": "erudi-new",
            "model_path": str(resolved_new),
        }
        with (
            patch.object(MLX_Engine, "_start_server", return_value=new_handle) as mock_start,
            patch.object(MLX_Engine, "_pick_free_port", return_value=9092),
        ):
            model, tokenizer = MLX_Engine.get_model_and_tokenizer(
                llm_id="new",
                llm_local_path=str(new_dir),
            )

        old_proc.terminate.assert_called_once()
        mock_start.assert_called_once_with(
            model_path=resolved_new,
            alias="erudi-new",
            port=9092,
        )
        assert MLX_Engine._model_id == "new"
        assert model is new_handle


# =====================================================================
# UNIT — _mlx_vlm_server_runner helper module (picklable target)
# =====================================================================


@pytest.mark.unit
class TestMlxVlmServerRunnerHelper:
    """The runner is a module-level function so it can be pickled by spawn."""

    def test_runner_patches_sys_argv_and_calls_main(self, monkeypatch):
        import sys
        from src.engines import _mlx_vlm_server_runner as runner

        isolate_mlx_runner(monkeypatch)
        argv = ["mlx_vlm.server", "--model", "/x", "--host", "127.0.0.1", "--port", "9080"]
        captured: dict = {}
        fake_main = MagicMock(side_effect=lambda: captured.update(argv=list(sys.argv)))
        monkeypatch.setattr(runner, "_import_mlx_vlm_server_main", lambda: fake_main)
        monkeypatch.setattr(sys, "argv", ["pytest"])  # auto-restored by monkeypatch

        runner.run_mlx_vlm_server(argv)

        fake_main.assert_called_once()
        assert captured["argv"] == argv


@pytest.mark.unit
class TestChildRuntimeEnv:
    """`_apply_child_runtime_env` turns on APC and aligns the token-queue timeout.

    mlx-vlm reads `APC_ENABLED`/`APC_BLOCK_SIZE`/`APC_NUM_BLOCKS` and
    `MLX_VLM_TOKEN_QUEUE_TIMEOUT` from the environment at import/init, so the
    runner sets them into the child's own `os.environ` BEFORE importing the
    server. The values are explicit parameters (not inherited from the parent),
    so this factored helper is unit-testable without a spawn.
    """

    def _fresh_env(self, monkeypatch) -> dict:
        from src.engines import _mlx_vlm_server_runner as runner

        fake_env: dict = {}
        # Patch the module's own `os.environ` so the helper writes into an
        # isolated dict and never pollutes the real process environment.
        monkeypatch.setattr(runner.os, "environ", fake_env)
        return fake_env

    def test_enables_apc_and_pins_the_block_size(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        env = self._fresh_env(monkeypatch)
        runner._apply_child_runtime_env(apc_num_blocks=2048, token_queue_timeout_s=1401.0)
        assert env["APC_ENABLED"] == "1"
        # The parent sizes the pool as ceil(window / this), so the two must agree.
        assert env["APC_BLOCK_SIZE"] == str(runner.APC_BLOCK_SIZE_TOKENS) == "16"
        assert env["APC_NUM_BLOCKS"] == "2048"
        assert float(env["MLX_VLM_TOKEN_QUEUE_TIMEOUT"]) == pytest.approx(1401.0)
        # One sequence at a time: the prefix-cache barrier's proof relies on it
        # (mlx-vlm admits new requests BEFORE draining cancellations, so an
        # unbounded batch could share a step with a cancelled request still
        # holding cache blocks).
        assert env["MLX_VLM_MAX_NUM_SEQS"] == "1"
        # The prefill step rides on the command line (mlx_vlm's CLI rewrites
        # the variable from its own option).
        assert "PREFILL_STEP_SIZE" not in env

    def test_the_child_runner_never_configures_logging(self):
        """The child must not import ``src.core.logging``: it would install
        the backend's file handler in the child before mlx-vlm's
        ``logging.basicConfig`` (which then does nothing), so the child's INFO
        lines vanish from its own log and its warnings land in backend.log
        from a second process."""
        import subprocess
        import sys
        from pathlib import Path

        probe = (
            "import sys\n"
            "import src.engines._mlx_vlm_server_runner as runner\n"
            "runner._apply_child_runtime_env(apc_num_blocks=16, token_queue_timeout_s=60.0)\n"
            "assert 'src.core.logging' not in sys.modules, 'src.core.logging imported'\n"
            "print('ok')\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            timeout=120,
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "ok"

    def test_the_pinned_step_is_mlx_vlms_own_default(self):
        """mlx_vlm's CLI rewrites ``PREFILL_STEP_SIZE`` from its own
        ``--prefill-step-size`` default: the pin only holds while the two
        agree, which this test watches on a host where mlx_vlm imports."""
        common = pytest.importorskip("mlx_vlm.generate.common")
        from src.engines.memory_budget import MLX_PREFILL_STEP_TOKENS

        assert common.DEFAULT_PREFILL_STEP_SIZE == MLX_PREFILL_STEP_TOKENS

    def test_falls_back_to_upstream_defaults_when_unknown(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        env = self._fresh_env(monkeypatch)
        # None window -> no APC_NUM_BLOCKS override (upstream's 2048 default);
        # None timeout -> no MLX_VLM_TOKEN_QUEUE_TIMEOUT override (upstream 600s).
        runner._apply_child_runtime_env(apc_num_blocks=None, token_queue_timeout_s=None)
        assert env["APC_ENABLED"] == "1"
        assert env["APC_BLOCK_SIZE"] == "16"
        assert "APC_NUM_BLOCKS" not in env
        assert "MLX_VLM_TOKEN_QUEUE_TIMEOUT" not in env
        assert env["MLX_VLM_MAX_NUM_SEQS"] == "1"
        assert "PREFILL_STEP_SIZE" not in env

    def test_runner_forwards_the_apc_and_timeout_parameters(self, monkeypatch):
        import sys

        from src.engines import _mlx_vlm_server_runner as runner

        captured: dict = {}
        monkeypatch.setattr(
            runner,
            "_apply_child_runtime_env",
            lambda nb, to: captured.update(num_blocks=nb, timeout=to),
        )
        isolate_mlx_runner(monkeypatch)
        monkeypatch.setattr(runner, "_import_mlx_vlm_server_main", lambda: MagicMock())
        monkeypatch.setattr(sys, "argv", ["pytest"])

        runner.run_mlx_vlm_server(["mlx_vlm.server"], None, 4096, 1401.0)

        assert captured == {"num_blocks": 4096, "timeout": 1401.0}


@pytest.mark.unit
@pytest.mark.real_cache_limit
class TestBufferCacheBound:
    """The child bounds MLX's buffer cache at 0 before the server runs (#622)."""

    @staticmethod
    def _install_fake_mlx_core(monkeypatch, set_cache_limit):
        import sys
        import types

        fake_core = types.ModuleType("mlx.core")
        if set_cache_limit is not None:
            fake_core.set_cache_limit = set_cache_limit
        fake_pkg = types.ModuleType("mlx")
        fake_pkg.core = fake_core
        monkeypatch.setitem(sys.modules, "mlx", fake_pkg)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_core)

    @staticmethod
    def _stub_runner(monkeypatch, runner, fake_main):
        import sys

        isolate_mlx_runner(monkeypatch, real_buffer_cache=True)
        monkeypatch.setattr(runner, "_import_mlx_vlm_server_main", lambda: fake_main)
        monkeypatch.setattr(sys, "argv", ["pytest"])

    def test_the_predictors_limit_is_the_one_the_child_applies(self):
        """The memory prior is keyed on the child's buffer-cache limit: the
        two must be the same value, and the registered prior must be found
        under it."""
        from src.engines import _mlx_vlm_server_runner as runner
        from src.engines import memory_budget

        assert memory_budget.MLX_BUFFER_CACHE_LIMIT == runner.MLX_BUFFER_CACHE_LIMIT_BYTES
        assert (
            memory_budget.MLX_PREFILL_STEP_TOKENS,
            runner.MLX_BUFFER_CACHE_LIMIT_BYTES,
        ) in memory_budget.MEMORY_PRIORS

    def test_cache_limit_set_once_before_the_server_is_imported(self, monkeypatch, capsys):
        from src.engines import _mlx_vlm_server_runner as runner

        calls: list = []

        def _set_cache_limit(n):
            calls.append(("limit", n))
            return 123

        self._install_fake_mlx_core(monkeypatch, _set_cache_limit)
        self._stub_runner(monkeypatch, runner, lambda: calls.append(("main", None)))
        monkeypatch.setattr(
            runner,
            "_import_mlx_vlm_server_main",
            lambda: (calls.append(("import", None)), lambda: calls.append(("main", None)))[1],
        )

        runner.run_mlx_vlm_server(["mlx_vlm.server"])

        assert calls == [("limit", 0), ("import", None), ("main", None)]
        lines = capsys.readouterr().err.strip().splitlines()
        assert len(lines) == 1
        assert "[INFO]" in lines[0]
        assert "MLX buffer cache limit set to 0 bytes (was 123)" in lines[0]

    def test_missing_mlx_core_still_runs_main_with_one_diagnostic(self, monkeypatch, capsys):
        import sys

        from src.engines import _mlx_vlm_server_runner as runner

        monkeypatch.setitem(sys.modules, "mlx", None)
        monkeypatch.setitem(sys.modules, "mlx.core", None)
        fake_main = MagicMock()
        self._stub_runner(monkeypatch, runner, fake_main)

        runner.run_mlx_vlm_server(["mlx_vlm.server"])

        fake_main.assert_called_once()
        lines = capsys.readouterr().err.strip().splitlines()
        assert len(lines) == 1
        assert "[WARNING]" in lines[0]
        assert "buffer cache not bounded" in lines[0]


def _install_fake_module(monkeypatch, dotted, **attrs):
    """Install ``dotted`` (and every missing parent) as fake modules in ``sys.modules``."""
    import sys
    import types

    parts = dotted.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        if not isinstance(sys.modules.get(name), types.ModuleType) or name == dotted:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        if i > 1:
            # Through monkeypatch: on a Mac the parent is the real mlx-vlm package.
            parent = sys.modules[".".join(parts[: i - 1])]
            monkeypatch.setattr(parent, parts[i - 1], sys.modules[name], raising=False)
    for key, value in attrs.items():
        setattr(sys.modules[dotted], key, value)
    return sys.modules[dotted]


_TURN_END_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "turn_end_tokenizers.json"


def _turn_end_families():
    import json

    return json.loads(_TURN_END_FIXTURE.read_text(encoding="utf-8"))["families"]


@pytest.mark.unit
class TestTurnEndStopTokensPatch:
    """`_patch_turn_end_stop_tokens` completes the server's stop-token set (#249, #721).

    mlx-vlm 0.6.17 (`server/generation.py:_initialize_model`) builds `stop_tokens`
    from `config.eos_token_id` only (overridden by `generation_config.json`). It
    ignores the tokenizer's own eos and the token the chat template closes a
    message with, so Meta-Llama-3-8B-Instruct leaks `<|eot_id|>` and invents
    the next turns, Yi-1.5 leaks `<|im_end|>`, Phi-3 shows `<|end|>`, tiny-aya
    shows `<|END_RESPONSE|>` and Gemma streams `<end_of_turn>`. The patch adds
    the tokenizer's eos and the named end-of-turn tokens it knows -- never
    `<|end|>` on a Harmony (gpt-oss) tokenizer, where it separates the
    reasoning from the answer, though it does on the Phi family. The per-family facts are frozen from the real
    repos (`fixtures/turn_end_tokenizers.json`).
    """

    def _install_fake_generation(self, monkeypatch, *, config_stop, eos, unk, tokens):
        class _Tok:
            unk_token_id = unk
            eos_token_id = eos

            def convert_tokens_to_ids(self, t):
                # A fast HF tokenizer maps an unknown token to its unk id (None
                # when it has none, Llama 3 and Qwen).
                return tokens.get(t, unk)

        class ResponseGenerator:
            def _initialize_model(self):
                # Mirror the real method: config-derived stop set + tokenizer attr.
                self.tokenizer = _Tok()
                self.stop_tokens = set(config_stop)

        _install_fake_module(
            monkeypatch, "mlx_vlm.server.generation", ResponseGenerator=ResponseGenerator
        )
        return ResponseGenerator

    def _stop_set_for(self, monkeypatch, family):
        from src.engines import _mlx_vlm_server_runner as runner

        RG = self._install_fake_generation(
            monkeypatch,
            config_stop=family["config_stop"],
            eos=family["eos_token_id"],
            unk=family["unk_token_id"],
            tokens=family["tokens"],
        )
        assert runner._patch_turn_end_stop_tokens() is True
        rg = RG()
        rg._initialize_model()
        return rg.stop_tokens

    def test_returns_false_when_mlx_vlm_absent(self, monkeypatch):
        import sys
        import types
        from src.engines import _mlx_vlm_server_runner as runner

        bare_server = types.ModuleType("mlx_vlm.server")  # no `generation` attribute
        monkeypatch.setitem(sys.modules, "mlx_vlm.server", bare_server)
        monkeypatch.setitem(sys.modules, "mlx_vlm.server.generation", None)
        assert runner._patch_turn_end_stop_tokens() is False

    def test_returns_false_when_the_initializer_moved(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        class ResponseGenerator:  # no _initialize_model: an mlx-vlm bump moved it
            pass

        _install_fake_module(
            monkeypatch, "mlx_vlm.server.generation", ResponseGenerator=ResponseGenerator
        )
        assert runner._patch_turn_end_stop_tokens() is False

    # What each family proves, beyond its frozen exact set: ids the stop set
    # must hold and ids it must never hold.
    _FAMILY_RULES = {
        # Yi-1.5: config eos 2 (<|endoftext|>), tokenizer eos 7 (<|im_end|>):
        # the tokenizer's eos is added when the config disagrees.
        "yi": ({2, 7}, set()),
        # tiny-aya: the message closes on <|END_RESPONSE|>, not on the eos.
        "cohere2": ({261001}, set()),
        # <|end|> closes gpt-oss's analysis message before the final answer:
        # never a stop on its channel separator.
        "gpt_oss": (set(), {200007}),
        # No Harmony channel token: <|end|> closes Phi-3's turn (and is its eos).
        "phi3": ({32007}, set()),
        # Phi-4-mini-reasoning and Phi-3-vision declare <|endoftext|> as eos,
        # but their template closes the turn on <|end|>.
        "phi4_mini_reasoning": ({200020}, set()),
        "phi3_vision": ({32007}, set()),
    }

    @pytest.mark.parametrize("name", sorted(_turn_end_families()))
    def test_stop_set_per_family(self, monkeypatch, name):
        family = _turn_end_families()[name]
        stop = self._stop_set_for(monkeypatch, family)
        assert stop == set(family["expected_stop"]), family["repo"]
        required, forbidden = self._FAMILY_RULES.get(name, (set(), set()))
        assert required <= stop and not forbidden & stop, family["repo"]

    def test_the_harmony_guard_holds_even_when_end_is_declared_eos(self, monkeypatch):
        """A gpt-oss repack whose tokenizer declares `<|end|>` as its eos must
        still not stop there: the guard keys on the Harmony `<|channel|>`
        token, not on the eos declaration."""
        stop = self._stop_set_for(
            monkeypatch,
            {
                "repo": "a gpt-oss repack",
                "config_stop": [199999, 200002],
                "eos_token_id": 200007,
                "unk_token_id": None,
                "tokens": {"<|end|>": 200007, "<|channel|>": 200005, "<|return|>": 200002},
            },
        )
        assert stop == {199999, 200002}

    def test_the_named_turn_ends(self):
        from src.engines import _mlx_vlm_server_runner as runner

        assert set(runner.TURN_END_TOKENS) == {
            "<end_of_turn>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|END_RESPONSE|>",
            "<|end|>",
        }

    def test_an_unknown_token_is_never_added(self, monkeypatch):
        # A tokenizer without any named token maps them to unk (3): untouched.
        stop = self._stop_set_for(
            monkeypatch,
            {"config_stop": [1], "eos_token_id": 1, "unk_token_id": 3, "tokens": {}},
        )
        assert stop == {1}

    def test_a_list_eos_is_added_whole(self, monkeypatch):
        stop = self._stop_set_for(
            monkeypatch,
            {"config_stop": [1], "eos_token_id": [5, 6], "unk_token_id": None, "tokens": {}},
        )
        assert stop == {1, 5, 6}

    def test_a_tokenizer_that_raises_never_breaks_the_load(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        class _Tok:
            eos_token_id = 7

            def convert_tokens_to_ids(self, t):
                raise RuntimeError("tokenizer broke")

        class ResponseGenerator:
            def _initialize_model(self):
                self.tokenizer = _Tok()
                self.stop_tokens = {2}

        _install_fake_module(
            monkeypatch, "mlx_vlm.server.generation", ResponseGenerator=ResponseGenerator
        )
        assert runner._patch_turn_end_stop_tokens() is True
        rg = ResponseGenerator()
        rg._initialize_model()  # does not raise
        assert 2 in rg.stop_tokens


def _strict_parse_tool_call(text, tools=None):
    """mlx-vlm 0.6.17's `json_tools.parse_tool_call`, verbatim."""
    import json

    return json.loads(text.strip())


@pytest.mark.unit
class TestJsonToolCallTolerancePatch:
    """`_patch_json_tool_call_tolerance` parses the doubled-brace tool call (#721).

    The Qwen2.5 tool template shows the call format as
    `{{"name": <function-name>, "arguments": <args-json-object>}}`; a small
    model copies the doubled braces, mlx-vlm's strict `json.loads` rejects the
    call, and since the streamed text after `<tool_call>` is already
    suppressed the turn ends empty. The patch accepts that one shape (extra
    leading `{`, extra trailing `}`) and nothing else.
    """

    def _install(self, monkeypatch):
        return _install_fake_module(
            monkeypatch,
            "mlx_vlm.tool_parsers.json_tools",
            parse_tool_call=_strict_parse_tool_call,
            tool_call_start="<tool_call>",
            tool_call_end="</tool_call>",
        )

    def test_returns_false_when_mlx_vlm_absent(self, monkeypatch):
        import sys
        import types
        from src.engines import _mlx_vlm_server_runner as runner

        monkeypatch.setitem(sys.modules, "mlx_vlm.tool_parsers", types.ModuleType("x"))
        monkeypatch.setitem(sys.modules, "mlx_vlm.tool_parsers.json_tools", None)
        assert runner._patch_json_tool_call_tolerance() is False

    def test_returns_false_when_the_parser_moved(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        _install_fake_module(monkeypatch, "mlx_vlm.tool_parsers.json_tools")
        assert runner._patch_json_tool_call_tolerance() is False

    def test_parses_the_qwen_doubled_brace_call(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        mod = self._install(monkeypatch)
        assert runner._patch_json_tool_call_tolerance() is True
        # The exact text Qwen2.5-0.5B wrote (the child's "Invalid tool call" line).
        call = mod.parse_tool_call('{{"name": "get_weather", "arguments": {"city": "Paris"}}}}')
        assert call == {"name": "get_weather", "arguments": {"city": "Paris"}}

    def test_a_valid_call_parses_as_before(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        mod = self._install(monkeypatch)
        assert runner._patch_json_tool_call_tolerance() is True
        text = '\n{"name": "f", "arguments": {"a": 1}}\n'
        assert mod.parse_tool_call(text) == _strict_parse_tool_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            '{"name": "f", "arguments": {"a": 1}',  # truncated
            '{{"name": "f", "arguments": {"a": 1}',  # doubled but truncated
            '{{"name": "f", "arguments": {"a": 1}}} and then some prose',  # trailing text
            '{{"arguments": {"a": 1}}}',  # no name
            '{{"name": "f"}}',  # no arguments
            '{{"name": 3, "arguments": {}}}',  # name not a string
            '{{"name": "f", "arguments": [1]}}',  # arguments neither object nor string
        ],
    )
    def test_a_malformed_call_still_raises(self, monkeypatch, text):
        """Never executed: process_tool_calls logs `Invalid tool call` and
        drops it, as it does today."""
        from src.engines import _mlx_vlm_server_runner as runner

        mod = self._install(monkeypatch)
        assert runner._patch_json_tool_call_tolerance() is True
        with pytest.raises(ValueError):
            mod.parse_tool_call(text)


@pytest.mark.unit
class TestToolCallEscapesPatch:
    """`_patch_tool_call_escapes` reads a call whose only fault is a backslash
    JSON does not know: a shell command's `\\(`, `\\$` or `\\;` written as it is.

    mlx-vlm's JSON parsers raise on it, `process_tool_calls` drops the call,
    and the turn ends empty. A valid call parses as before; a call with any
    other fault still raises.
    """

    _FIND = r"find . \( -name '*.tmp' \) -exec rm {} \;"

    def _install(self, monkeypatch, *names):
        from src.engines import _mlx_vlm_server_runner as runner

        return {
            name: _install_fake_module(
                monkeypatch,
                f"mlx_vlm.tool_parsers.{name}",
                parse_tool_call=_strict_parse_tool_call,
                _convert_call=lambda call: call,
            )
            for name in names or runner._JSON_TOOL_PARSERS
        }

    def test_a_shell_command_is_read(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        text = '{"name": "bash", "arguments": {"command": "' + self._FIND + '"}}'
        for mod in self._install(monkeypatch).values():
            with pytest.raises(ValueError):
                mod.parse_tool_call(text)
        assert runner._patch_tool_call_escapes() is True
        assert runner._patch_tool_call_escapes() is True  # once, however often applied
        for name in runner._JSON_TOOL_PARSERS:
            import sys

            call = sys.modules[f"mlx_vlm.tool_parsers.{name}"].parse_tool_call(text)
            assert call == {"name": "bash", "arguments": {"command": self._FIND}}

    def test_after_the_doubled_brace_patch_a_call_with_both_faults_is_read(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        mod = self._install(monkeypatch)["json_tools"]
        assert runner._patch_json_tool_call_tolerance() is True
        assert runner._patch_tool_call_escapes() is True
        text = '{{"name": "bash", "arguments": {"command": "' + self._FIND + '"}}}'
        assert mod.parse_tool_call(text)["arguments"] == {"command": self._FIND}
        order = runner._IN_CHILD_PATCHES
        assert order.index("_patch_json_tool_call_tolerance") < order.index(
            "_patch_tool_call_escapes"
        )

    @pytest.mark.parametrize(
        "text",
        [
            '{"name": "f", "arguments": {"a": "x \\\\( y"}}',
            '{"name": "f", "arguments": {"a": "line\\nline\\t\\u00e9"}}',
        ],
    )
    def test_a_valid_call_parses_as_before(self, monkeypatch, text):
        from src.engines import _mlx_vlm_server_runner as runner

        mod = self._install(monkeypatch)["json_tools"]
        assert runner._patch_tool_call_escapes() is True
        assert mod.parse_tool_call(text) == _strict_parse_tool_call(text)

    @pytest.mark.parametrize(
        "text",
        [
            r'{"name": "f", "arguments": {"a": "\("}',  # cut short too
            r'{"name": "f", "arguments": {"a": "\("}} and prose',
            r'{"name": "f", "arguments": {"a": "\u12"}}',
        ],
    )
    def test_any_other_fault_still_raises(self, monkeypatch, text):
        from src.engines import _mlx_vlm_server_runner as runner

        mod = self._install(monkeypatch)["json_tools"]
        assert runner._patch_tool_call_escapes() is True
        with pytest.raises(ValueError):
            mod.parse_tool_call(text)

    def test_a_parser_that_moved_is_reported_and_the_others_are_patched(self, monkeypatch):
        import sys

        from src.engines import _mlx_vlm_server_runner as runner

        mods = self._install(monkeypatch)
        monkeypatch.setitem(sys.modules, "mlx_vlm.tool_parsers.mistral", None)
        assert runner._patch_tool_call_escapes() is False
        text = '{"name": "bash", "arguments": {"command": "' + self._FIND + '"}}'
        assert mods["json_tools"].parse_tool_call(text)["name"] == "bash"


_GRANITE_DECODE_TARGETS = (
    ("mlx_vlm.models.granite.language", "GraniteModel"),
    ("mlx_vlm.models.granitemoe.language", "GraniteMoEModel"),
)


@pytest.mark.unit
class TestGraniteDecodeEmbeddingMultiplierPatch:
    """`_patch_granite_decode_embedding_multiplier` keeps Granite's multiplier
    while decoding (#721).

    `models/granite/language.py` (`GraniteModel.__call__`) and
    `models/granitemoe/language.py` (`GraniteMoEModel.__call__`) multiply the
    embeddings by `embedding_multiplier` only when they receive `inputs_embeds`
    (the prefill); every decode step passes token ids, so the multiplier (12
    on granite-3.3 and 4.1) is skipped and the answer turns to noise after its
    first token. The patch embeds the ids itself, so the multiplier applies
    once on both paths. Both classes are faked here, so the real mlx-vlm is
    never patched in this process.
    """

    def _install(self, monkeypatch, *, skip=None):
        calls: list = []
        classes = {}
        for module_name, class_name in _GRANITE_DECODE_TARGETS:
            if module_name == skip:
                continue

            def __call__(self, inputs, cache=None, inputs_embeds=None, _name=class_name):
                calls.append((_name, inputs, cache, inputs_embeds))
                return "out"

            cls = type(
                class_name,
                (),
                {"embed_tokens": lambda self, inputs: ("embedded", inputs), "__call__": __call__},
            )
            _install_fake_module(monkeypatch, module_name, **{class_name: cls})
            classes[class_name] = cls
        return classes, calls

    @pytest.mark.parametrize("missing", [m for m, _ in _GRANITE_DECODE_TARGETS])
    def test_returns_false_when_a_module_is_absent(self, monkeypatch, missing):
        import sys
        import types
        from src.engines import _mlx_vlm_server_runner as runner

        self._install(monkeypatch, skip=missing)
        monkeypatch.setitem(sys.modules, missing.rsplit(".", 1)[0], types.ModuleType("x"))
        monkeypatch.setitem(sys.modules, missing, None)
        assert runner._patch_granite_decode_embedding_multiplier() is False

    @pytest.mark.parametrize("missing", [m for m, _ in _GRANITE_DECODE_TARGETS])
    def test_returns_false_when_a_model_class_moved(self, monkeypatch, missing):
        from src.engines import _mlx_vlm_server_runner as runner

        self._install(monkeypatch, skip=missing)
        _install_fake_module(monkeypatch, missing)
        assert runner._patch_granite_decode_embedding_multiplier() is False

    @pytest.mark.parametrize("class_name", [c for _, c in _GRANITE_DECODE_TARGETS])
    def test_a_decode_step_goes_through_the_embeddings_path(self, monkeypatch, class_name):
        from src.engines import _mlx_vlm_server_runner as runner

        classes, calls = self._install(monkeypatch)
        assert runner._patch_granite_decode_embedding_multiplier() is True
        classes[class_name]()("ids", "cache")
        assert calls == [(class_name, "ids", "cache", ("embedded", "ids"))]

    @pytest.mark.parametrize("class_name", [c for _, c in _GRANITE_DECODE_TARGETS])
    def test_a_prefill_keeps_its_embeddings(self, monkeypatch, class_name):
        from src.engines import _mlx_vlm_server_runner as runner

        classes, calls = self._install(monkeypatch)
        assert runner._patch_granite_decode_embedding_multiplier() is True
        classes[class_name]()("ids", None, inputs_embeds="given")
        assert calls == [(class_name, "ids", None, "given")]


@pytest.mark.unit
class TestInternlm2OutputHeadSanitizePatch:
    """`_patch_internlm2_output_head_sanitize` loads InternLM2's head (#721).

    `models/internlm2/internlm2.py` (`Model.sanitize`) prefixes `model.*` and
    `lm_head.*` with `language_model.`, but InternLM2 names its head
    `output.*`, so the strict load rejects the checkpoint: "Received 3
    parameters not in model: output.biases, output.scales, output.weight".
    """

    @staticmethod
    def _upstream_sanitize(self, weights):
        # mlx-vlm 0.6.17's Model.sanitize, minus the language-model pass.
        def transform_key(key):
            if key.startswith("language_model."):
                return key
            if key.startswith("model.") or key.startswith("lm_head."):
                return f"language_model.{key}"
            return key

        return {transform_key(k): v for k, v in weights.items()}

    def _install(self, monkeypatch):
        Model = type("Model", (), {"sanitize": self._upstream_sanitize})
        _install_fake_module(monkeypatch, "mlx_vlm.models.internlm2.internlm2", Model=Model)
        return Model

    def test_returns_false_when_mlx_vlm_absent(self, monkeypatch):
        import sys
        import types
        from src.engines import _mlx_vlm_server_runner as runner

        monkeypatch.setitem(sys.modules, "mlx_vlm.models.internlm2", types.ModuleType("x"))
        monkeypatch.setitem(sys.modules, "mlx_vlm.models.internlm2.internlm2", None)
        assert runner._patch_internlm2_output_head_sanitize() is False

    def test_returns_false_when_the_model_class_moved(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        _install_fake_module(monkeypatch, "mlx_vlm.models.internlm2.internlm2")
        assert runner._patch_internlm2_output_head_sanitize() is False

    def test_the_output_head_is_prefixed(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        Model = self._install(monkeypatch)
        assert runner._patch_internlm2_output_head_sanitize() is True
        out = Model().sanitize(
            {"output.weight": 1, "output.scales": 2, "output.biases": 3, "model.norm.weight": 4}
        )
        assert out == {
            "language_model.output.weight": 1,
            "language_model.output.scales": 2,
            "language_model.output.biases": 3,
            "language_model.model.norm.weight": 4,
        }

    def test_an_already_prefixed_head_is_left_alone(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        Model = self._install(monkeypatch)
        assert runner._patch_internlm2_output_head_sanitize() is True
        weights = {"language_model.output.weight": 1}
        assert Model().sanitize(dict(weights)) == weights

    def test_a_key_that_only_starts_like_output_is_left_alone(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        Model = self._install(monkeypatch)
        assert runner._patch_internlm2_output_head_sanitize() is True
        assert Model().sanitize({"outputs.weight": 1}) == {"outputs.weight": 1}


@pytest.mark.mlx_only
class TestMlxVlmPatchesOnTheRealModules:
    """The three model patches against the pinned mlx-vlm's real classes.

    Each test starts from upstream (the patched function's `__wrapped__`, in
    case a runner test applied the real patch in this process) and restores
    the attribute and the idempotence flag afterwards.
    """

    @pytest.fixture(autouse=True)
    def _needs_mlx_vlm(self):
        if not is_mlx_platform():
            pytest.skip("mlx-vlm is only installed on Apple Silicon")
        pytest.importorskip("mlx_vlm")

    def test_granite_decode_matches_the_prefill_path(self, monkeypatch):
        import mlx.core as mx
        from mlx_vlm.models.granite import language as granite_language
        from mlx_vlm.models.granite.config import ModelConfig

        from src.engines import _mlx_vlm_server_runner as runner

        from mlx_vlm.models.granitemoe import language as granitemoe_language

        for patched in (granite_language.GraniteModel, granitemoe_language.GraniteMoEModel):
            # Upstream behaviour even if an earlier test applied the patch here.
            upstream = getattr(patched.__call__, "__wrapped__", patched.__call__)
            monkeypatch.setattr(patched, "__call__", upstream)
            monkeypatch.setattr(patched, "_erudi_granite_multiplier_patch", False, raising=False)
        cls = granite_language.GraniteModel
        model = cls(
            ModelConfig(
                model_type="granite",
                hidden_size=16,
                num_hidden_layers=2,
                intermediate_size=32,
                num_attention_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=32,
                logits_scaling=1.0,
                attention_multiplier=0.25,
                embedding_multiplier=12.0,
                residual_multiplier=0.2,
                max_position_embeddings=64,
                num_key_value_heads=2,
                attention_bias=False,
                mlp_bias=False,
                rope_theta=10000.0,
            )
        )
        ids = mx.array([[1, 2, 3]])
        assert not mx.allclose(model(ids), model(ids, inputs_embeds=model.embed_tokens(ids)))

        assert runner._patch_granite_decode_embedding_multiplier() is True
        assert mx.allclose(model(ids), model(ids, inputs_embeds=model.embed_tokens(ids)))

    def test_granitemoe_decode_matches_the_prefill_path(self, monkeypatch):
        import mlx.core as mx
        from mlx_vlm.models.granite import language as granite_language
        from mlx_vlm.models.granitemoe import language as granitemoe_language
        from mlx_vlm.models.granitemoe.config import ModelConfig

        from src.engines import _mlx_vlm_server_runner as runner

        for cls in (granite_language.GraniteModel, granitemoe_language.GraniteMoEModel):
            # Upstream behaviour even if an earlier test applied the patch here.
            monkeypatch.setattr(cls, "__call__", getattr(cls.__call__, "__wrapped__", cls.__call__))
            monkeypatch.setattr(cls, "_erudi_granite_multiplier_patch", False, raising=False)
        model = granitemoe_language.GraniteMoEModel(
            ModelConfig(
                model_type="granitemoe",
                hidden_size=16,
                num_hidden_layers=2,
                intermediate_size=32,
                num_attention_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=32,
                logits_scaling=1.0,
                attention_multiplier=0.25,
                embedding_multiplier=12.0,
                residual_multiplier=0.2,
                max_position_embeddings=64,
                num_key_value_heads=2,
                attention_bias=False,
                rope_theta=10000.0,
                num_local_experts=2,
                num_experts_per_tok=1,
            )
        )
        ids = mx.array([[1, 2, 3]])
        assert not mx.allclose(model(ids), model(ids, inputs_embeds=model.embed_tokens(ids)))

        assert runner._patch_granite_decode_embedding_multiplier() is True
        assert mx.allclose(model(ids), model(ids, inputs_embeds=model.embed_tokens(ids)))

    def test_an_internlm2_checkpoint_loads_strictly(self, monkeypatch):
        from mlx.utils import tree_flatten
        from mlx_vlm.models.internlm2 import internlm2
        from mlx_vlm.models.internlm2.config import ModelConfig

        from src.engines import _mlx_vlm_server_runner as runner

        cls = internlm2.Model
        monkeypatch.setattr(cls, "sanitize", getattr(cls.sanitize, "__wrapped__", cls.sanitize))
        monkeypatch.setattr(cls, "_erudi_internlm2_head_patch", False, raising=False)
        model = cls(
            ModelConfig(
                model_type="internlm2",
                hidden_size=16,
                num_hidden_layers=1,
                intermediate_size=32,
                num_attention_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=32,
                bias=False,
            )
        )
        # The checkpoint's own names: `model.*` and the `output.*` head.
        checkpoint = {
            k.removeprefix("language_model."): v for k, v in tree_flatten(model.parameters())
        }
        assert "output.weight" in checkpoint
        with pytest.raises(ValueError, match="output.weight"):
            model.load_weights(list(model.sanitize(dict(checkpoint)).items()), strict=True)

        assert runner._patch_internlm2_output_head_sanitize() is True
        model.load_weights(list(model.sanitize(dict(checkpoint)).items()), strict=True)

    def test_the_real_tool_call_pass_extracts_the_doubled_brace_call(self, monkeypatch):
        from mlx_vlm.server.responses_state import process_tool_calls
        from mlx_vlm.tool_parsers import json_tools, load_tool_module

        from src.engines import _mlx_vlm_server_runner as runner

        strict = json_tools.parse_tool_call
        monkeypatch.setattr(json_tools, "parse_tool_call", getattr(strict, "__wrapped__", strict))
        monkeypatch.setattr(json_tools, "_erudi_tolerant_parse_patch", False, raising=False)
        output = (
            '<tool_call>\n{{"name": "get_weather", "arguments": {"city": "Paris"}}}}\n'
            "</tool_call>"
        )
        module = load_tool_module("json_tools")
        assert process_tool_calls(output, module, None)["calls"] == []

        assert runner._patch_json_tool_call_tolerance() is True
        calls = process_tool_calls(output, module, None)["calls"]
        assert [(c["function"]["name"], c["function"]["arguments"]) for c in calls] == [
            ("get_weather", '{"city": "Paris"}')
        ]

    @pytest.mark.parametrize(
        "written, command",
        [
            (r"find . \( -name x \) -exec rm {} \;", r"find . \( -name x \) -exec rm {} \;"),
            # Command's own parser drops every backslash before a bar.
            (r"grep 'a\|b' f \; ls", r"grep 'a\|b' f \; ls"),
            (r"grep 'a\|b' f", r"grep 'a\|b' f"),
            (r"grep 'a\\|b' f", r"grep 'a\|b' f"),
            (r"rm \'my file.txt\'", "rm 'my file.txt'"),
        ],
    )
    @pytest.mark.parametrize(
        "parser, wrap",
        [
            ("json_tools", '<tool_call>\n{"name": "bash", "arguments": %s}\n</tool_call>'),
            ("mistral", "[TOOL_CALLS]bash[ARGS]%s"),
            (
                "cohere2_moe",
                '<|START_ACTION|>[{"tool_name": "bash", "parameters": %s}]<|END_ACTION|>',
            ),
        ],
    )
    def test_the_real_tool_call_pass_keeps_a_shell_command(
        self, monkeypatch, parser, wrap, written, command
    ):
        import json as _json

        from mlx_vlm.server.responses_state import process_tool_calls
        from mlx_vlm.tool_parsers import load_tool_module

        from src.engines import _mlx_vlm_server_runner as runner

        assert parser in runner._JSON_TOOL_PARSERS
        for name in runner._JSON_TOOL_PARSERS:
            module = load_tool_module(name)
            original = module.parse_tool_call
            monkeypatch.setattr(module, "parse_tool_call", original)
            monkeypatch.setattr(module, "_erudi_escapes_patch", False, raising=False)
        module = load_tool_module(parser)
        output = wrap % ('{"command": "' + written + '"}')

        assert runner._patch_tool_call_escapes() is True
        (call,) = process_tool_calls(output, module, None)["calls"]
        assert call["function"]["name"] == "bash"
        assert _json.loads(call["function"]["arguments"]) == {"command": command}

    @pytest.mark.parametrize(
        "parser, output, name",
        [
            # The token cap or the window came first: no closing tag.
            (
                "json_tools",
                'I write.\n<tool_call>\n{"name": "bash", "arguments": {"command": "rm -rf rep',
                "bash",
            ),
            (
                "qwen3_coder",
                "<tool_call>\n<function=bash>\n<parameter=command>\nrm -rf rep",
                "bash",
            ),
            ("mistral", '[TOOL_CALLS]bash[ARGS]{"command": "rm -rf rep', "bash"),
            # Closed, and no JSON whatever is done of it.
            ("json_tools", '<tool_call>{"name": "bash", "arguments": {ls}}</tool_call>', "bash"),
            ("json_tools", "<tool_call>ls -la</tool_call>", ""),
        ],
    )
    def test_a_call_the_real_pass_cannot_read_reaches_the_client_as_unreadable(
        self, monkeypatch, parser, output, name
    ):
        """Upstream says nothing of it: the answer was simply empty."""
        from mlx_vlm.server import openai, responses_state
        from mlx_vlm.tool_parsers import load_tool_module

        from src.engines import _mlx_vlm_server_runner as runner

        for module in (openai, responses_state):
            monkeypatch.setattr(module, "process_tool_calls", module.process_tool_calls)
        monkeypatch.setattr(responses_state, "_erudi_unread_calls_patch", False, raising=False)
        module = load_tool_module(parser)
        assert openai.process_tool_calls(output, module, None)["calls"] == []

        assert runner._patch_unread_tool_calls() is True
        assert runner._patch_unread_tool_calls() is True
        assert openai.process_tool_calls is responses_state.process_tool_calls
        (call,) = openai.process_tool_calls(output, module, None)["calls"]
        assert call["function"] == {"name": name, "arguments": "{"}
        # A read call and a plain answer are upstream's own.
        assert openai.process_tool_calls("Hello.", module, None)["calls"] == []


@pytest.mark.unit
class TestUnreadToolCallsPatch:
    def test_reported_when_upstream_moved(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        _install_fake_module(monkeypatch, "mlx_vlm.server.responses_state")
        _install_fake_module(monkeypatch, "mlx_vlm.server.openai")
        assert runner._patch_unread_tool_calls() is False

    def test_the_whole_calls_of_a_completion_are_upstreams_own(self, monkeypatch):
        import types

        from src.engines import _mlx_vlm_server_runner as runner

        read = {"calls": [{"function": {"name": "a", "arguments": "{}"}}], "remaining_text": ""}
        names = {"process_tool_calls": lambda model_output, tool_module, tools: read}
        _install_fake_module(monkeypatch, "mlx_vlm.server.responses_state", **names)
        module = _install_fake_module(monkeypatch, "mlx_vlm.server.openai", **names)
        assert runner._patch_unread_tool_calls() is True
        tags = types.SimpleNamespace(tool_call_start="<tool_call>")
        assert module.process_tool_calls("<tool_call>x</tool_call><tool_call>y", tags, None) is read


@pytest.mark.unit
class TestSilentToolCallsPatch:
    """A model that writes a long file in one tool call is not a hung model."""

    def _patched(self, monkeypatch, original):
        from src.engines import _mlx_vlm_server_runner as runner

        names = {"suppress_tool_call_content": original}
        _install_fake_module(monkeypatch, "mlx_vlm.server.responses_state", **names)
        module = _install_fake_module(monkeypatch, "mlx_vlm.server.openai", **names)
        clock = [100.0]
        monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
        assert runner._patch_silent_tool_calls() is True
        assert runner._patch_silent_tool_calls() is True
        return module.suppress_tool_call_content, clock

    @staticmethod
    def _upstream(full_output, in_tool_call, tc_start, delta_content):
        if in_tool_call or tc_start in full_output:
            return True, None
        return False, delta_content

    def test_a_call_being_written_gives_a_sign_of_life(self, monkeypatch):
        suppress, clock = self._patched(monkeypatch, self._upstream)
        assert suppress("Hello", False, "<tool_call>", "Hello") == (False, "Hello")
        clock[0] += 60  # a long answer before the call does not count
        assert suppress("Hello<tool_call>", False, "<tool_call>", "x") == (True, None)
        beats = []
        for _token in range(130):
            clock[0] += 1
            inside, shown = suppress("...", True, "<tool_call>", "x")
            assert inside is True
            beats.append(bool(shown))
            assert not shown or shown == ""
        assert sum(beats) == 26 and beats[4] and not any(beats[:4])

    def test_a_call_that_never_closes_goes_silent(self, monkeypatch):
        """The parent then stops it, as any silence."""
        from src.agents.tool_call_bound import MAX_CALLS_PER_COMPLETION, TOOL_ARGUMENT_CHARS
        from src.engines import _mlx_vlm_server_runner as runner

        assert runner.TOOL_CALL_BEAT_CHARS > max(TOOL_ARGUMENT_CHARS.values())
        assert runner.TOOL_CALL_BEAT_CALLS >= MAX_CALLS_PER_COMPLETION
        suppress, clock = self._patched(monkeypatch, self._upstream)

        def beats(written):
            clock[0] += 10
            return bool(suppress(written, True, "<tool_call>", "x")[1])

        answer = "a" * 50_000 + "<tool_call>"  # what is before the call does not count
        assert beats(answer + "x" * runner.TOOL_CALL_BEAT_CHARS)
        assert not beats(answer + "x" * (runner.TOOL_CALL_BEAT_CHARS + 1))
        assert beats("<tool_call>x" * runner.TOOL_CALL_BEAT_CALLS)
        assert not beats("<tool_call>x" * (runner.TOOL_CALL_BEAT_CALLS + 1))

    def test_reported_when_upstream_moved(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        _install_fake_module(monkeypatch, "mlx_vlm.server.responses_state")
        _install_fake_module(monkeypatch, "mlx_vlm.server.openai")
        assert runner._patch_silent_tool_calls() is False

    def test_the_real_server_sends_it_as_an_empty_text(self):
        """Its ``has_payload`` test takes it, its schema writes it empty."""
        schemas = pytest.importorskip("mlx_vlm.server.schemas")
        from src.engines._mlx_vlm_server_runner import _Beat

        beat = _Beat()
        assert bool(beat)
        delta = schemas.ChatMessage(role="assistant", content=beat, reasoning=None)
        choice = schemas.ChatStreamChoice(delta=delta)
        written = json.loads(schemas.ChatStreamChunk(choices=[choice]).model_dump_json())
        assert written["choices"][0]["delta"]["content"] == ""


@pytest.mark.unit
class TestGemma3TiedLmHeadQuantPatch:
    """`_patch_gemma3_tied_lm_head_quant` completes mlx-vlm 0.6.13's tied-head
    sanitize for quantized Gemma3 checkpoints (#273).

    Hardware-found regression: `mlx-community/gemma-3-270m-it-4bit`
    (`model_type == "gemma3_text"`, tied embeddings, no `lm_head.*` tensors)
    fails `mlx_vlm.utils.load` on real 0.6.13 with

        ValueError: Expected shape (262144, 640) but received shape
        (262144, 80) for parameter language_model.lm_head.weight

    because `gemma3.LanguageModel.sanitize` copies ONLY
    `model.embed_tokens.weight` (the 4-bit packed tensor) to `lm_head.weight`
    without the `.scales`/`.biases` sidecars, so `nn.quantize`'s
    `f"{p}.scales" in weights` predicate leaves `lm_head` an UNQUANTIZED
    `nn.Linear`. The patch copies the sidecars whenever the upstream tied
    fallback fired on a quantized embedding, and only then.

    The fake below is a behavioral double of
    `mlx_vlm/models/gemma3/language.py:LanguageModel.sanitize` on 0.6.13.
    """

    _PFX = "language_model."

    def _install_fake_gemma3_language(self, monkeypatch):
        """Inject a minimal fake `mlx_vlm.models.gemma3.language` module."""
        import sys
        import types

        class LanguageModel:
            def sanitize(self, weights):
                # Mirror upstream 0.6.13: the guard checks the UNPREFIXED key
                # (always absent after gemma3_text.Model.sanitize prefixed
                # everything), and copies only the packed weight.
                if "lm_head.weight" not in weights:
                    weights["language_model.lm_head.weight"] = weights[
                        "language_model.model.embed_tokens.weight"
                    ]
                return {
                    k: v for k, v in weights.items() if "self_attn.rotary_emb.inv_freq" not in k
                }

        mlx_vlm = types.ModuleType("mlx_vlm")
        models = types.ModuleType("mlx_vlm.models")
        gemma3 = types.ModuleType("mlx_vlm.models.gemma3")
        language = types.ModuleType("mlx_vlm.models.gemma3.language")
        language.LanguageModel = LanguageModel
        gemma3.language = language
        models.gemma3 = gemma3
        mlx_vlm.models = models
        monkeypatch.setitem(sys.modules, "mlx_vlm", mlx_vlm)
        monkeypatch.setitem(sys.modules, "mlx_vlm.models", models)
        monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma3", gemma3)
        monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma3.language", language)
        return LanguageModel

    def _tied_quantized_weights(self):
        """Checkpoint-shaped dict: tied 4-bit embeddings, no lm_head tensors."""
        p = self._PFX
        return {
            f"{p}model.embed_tokens.weight": object(),
            f"{p}model.embed_tokens.scales": object(),
            f"{p}model.embed_tokens.biases": object(),
            f"{p}model.layers.0.mlp.down_proj.weight": object(),
        }

    def test_returns_false_when_mlx_vlm_absent(self, monkeypatch):
        import sys
        import types
        from src.engines import _mlx_vlm_server_runner as runner

        bare = types.ModuleType("mlx_vlm.models.gemma3")  # no `language` attr
        monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma3", bare)
        monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma3.language", None)
        assert runner._patch_gemma3_tied_lm_head_quant() is False

    def test_copies_quant_sidecars_when_tied_fallback_fires(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        LM = self._install_fake_gemma3_language(monkeypatch)
        assert runner._patch_gemma3_tied_lm_head_quant() is True

        p = self._PFX
        weights = self._tied_quantized_weights()
        out = LM().sanitize(dict(weights))

        # Upstream behavior preserved: packed weight aliased to the head.
        assert out[f"{p}lm_head.weight"] is weights[f"{p}model.embed_tokens.weight"]
        # Patch completion: the quant sidecars follow, so nn.quantize's
        # `f"{p}.scales" in weights` predicate converts lm_head too.
        assert out[f"{p}lm_head.scales"] is weights[f"{p}model.embed_tokens.scales"]
        assert out[f"{p}lm_head.biases"] is weights[f"{p}model.embed_tokens.biases"]

    def test_no_op_for_unquantized_tied_checkpoint(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        LM = self._install_fake_gemma3_language(monkeypatch)
        assert runner._patch_gemma3_tied_lm_head_quant() is True

        p = self._PFX
        weights = {
            f"{p}model.embed_tokens.weight": object(),  # float, no sidecars
            f"{p}model.layers.0.mlp.down_proj.weight": object(),
        }
        out = LM().sanitize(dict(weights))

        assert out[f"{p}lm_head.weight"] is weights[f"{p}model.embed_tokens.weight"]
        assert f"{p}lm_head.scales" not in out
        assert f"{p}lm_head.biases" not in out

    def test_no_op_when_checkpoint_ships_its_own_lm_head(self, monkeypatch):
        from src.engines import _mlx_vlm_server_runner as runner

        LM = self._install_fake_gemma3_language(monkeypatch)
        assert runner._patch_gemma3_tied_lm_head_quant() is True

        p = self._PFX
        own_head_w, own_head_s = object(), object()
        weights = self._tied_quantized_weights()
        weights[f"{p}lm_head.weight"] = own_head_w
        weights[f"{p}lm_head.scales"] = own_head_s
        out = LM().sanitize(dict(weights))

        # A genuinely shipped (untied) head keeps its own sidecars untouched.
        assert out[f"{p}lm_head.scales"] is own_head_s
        assert f"{p}lm_head.biases" not in out


# =====================================================================
# UNIT — MLX_Engine spawn argv + class attributes + payload model value
# =====================================================================


@pytest.mark.unit
class TestSpawnArgv:
    """`_spawn_child` must target the mlx-vlm runner with a 127.0.0.1 argv."""

    def test_spawn_argv_targets_mlx_vlm_runner(self, tmp_path):
        from src.engines._mlx_vlm_server_runner import run_mlx_vlm_server

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        captured: dict = {}

        def _fake_process(*, target, args, daemon):
            captured["target"] = target
            captured["argv"] = args[0]
            proc = MagicMock()
            proc.pid = 4321
            return proc

        with patch("src.engines.mlx_engine.mp.Process", side_effect=_fake_process):
            handle = MLX_Engine._spawn_child(
                model_path=model_dir,
                alias="erudi-x",
                port=9087,
            )

        assert captured["target"] is run_mlx_vlm_server
        argv = list(captured["argv"])
        # The per-spawn credential is asserted by `TestSpawnApiKey`; strip it
        # here so the rest of the argv is pinned verbatim.
        key_at = argv.index("--api-key")
        del argv[key_at : key_at + 2]
        assert argv == [
            "mlx_vlm.server",
            "--model",
            str(model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            "9087",
            "--log-level",
            "INFO",
            "--enable-thinking",
            # The prefill step the memory prior was measured at: on the
            # command line, because mlx_vlm's CLI rewrites PREFILL_STEP_SIZE
            # from its own option (``server/cli.py``).
            "--prefill-step-size",
            "2048",
        ]
        assert handle["port"] == 9087
        assert handle["alias"] == "erudi-x"
        assert handle["model_path"] == str(model_dir)
        assert handle["base_url"] == "http://127.0.0.1:9087"


def _spawn_mlx_child(tmp_path):
    """Run `_spawn_child` with `mp.Process` stubbed; return (handle, argv)."""
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    captured: dict = {}

    def _fake_process(*, target, args, daemon):
        captured["argv"] = list(args[0])
        return MagicMock(pid=4321)

    with patch("src.engines.mlx_engine.mp.Process", side_effect=_fake_process):
        handle = MLX_Engine._spawn_child(model_path=model_dir, alias="erudi-x", port=9087)
    return handle, captured["argv"]


@pytest.mark.unit
class TestSpawnApiKey:
    """mlx_vlm.server must not be left open to everything on the loopback.

    Spawned without `--api-key`, mlx_vlm.server authenticates NOTHING: any
    caller that can reach 127.0.0.1 -- another local process, or a web page
    the user has open, since a browser can POST across origins to a loopback
    port -- can run its own inference on the loaded model. mlx-vlm's own
    `--api-key` guard covers every route it registers, `/health` included
    (`TestMlxVlmApiKeyGuard` pins that upstream fact). These tests pin the
    same spawn contract `TestSpawnHardeningFlags` pins for llama-server.
    """

    def test_api_key_flag_carries_a_non_empty_secret(self, tmp_path):
        """`--api-key` is mlx-vlm's own flag; an empty value would leave the
        env var unset and the server unauthenticated, so the value itself is
        asserted, not just the flag."""
        _handle, argv = _spawn_mlx_child(tmp_path)
        assert "--api-key" in argv
        key = argv[argv.index("--api-key") + 1]
        assert isinstance(key, str) and len(key) >= 32

    def test_api_key_never_starts_with_a_dash(self, tmp_path, monkeypatch):
        """mlx_vlm.server parses its command line with argparse, which reads a
        value starting with "-" as an option: the child exits with "argument
        --api-key: expected one argument" (about one spawn in 64 with a
        URL-safe base64 key). Random bytes whose first one is 0xF8 begin with
        "-" in that alphabet: the key must not."""
        import secrets

        monkeypatch.setattr(secrets, "token_bytes", lambda n=32: b"\xf8" * n)
        _handle, argv = _spawn_mlx_child(tmp_path)
        key = argv[argv.index("--api-key") + 1]
        assert not key.startswith("-")
        assert len(key) >= 32

    def test_each_spawn_gets_a_different_key(self, tmp_path):
        """Per-spawn generation bounds a disclosure to the life of one child:
        swapping models (or a crash-respawn) invalidates a scraped key."""
        _h1, first = _spawn_mlx_child(tmp_path)
        _h2, second = _spawn_mlx_child(tmp_path)
        assert first[first.index("--api-key") + 1] != second[second.index("--api-key") + 1]

    def test_handle_exposes_the_key_to_the_callers_that_need_it(self, tmp_path):
        """The readiness probe and the ChatOpenAI client both reach the child
        only through the spawn handle; a key kept local to `_spawn_child`
        would lock Erudi out of its own server."""
        handle, argv = _spawn_mlx_child(tmp_path)
        assert handle["api_key"] == argv[argv.index("--api-key") + 1]

    def test_the_key_never_reaches_the_logs(self, tmp_path, caplog):
        """Backend logs are written to a world-readable temp file and shipped
        in bug reports; a key printed there outlives the process that used it."""
        import logging

        with caplog.at_level(logging.DEBUG):
            handle, _argv = _spawn_mlx_child(tmp_path)
        key = handle["api_key"]
        assert key
        for record in caplog.records:
            assert key not in record.getMessage()


@pytest.mark.unit
class TestSpawnContextBound:
    """The MLX window mechanism, distinct from llama-server's on purpose.

    mlx_vlm.server has no upfront KV allocation and no fit: its cache grows
    lazily and, unbounded, a prompt beyond the model's trained window returns
    HTTP 200 with silently degenerate output. `--max-kv-size W` is a clean
    PREFLIGHT VALIDATOR (an oversized request gets a 400 naming the exact
    budget; it is NOT a rotating cache), so the engine derives W from the
    local artifact's own config.json at spawn and passes it. No derivable
    window -> no flag (today's unbounded behaviour), never an invented number.
    """

    def _model_dir_with_config(self, tmp_path, config: dict) -> Path:
        model_dir = tmp_path / "model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return model_dir

    def _spawn(self, model_dir: Path):
        captured: dict = {}

        def _fake_process(*, target, args, daemon):
            captured["argv"] = list(args[0])
            return MagicMock(pid=4321)

        with patch("src.engines.mlx_engine.mp.Process", side_effect=_fake_process):
            handle = MLX_Engine._spawn_child(model_path=model_dir, alias="erudi-x", port=9087)
        return handle, captured["argv"]

    def test_trained_window_becomes_the_preflight_bound(self, tmp_path):
        model_dir = self._model_dir_with_config(tmp_path, {"max_position_embeddings": 32768})
        handle, argv = self._spawn(model_dir)
        assert "--max-kv-size" in argv
        assert argv[argv.index("--max-kv-size") + 1] == "32768"
        assert handle["context_tokens"] == 32768
        assert handle["trained_context_tokens"] == 32768

    def test_nested_text_config_window_is_found(self, tmp_path):
        # A VLM keeps its text model's window in a sub-config; the PR-A
        # aliases in read_local_generation_hints cover it.
        model_dir = self._model_dir_with_config(
            tmp_path, {"text_config": {"max_position_embeddings": 8192}}
        )
        handle, argv = self._spawn(model_dir)
        assert argv[argv.index("--max-kv-size") + 1] == "8192"
        assert handle["context_tokens"] == 8192

    def test_no_derivable_window_spawns_unbounded_with_one_warning(self, tmp_path, caplog):
        model_dir = self._model_dir_with_config(tmp_path, {"architectures": ["FooModel"]})
        with caplog.at_level(logging.WARNING):
            handle, argv = self._spawn(model_dir)
        assert "--max-kv-size" not in argv
        assert handle["context_tokens"] is None
        assert "trained_context_tokens" in handle
        assert handle["trained_context_tokens"] is None
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1

    def test_missing_config_file_spawns_unbounded(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        handle, argv = self._spawn(model_dir)
        assert "--max-kv-size" not in argv
        assert handle["context_tokens"] is None


@pytest.mark.unit
class TestSpawnApcAndTimeout:
    """`_spawn_child` sizes the APC pool from the window and aligns the child's
    token-queue timeout above the parent's first-chunk watchdog ceiling.

    Both values ride into the child as explicit `mp.Process` args
    (argv, log_path, apc_num_blocks, token_queue_timeout_s), so the runner sets
    them into the child's env before importing mlx-vlm. Automatic Prefix Caching
    lets a 2nd+ turn prefill only the suffix; the aligned timeout keeps a long
    cold prefill owned by the parent's curated turn, not the child's raw error.
    """

    def _spawn_capture_args(self, tmp_path, config: dict | None):
        model_dir = tmp_path / "model"
        model_dir.mkdir(exist_ok=True)
        if config is not None:
            (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        captured: dict = {}

        def _fake_process(*, target, args, daemon):
            captured["args"] = tuple(args)
            return MagicMock(pid=4321)

        with patch("src.engines.mlx_engine.mp.Process", side_effect=_fake_process):
            handle = MLX_Engine._spawn_child(model_path=model_dir, alias="erudi-x", port=9087)
        return handle, captured["args"]

    @pytest.mark.parametrize(
        "window,expected_blocks",
        # A window that is not a multiple of the block size takes one more block.
        [(32768, 2048), (4097, 257)],
    )
    def test_apc_pool_is_ceil_window_over_block_size(self, tmp_path, window, expected_blocks):
        from src.engines._mlx_vlm_server_runner import APC_BLOCK_SIZE_TOKENS

        assert APC_BLOCK_SIZE_TOKENS == 16
        _handle, args = self._spawn_capture_args(tmp_path, {"max_position_embeddings": window})
        # args = (argv, log_path, apc_num_blocks, token_queue_timeout_s)
        assert args[2] == expected_blocks

    def test_child_timeout_outlives_the_parent_ceiling(self, tmp_path):
        from src.agents.chat_model import first_chunk_budget_s

        # The timeout does not depend on the window; the largest window gives
        # the parent its largest prompts, hence its largest budgets.
        window = 131072

        _handle, args = self._spawn_capture_args(tmp_path, {"max_position_embeddings": window})
        token_queue_timeout = args[3]
        # The child must outlast every budget the parent's curated watchdog
        # can grant, so the parent owns a long prefill -- never the child's
        # raw timeout error -- whatever window the parent holds (its own, a
        # memory bound below it, or none) and whatever images the request
        # carries (their encoder time on top).
        for parent_window in (window, window // 2, None, 1_048_576):
            for encoder_s in (0.0, 600.0, 100_000.0):
                budget = first_chunk_budget_s(10 * window, parent_window, encoder_s=encoder_s)
                assert token_queue_timeout > budget, (parent_window, encoder_s)

    def test_unknown_window_falls_back_to_defaults_and_outlives_any_parent_ceiling(self, tmp_path):
        from src.agents.chat_model import FIRST_CHUNK_ABSOLUTE_MAX_S, first_chunk_ceiling_s

        _handle, args = self._spawn_capture_args(tmp_path, {"architectures": ["FooModel"]})
        # No derivable window -> mlx-vlm's own 2048-block APC default (no override).
        assert args[2] is None
        # A memory bound applied after the spawn becomes the parent's window,
        # and can raise its ceiling up to the absolute max: the child must
        # outlive every ceiling the parent can reach.
        assert args[3] == pytest.approx(FIRST_CHUNK_ABSOLUTE_MAX_S + 60.0) == 3660.0
        assert args[3] > first_chunk_ceiling_s(None)
        assert args[3] > first_chunk_ceiling_s(60_000)

    def test_chat_child_watches_its_parent(self, tmp_path):
        """The chat child exits with the backend (#749): an `os._exit` of the
        backend runs no atexit and would orphan a ~1 GB process."""
        _handle, args = self._spawn_capture_args(tmp_path, {"max_position_embeddings": 4096})
        # args = (argv, log_path, apc_num_blocks, token_queue_timeout_s, watch_parent)
        assert len(args) == 6
        assert args[4] is True
        # The backend's own pid: read in the child after the bootstrap, a
        # parent that died meanwhile would leave ppid 1 as the baseline.
        assert args[5] == os.getpid()


_KEY = "k-secret-never-logged-0123456789abcdef"
_GIB = 1024**3


def _bound_handle(tmp_path, *, trained=32768, base=2 * _GIB):
    """A handle as `_spawn_child` returns it, for a child that just got ready."""
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "max_position_embeddings": trained,
                "num_hidden_layers": 24,
                "num_attention_heads": 14,
                "num_key_value_heads": 2,
                "hidden_size": 896,
                "vocab_size": 151_936,
            }
        ),
        encoding="utf-8",
    )
    return {
        "pid": 4321,
        "proc": None,
        "port": 9087,
        "base_url": "http://127.0.0.1:9087",
        "alias": "erudi-x",
        "model_path": str(model_dir),
        "api_key": _KEY,
        "context_tokens": trained,
        "trained_context_tokens": trained,
    }, base


def _settings_response(status=200, applied=None, rejected=None):
    response = MagicMock()
    response.status_code = status
    response.json.return_value = {
        "op": "merge",
        "applied": applied if applied is not None else {},
        "rejected": rejected if rejected is not None else [],
    }
    return response


def _current_response(max_kv_size, status=200):
    """`GET /v1/settings` as mlx_vlm answers it: the live knob values."""
    response = MagicMock()
    response.status_code = status
    response.json.return_value = {"current": {"max_kv_size": max_kv_size}}
    return response


@pytest.mark.unit
class TestMemoryBoundWindow:
    """After the base is measured, a binding memory ceiling lowers the child's
    live `max_kv_size` through `PATCH /v1/settings` at load (the memory brake
    moves it later, `test_memory_brake_engine`), never below the 4096 floor,
    never failing the load."""

    def _apply(self, handle, base, *, ceiling=None, patch_mock=None, get_mock=None):
        from src.engines.memory_budget import MemoryBudget

        if patch_mock is None:
            patch_mock = Mock(return_value=_settings_response())
        if get_mock is None:
            # The child still at its spawn bound.
            get_mock = Mock(return_value=_current_response(handle["trained_context_tokens"]))
        self.get_mock = get_mock
        with (
            patch("src.engines.process_footprint.footprint", return_value=base),
            patch.object(MemoryBudget, "tokens_at_ceiling", lambda self: ceiling),
            patch("src.engines.mlx_engine.requests.patch", patch_mock),
            patch("src.engines.mlx_engine.requests.get", get_mock),
        ):
            MLX_Engine._read_server_properties(handle)
        MLX_Engine._model = handle
        return patch_mock

    def test_a_binding_ceiling_patches_the_child_once_with_the_key(self, tmp_path, caplog):
        handle, base = _bound_handle(tmp_path)
        patch_mock = Mock(return_value=_settings_response(applied={"max_kv_size": 20_000}))

        with caplog.at_level(logging.INFO):
            self._apply(handle, base, ceiling=20_000, patch_mock=patch_mock)

        assert patch_mock.call_count == 1
        args, kwargs = patch_mock.call_args
        assert args[0] == "http://127.0.0.1:9087/v1/settings"
        assert kwargs["json"] == {"max_kv_size": 20_000}
        assert kwargs["headers"] == {"Authorization": f"Bearer {_KEY}"}
        assert kwargs["timeout"] == 2.0
        assert handle["context_tokens"] == 20_000
        assert MLX_Engine.memory_bound_tokens() == 20_000
        assert MLX_Engine.effective_context_tokens() == 20_000
        # The trained window stays known to the engine.
        assert handle["trained_context_tokens"] == 32768
        lines = [
            r.getMessage() for r in caplog.records if "Window bounded by memory" in r.getMessage()
        ]
        assert lines == [
            "[MLX_Engine] Window bounded by memory: trained=32768, ceiling=20000, bound=20000"
        ]
        assert not any(_KEY in r.getMessage() for r in caplog.records)
        # A confirmed PATCH needs no read-back.
        self.get_mock.assert_not_called()

    def test_a_ceiling_below_the_floor_patches_the_floor(self, tmp_path):
        handle, base = _bound_handle(tmp_path)
        patch_mock = Mock(return_value=_settings_response(applied={"max_kv_size": 4096}))

        self._apply(handle, base, ceiling=-300, patch_mock=patch_mock)

        assert patch_mock.call_args.kwargs["json"] == {"max_kv_size": 4096}
        assert MLX_Engine.memory_bound_tokens() == 4096
        assert MLX_Engine.effective_context_tokens() == 4096

    def test_an_unknown_trained_window_is_bounded_by_a_binding_ceiling(self, tmp_path):
        # Spawned without --max-kv-size (no trained window): the bound gives
        # the child its first window.
        handle, base = _bound_handle(tmp_path)
        handle["context_tokens"] = None
        handle["trained_context_tokens"] = None
        patch_mock = Mock(return_value=_settings_response(applied={"max_kv_size": 20_000}))

        self._apply(handle, base, ceiling=20_000, patch_mock=patch_mock)

        assert patch_mock.call_count == 1
        assert patch_mock.call_args.kwargs["json"] == {"max_kv_size": 20_000}
        assert handle["context_tokens"] == 20_000
        assert MLX_Engine.memory_bound_tokens() == 20_000
        assert MLX_Engine.effective_context_tokens() == 20_000

    def test_a_non_binding_ceiling_changes_nothing(self, tmp_path):
        handle, base = _bound_handle(tmp_path)

        patch_mock = self._apply(handle, base, ceiling=40_000)

        patch_mock.assert_not_called()
        assert MLX_Engine.memory_bound_tokens() is None
        assert handle["context_tokens"] == 32768

    def test_a_trained_window_at_the_floor_is_bound_without_a_patch(self, tmp_path):
        # The child already enforces 4096 since its spawn: no HTTP call, but
        # memory binds -- the notice must be able to fire.
        handle, base = _bound_handle(tmp_path, trained=4096)

        patch_mock = self._apply(handle, base, ceiling=1000)

        patch_mock.assert_not_called()
        assert MLX_Engine.memory_bound_tokens() == 4096
        assert handle["context_tokens"] == 4096

    def test_an_unreadable_base_is_no_bound(self, tmp_path, caplog):
        handle, _base = _bound_handle(tmp_path)

        with caplog.at_level(logging.INFO):
            patch_mock = self._apply(handle, None, ceiling=1000)

        patch_mock.assert_not_called()
        assert MLX_Engine.memory_bound_tokens() is None
        assert handle["context_tokens"] == 32768
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert [r for r in caplog.records if "Base footprint unknown" in r.getMessage()]

    def test_a_base_measurement_that_raised_is_one_record(self, tmp_path, caplog):
        # The failed measurement already wrote its WARNING: no second record
        # about the same missing base.
        handle, _base = _bound_handle(tmp_path)
        patch_mock = Mock(return_value=_settings_response())

        with (
            caplog.at_level(logging.INFO),
            patch("src.engines.process_footprint.footprint", side_effect=OSError("no proc")),
            patch("src.engines.mlx_engine.requests.patch", patch_mock),
        ):
            MLX_Engine._read_server_properties(handle)
        MLX_Engine._model = handle

        patch_mock.assert_not_called()
        assert MLX_Engine.memory_bound_tokens() is None
        assert handle["context_tokens"] == 32768
        records = [r for r in caplog.records if "MLX_Engine" in r.getMessage()]
        assert [r.levelno for r in records] == [logging.WARNING]
        assert "Base footprint unreadable" in records[0].getMessage()

    def test_an_unreadable_total_is_no_bound(self, tmp_path):
        handle, base = _bound_handle(tmp_path)
        patch_mock = Mock(return_value=_settings_response())

        with (
            patch("src.engines.process_footprint.footprint", return_value=base),
            patch("src.engines.memory_budget.total_memory_bytes", return_value=None),
            patch("src.engines.mlx_engine.requests.patch", patch_mock),
        ):
            MLX_Engine._read_server_properties(handle)
        MLX_Engine._model = handle

        patch_mock.assert_not_called()
        assert MLX_Engine.memory_bound_tokens() is None
        assert handle["context_tokens"] == 32768

    def test_unreadable_static_facts_never_fail_the_load(self, tmp_path, caplog):
        handle, base = _bound_handle(tmp_path)
        patch_mock = Mock(return_value=_settings_response())

        with (
            caplog.at_level(logging.INFO),
            patch.object(MLX_Engine, "_spawn_child", return_value=handle),
            patch.object(MLX_Engine, "_probe_ready"),
            patch("src.engines.process_footprint.footprint", return_value=base),
            patch("src.engines.memory_budget._static_facts", side_effect=OSError("disk gone")),
            patch("src.engines.mlx_engine.requests.patch", patch_mock),
        ):
            loaded = MLX_Engine._start_server(
                model_path=Path(handle["model_path"]), alias="erudi-x", port=9087
            )
        MLX_Engine._model = loaded

        patch_mock.assert_not_called()
        assert loaded is handle
        assert MLX_Engine.memory_bound_tokens() is None
        assert handle["context_tokens"] == 32768
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "OSError" in warnings[0].getMessage()
        assert "disk gone" not in warnings[0].getMessage()

    _FAILED_PATCHES = [
        "http_500",
        "timeout",
        "rejected",
        "applied_mismatch",
        "json_raises",
        "non_dict_body",
    ]

    @staticmethod
    def _failed_patch(outcome):
        import requests as requests_lib

        if outcome == "http_500":
            return Mock(return_value=_settings_response(status=500))
        if outcome == "timeout":
            return Mock(side_effect=requests_lib.Timeout(f"Bearer {_KEY} timed out"))
        if outcome == "rejected":
            return Mock(
                return_value=_settings_response(
                    rejected=[{"name": "max_kv_size", "reason": f"bad value {_KEY}"}]
                )
            )
        if outcome == "applied_mismatch":
            return Mock(return_value=_settings_response(applied={"max_kv_size": 19_999}))
        response = _settings_response()
        if outcome == "json_raises":
            response.json.side_effect = ValueError(f"not json {_KEY}")
        else:
            response.json.return_value = [f"{_KEY}"]
        return Mock(return_value=response)

    @staticmethod
    def _assert_one_clean_warning(caplog):
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        for record in caplog.records:
            assert _KEY not in record.getMessage()
            assert "Bearer" not in record.getMessage()
            assert "not json" not in record.getMessage()
            assert "bad value" not in record.getMessage()
        return warnings[0]

    @pytest.mark.parametrize("outcome", _FAILED_PATCHES)
    def test_a_failed_patch_the_child_did_not_apply_keeps_the_spawn_window(
        self, tmp_path, caplog, outcome
    ):
        handle, base = _bound_handle(tmp_path)
        patch_mock = self._failed_patch(outcome)

        with caplog.at_level(logging.INFO):
            self._apply(handle, base, ceiling=20_000, patch_mock=patch_mock)

        assert patch_mock.call_count == 1
        # One read-back, same key, same timeout: the child still runs its
        # spawn bound.
        assert self.get_mock.call_count == 1
        args, kwargs = self.get_mock.call_args
        assert args[0] == "http://127.0.0.1:9087/v1/settings"
        assert kwargs["headers"] == {"Authorization": f"Bearer {_KEY}"}
        assert kwargs["timeout"] == 2.0
        assert MLX_Engine.memory_bound_tokens() is None
        assert handle["context_tokens"] == 32768
        assert MLX_Engine.effective_context_tokens() == 32768
        self._assert_one_clean_warning(caplog)

    def test_a_lost_answer_the_child_applied_records_the_bound(self, tmp_path, caplog):
        # The child applied the bound but its answer was lost (a timeout can
        # fire after the child applied the change): the read-back shows it, so
        # the handle follows the child. The read-back is the same whatever
        # failed; each failure's clean WARNING is the test above.
        handle, base = _bound_handle(tmp_path)
        patch_mock = self._failed_patch("timeout")
        get_mock = Mock(return_value=_current_response(20_000))

        with caplog.at_level(logging.INFO):
            self._apply(handle, base, ceiling=20_000, patch_mock=patch_mock, get_mock=get_mock)

        assert get_mock.call_count == 1
        assert handle["context_tokens"] == 20_000
        assert MLX_Engine.memory_bound_tokens() == 20_000
        assert MLX_Engine.effective_context_tokens() == 20_000
        self._assert_one_clean_warning(caplog)
        assert [r for r in caplog.records if "Window bounded by memory" in r.getMessage()]

    @pytest.mark.parametrize(
        "read_back",
        ["timeout", "http_401", "json_raises", "non_dict_body", "no_current"],
    )
    def test_a_failed_read_back_keeps_the_spawn_window(self, tmp_path, caplog, read_back):
        import requests as requests_lib

        handle, base = _bound_handle(tmp_path)
        patch_mock = self._failed_patch("timeout")
        if read_back == "timeout":
            get_mock = Mock(side_effect=requests_lib.Timeout(f"Bearer {_KEY}"))
        else:
            response = _current_response(20_000, status=401 if read_back == "http_401" else 200)
            if read_back == "json_raises":
                response.json.side_effect = ValueError(f"not json {_KEY}")
            elif read_back == "non_dict_body":
                response.json.return_value = [20_000]
            elif read_back == "no_current":
                response.json.return_value = {"max_kv_size": 20_000}
            get_mock = Mock(return_value=response)

        with caplog.at_level(logging.INFO):
            self._apply(handle, base, ceiling=20_000, patch_mock=patch_mock, get_mock=get_mock)

        assert get_mock.call_count == 1
        assert MLX_Engine.memory_bound_tokens() is None
        assert handle["context_tokens"] == 32768
        self._assert_one_clean_warning(caplog)

    def test_stop_resets_the_three_window_fields(self, tmp_path):
        handle, _base = _bound_handle(tmp_path)
        handle["context_tokens"] = 20_000
        handle["memory_bound_tokens"] = 20_000
        MLX_Engine._model = handle

        MLX_Engine._stop_server_if_running()

        assert handle["context_tokens"] is None
        assert handle["trained_context_tokens"] is None
        assert handle["memory_bound_tokens"] is None
        assert MLX_Engine.memory_bound_tokens() is None

    @pytest.mark.parametrize("value", [0, True, "20000", 20_000.0])
    def test_the_accessor_answers_only_a_positive_int(self, value):
        MLX_Engine._model = {"memory_bound_tokens": value}
        assert MLX_Engine.memory_bound_tokens() is None

    def test_the_accessor_is_none_without_a_child(self):
        MLX_Engine._model = None
        assert MLX_Engine.memory_bound_tokens() is None


@pytest.mark.unit
class TestMlxVlmApiKeyGuard:
    """The upstream fact the MLX key relies on, pinned against the installed mlx-vlm.

    `MLX_Engine` passes `--api-key` and nothing else: it is mlx-vlm's own guard
    (`_require_management_api_key`, a dependency of the router every inference
    route is registered on) that turns the key into 401s. If an mlx-vlm bump
    ever moved `/v1/chat/completions` or `/health` off that router, the key
    would guard nothing and this test is what says so. Skips where mlx-vlm is
    not installed (Linux CI).
    """

    ENV = "MLX_VLM_SERVER_API_KEY"

    @pytest.fixture
    def client(self, monkeypatch):
        pytest.importorskip("mlx_vlm.server.app")
        from fastapi.testclient import TestClient
        from mlx_vlm.server.app import app

        monkeypatch.setenv(self.ENV, "s3cret-token")
        # No lifespan (no model is loaded); with the key a request reaches the
        # route and fails there in whatever way mlx-vlm sees fit -- anything
        # but 401 is the proof that the guard, not the route, was the gate.
        return TestClient(app, raise_server_exceptions=False)

    def test_chat_completions_requires_the_key(self, client):
        # A local path that does not exist: with the key the route fails on it
        # without asking the Hugging Face Hub (a repo id would be looked up).
        body = {"model": "/nonexistent/model", "messages": [{"role": "user", "content": "ping"}]}
        assert client.post("/v1/chat/completions", json=body).status_code == 401
        headers = {"Authorization": "Bearer s3cret-token"}
        assert client.post("/v1/chat/completions", json=body, headers=headers).status_code != 401

    def test_health_requires_the_key(self, client):
        assert client.get("/health").status_code == 401
        headers = {"Authorization": "Bearer s3cret-token"}
        assert client.get("/health", headers=headers).status_code != 401


@pytest.mark.unit
class TestPayloadModelValue:
    """mlx-vlm requires the real preloaded model path, not a sentinel."""

    def test_returns_model_path(self):
        handle = {"alias": "erudi-x", "model_path": "/models/erudi-x"}
        assert MLX_Engine._payload_model_value(handle) == "/models/erudi-x"


@pytest.mark.unit
class TestTranslatePayloadKwargsSeed:
    """mlx_vlm.server seeds its sampler from ``DEFAULT_SEED`` whenever a request
    carries no ``seed`` (``generation.py``: ``self.seed = DEFAULT_SEED if seed is
    None``), so every generation replayed byte-for-byte whatever the
    temperature: four fresh conversations at 0.6 / 0.95 / top_k 20 gave the same
    answer and reasoning trace. The MLX translation must stamp a fresh random
    seed on every request; llama-server samples randomly by default and gets
    none (see test_cpu_engine_server)."""

    def test_adds_an_integer_seed(self):
        out = MLX_Engine._translate_payload_kwargs(
            {
                "repetition_penalty": 1.1,
                "repetition_context_size": 64,
            }
        )
        assert isinstance(out["seed"], int)
        # mlx_vlm masks the seed to 32 bits: keep it non-negative and in range.
        assert 0 <= out["seed"] < 2**32
        # A fresh seed per request, never a constant.
        seeds = {MLX_Engine._translate_payload_kwargs({})["seed"] for _ in range(8)}
        assert len(seeds) > 1

    def test_keeps_the_hf_names_and_the_thinking_flag_untouched(self):
        kwargs = {
            "repetition_penalty": 1.1,
            "repetition_context_size": 64,
            "top_k": 20,
            "min_p": 0.0,
            "enable_thinking": False,
        }
        out = MLX_Engine._translate_payload_kwargs(kwargs)
        assert {k: v for k, v in out.items() if k != "seed"} == kwargs
        # The caller's dict is not mutated.
        assert "seed" not in kwargs

    def test_does_not_override_an_explicit_seed(self):
        out = MLX_Engine._translate_payload_kwargs({"seed": 7})
        assert out["seed"] == 7


# =====================================================================
# INTEGRATION — real mlx_lm.server subprocess + real model
# =====================================================================


@pytest.mark.mlx_only
class TestSubprocessReal:
    """Spawn a real `mlx_lm.server` against a small downloaded model.

    Uses the session-scoped `mlx_test_model_path` fixture, which skips on
    non-Apple-Silicon hosts. Covers the subprocess lifecycle (spawn / health /
    cleanup / swap); token streaming is exercised end-to-end through the live
    ChatOpenAI path in `TestE2EConversationsRealMLX` and the regression classes
    below.
    """

    def test_child_refuses_unauthenticated_requests_and_still_chats(self, mlx_test_model_path):
        """The real child, with the engine's own handle: mlx-vlm's `--api-key`
        guard rejects an unauthenticated (or wrongly keyed) chat request and
        `/health` with 401, while the backend's probe (already passed inside
        `get_model_and_tokenizer`) and the ChatOpenAI client, which read the
        key from the handle, still drive the model."""
        import requests

        try:
            model, tokenizer = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test",
                llm_local_path=str(mlx_test_model_path),
            )
            assert model["proc"].is_alive(), "subprocess died right after spawn"
            assert tokenizer == {"type": "remote", "provider": "mlx-vlm-server"}
            base_url = model["base_url"]
            r = requests.get(
                f"{base_url}/health",
                timeout=5,
                headers={"Authorization": f"Bearer {model['api_key']}"},
            )
            assert r.status_code == 200
            chat_body = {
                "model": model["model_path"],
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "stream": False,
            }
            r = requests.post(f"{base_url}/v1/chat/completions", json=chat_body, timeout=10)
            assert r.status_code == 401, r.text
            assert r.headers.get("WWW-Authenticate") == "Bearer"
            r = requests.get(f"{base_url}/health", timeout=5)
            assert r.status_code == 401
            r = requests.post(
                f"{base_url}/v1/chat/completions",
                json=chat_body,
                timeout=10,
                headers={"Authorization": "Bearer not-the-key"},
            )
            assert r.status_code == 401

            chat = _build_real_mlx_chat_model("qwen-test", mlx_test_model_path, max_tokens=8)
            reply = chat.invoke("Say hi.")
            assert isinstance(reply.content, str) and reply.content.strip()
        finally:
            MLX_Engine.cleanup()

    def test_real_child_writes_its_own_log_and_never_its_key(self, mlx_test_model_path):
        """The real mlx-vlm child, with the real argv: what it prints must land
        in its per-spawn file (that file is the whole crash report), and the
        `--api-key` it was spawned with must not -- the file is quoted in bug
        reports, and a leaked key outlives the process that used it."""
        from src.engines import mlx_child_log

        try:
            model, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test",
                llm_local_path=str(mlx_test_model_path),
            )
            proc = model["proc"]
            log_path = MLX_Engine._child_log_path_of(proc)
            assert log_path, "the spawn captured no output file"
            assert Path(log_path).name == f"mlx-child-{model['port']}.log"

            captured = Path(log_path).read_text(encoding="utf-8", errors="replace")
            assert captured.strip(), "the child wrote nothing to its log"
            assert model["api_key"] not in captured
            # And the same file is what a crash report would quote.
            assert mlx_child_log.read_child_log_tail(log_path)
            assert model["api_key"] not in MLX_Engine._read_child_output(proc)
        finally:
            MLX_Engine.cleanup()

    def test_a_binding_memory_ceiling_bounds_the_live_child(self, mlx_test_model_path, monkeypatch):
        """The real child, with a memory ceiling forced below the model's
        trained window: the engine lowers the child's live `max_kv_size`, the
        child refuses a request above the bound with its own 400 and serves
        one under it -- the same child throughout, no respawn."""
        import requests

        from src.engines.memory_budget import MemoryBudget

        monkeypatch.setattr(MemoryBudget, "tokens_at_ceiling", lambda self: 6000)
        try:
            model, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test",
                llm_local_path=str(mlx_test_model_path),
            )
            pid = model["pid"]
            assert model["trained_context_tokens"] == 32768
            assert MLX_Engine.memory_bound_tokens() == 6000
            assert MLX_Engine.effective_context_tokens() == 6000
            base_url = model["base_url"]
            headers = {"Authorization": f"Bearer {model['api_key']}"}

            r = requests.get(f"{base_url}/v1/settings", headers=headers, timeout=5)
            assert r.status_code == 200, r.text
            assert r.json()["current"]["max_kv_size"] == 6000

            over = {
                "model": model["model_path"],
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 6000,
                "stream": False,
            }
            r = requests.post(
                f"{base_url}/v1/chat/completions", json=over, headers=headers, timeout=30
            )
            assert r.status_code == 400, r.text
            assert "MAX_KV_SIZE is 6000" in r.text

            under = dict(over, max_tokens=8, stream=True)
            with requests.post(
                f"{base_url}/v1/chat/completions",
                json=under,
                headers=headers,
                timeout=60,
                stream=True,
            ) as r:
                assert r.status_code == 200
                body = b"".join(r.iter_content(chunk_size=None))
            assert b"data:" in body

            again, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test",
                llm_local_path=str(mlx_test_model_path),
            )
            assert again["pid"] == pid
            assert again["proc"].is_alive()
            assert MLX_Engine.memory_bound_tokens() == 6000
        finally:
            MLX_Engine.cleanup()

    def test_cleanup_kills_subprocess_and_frees_port(self, mlx_test_model_path):
        model, _ = MLX_Engine.get_model_and_tokenizer(
            llm_id="qwen-test",
            llm_local_path=str(mlx_test_model_path),
        )
        port = model["port"]
        proc = model["proc"]
        assert proc.is_alive()
        log_path = MLX_Engine._child_log_path_of(proc)
        assert log_path and Path(log_path).exists()

        MLX_Engine.cleanup()

        for _ in range(20):
            if not proc.is_alive():
                break
            time.sleep(0.1)
        assert not proc.is_alive(), "subprocess survived cleanup()"
        # An orderly cleanup leaves no child log behind.
        assert not Path(log_path).exists()

        with _stdlib_socket.socket(_stdlib_socket.AF_INET, _stdlib_socket.SOCK_STREAM) as s:
            s.setsockopt(_stdlib_socket.SOL_SOCKET, _stdlib_socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))  # must not raise

    def test_switch_to_an_id_on_the_same_weights_keeps_the_child(self, mlx_test_model_path):
        """A second model row on the same weights folder (a KB assistant and
        its base, #755) adopts the live child: same process, re-keyed to the
        new id, never stopped and respawned."""
        try:
            m1, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test",
                llm_local_path=str(mlx_test_model_path),
            )
            proc, pid = m1["proc"], m1["pid"]
            assert proc.is_alive()

            m2, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test-bis",
                llm_local_path=str(mlx_test_model_path),
            )

            assert m2["proc"] is proc
            assert m2["pid"] == pid
            assert proc.is_alive(), "the child serving the same weights was stopped"
            assert MLX_Engine._model_id == "qwen-test-bis"
            assert MLX_Engine.loaded_child_for("qwen-test-bis")
            assert not MLX_Engine.loaded_child_for("qwen-test")
            # The first id still reads as served by its weights (read-only probe).
            assert MLX_Engine.loaded_child_serves("qwen-test", str(mlx_test_model_path))
        finally:
            MLX_Engine.cleanup()

    def test_switch_to_other_weights_terminates_the_old_child(self, mlx_test_model_path, tmp_path):
        """A model on another weights folder stops the live child and spawns
        its own. The second folder links to the same files: the engine tells
        weights apart by their folder, so no second download is needed."""
        other_weights = tmp_path / "other-weights"
        other_weights.mkdir()
        for entry in Path(mlx_test_model_path).iterdir():
            (other_weights / entry.name).symlink_to(entry.resolve())
        try:
            m1, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test",
                llm_local_path=str(mlx_test_model_path),
            )
            old_proc = m1["proc"]
            assert old_proc.is_alive()

            m2, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-other",
                llm_local_path=str(other_weights),
            )
            for _ in range(20):
                if not old_proc.is_alive():
                    break
                time.sleep(0.1)
            assert not old_proc.is_alive(), "old subprocess was not terminated on switch"
            assert m2["proc"] is not old_proc
            assert m2["proc"].is_alive()
            assert Path(m2["model_path"]) == other_weights.resolve()
            assert MLX_Engine._model_id == "qwen-other"
            assert not MLX_Engine.loaded_child_serves("qwen-test", str(mlx_test_model_path))
        finally:
            MLX_Engine.cleanup()

    async def test_idle_tick_reaps_real_subprocess_without_deadlock(self, mlx_test_model_path):
        """Wave C regression: the idle-cleanup tick reaps a REAL child subprocess
        without the old reentrant-lock deadlock (the monitor held ``cls._lock``
        then called a ``cleanup()`` that re-acquired the same non-reentrant lock).
        The tick must complete promptly and the child must actually die.
        """
        import asyncio
        from datetime import datetime, timedelta

        MLX_Engine.get_model_and_tokenizer(
            llm_id="qwen-test",
            llm_local_path=str(mlx_test_model_path),
        )
        proc = MLX_Engine._model["proc"]
        assert proc.is_alive()
        try:
            # Backdate the idle clock so the next tick treats the model as reapable.
            MLX_Engine._last_used = datetime.now() - timedelta(seconds=10_000)
            assert MLX_Engine._should_cleanup() is True
            # Must NOT hang — the old reentrant-lock path would deadlock here.
            await asyncio.wait_for(MLX_Engine._cleanup_tick(), timeout=15)
            assert MLX_Engine._model is None  # engine state reset
            for _ in range(30):
                if not proc.is_alive():
                    break
                time.sleep(0.1)
            assert not proc.is_alive(), "real subprocess was not terminated by the idle tick"
        finally:
            MLX_Engine.cleanup()


@pytest.mark.mlx_only
class TestToolCallReal:
    """Qwen2.5-0.5B (the session model) calls a tool through the real child (#721).

    Its template shows the call as `{{"name": ..., "arguments": ...}}` and the
    model copies the doubled braces; without the tolerant parser the turn
    ends with no content and no tool call.

    Each assertion carries the whole choice as JSON (a plain object would be
    shortened in the report), and with ``ERUDI_TEST_ARTIFACTS_DIR`` set the
    child's log is copied there before the orderly stop deletes it: CI keeps
    both when the call does not come back as expected.
    """

    @staticmethod
    def _keep_child_log(model) -> None:
        target = os.environ.get("ERUDI_TEST_ARTIFACTS_DIR")
        if not target or not isinstance(model, dict):
            return
        log_path = MLX_Engine._child_log_path_of(model.get("proc"))
        if log_path and Path(log_path).exists():
            import shutil

            Path(target).mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_path, Path(target) / f"tool-call-{Path(log_path).name}")

    def test_the_tool_call_comes_back_structured(self, mlx_test_model_path):
        import json as _json

        import requests

        model = None
        try:
            model, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-test",
                llm_local_path=str(mlx_test_model_path),
            )
            body = {
                "model": model["model_path"],
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "What is the weather in Paris right now?"},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get the current weather for a city",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "max_tokens": 200,
                "temperature": 0.0,
                "stream": False,
            }
            r = requests.post(
                f"{model['base_url']}/v1/chat/completions",
                json=body,
                timeout=120,
                headers={"Authorization": f"Bearer {model['api_key']}"},
            )
            assert r.status_code == 200, r.text
            choice = r.json()["choices"][0]
            seen = _json.dumps(choice, ensure_ascii=False)
            calls = choice["message"].get("tool_calls") or []
            assert [c["function"]["name"] for c in calls] == ["get_weather"], seen
            assert _json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}, seen
            assert choice["finish_reason"] == "tool_calls", seen
        finally:
            self._keep_child_log(model)
            MLX_Engine.cleanup()


@pytest.mark.mlx_only
class TestMemoryBrakeReal:
    """The memory brake on a real child, the pressure sensor faked.

    What a release gives back was measured on the STREAMED path (the one
    every conversation turn takes): the prefix-cache reset alone frees
    nothing, the non-streamed 1-token request after it makes mlx_vlm clear
    MLX's buffer cache (1.833 -> 1.054 GiB after a 22.9k-token turn, for a
    0.727 GiB base on Qwen2.5-0.5B)."""

    def test_an_idle_release_returns_a_streamed_turns_memory_and_shrinks_the_bound(
        self, mlx_test_model_path, monkeypatch
    ):
        from datetime import datetime, timedelta

        import requests

        from src.engines import memory_brake, process_footprint
        from src.engines.working_window import canonical_working_window, trigger_tokens

        gib = 1024**3
        try:
            handle, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen-brake", llm_local_path=str(mlx_test_model_path)
            )
            pid = handle["pid"]
            base = handle["base_footprint_bytes"]
            assert base is not None
            headers = {"Authorization": f"Bearer {handle['api_key']}"}
            # One big STREAMED turn, measured like a conversation turn.
            token = MLX_Engine.begin_memory_window()
            big = " ".join(f"word{i} alpha beta gamma" for i in range(3000))
            usage = None
            with requests.post(
                f"{handle['base_url']}/v1/chat/completions",
                json={
                    "model": handle["model_path"],
                    "messages": [{"role": "user", "content": big}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                headers=headers,
                stream=True,
                timeout=600,
            ) as resp:
                assert resp.status_code == 200
                for line in resp.iter_lines():
                    if line.startswith(b"data: ") and line != b"data: [DONE]":
                        chunk = json.loads(line[6:])
                        if chunk.get("usage"):
                            usage = chunk["usage"]
            assert usage is not None
            MLX_Engine.note_call_usage(handle, usage["prompt_tokens"], usage["completion_tokens"])
            MLX_Engine.end_memory_window(token)
            time.sleep(3)
            before = process_footprint.footprint(pid)
            excess = before - base
            assert excess > gib // 2, f"the big turn left only {excess} bytes above base"

            window = canonical_working_window(
                handle["context_tokens"], MLX_Engine._memory_ceiling(handle)
            )
            shrunk = max(4096, int(window * memory_brake.SHRINK_FACTOR))
            useful = handle["last_request_tokens"] >= trigger_tokens(shrunk, 80)
            # A warning, and the user away past the walk-away delay.
            monkeypatch.setattr(process_footprint, "pressure_level", lambda: 2)
            MLX_Engine._last_used = datetime.now() - timedelta(
                seconds=memory_brake.WARNING_RELEASE_IDLE_S + 1
            )

            outcome = MLX_Engine.brake_point("idle")

            assert outcome.acted
            assert "release" in outcome.action
            # The engine read the residual once the footprint had settled
            # (bounded, ``RELEASE_SETTLE_S``): a read now is past that wait.
            residual = handle["brake"].excess_after_release
            after = process_footprint.footprint(pid)
            assert residual <= int(0.4 * gib), residual
            assert before - after >= excess - int(0.4 * gib), (before, after, base)
            # The same child, still serving.
            assert MLX_Engine._model is handle and handle["proc"].is_alive()
            assert handle["pid"] == pid
            if useful:
                assert "shrink" in outcome.action
                live = requests.get(
                    f"{handle['base_url']}/v1/settings", headers=headers, timeout=5
                ).json()["current"]["max_kv_size"]
                assert live == shrunk == handle["context_tokens"]
        finally:
            MLX_Engine.cleanup()


def _build_real_mlx_chat_model(llm_id, model_path, *, max_tokens):
    """Spawn the real mlx_lm.server for `model_path` and wrap it as the live
    ChatOpenAI model (`build_chat_model`). Caller must `config.LLM_Engine.cleanup()`.
    """
    from src.core import config
    from src.engines.base_engine import BaseEngine, ModelRef
    from src.agents.model_factory import build_chat_model

    config.LLM_Engine = BaseEngine.get_engine()
    return build_chat_model(
        ModelRef(llm_id, str(model_path)), temperature=0.0, top_p=1.0, max_tokens=max_tokens
    )


# =====================================================================
# INTEGRATION — thinking-model regression (ChatOpenAI path, opt-in ERUDI_TEST_THINKING=1)
# =====================================================================


@pytest.mark.mlx_only
class TestThinkingServerSideActivation:
    """Both halves of the MLX thinking design, proven at the raw SSE boundary (#554).

    Half 1 — activation: `_spawn_child` passes `--enable-thinking`, so a request
    that does not set `enable_thinking` (Erudi's chat turns never do) still gets
    thinking-on-by-default from mlx-vlm — without it, a thinking model answers
    directly and no reasoning ever exists.

    Half 2 — dedicated delivery: mlx-vlm's native server-side split routes the
    reasoning to the dedicated `delta.reasoning` field (mirrored into
    `delta.reasoning_content` on the pinned 0.6.17), and no `<think>` marker
    leaks into `delta.content`. `Erudi_Chat_OpenAI` is what carries that field
    to the runner (pinned in test_stream_watchdog.py); this test pins the
    server side of the contract. Opt-in via `mlx_thinking_model_path`
    (ERUDI_TEST_THINKING=1).
    """

    def test_thinking_activates_and_streams_in_the_dedicated_field(self, mlx_thinking_model_path):
        import requests

        try:
            model, _ = MLX_Engine.get_model_and_tokenizer(
                llm_id="qwen3-thinking",
                llm_local_path=str(mlx_thinking_model_path),
            )
            payload = {
                # mlx_vlm.server resolves `model` through get_cached_model(),
                # so it must carry the real preloaded model path.
                "model": model["model_path"],
                "messages": [{"role": "user", "content": "What is 17*23? Think step by step."}],
                "max_tokens": 1500,
                "temperature": 0.0,
                "stream": True,
            }
            contents: List[str] = []
            reasonings: List[str] = []
            with requests.post(
                f"{model['base_url']}/v1/chat/completions",
                json=payload,
                stream=True,
                timeout=300,
                headers={"Authorization": f"Bearer {model['api_key']}"},
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith(b"data: "):
                        continue
                    data = line[len(b"data: ") :]
                    if data.strip() == b"[DONE]":
                        break
                    delta = json.loads(data)["choices"][0]["delta"]
                    if delta.get("content"):
                        contents.append(delta["content"])
                    if delta.get("reasoning") or delta.get("reasoning_content"):
                        reasonings.append(delta.get("reasoning") or delta["reasoning_content"])

            text = "".join(contents)
            reasoning = "".join(reasonings)
            assert reasoning.strip(), (
                "no delta.reasoning chunks arrived -- thinking did not activate "
                "server-side, or the native split stopped routing it"
            )
            assert "<think>" not in text and "</think>" not in text, (
                f"reasoning markers leaked into delta.content (the native split "
                f"is off): {text[:200]!r}"
            )
        finally:
            MLX_Engine.cleanup()


@pytest.mark.mlx_only
class TestThinkingModelRegression:
    """Reasoning must actually FLOW as thinking events and never leak into the
    ANSWER text (#554). The server extracts it into the dedicated
    `delta.reasoning` field, `Erudi_Chat_OpenAI` re-attaches it to the message
    chunks, and the runner emits it as `thinking` events -- so this regression
    asserts on the RUNNER's event stream, the end of that whole chain. The
    non-empty `thinking` assertion is what makes this test meaningful: without
    server-side activation (`--enable-thinking`) the model never thinks and a
    no-leak-only assertion would pass vacuously. Opt-in via
    `mlx_thinking_model_path` (ERUDI_TEST_THINKING=1).
    """

    async def test_thinking_flows_and_does_not_leak_into_answer(
        self,
        mlx_thinking_model_path,
    ):
        from types import SimpleNamespace

        from langgraph.checkpoint.memory import InMemorySaver

        from src.core import config
        from src.engines.base_engine import BaseEngine
        from src.agents.runner import AgentRunner, GenParams

        config.LLM_Engine = BaseEngine.get_engine()
        llm = SimpleNamespace(
            id="qwen3-thinking", link=str(mlx_thinking_model_path), name="qwen3-thinking"
        )
        runner = AgentRunner(checkpointer=InMemorySaver())
        try:
            answer, thinking = "", ""
            async for event in runner.astream_text(
                llm=llm,
                user_message="What is 17*23? Think step by step.",
                system_prompt="You are a helpful assistant.",
                params=GenParams(temperature=0.0, top_p=1.0, max_tokens=1500),
                thread_id="think-regression",
                compaction_threshold=80,
            ):
                if event["t"] == "answer":
                    answer += event["text"]
                elif event["t"] == "thinking":
                    thinking += event["text"]
            assert thinking.strip(), (
                "no thinking events reached the runner — server-side thinking "
                "is not activating (or the inline <think> contract broke)"
            )
            for needle in ["<think>", "</think>", "<|channel>", "<channel|>"]:
                assert (
                    needle not in answer
                ), f"reasoning marker {needle!r} leaked into the ANSWER text: {answer!r}"
        finally:
            config.LLM_Engine.cleanup()


# =====================================================================
# INTEGRATION — Gemma EOS regression (ChatOpenAI path, opt-in ERUDI_TEST_GEMMA=1)
# =====================================================================


@pytest.mark.mlx_only
class TestGemmaEOSRegression:
    """Gemma must stop on `<end_of_turn>` on the live ChatOpenAI path rather than
    running to the token cap. Opt-in via ERUDI_TEST_GEMMA=1.
    """

    @pytest.fixture(scope="class")
    def gemma_path(self):
        import os

        if os.environ.get("ERUDI_TEST_GEMMA") != "1":
            pytest.skip("Set ERUDI_TEST_GEMMA=1 to enable Gemma EOS regression test")
        from huggingface_hub import snapshot_download

        repo = os.environ.get("ERUDI_MLX_GEMMA_REPO", "mlx-community/gemma-3-270m-it-4bit")
        try:
            return Path(snapshot_download(repo_id=repo))
        except Exception as exc:
            pytest.skip(f"Cannot fetch Gemma model {repo!r}: {exc}")

    async def test_gemma_stops_within_reasonable_bound(self, gemma_path):
        from langchain_core.messages import HumanMessage
        from src.core import config

        model = _build_real_mlx_chat_model("gemma-test", gemma_path, max_tokens=200)
        try:
            visible_chunks = 0
            async for chunk in model.astream([HumanMessage("Say hello.")]):
                if isinstance(chunk.content, str) and chunk.content:
                    visible_chunks += 1
            assert visible_chunks < 150, (
                "Gemma did not stop on <end_of_turn> on the ChatOpenAI path "
                "(ran to the token cap)"
            )
        finally:
            config.LLM_Engine.cleanup()


# =====================================================================
# E2E — full FastAPI stack with real MLX engine
# =====================================================================


@pytest.mark.mlx_only
@pytest.mark.e2e
class TestE2EConversationsRealMLX:
    """Drive `POST /erudi/conversations/{id}/query` through the new engine.

    These tests confirm the contract is preserved at the HTTP boundary —
    services, repository, streaming response, message persistence all
    keep working when the engine is server-mode subprocess MLX.

    Notes for maintainers:
      - The `_force_mlx_engine_in_config` autouse fixture pins
        `src.core.config.LLM_Engine = MLX_Engine` for the duration of each
        e2e test. Without it, an unrelated earlier test (e.g.
        `test_engines.py::test_get_engine_returns_valid_class`) could have
        set `config.LLM_Engine = CPU_Engine`, in which case these e2e
        tests would silently exercise CPU_Engine and produce baffling
        failures.
      - The endpoint currently routes through `endpoints._stream_on_single_thread`
        (a 1-thread ThreadPoolExecutor). Phase 3 removes that wrapper;
        these tests must keep passing through both Phase 2 (wrapper still
        there) and Phase 3 (wrapper gone).
    """

    @pytest.fixture(autouse=True)
    def _force_mlx_engine_in_config(self):
        from src.core import config

        prev = getattr(config, "LLM_Engine", None)
        config.LLM_Engine = MLX_Engine
        yield
        config.LLM_Engine = prev

    def _make_llm_row(self, db_session, model_path: Path):
        """Insert an Llm pointing to the real MLX model path."""
        from src.entities.Llm import Llm

        llm = Llm(
            name="Qwen2.5-0.5B-Instruct-4bit",
            description="Integration test model",
            local=1,
            link=str(model_path),
            type="qwen",
            is_attached_to_kb=False,
            param_size=0.5,
            quantized=True,
        )
        db_session.add(llm)
        db_session.commit()
        db_session.refresh(llm)
        return llm

    def test_query_endpoint_streams_real_response(
        self,
        client,
        test_db_session,
        mlx_test_model_path,
    ):
        try:
            llm = self._make_llm_row(test_db_session, mlx_test_model_path)
            create_resp = client.post(
                "/erudi/conversations/",
                json={
                    "llm_id": llm.id,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 32,
                    "custom_prompt": "",
                },
            )
            assert create_resp.status_code == 201, create_resp.text
            conv_id = create_resp.json()["id"]

            resp = client.post(
                f"/erudi/conversations/{conv_id}/query",
                json={"question": "Say hi.", "max_new_tokens": 16},
            )
            assert resp.status_code == 200, resp.text
            assert len(resp.text.strip()) > 0, "empty response body"

            # User message + assistant message must both have been persisted.
            from src.entities.Message import Message

            msgs = test_db_session.query(Message).filter(Message.conversation_id == conv_id).all()
            senders = [m.sender for m in msgs]
            assert "user" in senders
            assert "llm" in senders
        finally:
            MLX_Engine.cleanup()

    def test_generate_title_endpoint_writes_name(
        self,
        client,
        test_db_session,
        mlx_test_model_path,
    ):
        try:
            llm = self._make_llm_row(test_db_session, mlx_test_model_path)
            create_resp = client.post(
                "/erudi/conversations/",
                json={
                    "llm_id": llm.id,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 32,
                    "custom_prompt": "",
                },
            )
            conv_id = create_resp.json()["id"]

            resp = client.post(
                f"/erudi/conversations/{conv_id}/generate_title",
                json={"question": "Explain Python decorators briefly"},
            )
            assert resp.status_code == 200, resp.text

            from src.entities.Conversation import Conversation

            test_db_session.expire_all()
            conv = test_db_session.query(Conversation).filter(Conversation.id == conv_id).first()
            # Either the model produced a title, or the empty-question fallback
            # kicked in; either way, name must not be the literal "New Conversation"
            # if the model emitted anything, AND it must not be empty.
            assert conv.name and len(conv.name.strip()) > 0
        finally:
            MLX_Engine.cleanup()

    def test_two_consecutive_queries_reuse_same_subprocess(
        self,
        client,
        test_db_session,
        mlx_test_model_path,
    ):
        """Cache contract: same llm.id ⇒ same subprocess across requests."""
        try:
            llm = self._make_llm_row(test_db_session, mlx_test_model_path)
            create_resp = client.post(
                "/erudi/conversations/",
                json={
                    "llm_id": llm.id,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 16,
                    "custom_prompt": "",
                },
            )
            conv_id = create_resp.json()["id"]

            for q in ("first", "second"):
                r = client.post(
                    f"/erudi/conversations/{conv_id}/query",
                    json={"question": q, "max_new_tokens": 4},
                )
                assert r.status_code == 200

            # After both queries, the singleton must still hold the same pid.
            assert MLX_Engine._model is not None
            # `_model_id` may be stored as int or str depending on the impl's
            # normalization. Accept either to avoid coupling the test to that
            # internal choice.
            assert MLX_Engine._model_id in (llm.id, str(llm.id)), (
                f"expected _model_id to be {llm.id!r} or {str(llm.id)!r}, "
                f"got {MLX_Engine._model_id!r}"
            )
            assert MLX_Engine._model["proc"].is_alive()
        finally:
            MLX_Engine.cleanup()


class TestHardwareDetectionLogging:
    """The renderer polls diagnostics every minute; the detection line is
    written once per process, not once per poll."""

    def test_detected_line_is_info_once_then_debug(self, caplog, monkeypatch):
        monkeypatch.setattr(MLX_Engine, "_hardware_logged", False, raising=False)
        monkeypatch.setattr(MLX_Engine, "_detect_apple_silicon_chip", classmethod(lambda cls: "M4"))
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            MLX_Engine.get_hardware_info()
            MLX_Engine.get_hardware_info()
            MLX_Engine.get_hardware_info()
        detected = [r for r in caplog.records if "MLX hardware detected" in r.getMessage()]
        assert len(detected) == 3
        assert [r.levelno for r in detected].count(logging.INFO) == 1
        assert detected[0].levelno == logging.INFO
