"""The inference-mock seams (#739, plan §3.2): where a smoke build swaps the
inference and embedding children for test doubles.

Three call sites read the four ``SEAM_VARIABLES`` (``src/core/build_flags.py``),
each only behind ``smoke_build_enabled()``, the fail-closed lock E1a compiled
into the PYZ, and only through ``src.seams``, the package a release build
leaves out:

* ``BaseLlamaCppEngine._spawn_child``: ``ERUDI_MOCK_INFERENCE_ARGV`` (a JSON
  array) replaces ``[llama-server]`` and the rest of the argv stays the one
  ``_full_spawn_argv`` builds, security flags included; the binary is never
  looked up, so a smoke artifact without one still spawns;
* ``_mlx_vlm_server_runner._import_mlx_vlm_server_main``: ``runpy`` runs
  ``ERUDI_MOCK_MLX_SERVER`` for a chat argv, ``ERUDI_MOCK_MLX_EMBEDDER`` for an
  argv carrying ``--embedding-model``, after everything else the runner does;
* ``llama_embedder._server_command``: ``ERUDI_MOCK_EMBEDDER_ARGV``.

An armed seam needs ``ERUDI_DATA_ROOT``: without it the seam refuses and says
why. The lifespan says at boot which seams are armed (WARNING), or that a
variable is set while the lock is closed (INFO), and nothing otherwise.

Each call site is also tested lock closed: the variable is set, the seam code
must not be consulted, and the real path runs.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from src.core import build_flags
from src.core.exceptions import EngineException
from src.engines import _mlx_vlm_server_runner as runner
from src.engines import base_llama_cpp_engine
from src.engines.cpu_engine import CPU_Engine
from src.engines.cuda_engine import CUDA_Engine
from src.ingestion import llama_embedder

pytestmark = pytest.mark.unit

_BACKEND = Path(__file__).resolve().parents[1]
_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"
_KEY = "ab" * 32


@pytest.fixture(autouse=True)
def _no_seam_variable(monkeypatch):
    """Every test starts from an environment with no seam variable set."""
    for name in build_flags.SEAM_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def data_root(monkeypatch, tmp_path):
    root = tmp_path / "erudi-root"
    monkeypatch.setenv("ERUDI_DATA_ROOT", str(root))
    return root


class _FakeProc:
    pid = 4242
    stdout = None


@pytest.fixture
def popen(monkeypatch):
    """Record what ``_spawn_child`` hands to ``Popen``."""
    calls: list[list[str]] = []

    def fake_popen(argv, **kwargs):
        calls.append(list(argv))
        return _FakeProc()

    monkeypatch.setattr(base_llama_cpp_engine.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(CPU_Engine, "_attach_output_drainer", classmethod(lambda cls, p, d: None))
    monkeypatch.setattr(base_llama_cpp_engine.secrets, "token_hex", lambda n: _KEY)
    return calls


def _model(tmp_path: Path) -> Path:
    model = tmp_path / "models" / "m.gguf"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"GGUF")
    return model


def _install(monkeypatch, root: Path, *, with_binary: bool) -> Path:
    """A fake install tree: ``ROOT_DIR`` points at ``root``."""
    monkeypatch.setattr(base_llama_cpp_engine, "ROOT_DIR", root)
    server = root / "artifacts" / "llama-cpp" / "cpu" / "bin" / _EXE
    if with_binary:
        server.parent.mkdir(parents=True)
        server.write_bytes(b"\x00")
    return server


def _security_flags_in(argv: list[str]) -> None:
    assert argv[argv.index("--api-key") + 1] == _KEY
    for flag in ("--no-slots", "--no-webui", "--no-cache-idle-slots"):
        assert flag in argv
    assert argv[argv.index("-np") + 1] == "1"
    assert argv[argv.index("--cache-ram") + 1] == "0"


# ====================== The llama chat seam ======================


class TestLlamaSeam:
    def test_the_prefix_replaces_the_binary_on_a_tree_without_one(
        self, monkeypatch, tmp_path, popen, data_root, caplog
    ):
        _install(monkeypatch, tmp_path / "app", with_binary=False)
        prefix = [sys.executable, str(tmp_path / "mock_server.py"), "--mode", "llama"]
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", json.dumps(prefix))
        model = _model(tmp_path)

        with caplog.at_level(logging.INFO, logger="erudi"):
            CPU_Engine._spawn_child(model_path=model, alias="erudi-1", port=27201, ctx_size=4096)

        (argv,) = popen
        assert argv[: len(prefix)] == prefix
        # The spawn's INFO names the variable, never its value (a path).
        (info,) = [r for r in caplog.records if "Inference mock seam" in r.getMessage()]
        assert "ERUDI_MOCK_INFERENCE_ARGV" in info.getMessage()
        assert str(tmp_path) not in info.getMessage()
        # The rest is the argv the real binary would get, flag for flag.
        expected = CPU_Engine._full_spawn_argv(
            program=prefix,
            model_path=model,
            alias="erudi-1",
            port=27201,
            api_key=_KEY,
            ctx_size=4096,
        )
        assert argv == expected
        assert argv[len(prefix) : len(prefix) + 2] == ["-m", str(model)]
        _security_flags_in(argv)

    def test_the_prefix_is_kept_verbatim(self, monkeypatch, tmp_path, popen, data_root):
        # "./mock" and "mock" are different commands: no path normalisation.
        prefix = ["./mock_server", "--mode", "llama"]
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", json.dumps(prefix))
        CPU_Engine._spawn_child(model_path=_model(tmp_path), alias="a", port=27208)
        assert popen[0][:3] == prefix

    def test_the_binary_is_never_looked_up_under_the_seam(
        self, monkeypatch, tmp_path, popen, data_root
    ):
        def _boom(cls, install_dir=None):
            raise AssertionError("_find_llama_server called under the seam")

        monkeypatch.setattr(CPU_Engine, "_find_llama_server", classmethod(_boom))
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", json.dumps(["mock"]))
        CPU_Engine._spawn_child(model_path=_model(tmp_path), alias="a", port=27202)
        assert popen[0][0] == "mock"

    def test_lock_closed_ignores_the_variable_and_runs_the_binary(
        self, monkeypatch, tmp_path, popen, data_root
    ):
        server = _install(monkeypatch, tmp_path / "app", with_binary=True)
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", json.dumps(["mock"]))
        monkeypatch.setattr(base_llama_cpp_engine, "smoke_build_enabled", lambda: False)
        _seam_code_must_not_run(monkeypatch)

        CPU_Engine._spawn_child(model_path=_model(tmp_path), alias="a", port=27203)

        assert popen[0][0] == str(server)

    def test_no_data_root_refuses_the_seam_and_says_why(self, monkeypatch, tmp_path, popen, caplog):
        monkeypatch.delenv("ERUDI_DATA_ROOT", raising=False)
        server = _install(monkeypatch, tmp_path / "app", with_binary=True)
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", json.dumps(["mock"]))

        with caplog.at_level(logging.WARNING, logger="erudi"):
            CPU_Engine._spawn_child(model_path=_model(tmp_path), alias="a", port=27204)

        assert popen[0][0] == str(server)
        refused = [r for r in caplog.records if build_flags.SEAM_REFUSED_WARNING in r.getMessage()]
        assert refused and "ERUDI_DATA_ROOT" in refused[0].getMessage()
        assert refused[0].levelno == logging.WARNING

    def test_no_variable_runs_the_binary(self, monkeypatch, tmp_path, popen, data_root):
        server = _install(monkeypatch, tmp_path / "app", with_binary=True)
        CPU_Engine._spawn_child(model_path=_model(tmp_path), alias="a", port=27205)
        assert popen[0][0] == str(server)

    @pytest.mark.parametrize(
        "value", ["mock", "[]", '[""]', '["a", 1]', '{"argv": ["a"]}', "[unclosed"]
    )
    def test_a_malformed_value_fails_the_spawn_by_name(
        self, monkeypatch, tmp_path, popen, data_root, value
    ):
        # A smoke run whose mock is misconfigured must say so, never fall
        # back to a binary the smoke artifact may not even carry.
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", value)
        with pytest.raises(EngineException, match="ERUDI_MOCK_INFERENCE_ARGV"):
            CPU_Engine._spawn_child(model_path=_model(tmp_path), alias="a", port=27206)
        assert popen == []


_SERVER = str(Path("/opt/erudi/bin/llama-server"))

#: What every llama-server spawn carries after the engine's own argv.
_TAIL = [
    "--api-key",
    _KEY,
    "--no-slots",
    "--no-webui",
    "-np",
    "1",
    "--cache-ram",
    "0",
    "--no-cache-idle-slots",
]


def _spawned_argv(engine, monkeypatch, popen, model: Path, **ctx) -> list[str]:
    """The argv ``engine._spawn_child`` hands to ``Popen`` for the binary ``_SERVER``."""
    monkeypatch.setattr(
        engine, "_find_llama_server", classmethod(lambda cls, install_dir=None: Path(_SERVER))
    )
    monkeypatch.setattr(engine, "_build_spawn_env", classmethod(lambda cls, **kw: {}))
    monkeypatch.setattr(
        base_llama_cpp_engine.BaseLlamaCppEngine,
        "_attach_output_drainer",
        classmethod(lambda cls, p, d: None),
    )
    engine._spawn_child(model_path=model, alias="erudi-7", port=27207, **ctx)
    (argv,) = popen
    return argv


def _with_mmproj(tmp_path: Path) -> tuple[Path, Path]:
    model = _model(tmp_path)
    mmproj = model.parent / "mmproj-m.gguf"
    mmproj.write_bytes(b"GGUF")
    return model, mmproj


class TestFullSpawnArgv:
    """The argv passed to ``Popen``, written out: ``_full_spawn_argv`` is the
    argv the binary gets and the one the inference mock is held to."""

    def test_cpu_with_a_window_and_a_projector(self, monkeypatch, tmp_path, popen):
        model, mmproj = _with_mmproj(tmp_path)
        argv = _spawned_argv(CPU_Engine, monkeypatch, popen, model, ctx_size=8192)
        assert argv == [
            _SERVER,
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            "27207",
            "--alias",
            "erudi-7",
            "-c",
            "8192",
            "-ngl",
            "0",
            "--jinja",
            "--mmproj",
            str(mmproj),
            *_TAIL,
        ]

    def test_cpu_left_to_fit(self, monkeypatch, tmp_path, popen):
        # No window sized (an unreadable header): no -c, llama-server's fit.
        argv = _spawned_argv(CPU_Engine, monkeypatch, popen, _model(tmp_path), ctx_size=None)
        assert argv == [
            _SERVER,
            "-m",
            str(_model(tmp_path)),
            "--host",
            "127.0.0.1",
            "--port",
            "27207",
            "--alias",
            "erudi-7",
            "-ngl",
            "0",
            "--jinja",
            *_TAIL,
        ]

    def test_cuda_with_a_window_and_a_projector(self, monkeypatch, tmp_path, popen):
        model, mmproj = _with_mmproj(tmp_path)
        argv = _spawned_argv(
            CUDA_Engine,
            monkeypatch,
            popen,
            model,
            ctx_size=40960,
            gpu_layers=-1,
            fit_target_mib=1024,
        )
        assert argv == [
            _SERVER,
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            "27207",
            "--alias",
            "erudi-7",
            "-c",
            "40960",
            "-ngl",
            "-1",
            "-fitt",
            "1024",
            "--jinja",
            "--mmproj",
            str(mmproj),
            *_TAIL,
        ]

    def test_cuda_left_to_fit_with_the_windows_margin(self, monkeypatch, tmp_path, popen):
        # The 4096 floor does not fit: no -c, fit places the layers with the
        # margin CUDA overstates (#661).
        argv = _spawned_argv(
            CUDA_Engine,
            monkeypatch,
            popen,
            _model(tmp_path),
            ctx_size=None,
            gpu_layers=-1,
            fit_target_mib=12635,
        )
        assert argv == [
            _SERVER,
            "-m",
            str(_model(tmp_path)),
            "--host",
            "127.0.0.1",
            "--port",
            "27207",
            "--alias",
            "erudi-7",
            "-ngl",
            "-1",
            "-fitt",
            "12635",
            "--jinja",
            *_TAIL,
        ]

    def test_full_spawn_argv_is_what_popen_gets(self, monkeypatch, tmp_path, popen):
        model, _ = _with_mmproj(tmp_path)
        argv = _spawned_argv(CPU_Engine, monkeypatch, popen, model, ctx_size=8192)
        assert argv == CPU_Engine._full_spawn_argv(
            program=[_SERVER],
            model_path=model,
            alias="erudi-7",
            port=27207,
            api_key=_KEY,
            ctx_size=8192,
        )


# ====================== The embedder seam (Windows/Linux) ======================


class TestEmbedderSeam:
    @pytest.fixture
    def app_root(self, monkeypatch, tmp_path):
        root = tmp_path / "app"
        root.mkdir()
        monkeypatch.setattr(llama_embedder.config, "ROOT_DIR", root)
        return root

    def test_the_variable_is_the_command_on_a_tree_without_a_binary(
        self, monkeypatch, app_root, data_root
    ):
        command = [sys.executable, "fake_llama_embedding_server.py"]
        monkeypatch.setenv("ERUDI_MOCK_EMBEDDER_ARGV", json.dumps(command))
        assert llama_embedder._server_command() == command

    def test_lock_closed_ignores_the_variable(self, monkeypatch, app_root, data_root):
        server = app_root / "artifacts" / "llama-cpp" / "cpu" / "bin" / _EXE
        server.parent.mkdir(parents=True)
        server.write_bytes(b"\x00")
        monkeypatch.setenv("ERUDI_MOCK_EMBEDDER_ARGV", json.dumps(["mock"]))
        monkeypatch.setattr(llama_embedder, "smoke_build_enabled", lambda: False)
        _seam_code_must_not_run(monkeypatch)
        assert llama_embedder._server_command() == [str(server)]

    def test_lock_closed_on_a_tree_without_a_binary_raises_as_before(
        self, monkeypatch, app_root, data_root
    ):
        monkeypatch.setenv("ERUDI_MOCK_EMBEDDER_ARGV", json.dumps(["mock"]))
        monkeypatch.setattr(llama_embedder, "smoke_build_enabled", lambda: False)
        with pytest.raises(EngineException, match="llama-server binary not found"):
            llama_embedder._server_command()

    def test_no_data_root_refuses_the_seam(self, monkeypatch, app_root, caplog):
        monkeypatch.delenv("ERUDI_DATA_ROOT", raising=False)
        monkeypatch.setenv("ERUDI_MOCK_EMBEDDER_ARGV", json.dumps(["mock"]))
        with caplog.at_level(logging.WARNING, logger="erudi"):
            with pytest.raises(EngineException, match="llama-server binary not found"):
                llama_embedder._server_command()
        assert any(build_flags.SEAM_REFUSED_WARNING in r.getMessage() for r in caplog.records)

    def test_the_spawn_carries_the_command_then_the_real_flags(
        self, monkeypatch, app_root, data_root, tmp_path
    ):
        command = [sys.executable, "fake_llama_embedding_server.py"]
        monkeypatch.setenv("ERUDI_MOCK_EMBEDDER_ARGV", json.dumps(command))
        captured = {}

        def fake_popen(argv, **kwargs):
            captured["argv"] = argv
            captured["env"] = kwargs["env"]
            return _FakeProc()

        monkeypatch.setattr(llama_embedder.subprocess, "Popen", fake_popen)
        llama_embedder.spawn(
            port=27401, api_key=_KEY, model_path=tmp_path / "e5.gguf", log_path=None
        )
        assert captured["argv"][:2] == command
        assert "--embedding" in captured["argv"]
        assert _KEY not in captured["argv"]
        assert captured["env"]["LLAMA_API_KEY"] == _KEY


# ====================== The MLX seam ======================


_RECORDER = textwrap.dedent(
    """
    import json, os, sys
    with open({out!r}, "w", encoding="utf-8") as f:
        json.dump({{"argv": sys.argv, "name": __name__, "role": {role!r}}}, f)
    """
)


def _recorder(tmp_path: Path, role: str) -> tuple[Path, Path]:
    """A dummy double: a script that writes what it was run with."""
    out = tmp_path / f"{role}.json"
    script = tmp_path / f"{role}_mock.py"
    script.write_text(_RECORDER.format(out=str(out), role=role), encoding="utf-8")
    return script, out


_CHAT_ARGV = [
    "mlx_vlm.server",
    "--model",
    "/models/m",
    "--host",
    "127.0.0.1",
    "--port",
    "27301",
    "--api-key",
    _KEY,
]
_EMBED_ARGV = [
    "mlx_vlm.server",
    "--embedding-model",
    "/models/e5",
    "--host",
    "127.0.0.1",
    "--port",
    "27401",
    "--api-key",
    _KEY,
]


@pytest.fixture
def two_mocks(monkeypatch, tmp_path, data_root):
    chat, chat_out = _recorder(tmp_path, "chat")
    embed, embed_out = _recorder(tmp_path, "embed")
    monkeypatch.setenv("ERUDI_MOCK_MLX_SERVER", str(chat))
    monkeypatch.setenv("ERUDI_MOCK_MLX_EMBEDDER", str(embed))
    return {"chat": (chat, chat_out), "embed": (embed, embed_out)}


@pytest.fixture
def quiet_runner(monkeypatch):
    """Run ``run_mlx_vlm_server`` in-process without touching the real mlx-vlm."""
    for name in runner._IN_CHILD_PATCHES:
        monkeypatch.setattr(runner, name, lambda: True)
    monkeypatch.setattr(runner, "_bound_buffer_cache", lambda: None)
    for name in (
        "APC_ENABLED",
        "APC_BLOCK_SIZE",
        "APC_NUM_BLOCKS",
        "MLX_VLM_MAX_NUM_SEQS",
        "MLX_VLM_TOKEN_QUEUE_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["pytest"])
    monkeypatch.setattr(runner, "_RUNNER_PARAMS", {})


def _fake_mlx_vlm(monkeypatch):
    """A stand-in ``mlx_vlm.server.cli`` (absent on Linux CI, heavy on macOS)."""
    sentinel = lambda: None  # noqa: E731
    for name in ("mlx_vlm", "mlx_vlm.server"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    cli = types.ModuleType("mlx_vlm.server.cli")
    cli.main = sentinel
    monkeypatch.setitem(sys.modules, "mlx_vlm.server.cli", cli)
    return sentinel


class TestMlxSeam:
    def test_a_chat_argv_runs_the_chat_mock(self, two_mocks, quiet_runner):
        runner.run_mlx_vlm_server(list(_CHAT_ARGV), None, 64, 700.0)
        chat, chat_out = two_mocks["chat"]
        record = json.loads(chat_out.read_text(encoding="utf-8"))
        assert record["role"] == "chat"
        assert record["name"] == "__main__"
        assert not two_mocks["embed"][1].exists()
        # The real argv, then the runner's parameters as --erudi-* flags.
        assert record["argv"][0] == str(chat)
        assert record["argv"][1 : len(_CHAT_ARGV)] == _CHAT_ARGV[1:]
        extra = record["argv"][len(_CHAT_ARGV) :]
        assert extra == [
            "--erudi-apc-num-blocks",
            "64",
            "--erudi-token-queue-timeout-s",
            "700.0",
            "--erudi-watch-parent",
            "0",
        ]

    def test_an_embedding_argv_runs_the_embedder_mock(self, two_mocks, quiet_runner):
        runner.run_mlx_vlm_server(list(_EMBED_ARGV), None, None, None)
        embed, embed_out = two_mocks["embed"]
        record = json.loads(embed_out.read_text(encoding="utf-8"))
        assert record["role"] == "embed"
        assert record["argv"][1 : len(_EMBED_ARGV)] == _EMBED_ARGV[1:]
        # Parameters left to mlx-vlm's defaults are not recorded.
        assert record["argv"][len(_EMBED_ARGV) :] == ["--erudi-watch-parent", "0"]
        assert not two_mocks["chat"][1].exists()

    def test_the_runner_still_does_everything_before_the_mock(
        self, two_mocks, quiet_runner, monkeypatch, tmp_path
    ):
        order: list[str] = []
        monkeypatch.setattr(
            runner, "redirect_stdio_to", lambda path, **kw: order.append("redirect")
        )
        monkeypatch.setattr(runner, "_start_parent_watch", lambda pid: order.append("watch"))
        monkeypatch.setattr(runner, "_bound_buffer_cache", lambda: order.append("cache"))
        for name in runner._IN_CHILD_PATCHES:
            monkeypatch.setattr(runner, name, lambda name=name: order.append(name) or True)
        real_env = runner._apply_child_runtime_env
        monkeypatch.setattr(
            runner,
            "_apply_child_runtime_env",
            lambda *a: (order.append("env"), real_env(*a))[1],
        )

        runner.run_mlx_vlm_server(list(_CHAT_ARGV), str(tmp_path / "c.log"), 8, None, True, 1)

        assert order == ["redirect", "watch", "cache", "env", *runner._IN_CHILD_PATCHES]
        assert two_mocks["chat"][1].exists()
        assert os.environ["APC_NUM_BLOCKS"] == "8"

    def test_the_child_reports_the_mock_through_child_warning_only(
        self, two_mocks, quiet_runner, capsys, caplog
    ):
        with caplog.at_level(logging.DEBUG):
            runner.run_mlx_vlm_server(list(_CHAT_ARGV), None, None, None)
        err = capsys.readouterr().err
        lines = [line for line in err.splitlines() if build_flags.SEAM_ACTIVE_WARNING in line]
        assert len(lines) == 1 and lines[0].startswith("[WARNING]")
        assert "ERUDI_MOCK_MLX_SERVER" in lines[0]
        # The name, never the value (a path).
        assert str(two_mocks["chat"][0]) not in err
        # Never the backend's logger: the child must not open backend.log.
        assert not [r for r in caplog.records if "mock" in r.getMessage().lower()]

    def test_lock_closed_imports_the_real_server(self, two_mocks, monkeypatch):
        sentinel = _fake_mlx_vlm(monkeypatch)
        monkeypatch.setattr(runner, "smoke_build_enabled", lambda: False)
        _seam_code_must_not_run(monkeypatch)
        for argv in (_CHAT_ARGV, _EMBED_ARGV):
            monkeypatch.setattr(sys, "argv", list(argv))
            assert runner._import_mlx_vlm_server_main() is sentinel

    def test_no_variable_imports_the_real_server(self, monkeypatch, data_root):
        sentinel = _fake_mlx_vlm(monkeypatch)
        monkeypatch.setattr(sys, "argv", list(_CHAT_ARGV))
        assert runner._import_mlx_vlm_server_main() is sentinel

    def test_only_the_matching_variable_counts(self, monkeypatch, tmp_path, data_root):
        # The chat mock alone set: an embedding argv still gets the real server.
        sentinel = _fake_mlx_vlm(monkeypatch)
        chat, _ = _recorder(tmp_path, "chat")
        monkeypatch.setenv("ERUDI_MOCK_MLX_SERVER", str(chat))
        monkeypatch.setattr(sys, "argv", list(_EMBED_ARGV))
        assert runner._import_mlx_vlm_server_main() is sentinel

    def test_no_data_root_refuses_the_seam_and_says_why(self, two_mocks, monkeypatch, capsys):
        monkeypatch.delenv("ERUDI_DATA_ROOT", raising=False)
        sentinel = _fake_mlx_vlm(monkeypatch)
        monkeypatch.setattr(sys, "argv", list(_CHAT_ARGV))
        assert runner._import_mlx_vlm_server_main() is sentinel
        err = capsys.readouterr().err
        assert build_flags.SEAM_REFUSED_WARNING in err and "ERUDI_DATA_ROOT" in err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX spawn of the in-process child")
def test_a_spawned_child_runs_the_mock(monkeypatch, tmp_path, data_root):
    """The real ``mp.Process`` path in a source tree: the argv, key included,
    reaches the spawned child by pickle, and ``runpy`` runs the double in that
    child, after the runner's own steps. The acceptance on a frozen smoke
    build (the multiprocessing bootstrap of the frozen binary) needs the real
    mock server and is not run here."""
    import multiprocessing as mp

    out = tmp_path / "child.json"
    release = tmp_path / "release"
    script = tmp_path / "held_mock.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import json, os, sys, time
            with open({str(out)!r}, "w", encoding="utf-8") as f:
                json.dump({{"argv": sys.argv, "pid": os.getpid()}}, f)
            deadline = time.time() + 60
            while not os.path.exists({str(release)!r}) and time.time() < deadline:
                time.sleep(0.05)
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ERUDI_MOCK_MLX_SERVER", str(script))
    # The child must not import the real mlx-vlm for its patches: it finds
    # none on Linux and would take seconds on macOS. The patches report and
    # carry on, so the seam is reached either way.
    ctx = mp.get_context("spawn")
    proc = ctx.Process(
        target=runner.run_mlx_vlm_server,
        args=(list(_CHAT_ARGV), None, None, None, True, os.getpid()),
        daemon=True,
    )
    proc.start()
    try:
        deadline_s = 120
        import time

        start = time.time()
        while not out.exists() and time.time() - start < deadline_s and proc.is_alive():
            time.sleep(0.1)
        assert out.exists(), "the mock never ran in the child"
        record = json.loads(out.read_text(encoding="utf-8"))
        # The double ran in the spawned child itself, with the real argv.
        assert record["pid"] == proc.pid
        assert record["argv"][1 : len(_CHAT_ARGV)] == _CHAT_ARGV[1:]
    finally:
        release.write_text("", encoding="utf-8")
        proc.join(timeout=30)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=10)


# ====================== The lock at every call site ======================


def _seam_code_must_not_run(monkeypatch):
    """Lock closed, no seam function may run (each would read its variable)."""
    from src.seams import llama as llama_seam
    from src.seams import mlx as mlx_seam

    def _boom(*_a, **_k):
        raise AssertionError("seam code ran with the lock closed")

    monkeypatch.setattr(llama_seam, "mock_inference_prefix", _boom)
    monkeypatch.setattr(llama_seam, "mock_embedder_command", _boom)
    monkeypatch.setattr(mlx_seam, "mock_server_main", _boom)


def _python_sources():
    return sorted(
        path
        for path in (_BACKEND / "src").rglob("*.py")
        if "seams" not in path.relative_to(_BACKEND / "src").parts
    )


_BUILD_FLAGS = _BACKEND / "src" / "core" / "build_flags.py"

#: The names that carry the seam variables: only build_flags (which declares
#: them) and src.seams (which reads them) may use them.
_SEAM_CONSTANTS = frozenset(
    {name for name in vars(build_flags) if name.startswith("MOCK_")} | {"SEAM_VARIABLES"}
)


def _is_seam_module(name: str) -> bool:
    return name == "src.seams" or name.startswith("src.seams.")


def _guarded_by_the_lock(tree: ast.AST, target: ast.AST) -> bool:
    """Whether ``target`` sits in the body of an ``if smoke_build_enabled():``."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Name)
            and test.func.id == "smoke_build_enabled"
        ):
            continue
        for stmt in node.body:
            if any(child is target for child in ast.walk(stmt)):
                return True
    return False


def _docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _static_seam_imports(tree: ast.AST) -> list[ast.AST]:
    """``import src.seams...``, ``from src.seams... import x``, ``from src import seams``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_is_seam_module(alias.name) for alias in node.names):
                found.append(node)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if _is_seam_module(node.module) or (
                node.module == "src" and any(alias.name == "seams" for alias in node.names)
            ):
                found.append(node)
    return found


def _seam_rule_violations(source: str, rel: str, *, declares_constants: bool = False) -> list[str]:
    """What breaks the seam rules in a module of ``src/`` outside ``src/seams/``.

    * a static import of ``src.seams`` outside ``if smoke_build_enabled():``;
    * a dynamic import of it (``importlib.import_module``, ``__import__``),
      which neither this guard nor PyInstaller's analysis can follow;
    * a use of the seam-variable constants (``MOCK_*``, ``SEAM_VARIABLES``)
      or a seam variable's name in code (docstrings aside), except in
      ``build_flags`` (``declares_constants``), which declares them.
    """
    tree = ast.parse(source, filename=rel)
    violations = []
    for node in _static_seam_imports(tree):
        if not _guarded_by_the_lock(tree, node):
            violations.append(f"{rel}:{node.lineno}: src.seams imported outside the lock")
    docstrings = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            first = node.args[0]
            if (
                name in ("import_module", "__import__")
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and _is_seam_module(first.value)
            ):
                violations.append(f"{rel}:{node.lineno}: dynamic import of {first.value}")
        if declares_constants:
            continue
        used = None
        if isinstance(node, ast.Name) and node.id in _SEAM_CONSTANTS:
            used = node.id
        elif isinstance(node, ast.Attribute) and node.attr in _SEAM_CONSTANTS:
            used = node.attr
        elif isinstance(node, ast.ImportFrom):
            used = next((a.name for a in node.names if a.name in _SEAM_CONSTANTS), None)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and "ERUDI_MOCK_" in node.value
        ):
            used = repr(node.value)
        if used is not None:
            violations.append(f"{rel}:{node.lineno}: seam variable {used} used outside src.seams")
    return violations


def test_the_source_tree_keeps_the_seam_rules():
    # A release leaves src.seams out: an import reached with the lock closed
    # would fail there, and the lock is what keeps a seam from ever arming.
    # The variables are read by src.seams alone.
    violations = []
    for path in _python_sources():
        violations += _seam_rule_violations(
            path.read_text(encoding="utf-8"),
            str(path.relative_to(_BACKEND)),
            declares_constants=path == _BUILD_FLAGS,
        )
    assert violations == []


def test_the_seams_are_imported_at_the_three_call_sites_only():
    sites = set()
    for path in _python_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if _static_seam_imports(tree):
            sites.add(str(path.relative_to(_BACKEND)))
    assert sorted(sites) == [
        str(Path("src/engines/_mlx_vlm_server_runner.py")),
        str(Path("src/engines/base_llama_cpp_engine.py")),
        str(Path("src/ingestion/llama_embedder.py")),
    ]


_GUARDED = """
from src.core.build_flags import smoke_build_enabled
def f():
    if smoke_build_enabled():
        from src.seams.llama import mock_inference_prefix
        from src import seams
        import src.seams.mlx
"""


@pytest.mark.parametrize(
    "source",
    [
        "from src.seams.llama import mock_inference_prefix\n",
        "import src.seams.mlx\n",
        "from src import seams\n",
        "from src import config, seams\n",
        "def f():\n    if other():\n        from src.seams import read_seam\n",
        "import importlib\nimportlib.import_module('src.seams.llama')\n",
        "from importlib import import_module\nimport_module('src.seams')\n",
        "__import__('src.seams.mlx')\n",
        "if smoke_build_enabled():\n    importlib.import_module('src.seams.mlx')\n",
        "from src.core.build_flags import MOCK_INFERENCE_ARGV\n",
        "from src.core.build_flags import SEAM_VARIABLES\n",
        "from src.core import build_flags\nx = build_flags.MOCK_MLX_SERVER\n",
        "from src.core import build_flags\nfor n in build_flags.SEAM_VARIABLES: pass\n",
        "x = MOCK_EMBEDDER_ARGV\n",
        "import os\nos.environ.get('ERUDI_MOCK_MLX_EMBEDDER')\n",
    ],
)
def test_the_guard_flags_each_kind_of_violation(source):
    assert _seam_rule_violations(source, "x.py")


def test_the_guard_accepts_imports_behind_the_lock_and_docstrings():
    docstring = '"""Mentions ERUDI_MOCK_INFERENCE_ARGV in prose."""\n'
    assert _seam_rule_violations(_GUARDED, "x.py") == []
    assert _seam_rule_violations(docstring, "x.py") == []
    # build_flags declares the constants and names the variables.
    declares = 'MOCK_MLX_SERVER = "ERUDI_MOCK_MLX_SERVER"\nSEAM_VARIABLES = (MOCK_MLX_SERVER,)\n'
    assert _seam_rule_violations(declares, "build_flags.py", declares_constants=True) == []


# ====================== The lifespan start-up check ======================


async def _boot(monkeypatch):
    from fastapi import FastAPI

    from src.core import api

    async def _nothing(*_a, **_k):
        return None

    monkeypatch.setattr(api, "_start_services", _nothing)
    monkeypatch.setattr(api, "_stop_services", _nothing)
    async with api.lifespan(FastAPI()):
        pass


def _seam_records(caplog):
    texts = (
        build_flags.SEAM_ACTIVE_WARNING,
        build_flags.SEAM_INACTIVE_INFO,
        build_flags.SEAM_REFUSED_WARNING,
    )
    return [r for r in caplog.records if any(t in r.getMessage() for t in texts)]


class TestLifespanCheck:
    async def test_armed_warns_with_the_variables(self, monkeypatch, caplog, data_root):
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", '["mock"]')
        monkeypatch.setenv("ERUDI_MOCK_EMBEDDER_ARGV", '["mock"]')
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            await _boot(monkeypatch)
        (record,) = _seam_records(caplog)
        assert record.levelno == logging.WARNING
        assert record.getMessage() == (
            f"{build_flags.SEAM_ACTIVE_WARNING}: ERUDI_MOCK_INFERENCE_ARGV, ERUDI_MOCK_EMBEDDER_ARGV"
        )
        # Names only: a value never reaches the log.
        assert '["mock"]' not in record.getMessage()

    async def test_a_variable_with_the_lock_closed_is_an_info(self, monkeypatch, caplog, data_root):
        monkeypatch.setenv("ERUDI_MOCK_MLX_SERVER", "/x/mock.py")
        monkeypatch.setattr(build_flags, "smoke_build_enabled", lambda: False)
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            await _boot(monkeypatch)
        (record,) = _seam_records(caplog)
        assert record.levelno == logging.INFO
        assert record.getMessage() == f"{build_flags.SEAM_INACTIVE_INFO}: ERUDI_MOCK_MLX_SERVER"

    async def test_nothing_set_is_silent(self, monkeypatch, caplog, data_root):
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            await _boot(monkeypatch)
        assert _seam_records(caplog) == []

    async def test_an_empty_variable_counts_as_unset(self, monkeypatch, caplog, data_root):
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", "")
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            await _boot(monkeypatch)
        assert _seam_records(caplog) == []

    async def test_armed_without_a_data_root_warns_it_refuses(self, monkeypatch, caplog):
        monkeypatch.delenv("ERUDI_DATA_ROOT", raising=False)
        monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", '["mock"]')
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            await _boot(monkeypatch)
        (record,) = _seam_records(caplog)
        assert record.levelno == logging.WARNING
        assert record.getMessage().startswith(build_flags.SEAM_REFUSED_WARNING)
        assert "ERUDI_DATA_ROOT" in record.getMessage()
        assert build_flags.SEAM_ACTIVE_WARNING not in record.getMessage()


class TestStartupRecord:
    """``seam_startup_record``, the pure half of the lifespan check."""

    def test_the_matrix(self, monkeypatch):
        armed = {"ERUDI_MOCK_INFERENCE_ARGV": "x", "ERUDI_DATA_ROOT": "/r"}
        assert build_flags.seam_startup_record({}) is None
        assert build_flags.seam_startup_record({"ERUDI_DATA_ROOT": "/r"}) is None
        level, message = build_flags.seam_startup_record(armed)
        assert level == logging.WARNING and message.startswith(build_flags.SEAM_ACTIVE_WARNING)
        monkeypatch.setattr(build_flags, "smoke_build_enabled", lambda: False)
        level, message = build_flags.seam_startup_record(armed)
        assert level == logging.INFO and message.startswith(build_flags.SEAM_INACTIVE_INFO)

    def test_the_texts_are_ascii_and_distinct(self):
        texts = (
            build_flags.SEAM_ACTIVE_WARNING,
            build_flags.SEAM_INACTIVE_INFO,
            build_flags.SEAM_REFUSED_WARNING,
        )
        assert all(t.isascii() for t in texts)
        # The canary forbids the first and requires the second: neither may
        # contain another.
        for a in texts:
            for b in texts:
                assert a == b or a not in b

    def test_the_four_backend_variables(self):
        assert build_flags.SEAM_VARIABLES == (
            "ERUDI_MOCK_INFERENCE_ARGV",
            "ERUDI_MOCK_MLX_SERVER",
            "ERUDI_MOCK_MLX_EMBEDDER",
            "ERUDI_MOCK_EMBEDDER_ARGV",
        )


def test_a_real_child_process_never_imports_the_seams_with_the_lock_closed(tmp_path):
    """End to end in a fresh interpreter: lock closed, every variable set,
    the three call sites take the real path and ``src.seams`` stays unimported."""
    script = textwrap.dedent(
        """
        import json, sys
        from src.core import build_flags
        build_flags.smoke_build_enabled = lambda: False
        from src.engines import _mlx_vlm_server_runner as runner, base_llama_cpp_engine
        from src.ingestion import llama_embedder
        runner.smoke_build_enabled = build_flags.smoke_build_enabled
        base_llama_cpp_engine.smoke_build_enabled = build_flags.smoke_build_enabled
        llama_embedder.smoke_build_enabled = build_flags.smoke_build_enabled
        from src.engines.cpu_engine import CPU_Engine
        results = {}
        for name, call in (
            ("llama", lambda: CPU_Engine._spawn_program()),
            ("embedder", llama_embedder._server_command),
            ("mlx", runner._import_mlx_vlm_server_main),
        ):
            try:
                results[name] = repr(call())
            except Exception as exc:
                results[name] = type(exc).__name__
        results["seams_imported"] = sorted(m for m in sys.modules if m.startswith("src.seams"))
        print(json.dumps(results))
        """
    )
    env = dict(os.environ)
    for name in build_flags.SEAM_VARIABLES:
        env[name] = '["erudi-must-be-ignored"]'
    env["ERUDI_DATA_ROOT"] = str(tmp_path / "root")
    env["PYTHONPATH"] = str(_BACKEND)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_BACKEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    results = json.loads(result.stdout.strip().splitlines()[-1])
    assert results["seams_imported"] == []
    for name in ("llama", "embedder", "mlx"):
        assert "erudi-must-be-ignored" not in results[name], (name, results[name])
