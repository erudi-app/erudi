"""The full real-server suites, held offline on every backend-ci leg (they
themselves run only where a workflow provides the servers and the models):

- each carries the mock suite's test ids for its server (``SHARED_IDS``), so the
  same assertion holds the mock and the real server;
- their inputs are all or nothing: none set is a skip, some set is a failure
  naming the missing ones, a path that does not exist is a failure;
- the models they fetch are pinned: the chat models of the N1 matrix, and the
  e5 snapshot at the revision the app's embedding gate and the installers'
  GGUF are built from, with the files the gate requires.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

from tests.contract import _real_servers as real
from tests.contract import real_servers

pytestmark = pytest.mark.unit

CONTRACT = Path(__file__).resolve().parent
SUITES = {
    "mock": CONTRACT / "test_mock_contract.py",
    "llama": CONTRACT / "test_real_llama_server_contract.py",
    "mlx": CONTRACT / "test_real_mlx_server_contract.py",
}
BUILD_E5_GGUF = CONTRACT.parents[2] / "scripts" / "dev" / "backend" / "build_e5_gguf.py"


def _test_ids(path: Path) -> set[str]:
    """`name` or `name[param]` of every test function of a suite, read from
    its source (its `parametrize` over a literal list)."""
    ids = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
            continue
        params = []
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func).endswith("parametrize")
                and isinstance(decorator.args[1], ast.List)
            ):
                params = [ast.literal_eval(item) for item in decorator.args[1].elts]
        ids |= {f"{node.name}[{p}]" for p in params} if params else {node.name}
    return ids


@pytest.mark.parametrize("server", ["llama", "mlx"])
def test_a_real_suite_carries_the_mock_suite_ids_of_its_server(server):
    shared = set(real.SHARED_IDS[server])
    assert shared, server
    assert shared <= _test_ids(SUITES["mock"]), sorted(shared - _test_ids(SUITES["mock"]))
    assert shared <= _test_ids(SUITES[server]), sorted(shared - _test_ids(SUITES[server]))


def test_every_server_assertion_of_the_mock_suite_has_its_real_twin():
    """The mock suite's ids that assert a server's answer, by server; its
    own (flag tables, argv modes, the embedding double, the kwargs section)
    are the mock's alone."""
    mock_only = {
        "test_every_contract_argv_starts_the_mock_in_its_mode",
        "test_the_mock_accepts_no_flag_a_real_spawn_never_passes",
        "test_the_mock_only_options_are_its_own",
        "test_the_embedding_double_serves_the_embedding_spawn",
        "test_the_kwargs_section_is_held_by_the_recorded_bodies",
    }
    shared = set(real.SHARED_IDS["llama"]) | set(real.SHARED_IDS["mlx"])
    assert _test_ids(SUITES["mock"]) - mock_only == shared


def test_no_input_is_a_skip_and_some_inputs_are_a_failure(tmp_path):
    names = real.MLX_ENV
    assert real.inputs({}, names) is None
    with pytest.raises(real.RealServerSetupError, match=names["embedding"]):
        real.inputs({names["model"]: str(tmp_path)}, names)
    with pytest.raises(real.RealServerSetupError, match="nothing there"):
        real.inputs({names["model"]: str(tmp_path), names["embedding"]: "/nowhere"}, names)
    found = real.inputs({names["model"]: str(tmp_path), names["embedding"]: str(tmp_path)}, names)
    assert found.paths == {"model": tmp_path, "embedding": tmp_path}


def test_a_run_that_requires_the_suites_fails_without_their_inputs():
    """A workflow that means to run them sets `ERUDI_REAL_SUITES_REQUIRED=1`:
    no variable is then a failure, never a silent skip."""
    with pytest.raises(real.RealServerSetupError, match=real.REQUIRED_ENV):
        real.inputs({real.REQUIRED_ENV: "1"}, real.MLX_ENV)
    assert real.inputs({real.REQUIRED_ENV: "0"}, real.MLX_ENV) is None


def test_the_llama_suite_starts_the_vision_argv_on_the_pinned_vision_model():
    assert {"vision_model", "mmproj"} <= set(real.LLAMA_ENV)
    source = SUITES["llama"].read_text(encoding="utf-8")
    assert '"cpu-vision"' in source
    spec = real_servers.vision_model()
    assert "vision" in spec.capabilities
    assert any(f.name.startswith("mmproj") for f in spec.files)


@pytest.mark.parametrize("server", ["llama", "mlx"])
def test_a_tool_call_is_reported_never_asserted(server):
    """Whether a small model calls a tool is a capacity, N1's (Κ): the real
    suites record it and never fail on it."""
    tree = ast.parse(SUITES[server].read_text(encoding="utf-8"))
    (test,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and "tool_call" in n.name]
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(test)), test.name


def test_the_real_suites_are_neither_quality_nor_mlx_only_tests():
    """backend-ci collects and skips them; the MLX integration job's junit
    guard never sees them as `mlx_only` skips."""
    for server in ("llama", "mlx"):
        source = SUITES[server].read_text(encoding="utf-8")
        assert "pytestmark = pytest.mark.integration" in source
        assert "mlx_only" not in source and "mark.quality" not in source


def test_the_chat_models_are_reasoning_models_of_the_matrix():
    for server, key in real.CHAT_MODELS.items():
        spec = real_servers.chat_model(server)
        assert spec.key == key and "thinking" in spec.capabilities, server


def test_the_e5_snapshot_is_the_one_the_app_and_the_installers_use():
    from src.ingestion.embedding_model import EMBEDDING_MODEL_ID, REQUIRED_FILES

    spec = importlib.util.spec_from_file_location("erudi_build_e5_gguf", BUILD_E5_GGUF)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    e5 = real_servers.E5_SNAPSHOT
    assert e5.repo == EMBEDDING_MODEL_ID == build.E5_REPO_ID
    assert e5.revision == build.E5_SNAPSHOT_REVISION
    assert sorted(f.name for f in e5.files) == sorted(REQUIRED_FILES)
    for file in e5.files:
        assert (file.sha256 is None) != (file.git_blob is None) and file.size, file.name


def test_the_llama_fetch_needs_its_server_and_the_installers_gguf(capsys):
    with pytest.raises(SystemExit):
        real_servers.main(["fetch", "--server", "llama", "--dir", "x"])
    assert "--llama-server" in capsys.readouterr().err
