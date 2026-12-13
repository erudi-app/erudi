"""The build flags a PyInstaller spec compiles into the backend (`pyi_build_flags`).

The three specs call one helper, kept free of PyInstaller so every CI leg can
test it: it reads ``ERUDI_SMOKE_BUILD`` from the build environment (``1`` for
the test builds of app-build-smoke, unset for a release, anything else fails
the build), writes ``_erudi_build_flags.py`` into the build's work directory,
and returns what the spec hands to Analysis.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import pyi_build_flags
from src.core import build_flags

pytestmark = pytest.mark.unit


def _compiled_value(path: Path):
    namespace: dict = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace["SMOKE_BUILD"]


class TestRequested:
    @pytest.mark.parametrize("environ", [{}, {"ERUDI_SMOKE_BUILD": ""}, {"ERUDI_SMOKE_BUILD": "0"}])
    def test_a_release_build_by_default(self, environ):
        assert pyi_build_flags.smoke_build_requested(environ) is False

    def test_a_smoke_build_on_exactly_one(self):
        assert pyi_build_flags.smoke_build_requested({"ERUDI_SMOKE_BUILD": "1"}) is True

    @pytest.mark.parametrize("value", ["true", "True", "yes", " 1", "1 ", "2", "on"])
    def test_any_other_value_fails_the_build(self, value):
        # A typo must not pick either build silently.
        with pytest.raises(SystemExit, match="ERUDI_SMOKE_BUILD"):
            pyi_build_flags.smoke_build_requested({"ERUDI_SMOKE_BUILD": value})


class TestPrepare:
    def test_release_build(self, tmp_path):
        flags = pyi_build_flags.prepare_build_flags(tmp_path, environ={})
        module = Path(flags.module_dir) / "_erudi_build_flags.py"
        assert flags.smoke is False
        assert _compiled_value(module) is False
        assert flags.hiddenimports == ["_erudi_build_flags"]
        assert flags.excludes == list(build_flags.SEAM_PACKAGES)

    def test_smoke_build(self, tmp_path):
        flags = pyi_build_flags.prepare_build_flags(tmp_path, environ={"ERUDI_SMOKE_BUILD": "1"})
        module = Path(flags.module_dir) / "_erudi_build_flags.py"
        assert flags.smoke is True
        assert _compiled_value(module) is True
        assert flags.hiddenimports[0] == "_erudi_build_flags"
        assert flags.hiddenimports[1:] == pyi_build_flags.seam_hiddenimports()
        assert flags.excludes == []

    def test_the_module_name_is_the_one_the_runtime_imports(self):
        assert pyi_build_flags.FLAGS_MODULE == build_flags.FLAGS_MODULE

    def test_the_module_lives_in_the_work_directory_not_the_source_tree(self, tmp_path):
        flags = pyi_build_flags.prepare_build_flags(tmp_path, environ={})
        module_dir = Path(flags.module_dir)
        assert module_dir.is_relative_to(tmp_path)
        backend = Path(pyi_build_flags.__file__).resolve().parent
        assert not (backend / "_erudi_build_flags.py").exists()
        assert not (backend / "src" / "_erudi_build_flags.py").exists()

    def test_a_rebuild_with_the_other_flag_rewrites_the_module(self, tmp_path):
        pyi_build_flags.prepare_build_flags(tmp_path, environ={"ERUDI_SMOKE_BUILD": "1"})
        flags = pyi_build_flags.prepare_build_flags(tmp_path, environ={})
        assert _compiled_value(Path(flags.module_dir) / "_erudi_build_flags.py") is False

    def test_an_unchanged_module_keeps_its_mtime(self, tmp_path):
        # PyInstaller re-analyses a module whose file changed: rewriting an
        # identical file would cost every local rebuild a full analysis.
        flags = pyi_build_flags.prepare_build_flags(tmp_path, environ={})
        module = Path(flags.module_dir) / "_erudi_build_flags.py"
        before = module.stat().st_mtime_ns
        pyi_build_flags.prepare_build_flags(tmp_path, environ={})
        assert module.stat().st_mtime_ns == before

    def test_the_module_holds_nothing_but_the_constant(self, tmp_path):
        # scripts/ci/check_build_flags.py executes the compiled module out of
        # the PYZ and refuses one that names anything else.
        flags = pyi_build_flags.prepare_build_flags(tmp_path, environ={})
        source = (Path(flags.module_dir) / "_erudi_build_flags.py").read_text(encoding="utf-8")
        code = compile(source, "_erudi_build_flags.py", "exec")
        assert set(code.co_names) <= {"__doc__", "SMOKE_BUILD"}


class TestSeamHiddenimports:
    """A smoke build hidden-imports the modules of ``src/seams/`` and the
    modules each one imports, read by ``modulefinder``'s bytecode scanner."""

    def test_the_seam_modules_and_their_imports(self):
        names = pyi_build_flags.seam_hiddenimports()
        for name in ("src.seams", "src.seams.llama", "src.seams.mlx", "runpy", "json"):
            assert name in names, name
        assert names == sorted(set(names))
        assert "__main__" not in names

    def test_a_release_hidden_imports_no_seam_module(self, tmp_path):
        flags = pyi_build_flags.prepare_build_flags(tmp_path, environ={})
        assert not [n for n in flags.hiddenimports if n.startswith("src.seams")]

    def test_a_script_outside_the_package_brings_its_imports_only(self, tmp_path):
        script = tmp_path / "other.py"
        script.write_text(
            "import http.server\nfrom src.core import config\nimport erudi_not_a_module\n",
            encoding="utf-8",
        )
        names = pyi_build_flags.seam_hiddenimports([script])
        assert "http.server" in names
        # Never the backend's own package (PyInstaller analyses it already),
        # never a module that does not exist, never a builtin.
        assert not [n for n in names if n == "src" or n.startswith("src.")]
        assert "erudi_not_a_module" not in names
        assert "sys" not in names

    def test_the_inference_mock_and_the_embedding_double_are_scanned(self):
        repo = Path(pyi_build_flags.__file__).resolve().parents[1]
        sources = pyi_build_flags.mock_sources()
        assert repo / "tools" / "inference-mock" / "mock_server.py" in sources
        assert all(p.is_file() for p in sources)

    def test_what_the_doubles_import_is_collected(self):
        # The MLX child of a smoke build runs the mock with runpy against the
        # frozen PYZ; its mlx-embeddings mode loads the embedding double.
        names = pyi_build_flags.seam_hiddenimports()
        for name in ("http.server", "select", "socket", "importlib.util", "tokenizers"):
            assert name in names, name
        # Their imports only: a double is a file of the checkout, never a
        # module of the PYZ.
        assert not [n for n in names if n == "tests" or n.startswith("tests.")]

    def test_the_default_sources_are_the_seam_package(self):
        sources = pyi_build_flags.seam_sources()
        backend = Path(pyi_build_flags.__file__).resolve().parent
        assert sources
        assert all(p.is_relative_to(backend / "src" / "seams") for p in sources)
        assert backend / "src" / "seams" / "__init__.py" in sources
