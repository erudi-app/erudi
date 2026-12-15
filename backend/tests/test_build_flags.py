"""The compiled smoke-build flag and its fail-closed accessor (#739, plan §3.2).

``smoke_build_enabled()`` is the lock every inference-mock seam checks. A
frozen build decides from the ``_erudi_build_flags`` module the PyInstaller
spec compiled into its PYZ, and only an exact ``SMOKE_BUILD = True`` opens the
lock: a frozen build without the module, with one loaded from anywhere but the
PYZ, or with any other value, keeps it closed. Outside a frozen build (dev,
tests) the lock is open, like a pytest mock.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types

import pytest

from src.core import build_flags

pytestmark = pytest.mark.unit


@pytest.fixture
def frozen(monkeypatch):
    """Run as a PyInstaller build would: ``sys.frozen`` set."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)


class PyiFrozenLoader:
    """Stands for PyInstaller's loader of the modules in the PYZ (matched by name)."""


def _install_flags(monkeypatch, loader=PyiFrozenLoader, **attrs):
    module = types.ModuleType(build_flags.FLAGS_MODULE)
    if loader is not None:
        module.__spec__ = importlib.machinery.ModuleSpec(build_flags.FLAGS_MODULE, loader())
    for name, value in attrs.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, build_flags.FLAGS_MODULE, module)


def _remove_flags(monkeypatch):
    # None in sys.modules makes the import raise ImportError, whatever sys.path holds.
    monkeypatch.setitem(sys.modules, build_flags.FLAGS_MODULE, None)


class TestFailClosed:
    """The closed cases the report below does not reach; the open frozen
    build, a release, a frozen build without the module and the dev tree
    are each a ``TestReport`` case (its ``SEAM_LOCK`` line)."""

    def test_frozen_with_a_module_on_disk_is_closed(self, frozen, monkeypatch, tmp_path):
        # A `_erudi_build_flags.py` found on sys.path (beside the executable,
        # in the working directory) shadows nothing: only the PYZ's counts.
        (tmp_path / f"{build_flags.FLAGS_MODULE}.py").write_text("SMOKE_BUILD = True\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, build_flags.FLAGS_MODULE, raising=False)
        assert build_flags.smoke_build_enabled() is False
        assert build_flags.build_flags_report()[0] == "SMOKE_BUILD=missing"

    def test_frozen_with_a_module_without_a_loader_is_closed(self, frozen, monkeypatch):
        # A module loaded from disk is the test above (a real SourceFileLoader).
        _install_flags(monkeypatch, loader=None, SMOKE_BUILD=True)
        assert build_flags.smoke_build_enabled() is False

    # 1: an equality test (1 == True); "true": a parsed or truthy value;
    # None: a test against False. "True" is in TestReport.
    @pytest.mark.parametrize("value", [1, "true", None])
    def test_frozen_with_a_value_that_is_not_exactly_true_is_closed(
        self, frozen, monkeypatch, value
    ):
        _install_flags(monkeypatch, SMOKE_BUILD=value)
        assert build_flags.smoke_build_enabled() is False

    def test_frozen_module_without_the_constant_is_closed(self, frozen, monkeypatch):
        _install_flags(monkeypatch)
        assert build_flags.smoke_build_enabled() is False

    def test_dev_is_open_whatever_a_stray_module_says(self, monkeypatch):
        # Only a frozen build reads the compiled flag; a dev tree never has one.
        monkeypatch.delattr(sys, "frozen", raising=False)
        _install_flags(monkeypatch, SMOKE_BUILD=False)
        assert build_flags.smoke_build_enabled() is True


class TestReport:
    """What ``backend --build-flags`` prints, one ``KEY=value`` per line."""

    def test_release_build(self, frozen, monkeypatch):
        _install_flags(monkeypatch, SMOKE_BUILD=False)
        monkeypatch.setattr(build_flags, "present_seam_packages", lambda: [])
        assert build_flags.build_flags_report() == [
            "SMOKE_BUILD=False",
            "SEAM_LOCK=closed",
            "SEAM_MODULES=absent",
        ]

    def test_smoke_build(self, frozen, monkeypatch):
        _install_flags(monkeypatch, SMOKE_BUILD=True)
        monkeypatch.setattr(build_flags, "present_seam_packages", lambda: ["src.seams"])
        assert build_flags.build_flags_report() == [
            "SMOKE_BUILD=True",
            "SEAM_LOCK=open",
            "SEAM_MODULES=present:src.seams",
        ]

    def test_frozen_without_the_module(self, frozen, monkeypatch):
        _remove_flags(monkeypatch)
        monkeypatch.setattr(build_flags, "present_seam_packages", lambda: [])
        assert build_flags.build_flags_report() == [
            "SMOKE_BUILD=missing",
            "SEAM_LOCK=closed",
            "SEAM_MODULES=absent",
        ]

    def test_frozen_with_a_non_bool_value_shows_it(self, frozen, monkeypatch):
        _install_flags(monkeypatch, SMOKE_BUILD="True")
        monkeypatch.setattr(build_flags, "present_seam_packages", lambda: [])
        assert build_flags.build_flags_report()[:2] == ["SMOKE_BUILD='True'", "SEAM_LOCK=closed"]

    def test_dev(self, monkeypatch):
        monkeypatch.delattr(sys, "frozen", raising=False)
        _remove_flags(monkeypatch)
        monkeypatch.setattr(build_flags, "present_seam_packages", lambda: [])
        assert build_flags.build_flags_report() == [
            "SMOKE_BUILD=missing",
            "SEAM_LOCK=open",
            "SEAM_MODULES=absent",
        ]


def test_present_seam_packages_finds_an_importable_package(monkeypatch, tmp_path):
    pkg = tmp_path / "erudi_fake_seams"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(build_flags, "SEAM_PACKAGES", ("erudi_fake_seams", "erudi_no_such_pkg"))
    assert build_flags.present_seam_packages() == ["erudi_fake_seams"]


def test_the_runtime_never_reads_the_build_time_variable():
    # ERUDI_SMOKE_BUILD is read by the PyInstaller spec alone. A runtime read
    # would turn the compiled constant back into an environment switch, which
    # is exactly what a release must not carry.
    from pathlib import Path

    backend = Path(__file__).resolve().parents[1]
    for path in [backend / "run.py", *sorted((backend / "src").rglob("*.py"))]:
        assert "ERUDI_SMOKE_BUILD" not in path.read_text(encoding="utf-8"), path
