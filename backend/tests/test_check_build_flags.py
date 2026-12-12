"""scripts/ci/check_build_flags.py: is a frozen backend a release or a smoke build?

Two claims, both read off the frozen executable (#739, plan §3.2, checks (a)
and (b)):

* its PYZ table of contents (``PyInstaller.archive.readers``) holds
  ``_erudi_build_flags`` with the expected ``SMOKE_BUILD``, and, for a
  release, no module of a seam package;
* ``backend --build-flags`` prints the expected lines and no launcher event.

The archive tests write a small PKG + PYZ with PyInstaller's own writers, so
they need PyInstaller: the release and smoke builds install it from the lock,
backend-ci (the dev entrypoint) does not, and they skip there. The smoke gate
runs the script on a real frozen backend of every leg.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "check_build_flags", _ROOT / "scripts" / "ci" / "check_build_flags.py"
)
check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check)

pytestmark = pytest.mark.unit

_RELEASE_REPORT = "SMOKE_BUILD=False\nSEAM_LOCK=closed\nSEAM_MODULES=absent\n"
_SMOKE_REPORT = "SMOKE_BUILD=True\nSEAM_LOCK=open\nSEAM_MODULES=absent\n"


def _flags_code(source="SMOKE_BUILD = False\n"):
    return compile('"""Generated."""\n' + source, "_erudi_build_flags.py", "exec")


class TestFlagsValue:
    def test_reads_the_constant(self):
        assert check.flags_value(_flags_code("SMOKE_BUILD = True\n")) is True
        assert check.flags_value(_flags_code("SMOKE_BUILD = False\n")) is False

    def test_refuses_a_module_that_names_anything_else(self):
        # The value is read by executing the compiled module; one that calls
        # or imports anything is not the module the spec writes.
        with pytest.raises(check.CheckFailed, match="unexpected names"):
            check.flags_value(_flags_code("import os\nSMOKE_BUILD = bool(os.environ)\n"))

    def test_a_module_without_the_constant(self):
        assert check.flags_value(_flags_code("")) is check.MISSING


class TestTocErrors:
    def test_a_release_toc_passes(self):
        names = {"_erudi_build_flags", "src.core.build_flags", "src.main"}
        assert (
            check.toc_errors(names, False, expect_smoke=False, seam_packages=("src.seams",)) == []
        )

    def test_a_missing_flags_module_fails(self):
        errors = check.toc_errors({"src.main"}, check.MISSING, False, ("src.seams",))
        assert any("_erudi_build_flags" in e for e in errors)

    @pytest.mark.parametrize("seam", ["src.seams", "src.seams.llama"])
    def test_a_seam_module_in_a_release_fails(self, seam):
        names = {"_erudi_build_flags", seam}
        errors = check.toc_errors(names, False, False, ("src.seams",))
        assert any(seam in e for e in errors)

    def test_a_module_sharing_a_prefix_is_not_a_seam(self):
        names = {"_erudi_build_flags", "src.seamstress"}
        assert check.toc_errors(names, False, False, ("src.seams",)) == []

    def test_a_true_flag_in_a_release_fails(self):
        errors = check.toc_errors({"_erudi_build_flags"}, True, False, ("src.seams",))
        assert any("SMOKE_BUILD" in e for e in errors)

    def test_a_smoke_toc_passes_with_or_without_seams(self):
        for names in ({"_erudi_build_flags"}, {"_erudi_build_flags", "src.seams.llama"}):
            assert check.toc_errors(names, True, True, ("src.seams",)) == []

    def test_a_false_flag_in_a_smoke_build_fails(self):
        errors = check.toc_errors({"_erudi_build_flags"}, False, True, ("src.seams",))
        assert any("SMOKE_BUILD" in e for e in errors)


class TestReportErrors:
    def test_a_release_report_passes(self):
        assert check.report_errors(0, _RELEASE_REPORT, expect_smoke=False) == []

    def test_a_smoke_report_passes(self):
        assert check.report_errors(0, _SMOKE_REPORT, expect_smoke=True) == []

    def test_a_smoke_report_with_seams_passes(self):
        out = _SMOKE_REPORT.replace("absent", "present:src.seams")
        assert check.report_errors(0, out, expect_smoke=True) == []

    def test_the_wrong_build_fails(self):
        assert check.report_errors(0, _SMOKE_REPORT, expect_smoke=False)
        assert check.report_errors(0, _RELEASE_REPORT, expect_smoke=True)

    def test_a_release_with_seam_modules_fails(self):
        out = _RELEASE_REPORT.replace("absent", "present:src.seams")
        assert any("SEAM_MODULES" in e for e in check.report_errors(0, out, False))

    def test_a_non_zero_exit_fails(self):
        assert any("exit" in e for e in check.report_errors(1, _RELEASE_REPORT, False))

    def test_a_launcher_event_fails(self):
        # The mode answers and exits before the launcher starts anything.
        out = '{"event": "starting"}\n' + _RELEASE_REPORT
        assert any("event" in e for e in check.report_errors(0, out, False))


def test_the_report_of_the_dev_launcher_is_neither_build():
    # The source tree has no compiled flag: run.py reports SMOKE_BUILD=missing
    # (and an open lock, as in tests), which is neither a release nor a smoke
    # build. Exercises the real subprocess and parse.
    cmd = [sys.executable, str(_ROOT / "backend" / "run.py")]
    for expect in (False, True):
        errors = check.check_report(cmd, expect_smoke=expect)
        assert any("SMOKE_BUILD=missing" in e for e in errors), errors


# ── A real PKG/PYZ archive ────────────────────────────────────────────────────


def _fixture_executable(tmp_path, modules):
    """A PKG (CArchive) embedding a PYZ of ``modules`` {name: source}."""
    writers = pytest.importorskip("PyInstaller.archive.writers")
    pyz = tmp_path / "PYZ-00.pyz"
    entries = [(name, f"/src/{name.replace('.', '/')}.py", "PYMODULE") for name in modules]
    code = {name: compile(src, f"{name}.py", "exec") for name, src in modules.items()}
    writers.ZlibArchiveWriter(str(pyz), entries, code)
    exe = tmp_path / "backend"
    writers.CArchiveWriter(str(exe), [("PYZ.pyz", str(pyz), False, "z")], "libpython3.12.so")
    return exe


def test_a_release_archive_passes(tmp_path):
    exe = _fixture_executable(
        tmp_path,
        {"_erudi_build_flags": "SMOKE_BUILD = False\n", "src.core.build_flags": "X = 1\n"},
    )
    assert check.check_toc(exe, expect_smoke=False) == []


def test_a_release_archive_carrying_a_seam_fails(tmp_path):
    exe = _fixture_executable(
        tmp_path,
        {"_erudi_build_flags": "SMOKE_BUILD = False\n", "src.seams.llama": "X = 1\n"},
    )
    assert any("src.seams.llama" in e for e in check.check_toc(exe, expect_smoke=False))


def test_an_archive_without_the_flags_module_fails(tmp_path):
    exe = _fixture_executable(tmp_path, {"src.main": "X = 1\n"})
    assert any("_erudi_build_flags" in e for e in check.check_toc(exe, expect_smoke=False))


def test_a_smoke_archive_passes_as_a_smoke_build_only(tmp_path):
    exe = _fixture_executable(tmp_path, {"_erudi_build_flags": "SMOKE_BUILD = True\n"})
    assert check.check_toc(exe, expect_smoke=True) == []
    assert check.check_toc(exe, expect_smoke=False)


def test_a_file_that_is_no_archive_fails(tmp_path):
    pytest.importorskip("PyInstaller.archive.readers")
    exe = tmp_path / "backend"
    exe.write_bytes(b"not a frozen backend")
    assert check.check_toc(exe, expect_smoke=False)


def test_main_runs_both_checks_and_fails_on_either(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(check, "check_toc", lambda exe, expect_smoke: calls.append("toc") or [])
    monkeypatch.setattr(
        check, "check_report", lambda cmd, expect_smoke: calls.append("report") or ["bad"]
    )
    assert check.main(["backend/dist/backend/backend", "--expect-smoke", "false"]) == 1
    assert calls == ["toc", "report"]
    assert "bad" in capsys.readouterr().out
