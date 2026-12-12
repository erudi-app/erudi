"""scripts/ci/smoke_boot.py: boot a frozen backend to `ready`, then read its log.

The release canary (#739, plan §3.2 check (c)) boots the release backend with
every seam variable set and fails if ``backend.log`` carries the line an armed
seam writes, or lacks the line a closed lock writes for a variable it ignores.
The log is read after the process has ended, and a log file that does not exist
fails the check rather than passing it vacuously.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "smoke_boot", _ROOT / "scripts" / "ci" / "smoke_boot.py"
)
smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(smoke)

pytestmark = pytest.mark.unit


class TestLogErrors:
    def test_a_clean_log_passes(self, tmp_path):
        log = tmp_path / "backend.log"
        log.write_text("INFO boot\nINFO ready\n", encoding="utf-8")
        assert smoke.log_errors(log, ["inference mock active"]) == []

    def test_a_forbidden_line_fails(self, tmp_path):
        log = tmp_path / "backend.log"
        log.write_text("WARNING inference mock active: ERUDI_MOCK_INFERENCE_ARGV\n")
        (error,) = smoke.log_errors(log, ["inference mock active"])
        assert "inference mock active" in error

    def test_a_missing_log_fails(self, tmp_path):
        (error,) = smoke.log_errors(tmp_path / "backend.log", ["inference mock active"])
        assert "not found" in error

    def test_a_required_line_passes_when_present(self, tmp_path):
        log = tmp_path / "backend.log"
        log.write_text("INFO seam variable set but seam inactive: ERUDI_MOCK_MLX_SERVER\n")
        assert smoke.log_errors(log, [], ["seam variable set but seam inactive"]) == []

    def test_a_required_line_fails_when_absent(self, tmp_path):
        log = tmp_path / "backend.log"
        log.write_text("INFO boot\n", encoding="utf-8")
        (error,) = smoke.log_errors(log, [], ["seam variable set but seam inactive"])
        assert "does not contain" in error and "seam variable set but seam inactive" in error

    def test_a_missing_log_fails_a_requirement_too(self, tmp_path):
        (error,) = smoke.log_errors(tmp_path / "backend.log", [], ["anything"])
        assert "not found" in error


def test_the_log_options_are_optional():
    args = smoke.parse_args(["backend/dist/backend/backend"])
    assert args.port == "27182"
    assert args.log_file is None
    assert args.forbid_in_log == []
    assert args.require_in_log == []


def test_forbidding_a_line_requires_the_log_file():
    with pytest.raises(SystemExit):
        smoke.parse_args(["exe", "--forbid-in-log", "inference mock active"])


def test_requiring_a_line_requires_the_log_file():
    with pytest.raises(SystemExit):
        smoke.parse_args(["exe", "--require-in-log", "seam variable set but seam inactive"])


@pytest.mark.skipif(sys.platform == "win32", reason="the fake backend is a shebang script")
@pytest.mark.parametrize(
    ("log_text", "expected", "verdict"),
    [
        ("INFO seam variable set but seam inactive: X\n", 0, "SMOKE PASS"),
        ("INFO boot\n", 1, "does not contain 'seam variable set but seam inactive'"),
        (
            "INFO seam variable set but seam inactive: X\nWARNING inference mock active: X\n",
            1,
            "contains 'inference mock active'",
        ),
    ],
)
def test_main_reads_the_log_after_ready(tmp_path, monkeypatch, capsys, log_text, expected, verdict):
    log = tmp_path / "logs" / "backend.log"
    exe = tmp_path / "backend"
    ready = json.dumps({"event": "ready", "port": 1})
    exe.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, time\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "log.parent.mkdir(parents=True, exist_ok=True)\n"
        f"log.write_text({log_text!r})\n"
        f"print({ready!r}, flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    exe.chmod(0o755)
    monkeypatch.setenv("SMOKE_TIMEOUT", "30")
    code = smoke.main(
        [
            str(exe),
            "--log-file",
            str(log),
            "--forbid-in-log",
            "inference mock active",
            "--require-in-log",
            "seam variable set but seam inactive",
        ]
    )
    assert code == expected
    assert verdict in capsys.readouterr().out
    assert os.path.exists(log)
