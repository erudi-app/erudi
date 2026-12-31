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
    # A clean log, a forbidden line and a present required line are read by
    # ``test_main_reads_the_log_after_ready`` through ``main``.
    def test_a_missing_log_fails(self, tmp_path):
        (error,) = smoke.log_errors(tmp_path / "backend.log", ["inference mock active"])
        assert "not found" in error

    def test_a_required_line_fails_when_absent(self, tmp_path):
        log = tmp_path / "backend.log"
        log.write_text("INFO boot\n", encoding="utf-8")
        (error,) = smoke.log_errors(log, [], ["seam variable set but seam inactive"])
        assert "does not contain" in error and "seam variable set but seam inactive" in error


def test_the_boot_gets_a_session_token_of_its_own():
    # As the Electron app gives one to the backend it starts (#89), never the
    # caller's: a value inherited from the runner is replaced.
    env = smoke.boot_env({"PATH": "/usr/bin", "ERUDI_SESSION_TOKEN": "inherited"})
    assert env["PATH"] == "/usr/bin"
    assert len(env["ERUDI_SESSION_TOKEN"]) >= 43
    assert env["ERUDI_SESSION_TOKEN"] != "inherited"
    assert env["ERUDI_SESSION_TOKEN"] != smoke.boot_env({})["ERUDI_SESSION_TOKEN"]
    assert env["ERUDI_FORCE_CPU"] == "1"
    assert smoke.boot_env({"ERUDI_FORCE_CPU": ""})["ERUDI_FORCE_CPU"] == ""


def test_a_log_check_without_the_log_file_is_refused():
    """A canary that forgot ``--log-file`` would otherwise pass without reading anything."""
    with pytest.raises(SystemExit):
        smoke.parse_args(["exe", "--forbid-in-log", "inference mock active"])
    with pytest.raises(SystemExit):
        smoke.parse_args(["exe", "--require-in-log", "seam variable set but seam inactive"])


@pytest.mark.skipif(sys.platform == "win32", reason="the fake backend is a shebang script")
@pytest.mark.parametrize(
    ("log_text", "expected", "verdict"),
    [
        ("INFO seam variable set but seam inactive: X\n", 0, "SMOKE PASS"),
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


@pytest.mark.skipif(sys.platform == "win32", reason="the fake backend is a shebang script")
def test_the_backend_is_stopped_at_ready_before_it_asks_for_a_catalog(tmp_path, monkeypatch):
    """The release's canary boots a real release: its seam is closed, so its
    catalog refresh would ask GitHub, FIRST_CHECK_DELAY_S after the start. The
    smoke test stops it at `ready`, seconds earlier."""
    from src.database.catalog_refresh import FIRST_CHECK_DELAY_S

    assert FIRST_CHECK_DELAY_S >= 10
    exe, asked = tmp_path / "backend", tmp_path / "asked"
    ready = json.dumps({"event": "ready", "port": 1})
    exe.write_text(
        f"#!{sys.executable}\nimport pathlib, time\nprint({ready!r}, flush=True)\n"
        f"time.sleep(1)\npathlib.Path({str(asked)!r}).touch()\ntime.sleep(60)\n",
        encoding="utf-8",
    )
    exe.chmod(0o755)
    monkeypatch.setenv("SMOKE_TIMEOUT", "30")
    assert smoke.main([str(exe)]) == 0
    assert not asked.exists()
