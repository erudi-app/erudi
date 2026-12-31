"""The shell tool's probe (src/core/bashkit_probe.py), run from the sources.

The release and smoke builds run ``backend --bashkit-probe`` on the frozen
backend; here the same checks run on the dev venv, on every OS of the CI.
``ERUDI_PROBE_TRASH`` stays unset, so no test touches the real Trash.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.core import bashkit_probe

_LAUNCHER = Path(__file__).resolve().parents[1] / "run.py"
_CHECKS = [
    "import_bashkit",
    "import_send2trash",
    "shell_ls",
    "shell_cat",
    "shell_write",
    "shell_outside_read",
    "shell_parent_confined",
    "shell_python",
    "shell_timeout",
    "shell_cancel",
    "trash",
]


def _results(output: str) -> dict[str, str]:
    """``{check: PASS|FAIL}`` from the PROBE lines, every line of the format."""
    assert output.isascii()
    *lines, last = output.splitlines()
    assert last in ("PROBE_RESULT=PASS", "PROBE_RESULT=FAIL")
    results = {}
    for line in lines:
        prefix, rest = line.split(" ", 1)
        assert prefix == "PROBE", line
        name, verdict = rest.split(" ", 1)[0].split("=")
        assert verdict in ("PASS", "FAIL"), line
        results[name] = verdict
    return results


@pytest.fixture(autouse=True)
def _no_trash(monkeypatch):
    monkeypatch.delenv("ERUDI_PROBE_TRASH", raising=False)


@pytest.mark.unit
def test_every_check_passes_from_the_sources(capsys):
    status = bashkit_probe.run_bashkit_probe()
    output = capsys.readouterr().out
    assert status == 0, output
    assert _results(output) == {name: "PASS" for name in _CHECKS}, output
    assert "PROBE trash=PASS skipped" in output


@pytest.mark.unit
def test_an_extra_check_runs_in_its_own_folder_and_can_fail_the_probe(monkeypatch, capsys):
    folders = []

    def passing(folder: Path) -> str:
        assert folder.is_dir() and not list(folder.iterdir())
        folders.append(folder)
        return "caf\u00e9"

    def failing(folder: Path) -> str:
        folders.append(folder)
        raise RuntimeError("broken")

    monkeypatch.setattr(bashkit_probe, "EXTRA_CHECKS", [("extra_ok", passing), ("extra", failing)])
    status = bashkit_probe.run_bashkit_probe()
    output = capsys.readouterr().out
    assert status == 1, output
    assert "PROBE extra_ok=PASS caf\\xe9" in output
    assert "PROBE extra=FAIL RuntimeError: broken" in output
    assert output.splitlines()[-1] == "PROBE_RESULT=FAIL"
    assert folders[0] != folders[1] and not any(folder.exists() for folder in folders)


@pytest.mark.unit
def test_the_launcher_mode_probes_and_exits_before_anything_starts(tmp_path):
    env = dict(os.environ, ERUDI_DATA_ROOT=str(tmp_path / "root"))
    env.pop("ERUDI_PROBE_TRASH", None)
    result = subprocess.run(
        [sys.executable, str(_LAUNCHER), "--bashkit-probe"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # Only probe lines: no launcher event on stdout, and no data folder. The
    # launcher registers the shell's copy-on-write check (src/shell/probe.py) and
    # the MCP client's (src/mcp_client/probe.py).
    registered = ["mcp", "copy_on_write"]
    assert _results(result.stdout) == {name: "PASS" for name in [*_CHECKS, *registered]}
    assert not (tmp_path / "root").exists()
