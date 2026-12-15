"""How pytest runs the quality tests against a session.

- `--confcutdir=tests/quality` keeps `tests/conftest.py` (the throwaway
  database, `run`, `src`) out of the quality run, which drives a backend it
  shares no code with, a frozen build included;
- a `quality` test without a session (`ERUDI_QUALITY_SESSION` unset) is
  skipped, never run against nothing: the leg's status then finds no run
  recorded, which is GATE_RED;
- `run_model` records the run as started before it plays the scenarios, and
  its result after: a run that crashed in between leaves the start alone.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.quality.engine import ModelInfo, Session, load_scenario
from tests.quality.session.state import SessionState, run_model

BACKEND = Path(__file__).resolve().parents[2]
PROBE = (
    "import sys, pytest\n"
    "code = pytest.main(sys.argv[1:] + ['-q', '--collect-only', '-p', 'no:cacheprovider',\n"
    "                                   'tests/quality/test_engine_detect.py'])\n"
    "loaded = sorted(m for m in ('run', 'src', 'sqlalchemy') if m in sys.modules)\n"
    "print('LOADED=' + ','.join(loaded))\n"
    "sys.exit(code)\n"
)


def _collect(*args):
    done = subprocess.run(
        [sys.executable, "-c", PROBE, *args],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("LOADED=")]
    return line.removeprefix("LOADED=")


@pytest.mark.integration
def test_confcutdir_keeps_the_backend_conftest_out():
    assert _collect("--confcutdir=tests/quality") == ""


@pytest.mark.integration
def test_without_confcutdir_the_backend_conftest_loads():
    """The probe's positive control: it sees the import it guards against."""
    assert "run" in _collect().split(",")


QUALITY_TEST = """
import pytest

@pytest.mark.quality
def test_needs_a_backend():
    pass

def test_engine_unit():
    pass
"""


@pytest.mark.integration
def test_a_quality_test_without_a_session_is_skipped(tmp_path):
    """The quality conftest, copied beside a probe file, decides alone."""
    shutil.copy(Path(__file__).resolve().parent / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_probe.py").write_text(QUALITY_TEST, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "ERUDI_QUALITY_SESSION"}
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(tmp_path),
            "test_probe.py",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "1 passed, 1 skipped" in done.stdout
    assert "ERUDI_QUALITY_SESSION" in done.stdout


class _Session(Session):
    """Answers every question the same way; no backend."""

    def __init__(self, crash=False):
        self.crash = crash

    def cold_start(self):
        if self.crash:
            raise KeyboardInterrupt  # stands for a run killed mid-way

    def open_conversation(self, setup):
        return 1

    def query(self, conversation, payload):
        yield json.dumps({"t": "turn", "client_turn_id": payload["client_turn_id"]})
        yield json.dumps({"t": "answer", "text": "Paris is the capital of France."})
        yield json.dumps({"t": "done", "assistant_message_id": 2})

    def fetch_messages(self, conversation):
        return []

    def generation_busy(self):
        return False


SCENARIO = load_scenario(
    {
        "schema": 1,
        "id": "n1.format.hello",
        "steps": [{"do": "ask", "question": "Capital of France?", "lang": "en", "checks": ["R1"]}],
    },
    source="format.json",
)


def _state(tmp_path):
    state = SessionState.create(tmp_path / "session", leg="ubuntu-cpu", backend_argv=["x"])
    state.data["runs"].append({"index": 0, "profile": "default", "state": "ready", "url": "u"})
    state.data["models"]["m"] = {
        "row_id": 2,
        "link": str(tmp_path),
        "params_b": 0.6,
        "capabilities": [],
        "files": {},
    }
    state.save()
    return state


@pytest.mark.unit
def test_run_model_records_the_start_then_the_result(tmp_path):
    state = _state(tmp_path)
    info = ModelInfo(id="m", params_b=0.6)
    result = run_model(state, "m", [SCENARIO], session=_Session(), model=info)
    assert result["summary"]["nothing_ran"] is False
    (run,) = state.collect_runs()
    assert (run["profile"], run["model"], run["started"]) == ("default", "m", True)
    assert run["result"] == result


@pytest.mark.unit
def test_a_run_that_crashed_leaves_its_start_without_a_result(tmp_path):
    state = _state(tmp_path)
    info = ModelInfo(id="m", params_b=0.6)
    with pytest.raises(KeyboardInterrupt):
        run_model(state, "m", [SCENARIO], session=_Session(crash=True), model=info)
    (run,) = state.collect_runs()
    assert run["started"] is True
    assert run["result"] is None


class _SilentSession(_Session):
    def query(self, conversation, payload):
        from tests.quality.engine import SessionAborted

        raise SessionAborted("no line from the backend for 600 s")
        yield  # a generator, like the live session's stream


@pytest.mark.unit
def test_an_aborted_run_is_recorded_and_stops_every_later_run(tmp_path):
    state = _state(tmp_path)
    info = ModelInfo(id="m", params_b=0.6)
    result = run_model(state, "m", [SCENARIO], session=_SilentSession(), model=info)
    assert result["summary"]["aborted"]
    assert "no line" in SessionState.load(state.folder).data["aborted"]
    with pytest.raises(RuntimeError, match="aborted"):
        run_model(state, "m", [SCENARIO], session=_Session(), model=info)
