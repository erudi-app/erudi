"""The launcher's pieces on their own: what counts as an event on the
backend's stdout, and how the orphan sweep decides."""

import subprocess
import sys
import time

import pytest

from tests.quality.session import launcher
from tests.quality.session.launcher import Proc, ProcessListingError, _event, end_orphans


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw, event",
    [
        (b'{"event": "ready", "port": 27183, "ts": "x"}\n', "ready"),
        (b'  {"event": "startup_error", "code": "PORT_TIMEOUT"}\r\n', "startup_error"),
        (b"INFO:     Started server process [1]\n", None),
        (b"{not json\n", None),
        (b'{"t": "answer"}\n', None),
        (b'{"event": 3}\n', None),
        (b"\xff\xfe garbage\n", None),
    ],
)
def test_only_the_launcher_events_are_read(raw, event):
    parsed = _event(raw)
    assert (parsed or {}).get("event") == event


@pytest.mark.unit
def test_no_process_listing_is_never_a_clean_sweep(monkeypatch, tmp_path):
    def broken():
        raise ProcessListingError("ps: not found")

    monkeypatch.setattr(launcher, "list_processes", broken)
    orphans = end_orphans(tmp_path, [])
    assert orphans == [{"pid": None, "command": "no orphan can be ruled out: ps: not found"}]


@pytest.mark.integration
def test_a_child_that_exits_within_the_settle_time_is_not_an_orphan(tmp_path):
    root = tmp_path / "root"
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(1.5)", str(root / "marker")]
    )
    try:
        started = time.monotonic()
        assert end_orphans(root, [], settle=10) == []
        assert time.monotonic() - started >= 1.0
    finally:
        child.kill()
        child.wait()


@pytest.mark.integration
def test_a_watched_descendant_still_alive_is_an_orphan(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        (seen,) = [p for p in launcher.list_processes() if p.pid == child.pid]
        orphans = end_orphans(tmp_path / "elsewhere", [Proc(seen.pid, 1, seen.command)], settle=0)
        assert [o["pid"] for o in orphans] == [child.pid]
        child.wait(timeout=30)  # ended by the sweep
    finally:
        child.kill()
        child.wait()
