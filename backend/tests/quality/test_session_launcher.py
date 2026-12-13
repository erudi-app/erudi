"""The launcher's pieces on their own: what counts as an event on the
backend's stdout, the process listing on each OS, the identity check before
any kill, and how the orphan sweep decides."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.quality.session import launcher
from tests.quality.session.launcher import (
    CUT_SHORT_MARKERS,
    Proc,
    ProcessListingError,
    _event,
    end_orphans,
    identify,
    kill_identified,
    parse_ps_listing,
    parse_windows_listing,
)

RUN_PY = Path(__file__).resolve().parents[2] / "run.py"

# What `Get-CimInstance Win32_Process` piped to ConvertTo-Json prints (the
# session's script): an array, a CommandLine that is null for system processes.
WINDOWS_LISTING = (
    '[{"pid":0,"ppid":0,"cmd":"","started":""},'
    '{"pid":4,"ppid":0,"cmd":"","started":""},'
    '{"pid":5120,"ppid":812,"cmd":"\\"C:\\\\pg\\\\bin\\\\postgres.exe\\" -D '
    '\\"C:\\\\Users\\\\runner\\\\s\\\\root\\\\data\\\\postgres\\"",'
    '"started":"2026-12-13T00:03:25.1230000Z"},'
    '{"pid":6000,"ppid":5120,"cmd":null,"started":"2026-12-13T00:03:26.0000000Z"}]'
)
PS_LISTING = (
    "    1     0 Sat Dec 13 00:00:01 2026 /sbin/launchd\n"
    "  123     1 Sat Dec 13 00:03:25 2026 /usr/bin/python3 run.py --port 27182\n"
    "  124   123 Sat Dec 13 00:03:26 2026\n"
    "garbage line\n"
)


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
def test_the_windows_listing_is_parsed():
    procs = parse_windows_listing(WINDOWS_LISTING)
    by_pid = {proc.pid: proc for proc in procs}
    assert set(by_pid) == {0, 4, 5120, 6000}
    assert by_pid[5120].ppid == 812
    assert by_pid[5120].started == "2026-12-13T00:03:25.1230000Z"
    assert by_pid[5120].command.startswith('"C:\\pg\\bin\\postgres.exe" -D')
    assert by_pid[6000].command == ""


@pytest.mark.unit
def test_a_windows_listing_of_one_process_is_an_object_not_a_list():
    (proc,) = parse_windows_listing('{"pid":7,"ppid":1,"cmd":"x","started":"t"}')
    assert (proc.pid, proc.command) == (7, "x")


@pytest.mark.unit
@pytest.mark.parametrize("text", ["", "[]", "not json", "7\t1\tcmd", '[{"pid":"x"}]'])
def test_a_windows_listing_without_a_process_is_an_error(text):
    with pytest.raises(ProcessListingError):
        parse_windows_listing(text)


@pytest.mark.unit
def test_the_ps_listing_is_parsed_with_start_times():
    procs = parse_ps_listing(PS_LISTING)
    assert [(p.pid, p.ppid) for p in procs] == [(1, 0), (123, 1), (124, 123)]
    assert procs[1].started == "Sat Dec 13 00:03:25 2026"
    assert procs[1].command == "/usr/bin/python3 run.py --port 27182"
    assert procs[2].command == ""


@pytest.mark.unit
@pytest.mark.parametrize("text", ["", "garbage\n"])
def test_a_ps_listing_without_a_process_is_an_error(text):
    with pytest.raises(ProcessListingError):
        parse_ps_listing(text)


@pytest.mark.integration
def test_the_listing_always_finds_this_process():
    """On every OS: a listing that parses to nothing, or misses the process
    asking, is an error, never an empty machine."""
    (me,) = [proc for proc in launcher.list_processes() if proc.pid == os.getpid()]
    assert me.started


@pytest.mark.unit
def test_a_listing_that_misses_this_process_is_an_error(monkeypatch):
    other = subprocess.CompletedProcess([], 0, stdout=b"", stderr=b"")
    other.stdout = WINDOWS_LISTING.encode() if os.name == "nt" else PS_LISTING.encode()
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: other)
    monkeypatch.setattr(launcher.os, "getpid", lambda: 99999)
    with pytest.raises(ProcessListingError):
        launcher.list_processes()


@pytest.mark.unit
def test_no_process_listing_is_never_a_clean_sweep(monkeypatch, tmp_path):
    def broken():
        raise ProcessListingError("ps: not found")

    monkeypatch.setattr(launcher, "list_processes", broken)
    orphans = end_orphans(tmp_path)
    assert orphans == [{"pid": None, "command": "no orphan can be ruled out: ps: not found"}]


def _sleeper(*argv, seconds=120):
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})", *argv])


@pytest.mark.integration
def test_a_child_that_exits_within_the_settle_time_is_not_an_orphan(tmp_path):
    root = tmp_path / "root"
    child = _sleeper(str(root / "marker"), seconds=1.5)
    try:
        started = time.monotonic()
        assert end_orphans(root, settle=10) == []
        assert time.monotonic() - started >= 1.0
    finally:
        child.kill()
        child.wait()


@pytest.mark.integration
def test_a_process_naming_the_root_is_an_orphan_and_is_ended(tmp_path):
    root = tmp_path / "root"
    child = _sleeper(str(root / "marker"))
    try:
        orphans = end_orphans(root, settle=0)
        assert [o["pid"] for o in orphans] == [child.pid]
        child.wait(timeout=30)
    finally:
        child.kill()
        child.wait()


@pytest.mark.integration
def test_a_descendant_that_does_not_name_the_root_is_left_alone(tmp_path):
    """A console host, or anything else whose command line does not name the
    data root, is never killed by the sweep."""
    child = _sleeper()
    try:
        assert any(p.pid == child.pid for p in launcher.list_processes())
        assert end_orphans(tmp_path / "root", settle=0) == []
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()


@pytest.mark.integration
def test_a_pid_is_killed_only_when_its_start_time_matches():
    child = _sleeper()
    try:
        identity = identify(child.pid)
        assert identity is not None and identity["pid"] == child.pid
        assert kill_identified({**identity, "started": "Mon Jan  1 00:00:00 2001"}) is False
        time.sleep(0.5)
        assert child.poll() is None, "a pid whose start time differs was killed"
        assert kill_identified(identity) is True
        child.wait(timeout=30)
    finally:
        child.kill()
        child.wait()


@pytest.mark.unit
def test_an_unknown_identity_is_never_killed():
    assert kill_identified(None) is False
    assert kill_identified({"pid": os.getpid(), "started": None}) is False


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="a POSIX stand-in for postgres and pg_ctl")
def test_a_leftover_postmaster_is_stopped_with_pg_ctl_before_any_kill(tmp_path):
    root = tmp_path / "root"
    bin_dir = tmp_path / "pginstall" / "bin"
    bin_dir.mkdir(parents=True)
    calls = tmp_path / "pg_ctl.calls"
    postgres = bin_dir / "postgres"
    postgres.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(120)\n", encoding="utf-8")
    pg_ctl = bin_dir / "pg_ctl"
    pg_ctl.write_text(f'#!/bin/sh\necho "$@" >> "{calls}"\n', encoding="utf-8")
    postgres.chmod(0o755)
    pg_ctl.chmod(0o755)
    data = root / "data" / "postgres"
    child = subprocess.Popen([str(postgres), "-D", str(data)])
    try:
        deadline = time.monotonic() + 10
        while not any(str(data) in p.command for p in launcher.list_processes()):
            assert time.monotonic() < deadline
            time.sleep(0.1)
        orphans = end_orphans(root, settle=0)
        assert [o["pid"] for o in orphans] == [child.pid]
        assert calls.read_text(encoding="utf-8").split() == [
            "stop",
            "-D",
            str(data),
            "-m",
            "immediate",
            "-w",
            "-t",
            "30",
        ]
        child.wait(timeout=30)  # the stand-in ignores pg_ctl: the kill ended it
    finally:
        child.kill()
        child.wait()


@pytest.mark.unit
def test_the_cut_short_markers_are_what_run_py_logs():
    source = RUN_PY.read_text(encoding="utf-8")
    flat = re.sub(r'"\s*\n\s*f?"', "", source)  # join the implicitly concatenated literals
    for marker in CUT_SHORT_MARKERS:
        assert marker in flat, marker


@pytest.mark.unit
def test_the_stop_budget_covers_every_wait_of_a_stop():
    budget = launcher.stop_budget(65)
    assert budget >= (
        65
        + launcher.KILL_WAIT_S
        + launcher.READER_JOIN_S
        + launcher.ORPHAN_SETTLE_S
        + launcher.PG_STOP_TIMEOUT_S
        + 4 * launcher.LISTING_TIMEOUT_S
    )


def _listing(*procs):
    """A machine of these processes, plus this one (a listing always has it)."""
    me = Proc(os.getpid(), 1, "Sat Dec 13 10:00:00 2026", "pytest")
    return lambda: [me, *procs]


@pytest.mark.unit
def test_a_process_started_before_the_backend_is_never_its_orphan(monkeypatch, tmp_path):
    root = tmp_path / "root"
    older = Proc(501, 1, "Sat Dec 13 09:59:00 2026", f"zsh -c 'tail {root}/logs/x'")
    newer = Proc(502, 1, "Sat Dec 13 10:00:30 2026", f"llama-server -m {root}/pinned/m.gguf")
    monkeypatch.setattr(launcher, "list_processes", _listing(older, newer))
    killed = []
    monkeypatch.setattr(launcher, "kill_identified", lambda identity: killed.append(identity))
    orphans = end_orphans(root, settle=0, since="Sat Dec 13 10:00:00 2026")
    assert [o["pid"] for o in orphans] == [502]
    assert [k["pid"] for k in killed] == [502]


@pytest.mark.unit
def test_the_requester_and_its_parents_are_never_orphans(monkeypatch, tmp_path):
    """The shell that ran `stop` may name the root in its command line: it
    asked for the stop, it is not the backend's."""
    root = tmp_path / "root"
    shell = Proc(601, 1, "Sat Dec 13 10:00:30 2026", f"bash -c 'stop --dir {root}'")
    monkeypatch.setattr(launcher, "list_processes", _listing(shell))
    monkeypatch.setattr(launcher, "kill_identified", lambda identity: pytest.fail("killed"))
    assert end_orphans(root, settle=0, protect=[601]) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "later, earlier",
    [
        ("Sat Dec 13 10:00:00 2026", "Sat Dec 13 09:59:59 2026"),
        ("2026-12-13T10:00:00.1234567Z", "2026-12-13T09:59:59.0000000Z"),
    ],
)
def test_start_times_compare_on_both_formats(later, earlier):
    assert launcher.start_epoch(later) > launcher.start_epoch(earlier)
    assert launcher.start_epoch("") is None
