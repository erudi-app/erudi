"""The launcher's pieces on their own: what counts as an event on the
backend's stdout, the process listing on each OS, start times, the identity
check before any kill, and the orphan rule:

- a descendant the supervisor saw (pid and start time) that survives the stop;
- or a process started after the backend, reparented, whose command line
  names the data root at a path boundary;
- nothing else, ever: a user's `tail -f <root>/...`, its `grep`, an editor, a
  sibling root, an older process; and without a floor (the backend's start
  unknown, a snapshot failed, the asking command's lineage unknown) only the
  identified descendants, the sweep saying that orphans cannot be ruled out.
"""

import calendar
import datetime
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
    identify,
    kill_identified,
    names_root,
    parse_ps_listing,
    parse_windows_listing,
    reparented,
    start_epoch,
    sweep,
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


# ---- start times ------------------------------------------------------------

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@pytest.mark.unit
@pytest.mark.parametrize("day", range(14, 21))  # Monday 14 to Sunday 20 December 2026
def test_a_ps_start_time_reads_on_every_weekday(day):
    name = DAYS[datetime.date(2026, 12, day).weekday()]
    started = f"{name} Dec {day} 10:00:00 2026"
    assert start_epoch(started) == calendar.timegm((2026, 12, day, 10, 0, 0))


@pytest.mark.unit
def test_a_padded_ps_day_and_the_windows_form_read():
    assert start_epoch("Tue Dec  1 10:00:00 2026") == calendar.timegm((2026, 12, 1, 10, 0, 0))
    iso = start_epoch("2026-12-15T10:00:00.1234567Z")
    assert iso == pytest.approx(calendar.timegm((2026, 12, 15, 10, 0, 0)) + 0.123456)
    assert start_epoch("") is None
    assert start_epoch("Tuesday") is None


@pytest.mark.unit
@pytest.mark.skipif(os.name == "nt", reason="ps")
def test_ps_runs_in_utc_and_the_c_locale(monkeypatch):
    seen = {}

    def run(argv, **kwargs):
        seen.update(kwargs["env"])
        line = f"{os.getpid()} 1 Tue Dec 15 10:00:00 2026 pytest\n"
        return subprocess.CompletedProcess(argv, 0, stdout=line.encode(), stderr=b"")

    monkeypatch.setattr(launcher.subprocess, "run", run)
    launcher.list_processes()
    assert (seen["TZ"], seen["LC_ALL"]) == ("UTC", "C")


# ---- the orphan rule, on a machine described process by process -------------

BACKEND_START = "Sun Dec 13 10:00:00 2026"


def _at(hms):
    return f"Sun Dec 13 {hms} 2026"


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A described machine: `machine.procs` is what the listing shows,
    `machine.killed` the pids killed one by one (through `_kill`, faked on
    every OS); a group kill fails the test."""
    root = tmp_path / "root"

    class Machine:
        pass

    m = Machine()
    m.root = root
    shell = Proc(700, 1, _at("09:00:00"), "-zsh")
    m.tail = Proc(701, 700, _at("10:05:00"), f"tail -f {root}/logs/backend.log")
    m.grep = Proc(702, 700, _at("10:05:00"), "grep ERROR")
    m.vim = Proc(703, 700, _at("10:06:00"), f"vim {root}/x")
    m.sibling = Proc(704, 1, _at("10:07:00"), f"/pg/bin/postgres -D {root}2/data/postgres")
    m.postgres = Proc(705, 1, _at("10:00:01"), f"/pg/bin/postgres -D {root}/data/postgres")
    m.mlx = Proc(706, 1, _at("10:00:05"), "python -c from multiprocessing.spawn import x")
    m.older = Proc(707, 1, _at("09:59:00"), f"python {root}/old.py")
    m.same_second = Proc(708, 1, _at("10:00:00"), f"llama-server -m {root}/pinned/m.gguf")
    me = Proc(os.getpid(), 1, _at("08:00:00"), "pytest")
    m.procs = [me, shell, m.tail, m.grep, m.vim, m.sibling, m.postgres, m.mlx, m.older]
    m.procs.append(m.same_second)
    m.killed = []
    monkeypatch.setattr(launcher, "list_processes", lambda: list(m.procs))
    # The one kill entry point (`_kill`), on every OS: a fake of the POSIX
    # kill alone would let a Windows run reach the real handle kill.
    monkeypatch.setattr(launcher, "_kill", lambda proc: m.killed.append(proc.pid) or "killed")
    monkeypatch.setattr(
        launcher.os, "killpg", lambda *a: pytest.fail("a group was killed"), raising=False
    )
    # The MLX child as the supervisor saw it, under the backend (pid 600).
    m.watched = [Proc(706, 600, m.mlx.started, m.mlx.command)]
    return m


def _sweep(m, **changes):
    kwargs = {"watched": m.watched, "since": BACKEND_START, "protect": [], "settle": 0}
    kwargs.update(changes)
    return sweep(m.root, **kwargs)


@pytest.mark.unit
def test_the_sweep_ends_the_surviving_descendants_and_the_reparented_root_processes(machine):
    found = _sweep(machine)
    assert sorted(machine.killed) == [705, 706]
    assert {o["pid"]: o["why"] for o in found if o["pid"] in (705, 706)} == {
        705: "reparented, names the data root",
        706: "a descendant of the backend",
    }


@pytest.mark.unit
def test_a_user_tail_grep_or_editor_on_the_root_is_never_touched(machine):
    _sweep(machine)
    for proc in (machine.tail, machine.grep, machine.vim):
        assert proc.pid not in machine.killed


@pytest.mark.unit
def test_a_sibling_root_and_an_older_process_are_never_touched(machine):
    found = _sweep(machine)
    for proc in (machine.sibling, machine.older):
        assert proc.pid not in machine.killed
        assert proc.pid not in [o["pid"] for o in found]


@pytest.mark.unit
def test_a_process_of_the_backend_s_start_second_is_reported_not_killed(machine):
    found = _sweep(machine)
    assert 708 not in machine.killed
    (entry,) = [o for o in found if o["pid"] == 708]
    assert "cannot be told" in entry["why"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "changes, why",
    [
        ({"since": None}, "the backend's start time is unknown"),
        ({"protect": None}, "the lineage of the command that asked is unknown"),
        ({"uncertain": ["a snapshot failed: ps timed out"]}, "a snapshot failed"),
    ],
)
def test_without_a_floor_only_the_identified_descendants_are_ended(machine, changes, why):
    found = _sweep(machine, **changes)
    assert machine.killed == [706]
    (doubt,) = [o for o in found if o["pid"] is None]
    assert "cannot be ruled out" in doubt["command"] and why in doubt["command"]


@pytest.mark.unit
def test_no_listing_after_the_stop_kills_nothing_and_says_so(machine, monkeypatch):
    def broken():
        raise ProcessListingError("ps: not found")

    monkeypatch.setattr(launcher, "list_processes", broken)
    found = _sweep(machine)
    assert machine.killed == []
    assert found == [{"pid": None, "command": "no orphan can be ruled out: ps: not found"}]


@pytest.mark.unit
def test_the_requester_and_its_parents_are_never_orphans(machine):
    machine.procs.append(Proc(709, 1, _at("10:30:00"), f"bash -c 'stop --dir {machine.root}'"))
    _sweep(machine, protect=[709])
    assert 709 not in machine.killed


@pytest.mark.unit
@pytest.mark.parametrize(
    "command, names",
    [
        ("{root}/data/postgres", True),
        ("postgres -D {root}", True),
        ('postgres -D "{root}"', True),
        ("x --dir={root}/y", True),
        ("postgres -D {root}2/data", False),
        ("postgres -D /elsewhere{root}/data", False),
        ("postgres -D {root}-old", False),
    ],
)
def test_the_root_is_named_only_at_a_path_boundary(tmp_path, command, names):
    root = tmp_path / "root"
    assert names_root(command.format(root=root), root) is names


@pytest.mark.unit
def test_the_root_is_matched_without_case_where_the_file_system_ignores_it(tmp_path):
    root = tmp_path / "Root"
    assert names_root(f"x {str(root).upper()}/y", root, fold_case=True)
    assert not names_root(f"x {str(root).upper()}/y", root, fold_case=False)


@pytest.mark.unit
def test_reparented_means_a_new_parent_or_none():
    procs = [
        Proc(1, 0, _at("00:00:00"), "/sbin/launchd"),
        Proc(50, 1, _at("08:00:00"), "/lib/systemd/systemd --user"),
        Proc(60, 1, _at("08:00:00"), "-zsh"),
        Proc(70, 1, _at("11:00:00"), "reused pid"),
    ]
    assert reparented(Proc(10, 1, _at("10:00:00"), "x"), procs)
    assert reparented(Proc(11, 99, _at("10:00:00"), "x"), procs)  # parent gone
    assert reparented(Proc(12, 70, _at("10:00:00"), "x"), procs)  # parent younger: pid reused
    assert reparented(Proc(13, 50, _at("10:00:00"), "x"), procs)  # a subreaper
    assert not reparented(Proc(14, 60, _at("10:00:00"), "x"), procs)


@pytest.mark.unit
def test_an_unknown_lineage_is_none_never_a_guess(monkeypatch):
    def broken():
        raise ProcessListingError("ps: timed out")

    monkeypatch.setattr(launcher, "list_processes", broken)
    assert launcher.requester_lineage() is None


@pytest.mark.unit
def test_a_snapshot_records_its_failure(monkeypatch):
    def broken():
        raise ProcessListingError("ps: timed out")

    monkeypatch.setattr(launcher, "list_processes", broken)
    watch = launcher.Watch(1234)
    watch.take()
    assert watch.procs == [] and watch.failures == ["a snapshot failed: ps: timed out"]


@pytest.mark.unit
def test_a_snapshot_keeps_every_descendant_it_ever_saw(monkeypatch):
    me, backend = Proc(os.getpid(), 1, _at("08:00:00"), "pytest"), Proc(9, 1, _at("10:00:00"), "x")
    ten = Proc(10, 9, _at("10:00:01"), "b")
    first = [me, backend, ten, Proc(11, 10, _at("10:00:02"), "d")]
    second = [me, backend, ten, Proc(12, 10, _at("10:00:03"), "f")]
    listings = iter([first, second])
    monkeypatch.setattr(launcher, "list_processes", lambda: next(listings))
    watch = launcher.Watch(9)
    watch.take()
    watch.take()
    assert sorted(p.pid for p in watch.procs) == [10, 11, 12]
    assert watch.failures == []


# ---- a parent pid Windows never updates --------------------------------------
#
# Windows keeps a process's ParentProcessId when its parent dies, so an old
# process can name a pid a fresh process of ours was given since. A child
# never starts before its parent: such a process is not a descendant, and is
# never killed with the tree.


def _stale_machine():
    """The backend (600), its real child (601) and grandchild (602), and an
    older process (650, with its own child 651) whose recorded parent pid is
    the backend's by reuse, plus a 'child' whose start time cannot be read."""
    backend = Proc(600, 1, _at("10:00:00"), "python run.py")
    child = Proc(601, 600, _at("10:00:05"), "llama-server")
    grandchild = Proc(602, 601, _at("10:00:06"), "llama-server helper")
    stale = Proc(650, 600, _at("08:00:00"), "C:\\actions-runner\\bin\\Runner.Worker.exe")
    stale_child = Proc(651, 650, _at("08:00:01"), "conhost.exe")
    unreadable = Proc(652, 600, "", "unknown")
    me = Proc(os.getpid(), 1, _at("07:00:00"), "pytest")
    return [me, backend, child, grandchild, stale, stale_child, unreadable]


@pytest.mark.unit
def test_a_process_older_than_its_recorded_parent_is_not_a_descendant():
    procs = _stale_machine()
    assert sorted(p.pid for p in launcher.descendants(600, procs)) == [601, 602]


@pytest.mark.unit
def test_a_parent_missing_from_the_listing_has_no_descendants():
    assert launcher.descendants(999, _stale_machine()) == []


@pytest.mark.unit
def test_a_snapshot_records_no_process_older_than_the_backend(monkeypatch):
    monkeypatch.setattr(launcher, "list_processes", _stale_machine)
    watch = launcher.Watch(600, started=_at("10:00:00"))
    watch.take()
    assert sorted(p.pid for p in watch.procs) == [601, 602]


@pytest.mark.unit
def test_a_snapshot_of_a_pid_that_is_no_longer_the_backend_records_nothing(monkeypatch):
    """The backend exited and was reaped: its pid may name another process."""
    monkeypatch.setattr(launcher, "list_processes", _stale_machine)
    watch = launcher.Watch(600, started=_at("09:00:00"))
    watch.take()
    assert watch.procs == [] and watch.failures == []


@pytest.mark.unit
def test_a_snapshot_after_the_backend_exited_keeps_its_children_by_start_time(monkeypatch):
    """Windows: the backend is gone, its children still name its pid."""
    monkeypatch.setattr(
        launcher, "list_processes", lambda: [p for p in _stale_machine() if p.pid != 600]
    )
    watch = launcher.Watch(600, started=_at("10:00:00"))
    watch.take()
    assert sorted(p.pid for p in watch.procs) == [601, 602]


def _on_windows(monkeypatch, outcome="killed"):
    """The OS name faked to Windows; each kill through a handle recorded as
    (pid, start) and answered `outcome`; a kill by pid number fails the test."""
    killed = []

    def terminate(pid, started):
        killed.append(pid)
        return outcome(pid) if callable(outcome) else outcome

    monkeypatch.setattr(launcher, "_win_terminate", terminate, raising=False)
    monkeypatch.setattr(
        launcher, "_kill_pid", lambda pid: pytest.fail(f"pid {pid} was killed by its number")
    )
    monkeypatch.setattr(launcher.os, "name", "nt")
    return killed


@pytest.mark.unit
def test_an_identified_tree_kill_spares_an_older_process_and_says_so(monkeypatch, capsys):
    killed = _on_windows(monkeypatch)
    identity = {"pid": 600, "started": _at("10:00:00")}
    assert kill_identified(identity, procs=_stale_machine(), tree=True) is True
    # Leaves first, the root last: a root killed first takes its job object's
    # processes with it, and their freed pids could be anyone's by the next kill.
    assert killed == [602, 601, 600]
    err = capsys.readouterr().err
    assert "pid=650 ppid=600" in err and "Runner.Worker.exe" in err
    assert "pid=652 ppid=600" in err


@pytest.mark.unit
def test_the_sweep_never_kills_a_watched_process_older_than_the_backend(machine, capsys):
    """A snapshot taken before the start-time rule (or edited by hand) named
    an older process: it is refused, and the refusal is written down."""
    old = Proc(709, 600, _at("09:00:00"), "C:\\actions-runner\\Runner.Listener.exe")
    machine.procs.append(old)
    found = _sweep(machine, watched=[*machine.watched, old])
    assert 709 not in machine.killed and 706 in machine.killed
    (entry,) = [o for o in found if o["pid"] == 709]
    assert "older than the backend" in entry["why"]
    assert "pid=709 ppid=600" in capsys.readouterr().err


def _n1_windows_listing():
    """The N1 Windows leg of PR #869 (run 51201398903): what its supervisor's
    snapshots saw, trimmed. The `start` command that spawned the supervisor
    (its venv redirector 1396 is that command's child) had exited, and its
    pid, 2848, had gone to a llama-server since; Windows kept 2848 as the
    redirector's parent. The old rule followed it and recorded the
    supervisor (6396) and its console host (3704) as the backend's
    descendants; the sweep then killed that conhost as an orphan (GATE_RED)."""
    iso = "2026-12-22T23:{}Z".format
    return [
        Proc(768, 1396, iso("56:08.4385770"), "venv\\Scripts\\python.exe run.py"),
        Proc(6796, 768, iso("56:08.4425060"), "python.exe run.py --port 27182"),
        Proc(2848, 6796, iso("59:43.1980970"), "llama-server.exe -m qwen3.gguf"),
        Proc(3096, 2848, iso("59:43.2000130"), "\\??\\C:\\Windows\\system32\\conhost.exe 0x4"),
        Proc(1396, 2848, iso("56:08.0399480"), "venv\\Scripts\\python.exe -m session _supervise"),
        Proc(6396, 1396, iso("56:08.0429980"), "python.exe -m session _supervise"),
        Proc(3704, 6396, iso("56:08.0442560"), "\\??\\C:\\Windows\\system32\\conhost.exe 0x4"),
        Proc(5804, 6396, iso("59:47.0350240"), "powershell -NoProfile -EncodedCommand x"),
    ]


@pytest.mark.unit
def test_the_supervisor_s_own_console_host_is_never_a_backend_orphan(monkeypatch, tmp_path):
    procs = _n1_windows_listing()
    monkeypatch.setattr(launcher, "list_processes", lambda: list(procs))
    watch = launcher.Watch(768, started=procs[0].started)
    watch.take()
    assert sorted(p.pid for p in watch.procs) == [2848, 3096, 6796]
    # The backend stopped: its tree is gone; the supervisor sweeps from 6396.
    procs[:] = procs[4:]
    killed = _on_windows(monkeypatch)
    monkeypatch.setattr(launcher.os, "getpid", lambda: 6396)
    found = sweep(tmp_path / "root", watched=watch.procs, since=watch.started, protect=[], settle=0)
    assert killed == [] and found == []


class _HeldChild:
    """A Popen the session holds: its kill goes through the handle."""

    pid = 600

    def __init__(self):
        self.killed = False

    def kill(self):
        self.killed = True


def _no_taskkill_tree(argv, **kwargs):
    assert "/T" not in [a.upper() for a in argv], f"a tree kill by parent pid: {argv}"
    raise AssertionError(f"unexpected command: {argv}")


@pytest.mark.unit
def test_the_hard_kill_on_windows_follows_start_times_not_parent_pids(monkeypatch, capsys):
    """Fakes: the listing, the kill through a handle and the OS name. What
    runs on a Windows runner (OpenProcess, GetProcessTimes, TerminateProcess)
    is covered by the Windows-only tests below."""
    listings = []
    monkeypatch.setattr(launcher, "list_processes", lambda: listings.append(1) or _stale_machine())
    killed = _on_windows(monkeypatch)
    monkeypatch.setattr(launcher.subprocess, "run", _no_taskkill_tree)
    backend = launcher.BackendProcess(["x"], {}, Path("log"), Path("."))
    backend.proc = _HeldChild()
    backend.proc.kill = lambda: killed.append("backend, through its handle")
    backend.kill_tree()
    assert killed == [602, 601, "backend, through its handle"]
    assert listings == [1]  # the one listing `STOP_LISTINGS` counts for it
    assert "pid=650 ppid=600" in capsys.readouterr().err


@pytest.mark.unit
def test_a_pid_that_names_another_process_by_kill_time_is_left_alone(monkeypatch, capsys):
    """Between the listing and the kill a process may exit and its pid go to
    another: the handle's creation time differs, so nothing is killed."""
    monkeypatch.setattr(launcher, "list_processes", _stale_machine)
    _on_windows(monkeypatch, outcome=lambda pid: "other" if pid == 601 else "killed")
    backend = launcher.BackendProcess(["x"], {}, Path("log"), Path("."))
    backend.proc = _HeldChild()
    backend.kill_tree()
    err = capsys.readouterr().err
    assert "pid=601 ppid=600" in err and "another process" in err


@pytest.mark.unit
def test_the_backend_is_killed_even_when_a_descendant_s_kill_fails(monkeypatch):
    def failing(pid):
        raise OSError("kernel32 unavailable")

    monkeypatch.setattr(launcher, "list_processes", _stale_machine)
    _on_windows(monkeypatch, outcome=failing)
    backend = launcher.BackendProcess(["x"], {}, Path("log"), Path("."))
    backend.proc = _HeldChild()
    with pytest.raises(OSError):
        backend.kill_tree()
    assert backend.proc.killed  # the root, through its handle, whatever came before


@pytest.mark.unit
def test_an_identified_tree_kill_reaches_its_root_even_when_a_leaf_s_kill_fails(monkeypatch):
    def failing_leaf(pid):
        if pid == 602:
            raise OSError("kernel32 unavailable")
        return "killed"

    killed = _on_windows(monkeypatch, outcome=failing_leaf)
    identity = {"pid": 600, "started": _at("10:00:00")}
    with pytest.raises(OSError):
        kill_identified(identity, procs=_stale_machine(), tree=True)
    assert killed[-1] == 600


@pytest.mark.unit
@pytest.mark.parametrize("outcome", ["other", "denied", "gone"])
def test_a_refused_kill_is_never_reported_as_a_kill(monkeypatch, outcome):
    """The CLI writes 'killed by identity' from this answer."""
    _on_windows(monkeypatch, outcome=outcome)
    identity = {"pid": 600, "started": _at("10:00:00")}
    assert kill_identified(identity, procs=_stale_machine()) is False
    assert kill_identified(identity, procs=_stale_machine(), tree=True) is False


@pytest.mark.unit
def test_a_windows_creation_time_reads_as_the_listing_s_epoch():
    # 2026-12-13T10:00:00.5Z as a FILETIME: 100 ns ticks since 1601-01-01.
    ticks = (calendar.timegm((2026, 12, 13, 10, 0, 0)) + 11644473600) * 10**7 + 5 * 10**6
    assert launcher._filetime_epoch(ticks >> 32, ticks & 0xFFFFFFFF) == pytest.approx(
        start_epoch("2026-12-13T10:00:00.5000000Z")
    )


@pytest.mark.unit
def test_the_hard_kill_on_windows_without_a_listing_kills_the_backend_alone(monkeypatch, capsys):
    def broken():
        raise ProcessListingError("powershell: timed out")

    monkeypatch.setattr(launcher, "list_processes", broken)
    killed = _on_windows(monkeypatch)
    monkeypatch.setattr(launcher.subprocess, "run", _no_taskkill_tree)
    backend = launcher.BackendProcess(["x"], {}, Path("log"), Path("."))
    backend.proc = _HeldChild()
    backend.kill_tree()
    assert backend.proc.killed and killed == []
    assert "powershell: timed out" in capsys.readouterr().err


# ---- real processes -----------------------------------------------------------


def _sleeper(*argv, seconds=120):
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})", *argv])


def _tree_of(child):
    """The child as the listing shows it, with its own descendants: on Windows
    a venv's `python.exe` is a redirector that starts the base interpreter."""
    procs = launcher.list_processes()
    (seen,) = [p for p in procs if p.pid == child.pid]
    return [seen, *launcher.descendants(child.pid, procs)]


def _detached(*argv):
    """Start a process its parent leaves at once (reparented, like a
    postmaster pg_ctl started); return its listing entry."""
    marker = f"marker-{time.monotonic_ns()}"
    quoted = " ".join(f"'{a}'" for a in [*argv, marker])
    subprocess.run(["/bin/sh", "-c", f"{quoted} >/dev/null 2>&1 &"], check=True)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        found = [p for p in launcher.list_processes() if marker in p.command]
        if found:
            return found[0].pid
        time.sleep(0.1)
    raise AssertionError("the detached process never showed")


def _alive(pid):
    return any(p.pid == pid for p in launcher.list_processes())


def _floor():
    """A start time older than anything this test starts: this process's."""
    time.sleep(1.1)  # whole-second start times: the children start a second later
    return identify(os.getpid())["started"]


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="reparenting through a POSIX shell")
def test_a_reparented_process_naming_the_root_is_ended(tmp_path):
    root = tmp_path / "root"
    since = _floor()
    pid = _detached(sys.executable, "-c", "import time; time.sleep(120)", str(root / "x"))
    try:
        found = sweep(root, watched=[], since=since, protect=[], settle=0)
        assert [o["pid"] for o in found] == [pid]
        deadline = time.monotonic() + 10
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _alive(pid)
    finally:
        launcher._kill_pid(pid)


@pytest.mark.integration
def test_a_child_of_ours_naming_the_root_is_not_reparented_and_is_left_alone(tmp_path):
    root = tmp_path / "root"
    since = _floor()
    child = _sleeper(str(root / "x"))
    try:
        assert sweep(root, watched=[], since=since, protect=[], settle=0) == []
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()


@pytest.mark.integration
def test_a_surviving_descendant_is_ended_whatever_its_command_line(tmp_path):
    child = _sleeper()
    try:
        tree = _tree_of(child)
        found = sweep(tmp_path / "root", watched=tree, since=None, protect=[], settle=0)
        assert sorted(o["pid"] for o in found if o["pid"]) == sorted(p.pid for p in tree)
        child.wait(timeout=30)
        alive = {p.pid for p in launcher.list_processes()}
        assert [p for p in tree if p.pid in alive] == []
    finally:
        child.kill()
        child.wait()


@pytest.mark.integration
def test_a_descendant_that_exits_within_the_settle_time_is_not_an_orphan(tmp_path):
    child = _sleeper(seconds=1.5)
    try:
        tree = _tree_of(child)
        started = time.monotonic()
        found = sweep(tmp_path / "root", watched=tree, since=_at("10:00:00"), protect=[], settle=10)
        assert [o for o in found if o["pid"]] == []
        assert time.monotonic() - started >= 1.0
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
        # Its identified tree: on Windows the venv redirector's base interpreter too.
        assert kill_identified(identity, tree=True) is True
        child.wait(timeout=30)
    finally:
        child.kill()
        child.wait()


@pytest.mark.integration
@pytest.mark.skipif(os.name != "nt", reason="OpenProcess, GetProcessTimes, TerminateProcess")
def test_a_windows_kill_goes_through_a_handle_whose_creation_time_matches():
    import psutil

    child = _sleeper()
    tree = _tree_of(child)  # a venv's python.exe starts the base interpreter
    leaf = tree[-1]
    identity = {"pid": leaf.pid, "started": leaf.started}
    try:
        began = start_epoch(leaf.started)
        assert began == pytest.approx(psutil.Process(leaf.pid).create_time(), abs=0.01)
        assert launcher._win_terminate(leaf.pid, began + 5) == "other"
        time.sleep(0.5)
        assert launcher.is_running(identity), "a handle whose creation time differs was terminated"
        assert launcher._win_terminate(leaf.pid, began) == "killed"
        deadline = time.monotonic() + 10
        while launcher.is_running(identity) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not launcher.is_running(identity)
        assert launcher._win_terminate(leaf.pid, began) in ("gone", "other")
    finally:
        for proc in reversed(tree):
            launcher._kill(proc)
        child.kill()
        child.wait()


@pytest.mark.unit
def test_an_unknown_identity_is_never_killed():
    assert kill_identified(None) is False
    assert kill_identified({"pid": os.getpid(), "started": None}) is False


def _fake_postgres(tmp_path):
    bin_dir = tmp_path / "pginstall" / "bin"
    bin_dir.mkdir(parents=True)
    calls = tmp_path / "pg_ctl.calls"
    postgres = bin_dir / "postgres"
    postgres.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(120)\n", encoding="utf-8")
    pg_ctl = bin_dir / "pg_ctl"
    pg_ctl.write_text(f'#!/bin/sh\necho "$@" >> "{calls}"\n', encoding="utf-8")
    postgres.chmod(0o755)
    pg_ctl.chmod(0o755)
    return postgres, calls


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="a POSIX stand-in for postgres and pg_ctl")
@pytest.mark.parametrize("pid_file_matches", [True, False])
def test_pg_ctl_stops_only_the_postmaster_its_pid_file_names(tmp_path, pid_file_matches):
    root = tmp_path / "root"
    data = root / "data" / "postgres"
    data.mkdir(parents=True)
    postgres, calls = _fake_postgres(tmp_path)
    since = _floor()
    pid = _detached(str(postgres), "-D", str(data))
    named = pid if pid_file_matches else pid + 100000
    (data / "postmaster.pid").write_text(f"{named}\n{data}\n", encoding="utf-8")
    try:
        found = sweep(root, watched=[], since=since, protect=[], settle=0)
        assert [o["pid"] for o in found] == [pid]
        expected = ["stop", "-D", str(data), "-m", "immediate", "-w", "-t", "30"]
        called = calls.read_text(encoding="utf-8").split() if calls.exists() else []
        assert called == (expected if pid_file_matches else [])
        deadline = time.monotonic() + 10
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _alive(pid)  # the stand-in ignores pg_ctl: the kill ended it
    finally:
        launcher._kill_pid(pid)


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
        + launcher.STOP_LISTINGS * launcher.LISTING_TIMEOUT_S
    )
    assert launcher.STOP_LISTINGS >= 4


@pytest.mark.unit
def test_the_sweep_lists_the_processes_at_most_as_often_as_the_budget_counts(machine, monkeypatch):
    calls = []
    procs = machine.procs

    def counted():
        calls.append(1)
        return list(procs)

    monkeypatch.setattr(launcher, "list_processes", counted)
    _sweep(machine)  # no settle, no postmaster stopped: the sweep's own listings
    # One is the snapshot before the stop, one the forced stop's (Windows).
    assert len(calls) <= launcher.STOP_LISTINGS - 2


@pytest.mark.unit
@pytest.mark.parametrize("root", ["/", "/root", "/tmp"])
def test_a_session_root_at_the_top_of_the_disk_is_refused(root):
    with pytest.raises(ValueError):
        launcher.check_root(Path(root))


@pytest.mark.unit
def test_a_zombie_descendant_has_exited_and_is_not_an_orphan(machine):
    """An exited child its parent has not reaped yet shows as `<defunct>`."""
    machine.procs.remove(machine.mlx)
    machine.procs.append(Proc(706, 1, machine.mlx.started, "<defunct>"))
    assert 706 not in [o["pid"] for o in _sweep(machine)]
    assert 706 not in machine.killed
