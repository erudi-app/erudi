"""The harness signals only the process it elected as Erudi's main: checked again right before every
signal, and for an explicit --main-pid before anything runs. Stubbed process info, no real process."""

import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from erudi_eval import app_control, phases
from erudi_eval.discovery import DiscoveryContext, ProcInfo
from erudi_eval.layout import resolve_layout
from erudi_eval.runner import Abort

MAC_EXE = "/Applications/Erudi.app/Contents/MacOS/Erudi"
T0 = 1000.0


def mac_layout():
    """The default macOS layout, its install folder named outright: the default one counts only
    when it exists on the machine running the tests, which no CI runner has."""
    layout = resolve_layout(os_name="darwin", env={})
    layout.extra_install_dirs = [Path("/Applications/Erudi.app")]
    return layout


def ctx(layout, **kw):
    return DiscoveryContext(install_dirs=layout.install_dirs, data_root="/d", api_port=27182, **kw)


def erudi_main(pid=10, created=T0):
    return ProcInfo(
        pid=pid, ppid=1, name="Erudi", exe=MAC_EXE, cmdline=(MAC_EXE,), create_time=created
    )


def foreign(pid=99, created=T0):
    return ProcInfo(
        pid=pid,
        ppid=1,
        name="Safari",
        exe="/Applications/Safari.app/Contents/MacOS/Safari",
        cmdline=("Safari",),
        create_time=created,
    )


class Sent:
    """What a quit did: the signals sent to the verified process, the commands run."""

    def __init__(self):
        self.signals, self.cmds = [], []


def lookup_of(sent, *procs):
    """pid -> a live process whose send_signal is recorded in `sent`."""
    table = {
        p.pid: app_control.LiveProcess(p, lambda sig, pid=p.pid: sent.signals.append((pid, sig)))
        for p in procs
    }
    return table.get


def quit_with(layout, pid, created, *procs):
    sent = Sent()
    app_control.graceful_quit(
        layout,
        pid,
        ctx(layout),
        created,
        lookup=lookup_of(sent, *procs),
        run_cmd=lambda cmd, **kw: sent.cmds.append(cmd),
    )
    return sent


def linux_layout():
    layout = resolve_layout(os_name="linux", env={})
    layout.extra_install_dirs = [Path("/opt/Erudi")]
    return layout


LINUX_MAIN = ProcInfo(10, 1, "erudi", "/opt/Erudi/erudi", ("/opt/Erudi/erudi",), T0)


def test_quit_refuses_a_foreign_process():
    with pytest.raises(app_control.QuitRefused, match="not this installation"):
        quit_with(linux_layout(), 99, T0, foreign())


def test_quit_refuses_a_reused_pid_and_a_vanished_pid():
    layout = mac_layout()
    with pytest.raises(app_control.QuitRefused, match="reused"):
        quit_with(layout, 10, T0, erudi_main(created=T0 + 500))
    with pytest.raises(app_control.QuitRefused, match="gone"):
        quit_with(layout, 10, T0)


def test_quit_refuses_when_a_start_time_is_unknown_or_unreadable():
    layout = mac_layout()
    with pytest.raises(app_control.QuitRefused, match="no recorded start time"):
        quit_with(layout, 10, None, erudi_main())
    with pytest.raises(app_control.QuitRefused, match="no recorded start time"):
        quit_with(layout, 10, 0.0, erudi_main(created=0.0))
    with pytest.raises(app_control.QuitRefused, match="start time is unreadable"):
        quit_with(layout, 10, T0, erudi_main(created=0.0))


def test_quit_on_posix_signals_the_verified_process_never_an_app_name():
    for layout, main in ((mac_layout(), erudi_main()), (linux_layout(), LINUX_MAIN)):
        sent = quit_with(layout, 10, T0, main)
        assert sent.signals == [(10, signal.SIGTERM)] and sent.cmds == []


def test_quit_on_windows_is_a_pid_addressed_non_forced_taskkill():
    layout = resolve_layout(os_name="windows", env={})
    main = ProcInfo(10, 1, "Erudi.exe", "C:/x/Erudi.exe", ("C:/x/Erudi.exe",), T0)
    layout.extra_install_dirs = [Path("C:/x")]
    sent = quit_with(layout, 10, T0, main)
    assert sent.cmds == [["taskkill", "/PID", "10"]] and sent.signals == []


class _Launched:
    def __init__(self, pid, running=True):
        self.pid, self.running = pid, running

    def poll(self):
        return None if self.running else 0


def test_the_app_the_harness_launched_is_its_own_identity_before_the_first_sample():
    sent = Sent()
    lookup = lookup_of(sent, erudi_main())
    assert app_control.launched_identity(_Launched(10), 10, lookup) == T0
    assert app_control.launched_identity(_Launched(10, running=False), 10, lookup) is None
    assert app_control.launched_identity(_Launched(11), 10, lookup) is None
    assert app_control.launched_identity(None, 10, lookup) is None


def _preflight_run(main_pid, attach, procs_running):
    layout = mac_layout()
    run = MagicMock()
    run.layout = layout
    run.cfg = SimpleNamespace(attach=attach, main_pid=main_pid, profile="clean", api_port=27182)
    run.state.exclude_pids = set()
    run.state.context.return_value = ctx(layout)
    run.api.health_ok.return_value = False
    run.dir = Path("/nonexistent")
    return run


@pytest.fixture
def stubbed_preflight(monkeypatch):
    def install(procs, running):
        monkeypatch.setattr(
            phases,
            "system_info",
            lambda layout: {
                "app": {"installed": True, "flavour": None},
                "gpus": [],
                "free_disk_bytes": 1,
            },
        )
        monkeypatch.setattr(phases, "conditions", lambda *a: {})
        monkeypatch.setattr(phases.machine, "static_info", lambda: {})
        monkeypatch.setattr(phases, "take_snapshot", lambda: (procs, {}))
        monkeypatch.setattr(phases.app_control, "running_erudi", lambda *a: running)
        monkeypatch.setattr(phases, "_check_workload", lambda *a: {})
        monkeypatch.setattr(phases, "write_json", lambda *a: None)

    return install


def test_preflight_refuses_when_erudi_already_runs_and_not_attaching(stubbed_preflight):
    stubbed_preflight([erudi_main()], {10: "main"})
    with pytest.raises(Abort, match="already running"):
        phases.phase_preflight(_preflight_run(None, False, {10: "main"}))


def test_preflight_refuses_an_explicit_main_pid_that_is_not_erudi(stubbed_preflight):
    stubbed_preflight([erudi_main(), foreign()], {})
    with pytest.raises(Abort, match="--main-pid 99"):
        phases.phase_preflight(_preflight_run(99, True, {}))
    with pytest.raises(Abort, match="--main-pid 12345"):
        phases.phase_preflight(_preflight_run(12345, True, {}))


def test_preflight_accepts_an_explicit_main_pid_that_is_the_erudi_main(stubbed_preflight):
    stubbed_preflight([erudi_main(), foreign()], {})
    run = _preflight_run(10, True, {})
    run.api.health_ok.return_value = True
    run.check_flavour.return_value = (True, "")
    assert phases.phase_preflight(run)["app"]["installed"] is True
