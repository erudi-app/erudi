"""The harness signals only the process it elected as Erudi's main: checked again right before every
signal, and for an explicit --main-pid before anything runs. Stubbed process info, no real process."""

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
    return resolve_layout(os_name="darwin", env={})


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


def lookup_of(*procs):
    table = {p.pid: p for p in procs}
    return table.get


def quit_with(layout, pid, created, lookup):
    kills = []
    cmds = []
    out = app_control.graceful_quit(
        layout,
        pid,
        ctx(layout),
        created,
        lookup=lookup,
        kill=lambda p, s: kills.append((p, s)),
        run_cmd=lambda cmd, **kw: cmds.append(cmd),
    )
    return out, kills, cmds


def test_quit_refuses_a_foreign_process():
    layout = resolve_layout(os_name="linux", env={})
    layout.extra_install_dirs = [Path("/opt/Erudi")]
    kills = []
    with pytest.raises(app_control.QuitRefused, match="not this installation"):
        app_control.graceful_quit(
            layout,
            99,
            ctx(layout),
            T0,
            lookup=lookup_of(foreign()),
            kill=lambda p, s: kills.append(p),
            run_cmd=lambda *a, **k: None,
        )
    assert kills == []


def test_quit_refuses_a_reused_pid_and_a_vanished_pid():
    layout = mac_layout()
    for lookup in (lookup_of(erudi_main(created=T0 + 500)), lookup_of()):
        with pytest.raises(app_control.QuitRefused):
            quit_with(layout, 10, T0, lookup)


def test_quit_proceeds_for_the_elected_main():
    layout = mac_layout()
    out, kills, cmds = quit_with(layout, 10, T0, lookup_of(erudi_main()))
    assert cmds == [["osascript", "-e", 'quit app "Erudi"']] and kills == []
    layout = resolve_layout(os_name="linux", env={})
    layout.extra_install_dirs = [Path("/opt/Erudi")]
    main = ProcInfo(10, 1, "erudi", "/opt/Erudi/erudi", ("/opt/Erudi/erudi",), T0)
    _, kills, _ = quit_with(layout, 10, T0, lookup_of(main))
    assert [p for p, _ in kills] == [10]


def test_quit_refuses_without_the_elected_create_time():
    with pytest.raises(app_control.QuitRefused):
        quit_with(mac_layout(), 10, None, lookup_of(erudi_main()))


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
