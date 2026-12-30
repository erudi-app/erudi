from pathlib import Path


from erudi_eval.app_control import quit_command
from erudi_eval.layout import resolve_layout
from erudi_eval.platform_info import disk_allows_download

GB = 1024**3


def test_layouts_per_os(tmp_path):
    mac = resolve_layout(os_name="darwin", env={})
    assert mac.main_exe == Path("/Applications/Erudi.app/Contents/MacOS/Erudi")
    assert mac.capture_logs[0] == mac.backend_log_dir / "erudi-backend.log"
    assert mac.backend_lib.as_posix().endswith("Contents/Resources/backend/_internal")
    win = resolve_layout(
        os_name="windows",
        env={
            "LOCALAPPDATA": "C:/Users/u/AppData/Local",
            "APPDATA": "C:/Users/u/AppData/Roaming",
        },
    )
    assert win.main_exe == Path("C:/Users/u/AppData/Local/Programs/Erudi/Erudi.exe")
    assert win.data_root == Path("C:/Users/u/AppData/Local/erudi/backend/prod")
    assert win.capture_logs[0] == Path("C:/Users/u/AppData/Local/erudi/logs/erudi-backend.log")
    appimage = tmp_path / "Erudi-1.1.2-cuda.AppImage"
    appimage.write_text("")
    lin = resolve_layout(
        str(appimage), os_name="linux", env={"XDG_DATA_HOME": "/d", "XDG_STATE_HOME": "/s"}
    )
    assert (
        lin.main_exe == appimage
        and lin.data_root == Path("/d/erudi/backend/prod")
        and lin.backend_log_dir == Path("/s/erudi/logs")
        and lin.capture_logs[0] == Path("/s/erudi/logs/erudi-backend.log")
    )
    mount = tmp_path / ".mount_ErudiX"
    (mount / "resources").mkdir(parents=True)
    lin.learn_main_exe(str(mount / "erudi"))
    assert lin.resources_dir == mount / "resources" and str(mount) in lin.install_dirs


def test_only_windows_quits_through_a_command_and_it_is_pid_addressed():
    assert quit_command(resolve_layout(os_name="darwin"), 42) is None
    assert quit_command(resolve_layout(os_name="linux", env={}), 42) is None
    win = resolve_layout(os_name="windows", env={})
    assert quit_command(win, 42) == ["taskkill", "/PID", "42"]


def test_disk_gate():
    assert disk_allows_download(10 * GB, 3 * GB, 5)[0] is True
    ok, why = disk_allows_download(7 * GB, 3 * GB, 5)
    assert not ok and "headroom" in why
    assert (
        disk_allows_download(None, 1, 5)[0] is False
        and disk_allows_download(100 * GB, None, 5)[0] is False
    )


def test_attach_on_linux_without_install_is_refused(monkeypatch, capsys):
    """With no install dir to scope discovery, any process named erudi could be
    elected main and quit-signalled: attach must demand --app-path instead."""
    from erudi_eval import cli
    from erudi_eval import layout as layout_mod

    real = layout_mod.resolve_layout
    monkeypatch.setattr(
        layout_mod, "resolve_layout", lambda app_path=None: real(app_path, os_name="linux", env={})
    )
    assert cli.main(["run", "--attach"]) == 2
    assert "--app-path" in capsys.readouterr().err
