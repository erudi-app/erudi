"""The Windows Recycle Bin that keeps nothing (``src.utils.trash.keeps``): the
real one, on throwaway files, its settings put back."""

from __future__ import annotations

import os

import pytest

from src.utils import trash


@pytest.mark.skipif(os.name == "nt", reason="elsewhere the Trash refuses with an error")
def test_elsewhere_the_trash_keeps_everything(tmp_path):
    trash.set_trash_override(None)
    assert trash.keeps(tmp_path, 1 << 60)


@pytest.mark.skipif(os.name != "nt", reason="the Windows Recycle Bin")
def test_a_recycle_bin_turned_off_or_too_small_is_known(tmp_path):
    import ctypes
    import winreg

    trash.set_trash_override(None)
    assert trash.keeps(tmp_path, 1000)
    assert not trash.keeps(tmp_path, 1 << 50)
    kernel32 = ctypes.WinDLL("kernel32")
    mount, volume = ctypes.create_unicode_buffer(1024), ctypes.create_unicode_buffer(64)
    kernel32.GetVolumePathNameW(str(tmp_path), mount, 1024)
    kernel32.GetVolumeNameForVolumeMountPointW(mount.value, volume, 64)
    guid = volume.value[volume.value.index("{") : volume.value.index("}") + 1]
    key = winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER,
        rf"{trash._EXPLORER}\Volume\{guid}",
        access=winreg.KEY_ALL_ACCESS,
    )
    try:
        before = winreg.QueryValueEx(key, "NukeOnDelete")[0]
    except OSError:
        before = None
    winreg.SetValueEx(key, "NukeOnDelete", 0, winreg.REG_DWORD, 1)
    try:
        assert not trash.keeps(tmp_path, 1)
    finally:
        if before is None:
            winreg.DeleteValue(key, "NukeOnDelete")
        else:
            winreg.SetValueEx(key, "NukeOnDelete", 0, winreg.REG_DWORD, before)
        key.Close()
    assert trash.keeps(tmp_path, 1000)
