"""Files that are really only online, on Windows (#541): placeholders made
with the Cloud Files API, the one OneDrive uses, in a sync root of the test's
own under ``tmp_path``. No provider is connected, so anything that opens one
to read it fails: a copy that needed its content would be seen. (macOS lets
only a file provider make such a file: ``cow.online_only`` is then held by
``test_shell_folder_cow``.)"""

from __future__ import annotations

import ctypes
import os

import pytest

from src.shell import cow

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the Windows Cloud Files API")


def _api():
    from ctypes import wintypes as w

    class Registration(ctypes.Structure):
        _fields_ = [
            ("size", w.ULONG), ("name", w.LPCWSTR), ("version", w.LPCWSTR),
            ("root_id", w.LPCVOID), ("root_id_len", w.DWORD), ("file_id", w.LPCVOID),
            ("file_id_len", w.DWORD), ("provider", ctypes.c_byte * 16),
        ]  # fmt: skip

    class Policies(ctypes.Structure):
        _fields_ = [
            ("size", w.ULONG), ("hydration", w.USHORT), ("hydration_mod", w.USHORT),
            ("population", w.USHORT), ("population_mod", w.USHORT), ("in_sync", w.DWORD),
            ("hard_link", w.DWORD), ("management", w.DWORD),
        ]  # fmt: skip

    class Placeholder(ctypes.Structure):
        _fields_ = [
            ("name", w.LPCWSTR), ("created", ctypes.c_int64), ("accessed", ctypes.c_int64),
            ("written", ctypes.c_int64), ("changed", ctypes.c_int64), ("attributes", w.DWORD),
            ("length", ctypes.c_int64), ("file_id", w.LPCVOID), ("file_id_len", w.DWORD),
            ("flags", w.DWORD), ("result", ctypes.c_long), ("usn", ctypes.c_int64),
        ]  # fmt: skip

    return ctypes.WinDLL("cldapi"), Registration, Policies, Placeholder


@pytest.fixture
def cloud(tmp_path):
    """A folder with a local file and two online-only ones, one in a
    subfolder."""
    try:
        api, Registration, Policies, Placeholder = _api()
    except OSError:
        pytest.skip("no Cloud Files API here")
    root = tmp_path / "OneDrive"
    (root / "sub").mkdir(parents=True)
    (root / "local.txt").write_text("on this computer\n")
    registration = Registration(
        ctypes.sizeof(Registration),
        "Erudi test",
        "1",
        None,
        0,
        None,
        0,
        (ctypes.c_byte * 16)(*range(16)),
    )
    policies = Policies(ctypes.sizeof(Policies), 2, 0, 3, 0, 0, 0, 0)
    code = api.CfRegisterSyncRoot(
        ctypes.c_wchar_p(str(root)), ctypes.byref(registration), ctypes.byref(policies), 0
    )
    if code != 0:
        pytest.skip(f"no sync root here (0x{code & 0xFFFFFFFF:08x})")
    try:
        for folder, name in ((root, "online.docx"), (root / "sub", "deep.pdf")):
            identity = ctypes.create_string_buffer(b"id")
            made = Placeholder(
                name, 133_000_000_000_000_000, 133_000_000_000_000_000, 133_000_000_000_000_000,
                133_000_000_000_000_000, 0x80, 5_000_000,
                ctypes.cast(identity, ctypes.c_void_p), 2, 2, 0, 0,
            )  # fmt: skip
            code = api.CfCreatePlaceholders(
                ctypes.c_wchar_p(str(folder)), ctypes.byref(made), 1, 0, None
            )
            assert code == 0 and made.result == 0, (hex(code & 0xFFFFFFFF), made.result)
        yield root
    finally:
        api.CfUnregisterSyncRoot(ctypes.c_wchar_p(str(root)))


def test_a_onedrive_file_is_known_and_never_opened(cloud, tmp_path):
    found = cow.survey(cloud)
    assert found.online == {"online.docx", "sub/deep.pdf"}
    assert found["online.docx"].size == 5_000_000
    with pytest.raises(OSError):  # what opening it would have shown
        (cloud / "online.docx").read_bytes()


def test_a_folder_of_onedrive_is_worked_in_without_a_download(cloud, tmp_path):
    from tests import _shell_cow_oracle as oracle

    mirror = tmp_path / "mirror"
    mirror.mkdir()
    R0, M0 = cow.build_mirror(cloud, mirror, clone=False)
    assert (mirror / "local.txt").read_text() == "on this computer\n"
    with pytest.raises(OSError):
        (mirror / "online.docx").read_bytes()
    (mirror / "new").mkdir()
    os.rename(mirror / "online.docx", mirror / "new" / "moved.docx")
    (mirror / "local.txt.new").write_text("rewritten\n")
    os.replace(mirror / "local.txt.new", mirror / "local.txt")
    M1 = cow.scan(mirror, skip_reserved=False)
    plan = cow.diff(R0, M0, M1)
    assert plan.effects.moved == [("online.docx", "new/moved.docx")]
    assert plan.effects.modified == ["local.txt"]
    trash = oracle.LocalTrash(tmp_path / "trash")
    cow.apply(cloud, mirror, plan, R0, M1, trash)

    after = cow.survey(cloud)
    assert "new/moved.docx" in after.online  # moved, still only online
    assert (cloud / "local.txt").read_text() == "rewritten\n"
