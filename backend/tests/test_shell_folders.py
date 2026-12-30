"""The folder a conversation works in (``src.shell.folders``, #541): which
ones are refused, whatever the spelling, and what "there" means. Every folder
is under ``tmp_path``; the system's own are only named, never opened."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from src.launcher import runtime_paths as rp
from src.shell import folders

pytestmark = pytest.mark.unit


@pytest.fixture
def places(tmp_path, monkeypatch):
    """A user's home that holds Erudi's folders, as an installed app has."""
    home = folders.canonical(tmp_path) / "user"
    data = home / "Library" / "App" / "erudi" / "data"
    logs = home / "Library" / "Logs" / "erudi"
    agent = home / ".erudi"
    electron = home / "Config" / "erudi"
    documents = home / "Documents" / "Rapport-Q4"
    for folder in (data, logs, agent / "conversations", electron / "Storage", documents):
        folder.mkdir(parents=True)
    monkeypatch.setattr(
        rp,
        "_RUNTIME_PATHS",
        rp.RuntimePaths(
            "prod", tmp_path, data_dir=data, log_dir=logs, home_dir=agent, electron_dirs=(electron,)
        ),
    )
    monkeypatch.setattr(folders, "_user_home", lambda: home)
    return home


def _reason(path) -> str:
    with pytest.raises(folders.FolderRefused) as refused:
        folders.check_folder(str(path))
    return refused.value.reason


def test_a_folder_of_the_users_is_accepted_at_its_one_path(places):
    chosen = folders.check_folder(str(places / "Documents" / ".." / "Documents" / "Rapport-Q4"))
    assert chosen.path == places / "Documents" / "Rapport-Q4"
    assert os.path.ismount(chosen.volume)


def test_the_whole_home_folder_is_accepted_and_erudis_parts_are_named(places):
    assert folders.check_folder(str(places)).path == places
    assert folders.erudi_parts(places).own == {
        ".erudi",
        "Library/App/erudi/data",
        "Library/Logs/erudi",
        "Config/erudi",
    }
    assert not folders.erudi_parts(places / "Documents")


@pytest.mark.parametrize(
    "inside",
    [
        ".erudi",
        ".erudi/conversations",
        "Library/App/erudi/data",
        "Library/Logs/erudi",
        "Config/erudi",
        "Config/erudi/Storage",
    ],
)
def test_erudis_own_folders_are_refused_with_what_they_hold(places, inside):
    assert _reason(places / inside) == folders.REFUSED_ERUDI


@pytest.mark.parametrize("above", ["Library", "Library/App", "Library/App/erudi", "Config"])
def test_a_folder_that_holds_erudis_data_is_refused(places, above):
    assert _reason(places / above) == folders.REFUSED_HOLDS_ERUDI


def test_an_unknown_home_opens_nothing_and_fails_nothing(places, monkeypatch):
    def unknown(_cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.undo()
    data = places / "Library" / "App" / "erudi" / "data"
    paths = rp.RuntimePaths("prod", places, data_dir=data, log_dir=places / "Library" / "Logs")
    monkeypatch.setattr(rp, "_RUNTIME_PATHS", paths)
    monkeypatch.setattr(Path, "home", classmethod(unknown))
    folders.remember_erudi_folders()
    assert _reason(places) == folders.REFUSED_HOLDS_ERUDI  # no home to allow whole
    assert _reason(data) == folders.REFUSED_ERUDI
    assert _reason(SYSTEM[0]) == folders.REFUSED_SYSTEM
    shown = folders.display(places / "Documents")
    assert shown == {"name": "Documents", "parent": str(places)}


def test_the_folder_above_the_home_is_refused(places):
    assert _reason(places.parent) == folders.REFUSED_HOLDS_ERUDI


def test_a_link_to_a_refused_folder_is_refused(places):
    link = places / "Documents" / "innocent"
    try:
        os.symlink(places / ".erudi", link, target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic link here")
    assert _reason(link) == folders.REFUSED_ERUDI


def test_a_link_to_a_folder_is_kept_as_what_it_leads_to(places):
    link = places / "shortcut"
    try:
        os.symlink(places / "Documents", link, target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic link here")
    assert folders.check_folder(str(link)).path == places / "Documents"


def _ignores_case(folder: Path) -> bool:
    return (folder / "DOCUMENTS").exists()


def test_another_case_or_unicode_form_is_the_same_folder(places):
    if not _ignores_case(places):
        pytest.skip("a volume that tells case apart")
    assert _reason(places / ".ERUDI") == folders.REFUSED_ERUDI
    assert _reason(places / "LIBRARY") == folders.REFUSED_HOLDS_ERUDI
    chosen = folders.check_folder(str(places / "documents" / "RAPPORT-q4"))
    assert str(chosen.path) == str(places / "Documents" / "Rapport-Q4")
    accents = places / unicodedata.normalize("NFC", "Études")
    accents.mkdir()
    other = places / unicodedata.normalize("NFD", "Études")
    if other.exists():
        one = folders.check_folder(str(accents)).path
        assert str(folders.check_folder(str(other)).path) == str(one)


@pytest.mark.parametrize("raw", ["", "  ", "Documents", "~/Documents", "a\0b", None, 7])
def test_what_is_no_absolute_path_is_refused(places, raw):
    with pytest.raises(folders.FolderRefused) as refused:
        folders.check_folder(raw)
    assert refused.value.reason == folders.REFUSED_INVALID


def test_a_missing_path_and_a_file_say_so(places):
    assert _reason(places / "gone") == folders.REFUSED_NOT_FOUND
    (places / "a.txt").write_text("x")
    assert _reason(places / "a.txt") == folders.REFUSED_NOT_A_FOLDER


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="modes")
def test_a_folder_that_cannot_be_read_says_so(places):
    locked = places / "locked"
    locked.mkdir(mode=0o000)
    try:
        assert _reason(locked) == folders.REFUSED_UNREADABLE
    finally:
        locked.chmod(0o700)


SYSTEM = {
    "darwin": ["/System", "/Library/Fonts", "/usr/bin", "/etc", "/private/var/log", "/Volumes",
               "/Users", "/Applications", "/tmp"],
    "linux": ["/usr", "/etc", "/var/log", "/home", "/proc", "/tmp", "/dev"],
    "win32": [r"C:\Windows", r"C:\Windows\System32", r"C:\Program Files", r"C:\ProgramData",
              r"C:\Users", "c:/windows"],
}[sys.platform]  # fmt: skip


@pytest.mark.parametrize("path", SYSTEM)
def test_the_systems_folders_are_refused(places, path):
    assert _reason(path) == folders.REFUSED_SYSTEM


def test_the_root_of_the_disk_is_refused(places):
    assert _reason("C:\\" if os.name == "nt" else "/") == folders.REFUSED_ROOT


@pytest.mark.skipif(os.name != "nt", reason="Windows names")
def test_a_windows_folder_has_no_other_spelling(places):
    drive = str(places)[:2]
    assert _reason(f"\\\\localhost\\{drive[0]}$" + str(places / ".erudi")[2:]) in (
        folders.REFUSED_ERUDI,
        folders.REFUSED_NOT_FOUND,  # no administrative share here
    )
    assert _reason("\\\\?\\" + str(places / ".erudi")) == folders.REFUSED_ERUDI
    junction = places / "Documents" / "j"
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(places / ".erudi")],
        check=True,
        capture_output=True,
    )
    assert _reason(junction) == folders.REFUSED_ERUDI


# ------------------------------------------------- there, or not


def test_a_folder_moved_away_is_missing_and_found_again(places):
    folder = places / "Documents" / "Rapport-Q4"
    chosen = folders.check_folder(str(folder))
    assert folders.reachable(chosen.path, chosen.volume)
    folder.rename(places / "elsewhere")
    assert not folders.reachable(chosen.path, chosen.volume)
    assert not folder.exists()  # never made again
    (places / "elsewhere").rename(folder)
    assert folders.reachable(chosen.path, chosen.volume)


def test_another_folder_at_the_same_path_is_the_users_folder(places):
    folder = places / "Documents" / "Rapport-Q4"
    chosen = folders.check_folder(str(folder))
    folder.rename(places / "old")
    folder.mkdir()
    assert folders.reachable(chosen.path, chosen.volume)


def test_a_link_in_place_of_the_folder_or_above_it_is_not_the_folder(places):
    folder = places / "Documents" / "Rapport-Q4"
    chosen = folders.check_folder(str(folder))
    folder.rename(places / "old")
    try:
        os.symlink(places / "old", folder, target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic link here")
    assert not folders.reachable(chosen.path, chosen.volume)
    folder.unlink()
    (places / "old").rename(folder)
    (places / "Documents").rename(places / "moved")
    os.symlink(places / "moved", places / "Documents", target_is_directory=True)
    assert not folders.reachable(chosen.path, chosen.volume)


def test_the_empty_mount_point_of_a_disk_taken_away_is_not_the_folder(places):
    folder = places / "Documents"
    assert not folders.reachable(folder, str(places / "Documents"))


def test_a_folder_that_does_not_answer_counts_as_missing(places, monkeypatch):
    import threading

    stuck = threading.Event()
    monkeypatch.setattr(folders, "folder_state", lambda *a: stuck.wait(5) or "ok")
    assert not folders.reachable(places, None, timeout=0.1)
    stuck.set()


def test_a_folder_that_does_not_answer_is_asked_once_at_a_time(places, monkeypatch):
    """The interface asks every few seconds: the stuck threads do not pile up."""
    import threading

    answer, asked = threading.Event(), []

    def state(*a):
        asked.append(a)
        answer.wait(5)
        return folders.STATE_OK

    monkeypatch.setattr(folders, "folder_state", state)
    for _ in range(5):
        assert not folders.reachable(places, None, timeout=0.02)
    assert len(asked) == 1
    assert folders.missing_among([(places, None), (places / "Documents", None)], 0.02) == [0, 1]
    assert len(asked) == 2
    answer.set()
    assert folders.reachable(places, None)


def test_erudis_parts_are_found_asking_the_folder_once(places, monkeypatch):
    stat, asked = os.stat, []

    def counted(path, *a, **k):
        if str(path) == str(places):
            asked.append(path)
        return stat(path, *a, **k)

    monkeypatch.setattr(os, "stat", counted)
    assert len(folders.erudi_parts(places).own) == 4
    assert len(asked) <= 1


def test_a_folder_looked_at_says_what_is_erudis_in_it(places):
    volume = folders.mount_point(places)
    assert folders.look(places, volume) == folders.erudi_parts(places)
    assert folders.look(places / "Documents", volume) == folders.ErudiParts()
    assert folders.look(places / "gone", volume) is None


def test_erudis_parts_have_the_name_the_disk_stores(places):
    """macOS keeps ``Library/Logs/Erudi`` where the backend writes
    ``Library/Logs/erudi``: a name nobody uses would hide nothing."""
    if not _ignores_case(places):
        pytest.skip("a volume that tells case apart")
    logs = places / "Library" / "Logs"
    (logs / "erudi").rename(logs / "ERUDI")
    assert "Library/Logs/ERUDI" in folders.erudi_parts(places).own


def test_a_link_to_erudis_folder_is_erudis_too(places):
    """The agent's home may be a link: removing it would lose the home."""
    (places / ".erudi").rename(places / "Documents" / "agent")
    try:
        os.symlink(places / "Documents" / "agent", places / ".erudi", target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic link here")
    parts = folders.erudi_parts(places)
    assert "Documents/agent" in parts.own and parts.links == {".erudi"}


def test_the_name_and_the_place_shown(places):
    sep = os.sep
    assert folders.display(places / "Documents" / "Rapport-Q4") == {
        "name": "Rapport-Q4",
        "parent": f"~{sep}Documents",
    }
    assert folders.display(places / "Documents") == {"name": "Documents", "parent": "~"}
    assert folders.display(places)["name"] == "user"


def test_the_interface_has_a_sentence_for_every_refusal():
    root = Path(__file__).resolve().parents[2] / "frontend" / "src" / "locales"
    for language in ("en", "fr", "es", "zh"):
        chat = json.loads((root / language / "chat.json").read_text(encoding="utf-8"))
        assert set(chat["folder"]["refused"]) == set(folders.REFUSALS), language


# ------------------------------------------------- one command at a time


async def test_two_commands_in_one_folder_take_their_turn(places):
    order = []

    async def work(name, folder):
        async with folders.FolderTurn(folder):
            order.append(f"{name} in")
            await asyncio.sleep(0.02)
            order.append(f"{name} out")

    docs = places / "Documents"
    await asyncio.gather(work("a", docs), work("b", docs / "Rapport-Q4"), work("c", places))
    assert [o.split()[1] for o in order] == ["in", "out"] * 3

    order.clear()
    await asyncio.gather(work("a", places / "x"), work("b", places / "xy"))
    assert order[:2] == ["a in", "b in"]  # neither holds the other


async def test_a_cancelled_wait_takes_no_turn(places):
    async with folders.FolderTurn(places):
        waiting = asyncio.ensure_future(folders.FolderTurn(places).__aenter__())
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    async with asyncio.timeout(1):
        async with folders.FolderTurn(places):
            pass
