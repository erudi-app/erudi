"""The copy-on-write (``src.shell.cow``) on a real folder of the user's (#541):
what a folder the user chose holds that a work folder of Erudi's never does.

* files the user saves while a command runs;
* parts Erudi must never touch (its own folders, inside a chosen home folder);
* files that are only online (iCloud Drive, OneDrive): never read, never
  downloaded, yet listed, moved and deleted like the others;
* sockets, junctions, links that leave the folder, the user's hard links;
* more entries than a mirror is worth.

Every folder is under ``tmp_path``. Which files are online only is decided by
``cow.online_only`` from their status; a test names them instead, since only a
sync client can make one (the Windows one is real: ``test_shell_cloud.py``).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from src.shell import cow
from tests import _shell_cow_oracle as oracle

MODES = ["hardlinks"] + (["clone"] if cow.clone_supported() else [])


@pytest.fixture
def real(tmp_path) -> Path:
    folder = tmp_path / "real"
    (folder / "photos" / "2024").mkdir(parents=True)
    (folder / "report.txt").write_text("the user's report\n")
    (folder / "notes.txt").write_text("notes\n")
    (folder / "photos" / "p1.jpg").write_text("p1\n")
    (folder / "photos" / "2024" / "p2.jpg").write_text("p2\n")
    return folder


class Run:
    """A command played as a mutation of the mirror, then measured."""

    def __init__(self, tmp_path, real, mode, **options):
        self.real, self.clone = real, mode == "clone"
        self.mirror = tmp_path / "mirror"
        self.mirror.mkdir()
        self.trash = oracle.LocalTrash(tmp_path / "trash")
        self.R0, self.M0 = cow.build_mirror(real, self.mirror, clone=self.clone, **options)
        self.options = options

    def measure(self, command) -> cow.Plan:
        command(self.mirror)
        self.M1 = cow.scan(self.mirror, skip_reserved=False)
        changed = cow.content_changed_in(self.mirror, self.real) if self.clone else None
        self.plan = cow.diff(self.R0, self.M0, self.M1, None, changed)
        return self.plan

    def apply(self, **options) -> int:
        return cow.apply(self.real, self.mirror, self.plan, self.R0, self.M1, self.trash, **options)


def _replace(path: Path, text: str) -> None:
    """How bashkit writes a file: a new one renamed over it."""
    new = path.with_name(path.name + ".new")
    new.write_text(text)
    os.replace(new, path)


# ------------------------------------------------- what a rewritten file keeps

_TAG = "com.apple.metadata:_kMDItemUserTags" if sys.platform == "darwin" else "user.tag"


def _guard(path: Path) -> None:
    """Give a file a tag and an access list of its own, as a user does."""
    if os.name == "nt":
        subprocess.run(["icacls", str(path), "/deny", "*S-1-5-7:(W)"], check=True)
    elif sys.platform == "darwin":
        subprocess.run(["xattr", "-w", _TAG, "red", str(path)], check=True)
        subprocess.run(["chmod", "+a", "everyone deny writeextattr", str(path)], check=True)
    else:
        os.setxattr(path, _TAG, b"red")


def _guards(path: Path) -> list:
    if os.name == "nt":
        listed = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True)
        return sorted(line.replace(str(path), "").strip() for line in listed.stdout.splitlines())
    if sys.platform == "darwin":
        names = subprocess.run(["xattr", str(path)], capture_output=True, text=True).stdout
        rights = subprocess.run(["ls", "-le", str(path)], capture_output=True, text=True).stdout
        return [_TAG in names, *(line.strip() for line in rights.splitlines()[1:])]
    return [os.getxattr(path, _TAG)]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("file_mode", [0o640] if os.name == "nt" else [0o640, 0o440])
def test_a_rewritten_file_keeps_its_access_list_and_its_tags(mode, file_mode, tmp_path, real):
    target = real / "photos" / "p1.jpg"
    _guard(target)
    target.chmod(file_mode)
    kept = _guards(target)
    assert kept and all(kept)
    run = Run(tmp_path, real, mode)

    def command(m):
        _replace(m / "photos" / "p1.jpg", "retouched\n")
        (m / "photos" / "p1.jpg").chmod(file_mode)

    run.measure(command)
    run.apply()

    assert target.read_text() == "retouched\n"
    assert _guards(target) == kept
    assert os.name == "nt" or target.stat().st_mode & 0o777 == file_mode
    assert not [n for n in os.listdir(real) if n.startswith(cow.APPLY_PREFIX)]


@pytest.mark.parametrize("mode", MODES)
def test_an_access_list_that_cannot_be_kept_never_holds_the_apply_back(
    mode, tmp_path, real, monkeypatch, caplog
):
    from src.shell import attributes

    def refuse(source, target):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(attributes, "carry", refuse)
    run = Run(tmp_path, real, mode)
    run.measure(lambda m: [_replace(m / n, "new\n") for n in ("report.txt", "notes.txt")])
    with caplog.at_level("WARNING"):
        run.apply()
    assert (real / "report.txt").read_text() == (real / "notes.txt").read_text() == "new\n"
    assert len(run.trash.items) == 2
    assert len([r for r in caplog.records if "access rights" in r.getMessage()]) == 1


@pytest.mark.parametrize("mode", MODES)
def test_the_attributes_of_a_file_only_online_are_not_read(mode, tmp_path, real, monkeypatch):
    """Reading them could download it."""
    from src.shell import attributes

    inode = os.lstat(real / "report.txt").st_ino
    monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino == inode)
    monkeypatch.setattr(attributes, "carry", lambda *a: pytest.fail("read"))
    run = Run(tmp_path, real, mode)
    run.measure(lambda m: _replace(m / "report.txt", "new\n"))
    run.apply()
    assert (real / "report.txt").read_text() == "new\n"


# ------------------------------------------------- the user edits meanwhile


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "command",
    [
        lambda m: _replace(m / "report.txt", "the agent's\n"),
        lambda m: (m / "report.txt").unlink(),
        lambda m: os.replace(m / "notes.txt", m / "report.txt"),
    ],
    ids=["rewritten", "deleted", "replaced"],
)
def test_a_file_the_user_saved_meanwhile_is_never_replaced(mode, command, tmp_path, real):
    """An editor that saves in place keeps the inode: the size and the date
    say that the user's file is no longer the one the command read."""
    run = Run(tmp_path, real, mode)
    run.measure(command)
    with open(real / "report.txt", "a") as f:
        f.write("a paragraph the user just wrote\n")

    with pytest.raises(cow.Conflict):
        run.apply()

    assert (real / "report.txt").read_text().endswith("just wrote\n")
    assert run.trash.items == []
    assert not [n for n in os.listdir(real) if n.startswith(cow.APPLY_PREFIX)]


@pytest.mark.parametrize("mode", MODES)
def test_a_folder_whose_file_the_user_saved_meanwhile_is_not_deleted(mode, tmp_path, real):
    run = Run(tmp_path, real, mode)
    run.measure(lambda m: __import__("shutil").rmtree(m / "photos"))
    with open(real / "photos" / "p1.jpg", "a") as f:
        f.write("retouched\n")

    with pytest.raises(cow.Conflict):
        run.apply()

    assert (real / "photos" / "p1.jpg").read_text() == "p1\nretouched\n"


@pytest.mark.parametrize("mode", MODES)
def test_a_file_the_user_saved_meanwhile_can_still_be_moved(mode, tmp_path, real):
    """A move loses nothing: the file goes with what the user wrote."""
    run = Run(tmp_path, real, mode)
    run.measure(lambda m: os.rename(m / "report.txt", m / "photos" / "report.txt"))
    with open(real / "report.txt", "a") as f:
        f.write("more\n")

    run.apply()

    assert (real / "photos" / "report.txt").read_text() == "the user's report\nmore\n"


@pytest.mark.parametrize("mode", MODES)
def test_a_command_that_touches_then_writes_is_applied(mode, tmp_path, real):
    """On hard links the command's own ``touch`` reaches the real file: told
    so (``touches``), the check takes a new date for the command's."""

    def command(m):
        os.utime(m / "report.txt")
        _replace(m / "report.txt", "new\n")

    run = Run(tmp_path, real, mode)
    run.measure(command)
    run.apply(touches=True)

    assert (real / "report.txt").read_text() == "new\n"
    assert [os.path.basename(p) for p, _ in run.trash.items] == ["report.txt"]


@pytest.mark.skipif(not cow.clone_supported(), reason="the clone mirror")
def test_a_save_between_the_listing_and_the_clone_is_mirrored_again(tmp_path, real, monkeypatch):
    """The folder is listed first, then cloned: a clone that does not hold
    what was listed is thrown away and made again."""
    clone, calls = cow.clonefile, []

    def racing(src, dst):
        if os.path.basename(src) == "report.txt":
            calls.append(src)
            if len(calls) == 1:
                with open(src, "a") as f:
                    f.write("saved meanwhile\n")
        clone(src, dst)

    monkeypatch.setattr(cow, "clonefile", racing)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    R0, M0 = cow.build_mirror(real, mirror, clone=True)

    assert len(calls) == 2
    assert (mirror / "report.txt").read_text().endswith("saved meanwhile\n")
    assert R0["report.txt"].size == M0["report.txt"].size


# ------------------------------------------------- what is never touched


@pytest.mark.parametrize("mode", MODES)
def test_an_excluded_folder_is_never_mirrored(mode, tmp_path, real):
    (real / "Library" / "erudi" / "db").mkdir(parents=True)
    (real / "Library" / "erudi" / "db" / "secret").write_text("x")
    (real / "Library" / "other.txt").write_text("y")
    run = Run(tmp_path, real, mode, exclude=frozenset({"Library/erudi"}))

    assert (run.mirror / "Library" / "other.txt").exists()
    assert not (run.mirror / "Library" / "erudi").exists()
    assert not any(p.startswith("Library/erudi") for p in run.R0)
    plan = run.measure(lambda m: (m / "Library" / "new.txt").write_text("n"))
    assert plan.effects.created == ["Library/new.txt"]
    run.apply()
    assert (real / "Library" / "erudi" / "db" / "secret").read_text() == "x"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "command",
    [
        lambda m: __import__("shutil").rmtree(m / "Library"),
        lambda m: os.rename(m / "Library", m / "Moved"),
    ],
    ids=["deleted", "moved"],
)
def test_a_folder_that_holds_an_excluded_one_is_neither_moved_nor_deleted(
    mode, command, tmp_path, real
):
    (real / "Library" / "erudi").mkdir(parents=True)
    (real / "Library" / "erudi" / "secret").write_text("x")
    (real / "Library" / "other.txt").write_text("y")
    run = Run(tmp_path, real, mode, exclude=frozenset({"Library/erudi"}))
    plan = run.measure(command)

    assert cow.protected_paths(plan, run.R0) == ["Library"]
    with pytest.raises(cow.Conflict):
        run.apply()
    assert (real / "Library" / "erudi" / "secret").read_text() == "x"
    assert (real / "Library" / "other.txt").read_text() == "y"


# ------------------------------------------------- files that are only online


@pytest.fixture
def online(monkeypatch, real):
    """``report.txt`` and ``photos/p1.jpg`` are only online. Opening,
    cloning or linking one would download it: the test then fails."""
    names = {"report.txt", "p1.jpg"}
    inodes = {os.lstat(p).st_ino for p in real.rglob("*") if p.name in names}
    monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino in inodes)
    if cow.clonefile is not None:
        clone = cow.clonefile

        def guarded(src, dst):
            held = [src] if os.path.isfile(src) else [str(p) for p in Path(src).rglob("*")]
            assert not [p for p in held if os.lstat(p).st_ino in inodes], f"cloned {src}"
            clone(src, dst)

        monkeypatch.setattr(cow, "clonefile", guarded)
    link = os.link

    def guarded_link(src, dst, **kwargs):
        assert os.lstat(src).st_ino not in inodes, f"linked {src}"
        link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", guarded_link)
    return inodes


@pytest.mark.parametrize("mode", MODES)
def test_a_file_only_online_is_listed_and_never_read(mode, tmp_path, real, online):
    run = Run(tmp_path, real, mode)

    assert (run.mirror / "report.txt").exists()
    assert (run.mirror / "photos" / "p1.jpg").exists()
    assert run.R0.online == {"report.txt", "photos/p1.jpg"}
    with pytest.raises(OSError):  # never an empty file read as its content
        (run.mirror / "report.txt").read_bytes()
    assert not run.measure(lambda m: None).effects.any


@pytest.mark.parametrize("mode", MODES)
def test_a_file_only_online_moves_and_goes_to_the_trash_whole(mode, tmp_path, real, online):
    before = {p.name: os.lstat(p).st_ino for p in real.rglob("*") if p.is_file()}

    def command(m):
        os.rename(m / "report.txt", m / "photos" / "2024" / "report.txt")
        os.unlink(m / "photos" / "p1.jpg")

    run = Run(tmp_path, real, mode)
    plan = run.measure(command)
    assert plan.effects.moved == [("report.txt", "photos/2024/report.txt")]
    assert plan.effects.deleted == ["photos/p1.jpg"]
    run.apply()

    moved = real / "photos" / "2024" / "report.txt"
    assert os.lstat(moved).st_ino == before["report.txt"]
    assert run.trash.items[0][1] == before["p1.jpg"]


@pytest.mark.parametrize("mode", MODES)
def test_a_file_only_online_is_replaced_like_any_other(mode, tmp_path, real, online):
    run = Run(tmp_path, real, mode)
    plan = run.measure(lambda m: _replace(m / "report.txt", "new\n"))
    assert plan.effects.modified == ["report.txt"]
    run.apply()
    assert (real / "report.txt").read_text() == "new\n"
    assert [os.path.basename(p) for p, _ in run.trash.items] == ["report.txt"]


# ------------------------------------------------- odd entries


@pytest.mark.skipif(os.name == "nt", reason="a socket file")
@pytest.mark.parametrize("mode", MODES)
def test_a_folder_with_a_socket_is_mirrored_without_it(mode, tmp_path, real, monkeypatch):
    monkeypatch.chdir(real)  # a socket's path is short
    for name in ("top.sock", "photos/deep.sock"):
        s = socket.socket(socket.AF_UNIX)
        s.bind(name)
        s.close()
    run = Run(tmp_path, real, mode)

    assert not (run.mirror / "top.sock").exists()
    plan = run.measure(lambda m: __import__("shutil").rmtree(m / "photos"))
    assert plan.effects.deleted == ["photos"]
    run.apply()  # the folder goes to the Trash with its socket
    assert os.path.exists(real / "top.sock")
    assert not (real / "photos").exists()


@pytest.mark.skipif(os.name != "nt", reason="a junction")
def test_a_junction_is_never_followed(tmp_path, real):
    import _winapi

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "o.txt").write_text("outside\n")
    _winapi.CreateJunction(str(outside), str(real / "photos" / "j"))
    _winapi.CreateJunction(str(real), str(real / "loop"))
    run = Run(tmp_path, real, "hardlinks")

    assert not any("o.txt" in p for p in run.R0)
    assert not (run.mirror / "photos" / "j").exists()
    run.measure(lambda m: __import__("shutil").rmtree(m / "photos"))
    run.apply()
    assert (outside / "o.txt").read_text() == "outside\n"


@pytest.mark.parametrize("mode", MODES)
def test_a_file_with_a_name_outside_the_folder_keeps_it(mode, tmp_path, real):
    """The user's hard link to a file elsewhere: rewriting or deleting the
    name in the folder never changes the other one."""
    outside = tmp_path / "outside.txt"
    outside.write_text("shared\n")
    os.link(outside, real / "shared.txt")
    run = Run(tmp_path, real, mode)
    run.measure(lambda m: _replace(m / "shared.txt", "agent\n"))
    run.apply()
    assert outside.read_text() == "shared\n"
    assert (real / "shared.txt").read_text() == "agent\n"


@pytest.mark.parametrize("mode", MODES)
def test_a_folder_holding_a_name_like_erudis_is_deleted_like_any_other(mode, tmp_path, real):
    """Names are reserved at the top of the folder only."""
    (real / "photos" / ".erudi-notes").write_text("the user's\n")
    run = Run(tmp_path, real, mode)
    run.measure(lambda m: __import__("shutil").rmtree(m / "photos"))
    run.apply()
    assert not (real / "photos").exists()


@pytest.mark.parametrize("mode", MODES)
def test_a_path_longer_than_windows_takes_is_a_file_like_another(mode, tmp_path, real):
    """260 characters and more: a file the copy missed would be deleted
    without being counted on the card."""
    deep = "/".join(["photos", *["a folder with a rather long name"] * 9])
    top = cow.long_path(real)
    os.makedirs(os.path.join(top, *deep.split("/")))
    with open(os.path.join(top, *deep.split("/"), "thesis.txt"), "w") as f:
        f.write("years of work\n")
    run = Run(tmp_path, real, mode)
    assert f"{deep}/thesis.txt" in run.R0

    def command(m):
        source = os.path.join(cow.long_path(m), *deep.split("/"), "thesis.txt")
        os.rename(source, m / "thesis.txt")

    run.measure(command)
    assert run.plan.effects.moved == [(f"{deep}/thesis.txt", "thesis.txt")]
    run.apply()
    assert (real / "thesis.txt").read_text() == "years of work\n"


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="folder modes"
)
def test_a_large_folder_with_an_unreadable_one_is_known_as_large(real):
    """A whole home folder on macOS: some of it cannot be listed."""
    for i in range(30):
        (real / f"f{i}.txt").write_text("x")
    locked = real / "photos" / "locked"
    locked.mkdir(mode=0o000)
    try:
        assert cow.larger_than(real, 20)
        assert not cow.larger_than(real, 100)
    finally:
        locked.chmod(0o700)


def _list_only(monkeypatch, allowed):
    """Listing an online-only folder would download its list."""
    scandir, listdir = os.scandir, os.listdir

    def listed(call):
        def check(path, *a):
            assert allowed(str(path)), f"listed {path}"
            return call(path, *a)

        return check

    monkeypatch.setattr(os, "scandir", listed(scandir))
    monkeypatch.setattr(os, "listdir", listed(listdir))


def test_what_looks_through_a_folder_never_lists_one_that_is_only_online(real, monkeypatch):
    inode = os.lstat(real / "photos" / "2024").st_ino
    monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino == inode)
    _list_only(monkeypatch, lambda path: "2024" not in path)
    assert not cow.larger_than(real, 100)
    assert cow._first_unreadable(real, files=True) is None
    assert cow.holds_online(real, timeout=5)


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="folder modes"
)
def test_an_online_file_is_found_past_a_folder_that_cannot_be_listed(real, monkeypatch):
    locked = real / "a locked one"
    locked.mkdir(mode=0o000)
    try:
        assert not cow.holds_online(real, timeout=5)
        inode = os.lstat(real / "photos" / "2024" / "p2.jpg").st_ino
        monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino == inode)
        assert cow.holds_online(real, timeout=5)
        assert not cow.holds_online(real, exclude=frozenset({"photos/2024"}), timeout=5)
    finally:
        locked.chmod(0o700)


def test_a_folder_not_seen_whole_in_time_counts_as_holding_online_files(real):
    assert cow.holds_online(real, timeout=0)


# ------------------------------------------------- how large


@pytest.mark.parametrize("mode", MODES)
def test_a_folder_over_the_limit_is_not_mirrored(mode, tmp_path, real):
    for i in range(30):
        (real / f"f{i}.txt").write_text("x")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    with pytest.raises(cow.TooLarge):
        cow.build_mirror(real, mirror, clone=mode == "clone", limit=20)
    with pytest.raises(cow.TooLarge):
        cow.survey(real, limit=20)
    assert len(cow.survey(real, limit=100)) == 36


def test_a_volume_mounted_inside_the_folder_gets_no_mirror(tmp_path, real, monkeypatch):
    lstat = os.lstat

    def other_volume(path, *a, **k):
        st = lstat(path, *a, **k)
        if os.path.basename(os.fspath(path)) != "2024":
            return st
        values = list(st)
        values[2] = st.st_dev + 1
        return os.stat_result(values, {"st_mtime_ns": st.st_mtime_ns, "st_flags": 0})

    monkeypatch.setattr(os, "lstat", other_volume)
    with pytest.raises(cow.MirrorUnsupported):
        cow.survey(real)
