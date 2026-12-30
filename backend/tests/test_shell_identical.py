"""A file a command rewrites with the bytes it already held is not modified:
no card, nothing in the Trash, the file left as it was
(``src.shell.cow.without_identical_rewrites``). Real turns on both kinds of
mirror, then what must still count as a change, and what happens when the
user saves the file at that very moment."""

# ruff: noqa: F811, F401 -- the fixtures of the shell's other tests, imported
from __future__ import annotations

import os
import stat

import pytest

from src.shell import cow
from tests.test_shell_chosen import MODES, Chosen, _force, _tree, folder, home, play
from tests.test_shell_turns import _engine

pytestmark = pytest.mark.unit


def _asked(events) -> list:
    return [s for e in events if e["t"] == "approval_request" for s in _sentences(e)]


def _sentences(card) -> list:
    return [s["key"] for c in card["calls"] for s in c["explanation"]["sentences"]]


def _state(path):
    st = os.stat(path)
    return st.st_ino, st.st_mtime_ns, stat.S_IMODE(st.st_mode), path.read_text()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "command",
    [
        "sed -i 's/port = 1/port = 2/' report.txt",  # matches nothing
        "cat report.txt > /tmp/r && cat /tmp/r > report.txt",
        "cp report.txt t && mv t report.txt",
        'rm report.txt && printf "the user\'s report\\n" > report.txt',
        "sed -i 's/x/x/' report.txt sub/notes.txt",
    ],
)
async def test_an_identical_rewrite_asks_nothing_and_leaves_the_file(
    folder, home, play, monkeypatch, fake_trash, mode, command
):
    _force(monkeypatch, mode)
    # The bytes the commands write: the fixture's text ends lines as the system does.
    (folder / "report.txt").write_bytes(b"the user's report\n")
    before = _state(folder / "report.txt")
    tree = _tree(folder)

    events, results = await play(Chosen(folder, home), command)

    assert _asked(events) == [] and "[exit code 0]" in results[0]
    assert _state(folder / "report.txt") == before and _tree(folder) == tree
    assert fake_trash.items == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "command, sentences",
    [
        # Same size, other bytes.
        ("sed -i 's/report/repost/' report.txt", ["modified_file"]),
        # The same bytes with other rights.
        pytest.param(
            "cp report.txt t && chmod 600 t && mv t report.txt",
            ["modified_file"],
            marks=pytest.mark.skipif(os.name == "nt", reason="POSIX modes"),
        ),
        # The user's other file, whatever it holds, put in its place.
        ("mv twin.txt report.txt", ["overwritten", "moved_one"]),
        # The original went elsewhere: a copy stands at its place.
        ("mv report.txt old.txt && cp old.txt report.txt", ["moved_one"]),
        # In a folder made again, the user's own folder is what goes.
        (
            "rm -r sub && mkdir sub && printf 'notes\\n' > sub/notes.txt",
            ["replaced_folder", "users_files"],
        ),
        # Another change in the same command still asks, for itself alone.
        ("sed -i 's/x/x/' report.txt && rm sub/notes.txt", ["deleted_file"]),
    ],
)
async def test_any_other_change_still_asks(
    folder, home, play, monkeypatch, fake_trash, mode, command, sentences
):
    _force(monkeypatch, mode)
    (folder / "twin.txt").write_text("the user's report\n")
    tree = _tree(folder)

    events, _results = await play(Chosen(folder, home), command)

    assert _asked(events) == sentences
    assert _tree(folder) == tree and fake_trash.items == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("saved", ["before", "during"])
async def test_a_file_the_user_saves_meanwhile_is_never_taken_for_the_same(
    folder, home, play, monkeypatch, fake_trash, mode, saved
):
    """The comparison only ever drops a change, so losing the race cannot let
    one through: the command counts as a rewrite, asks, and theirs stays."""
    _force(monkeypatch, mode)
    report = folder / "report.txt"
    theirs = "the user's REPORT\n"
    compared = cow._same_bytes

    def save():
        report.write_text(theirs)

    def racing(new, old, node):
        if saved == "before":
            save()
            return compared(new, old, node)
        real_read = os.read

        def read(fd, size):
            data = real_read(fd, size)
            if data and not racing.done:
                racing.done = True
                save()
            return data

        racing.done = False
        monkeypatch.setattr(cow.os, "read", read)
        try:
            return compared(new, old, node)
        finally:
            monkeypatch.setattr(cow.os, "read", real_read)

    monkeypatch.setattr(cow, "_same_bytes", racing)

    events, _results = await play(Chosen(folder, home), "sed -i 's/x/x/' report.txt")

    assert _asked(events) == ["modified_file"]
    assert report.read_text() == theirs and fake_trash.items == []
