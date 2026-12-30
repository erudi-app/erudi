"""The shell in a folder the user chose (#541): real turns (runner, bashkit,
copy-on-write) on a folder of the user's under ``tmp_path``, with the helpers
of ``test_shell_turns``. What must hold above all: nothing of the user's is
changed or lost without the card the rules require, and nothing of Erudi's
stays in their folder."""

# ruff: noqa: F811, F401 -- the fixtures of test_shell_turns, imported
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.permissions import MODE_NEVER_ASK
from src.agents.runner import AgentRunner
from src.shell import applies, cow, folders, mirrors
from src.shell import session as session_module
from src.shell.reads import READONLY_ERROR, reads_only, reads_widely
from src.shell.session import ChosenSpace, ShellSession
from src.shell.startup import recover_at_start
from src.shell.tool import ShellTurn, bash_tool
from tests.test_shell_turns import (
    _bash,
    _engine,
    _model,
    _Store,
    _tool_results,
    _turn,
    home,
)

pytestmark = pytest.mark.unit

MODES = [cow.MODE_HARDLINKS] + ([cow.MODE_CLONE] if cow.clone_supported() else [])


class Chosen:
    """A conversation in a folder of the user's."""

    def __init__(self, folder: Path, home: Path, store=None):
        self.folder, self.store = folder, store or _Store()
        self.turn = ShellTurn(
            5,
            folder,
            ensure_workdir=lambda: folder,
            home=home,
            store=self.store,
            chosen=ChosenSpace(folders.mount_point(folder)),
        )
        self.turn.begin_run({})


@pytest.fixture
def folder(tmp_path):
    real = folders.canonical(tmp_path) / "Rapport Q4 é"
    (real / "sub").mkdir(parents=True)
    (real / "report.txt").write_text("the user's report\n")
    (real / "sub" / "notes.txt").write_text("notes\n")
    return real


def _tree(folder: Path) -> dict:
    return {
        p.relative_to(folder).as_posix(): p.read_text() if p.is_file() else None
        for p in folder.rglob("*")
    }


@pytest.fixture
def play(monkeypatch, home):
    async def run(shell, *commands):
        _model(
            monkeypatch,
            *[
                AIMessage(content="", tool_calls=[_bash(c, f"c{i}")])
                for i, c in enumerate(commands)
            ],
            AIMessage("Done."),
        )
        checkpointer = InMemorySaver()
        events = await _turn(
            AgentRunner(checkpointer=checkpointer), shell, tools=(bash_tool(shell.turn),)
        )
        results = [m.content for m in await _tool_results(checkpointer)]
        return events, results

    return run


def _force(monkeypatch, mode):
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: mode)


# ------------------------------------------------- reads


async def test_a_read_copies_nothing(folder, home, play, monkeypatch):
    monkeypatch.setattr(cow, "build_mirror", lambda *a, **k: pytest.fail("mirrored"))
    before = _tree(folder)

    _events, results = await play(
        Chosen(folder, home),
        "ls -A; cat report.txt",
        "cd sub && cat *.txt 2>/dev/null | sort",
        "pwd; find .. -name '*.txt' | sort",
    )

    assert "report.txt" in results[0] and "the user's report" in results[0]
    assert "notes" in results[1]
    assert "/workspace/sub" in results[2] and "../report.txt" in results[2]
    assert _tree(folder) == before


@pytest.mark.parametrize(
    "command", ["find . -dele?e", "find . -dele[t]e", "sort report.txt -?utput=report.txt"]
)
async def test_a_read_that_writes_is_refused_by_the_mount_and_asks(
    folder,
    home,
    play,
    command,
):
    """A name in the folder becomes an option when the glob expands: the
    text said a read, the read-only mount says no, and the copy then
    measures what it does."""
    (folder / "-delete").write_text("x")
    before = _tree(folder)
    events, _results = await play(Chosen(folder, home), command)
    assert _tree(folder) == before
    if "find" in command:
        assert events[-1]["t"] == "approval_request"


@pytest.mark.parametrize(
    "command",
    [
        "find . -dele?e 2>/dev/null; echo ok",
        "find . -dele?e 2>&1 | wc -l",
        "find . -dele[t]e &>/dev/null; true",
    ],
)
async def test_a_write_whose_refusal_is_hidden_is_not_taken_for_a_read(folder, home, play, command):
    (folder / "-delete").write_text("x")
    before = _tree(folder)
    events, _results = await play(Chosen(folder, home), command)
    assert _tree(folder) == before
    assert events[-1]["t"] == "approval_request"


def test_the_mount_refuses_every_write(folder, home):
    """bashkit's own refusal, which ``refused_a_write`` recognises."""
    session = ShellSession(
        folder, ensure_workdir=lambda: folder, allowed_root=home, chosen=ChosenSpace(None)
    )
    bash = session._make_bash(folder, writable=False)
    before = _tree(folder)
    for command in (
        "echo x > report.txt",
        "rm -rf /workspace/sub",
        "mv report.txt r2.txt",
        "touch report.txt",
        "chmod 000 report.txt",
        "mkdir new",
        "python3 -c \"open('report.txt','w').write('z')\"",
        "sed -i s/a/b/ report.txt",
        "find . -delete",
        "truncate -s 0 report.txt",
    ):
        assert READONLY_ERROR in bash.execute_sync(command).stderr, command
    assert _tree(folder) == before


@pytest.mark.parametrize(
    "command,read",
    [
        ("ls -la", True),
        ("cat a.txt | grep '<div>' | head -5", True),
        ("grep -rn total . 2>/dev/null", True),
        ("find . -name '*.pdf' | wc -l", True),
        ("ls *.pdf 2>&1", True),
        ("sed -n 1,5p a.txt", True),
        ("sed -i s/a/b/ a.txt", False),
        ("sort -uo a.txt b.txt", False),
        ("find . -name x -delete", False),
        ("cat a > b", False),
        ("cat a 2>/dev/nullx", False),
        ("echo x >&b.txt", False),
        ("rm a", False),
        ("ls && rm a", False),
        ("x=1; ls", False),
        ("python3 -c 'print(1)'", False),
        ("cat $(ls)", False),
        ("cat <<E\nx\nE", False),
        ("ls() { rm a; }; ls", False),
        ("find . -dele?e", True),  # the mount answers for it
        ("find . -dele?e 2>/dev/null", False),
        ("find . -name '*.pdf' 2>/dev/null", True),
        ("cat *.txt 2>/dev/null | sort", True),
    ],
)
def test_which_commands_look_like_reads(command, read):
    from bashkit import Bash

    assert reads_only(command, Bash().analyze(command)) is read


async def test_the_shells_state_follows_from_read_to_write(folder, home, play):
    _events, results = await play(
        Chosen(folder, home),
        "cd sub",
        "x=42; echo scratch > /tmp/s; echo $x > made.txt",
        "cat /tmp/s made.txt",
        "echo $x; pwd",
    )
    assert "scratch" in results[2] and "42" in results[2]
    assert "42" in results[3] and "/workspace/sub" in results[3]
    assert (folder / "sub" / "made.txt").read_text() == "42\n"


# ------------------------------------------------- writes


@pytest.mark.parametrize("mode", MODES)
async def test_a_delete_asks_and_names_the_users_folder(
    folder,
    home,
    play,
    monkeypatch,
    fake_trash,
    mode,
):
    _force(monkeypatch, mode)
    shell = Chosen(folder, home)
    events, _ = await play(shell, "rm report.txt")
    card = events[-1]
    assert card["t"] == "approval_request"
    assert card["calls"][0]["explanation"]["params"] == {
        "where": "folder",
        "folder": folder.name,
    }
    assert (folder / "report.txt").exists() and fake_trash.items == []
    assert not [n for n in os.listdir(folder) if n.startswith(".erudi")]


@pytest.mark.parametrize("mode", MODES)
async def test_a_command_that_sorts_the_users_files_asks_once_with_their_count(
    folder, home, play, monkeypatch, mode
):
    _force(monkeypatch, mode)
    for i in range(12):
        (folder / f"invoice {i}.pdf").write_text(str(i))
    before = _tree(folder)
    events, _ = await play(Chosen(folder, home), "mkdir pdf && mv *.pdf pdf/")
    cards = [e for e in events if e["t"] == "approval_request"]
    assert len(cards) == 1 and cards[0]["calls"][0]["tool_key"] == "files.move"
    assert cards[0]["calls"][0]["explanation"]["sentences"] == [
        {"key": "moved_many", "params": {"count": 12}}
    ]
    assert _tree(folder) == before


@pytest.mark.parametrize("mode", MODES)
async def test_a_write_is_applied_and_leaves_nothing_of_erudis(
    folder,
    home,
    play,
    monkeypatch,
    fake_trash,
    mode,
):
    _force(monkeypatch, mode)
    shell = Chosen(folder, home, _Store(mode=MODE_NEVER_ASK))
    await play(shell, "mkdir out && mv sub/notes.txt out/ && echo v2 > report.txt")
    assert _tree(folder) == {
        "report.txt": "v2\n", "sub": None, "out": None, "out/notes.txt": "notes\n",
    }  # fmt: skip
    assert [p.name for p in fake_trash.originals] == ["report.txt"]
    assert applies.pending() == []


@pytest.mark.parametrize("mode", MODES)
async def test_a_folder_emptied_then_removed_counts_what_is_lost_alone(
    folder, home, play, monkeypatch, mode
):
    """The card adds up: the files that moved out are not deleted."""
    _force(monkeypatch, mode)
    for i in range(3):
        (folder / "sub" / f"c{i}.txt").write_text("x")
    command = "mkdir new && mv sub/c*.txt new/ && rm -r sub"
    events, _ = await play(Chosen(folder, home), command)
    assert events[-1]["calls"][0]["explanation"]["sentences"] == [
        {"key": "deleted_folder", "params": {"name": "sub", "count": 1}},
        {"key": "users_files", "params": {"names": "sub/notes.txt"}},
        {"key": "moved_many", "params": {"count": 3}},
    ]


@pytest.mark.parametrize("mode", MODES)
async def test_only_what_is_lost_needs_room_in_the_trash(
    folder, home, play, monkeypatch, fake_trash, mode
):
    from src.utils import trash

    _force(monkeypatch, mode)
    (folder / "sub" / "big.bin").write_bytes(b"x" * 5000)
    monkeypatch.setattr(trash, "keeps", lambda place, size: size < 100)
    shell = Chosen(folder, home, _Store(mode=MODE_NEVER_ASK))
    await play(shell, "mv sub/big.bin . && rm -r sub")
    assert (folder / "big.bin").stat().st_size == 5000
    assert not (folder / "sub").exists()


async def test_a_name_erudi_reserves_is_refused(folder, home, play):
    _events, results = await play(Chosen(folder, home), "mkdir .erudi-apply-0123456789ab")
    assert "reserved" in results[0]
    assert not [n for n in os.listdir(folder) if n.startswith(".erudi")]


# ------------------------------------------------- the folder is not there


async def test_a_missing_folder_is_never_made_again(folder, home, play):
    shell = Chosen(folder, home, _Store(mode=MODE_NEVER_ASK))
    folder.rename(folder.parent / "away")
    _events, results = await play(shell, "ls", "echo x > new.txt")
    assert all("not there any more" in r for r in results)
    assert not folder.exists()
    (folder.parent / "away").rename(folder)
    _events, results = await play(shell, "cat report.txt")
    assert "the user's report" in results[0]


async def test_a_folder_that_goes_during_the_command_gets_nothing(
    folder,
    home,
    play,
    monkeypatch,
):
    execute = ShellSession._execute

    async def meanwhile(self, command, bash, *places):
        result = await execute(self, command, bash, *places)
        folder.rename(folder.parent / "away")
        return result

    monkeypatch.setattr(ShellSession, "_execute", meanwhile)
    _events, results = await play(Chosen(folder, home), "echo x > new.txt")
    assert "Not applied" in results[0]
    assert not folder.exists() and not (folder.parent / "away" / "new.txt").exists()
    assert applies.pending() == []


# ------------------------------------------------- a crash


async def test_an_apply_cut_short_is_finished_and_no_other(
    folder,
    home,
    play,
    monkeypatch,
    fake_trash,
):
    """The process dies in the apply: the record in the home brings the next
    start back to it. An apply folder this instance did not record came with
    the user's files: left alone."""

    class Died(BaseException):
        pass

    real_execute = cow.execute

    def dies(real, ops, trash, token, **kwargs):
        def stop(n, op):
            raise Died()

        return real_execute(real, ops, trash, token, **{**kwargs, "on_op": stop})

    monkeypatch.setattr(cow, "execute", dies)
    session = Chosen(folder, home).turn.session
    measured = await session.measure("mv report.txt sub/ && echo x > new.txt")
    settle, applies_settle = applies.settle, []
    monkeypatch.setattr(applies, "settle", lambda *a: applies_settle.append(a))
    with pytest.raises(Died):
        session._apply(measured, lambda p: None)
    session.close()
    monkeypatch.setattr(cow, "execute", real_execute)
    monkeypatch.setattr(applies, "settle", settle)
    assert [n for n in os.listdir(folder) if n.startswith(cow.APPLY_PREFIX)]
    foreign = folder / ".erudi-apply-0123456789ab"
    foreign.mkdir()
    (foreign / "journal.json").write_text(
        json.dumps({"ops": [{"op": "mkdir", "dst": "planted", "phase": 2}]})
    )
    (foreign / "thesis.txt").write_text("the user's")

    # Not there at the start: kept for later.
    folder.rename(folder.parent / "away")
    recover_at_start()
    assert len(applies.pending()) == 1
    (folder.parent / "away").rename(folder)
    recover_at_start()

    assert applies.pending() == []
    assert (folder / "sub" / "report.txt").read_text() == "the user's report\n"
    assert (folder / "new.txt").read_text() == "x\n"
    assert (foreign / "thesis.txt").exists() and not (folder / "planted").exists()
    assert [n for n in os.listdir(folder) if n.startswith(".erudi")] == [foreign.name]


async def _apply_and_unplug(session, command, monkeypatch, folder) -> None:
    """Apply ``command``; the folder goes away (its disk is unplugged) right
    after the apply's first step."""
    real_execute = cow.execute

    def unplugged(real, ops, trash, token, **kwargs):
        def go(n, op):
            if folder.exists():
                folder.rename(folder.parent / "away")

        return real_execute(real, ops, trash, token, **{**kwargs, "on_op": go})

    monkeypatch.setattr(cow, "execute", unplugged)
    measured = await session.measure(command)
    with pytest.raises(cow.ApplyError):
        session._apply(measured, lambda p: None)
    session.close()
    monkeypatch.setattr(cow, "execute", real_execute)


@pytest.mark.parametrize("mode", MODES)
async def test_an_apply_cut_by_an_unplugged_disk_is_finished_when_it_is_back(
    folder, home, play, monkeypatch, fake_trash, mode
):
    _force(monkeypatch, mode)
    session = Chosen(folder, home).turn.session
    command = "mv report.txt sub/ && echo x > new.txt"
    await _apply_and_unplug(session, command, monkeypatch, folder)
    assert len(applies.pending()) == 1
    applies.finish(folder, lambda p: None)  # still not there
    recover_at_start()
    assert len(applies.pending()) == 1 and not folder.exists()

    (folder.parent / "away").rename(folder)
    _events, results = await play(Chosen(folder, home), "ls")
    assert applies.pending() == []
    assert (folder / "sub" / "report.txt").read_text() == "the user's report\n"
    assert (folder / "new.txt").read_text() == "x\n"
    assert not [n for n in os.listdir(folder) if n.startswith(".erudi")]


def test_the_empty_mount_point_of_an_unplugged_disk_forgets_no_apply(folder, home):
    """The folder's path is there, its disk is not."""
    applies.record(folder, str(folder), "0123456789ab")
    applies.settle(folder, str(folder), "0123456789ab")
    assert len(applies.pending()) == 1


async def test_an_apply_left_in_a_folder_inside_is_finished_first(
    folder, home, play, monkeypatch, fake_trash
):
    """A conversation on the folder above never works on what another left
    half done below."""
    inner = folder / "sub"
    session = Chosen(inner, home).turn.session
    await _apply_and_unplug(session, "mkdir d && mv notes.txt d/", monkeypatch, inner)
    (folder / "away").rename(inner)
    assert [n for n in os.listdir(inner) if n.startswith(cow.APPLY_PREFIX)]
    _events, results = await play(
        Chosen(folder, home), "find . -name '.erudi*'; cat sub/d/notes.txt"
    )
    assert ".erudi" not in results[0] and "notes" in results[0]
    assert applies.pending() == []


@pytest.fixture
def dead_share(folder, home, monkeypatch):
    """An apply recorded in a folder inside, on a share that answers no more."""
    import threading

    share, answers, asked = folder / "share", threading.Event(), []
    share.mkdir()
    applies.record(share, folders.mount_point(share), "0123456789ab")
    state, recover = folders.folder_state, cow.recover

    def stuck(path, volume):
        if path == share:
            asked.append(path)
            answers.wait(20)
        return state(path, volume)

    def never(real, *a, **k):
        assert real != share, "touched"
        return recover(real, *a, **k)

    monkeypatch.setattr(folders, "folder_state", stuck)
    monkeypatch.setattr(cow, "recover", never)
    monkeypatch.setattr(folders, "REACH_TIMEOUT_S", 0.5)
    yield asked
    answers.set()


async def test_a_dead_share_inside_holds_no_command_back(folder, home, play, dead_share):
    import time

    started = time.monotonic()
    _events, results = await play(Chosen(folder, home), *["cat report.txt"] * 5)
    assert all("the user's report" in r for r in results)
    assert time.monotonic() - started < 5  # waited for once, not at each command
    assert len(applies.pending()) == 1 and len(dead_share) == 1


def test_the_start_waits_for_a_dead_share_no_longer(folder, home, dead_share):
    import time

    applies.record(folder, folders.mount_point(folder), "aaaaaaaaaaaa")
    started = time.monotonic()
    recover_at_start()
    assert time.monotonic() - started < 5
    assert [token for _f, _v, token in applies.pending()] == ["0123456789ab"]


def test_nothing_is_finished_where_the_disk_is_not(folder, home, monkeypatch):
    """The path inside is there, its disk is not: something else stands there."""
    applies.record(folder / "sub", str(folder / "sub"), "0123456789ab")
    monkeypatch.setattr(cow, "recover", lambda *a, **k: pytest.fail("touched"))
    assert applies.finish(folder, lambda p: None) == 0
    assert len(applies.pending()) == 1


def test_a_folder_inside_that_cannot_be_read_holds_nothing_back(folder, home, monkeypatch):
    applies.record(folder / "sub", folders.mount_point(folder), "0123456789ab")

    def unreadable(*_a, **_k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(cow, "recover", unreadable)
    assert applies.finish(folder, lambda p: None) == 0
    assert len(applies.pending()) == 1
    with pytest.raises(PermissionError):  # the folder worked in: said to the model
        applies.finish(folder / "sub", lambda p: None)


def test_an_apply_that_cannot_be_finished_is_said_once(folder, home, caplog):
    applies.record(folder, folders.mount_point(folder), "0123456789ab")
    left = folder / ".erudi-apply-0123456789ab"
    left.mkdir()
    (left / "journal.json").write_text("not a journal")
    with caplog.at_level("INFO"):
        for _ in range(3):
            applies.finish(folder, lambda p: None)
    assert len([r for r in caplog.records if "0123456789ab" in r.getMessage()]) == 1


# ------------------------------------------------- large, elsewhere, partly Erudi's


async def test_a_folder_too_large_reads_without_a_card_and_asks_for_the_rest(
    folder,
    home,
    play,
    monkeypatch,
):
    monkeypatch.setattr(session_module, "MIRROR_LIMITS", {m: 2 for m in MODES})
    monkeypatch.setattr(cow, "clonefile", lambda *a: pytest.fail("cloned"), raising=False)
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: MODES[-1])
    shell = Chosen(folder, home)
    events, results = await play(shell, "grep -r report .", "echo x > new.txt")
    assert "the user's report" in results[0]
    card = events[-1]
    assert card["t"] == "approval_request"
    assert [s["key"] for s in card["calls"][0]["explanation"]["sentences"]] == ["unknown"]
    assert not (folder / "new.txt").exists()


async def test_the_fallback_leaves_no_mark_in_the_users_folder(
    folder,
    home,
    play,
    monkeypatch,
):
    _force(monkeypatch, cow.MODE_FALLBACK)
    seen = []
    execute = ShellSession._execute

    async def watch(self, command, bash, *places):
        seen.append(sorted(os.listdir(folder)))
        return await execute(self, command, bash, *places)

    monkeypatch.setattr(ShellSession, "_execute", watch)
    shell = Chosen(folder, home, _Store(mode=MODE_NEVER_ASK))
    await play(shell, "ls", "echo x > new.txt", "cat new.txt")
    assert (folder / "new.txt").read_text() == "x\n"
    assert not any(n.startswith(".erudi") for names in seen for n in names)
    assert not [n for n in os.listdir(folder) if n.startswith(".erudi")]


async def test_a_refuse_on_create_holds_in_the_fallback(folder, home, play, monkeypatch):
    """What the command does is not known there: it may create a file."""
    _force(monkeypatch, cow.MODE_FALLBACK)
    others = {f"files.{key}": "allow" for key in ("move", "overwrite", "delete")}
    shell = Chosen(folder, home, _Store(rules={"files.create": "refuse", **others}))
    await play(shell, "echo n > new.txt")
    assert not (folder / "new.txt").exists()


# ------------------------------------------------- files that are only online


@pytest.fixture
def online(folder, monkeypatch):
    inode = os.lstat(folder / "report.txt").st_ino
    monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino == inode)


@pytest.mark.parametrize("mode", MODES)
async def test_a_command_that_writes_never_reads_a_file_only_online(
    folder,
    home,
    play,
    monkeypatch,
    online,
    mode,
):
    _force(monkeypatch, mode)
    shell = Chosen(folder, home, _Store(rules={"files.move": "allow"}))
    _events, results = await play(shell, "ls && cp report.txt copy.txt", "mv report.txt sub/")
    assert "only online" in results[0]
    assert not (folder / "copy.txt").exists() or (folder / "copy.txt").stat().st_size == 0
    assert (folder / "sub" / "report.txt").read_text() == "the user's report\n"


async def test_a_wide_read_never_downloads_and_a_named_one_may(
    folder,
    home,
    play,
    online,
    monkeypatch,
):
    _events, results = await play(Chosen(folder, home), "grep -r report .", "cat report.txt")
    assert "the user's" not in results[0]
    assert "the user's report" in results[1]


@pytest.mark.parametrize(
    "case", ["too large, seen after", "a folder not listed", "not listed and too large", "no copy"]
)
async def test_a_wide_read_never_downloads_whatever_the_survey_missed(
    folder, home, play, monkeypatch, case
):
    if "not listed" in case and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("folder modes")
    far = folder / "z" / "deep" / "far.txt"
    far.parent.mkdir(parents=True)
    far.write_text("FAR AWAY")
    inode = os.lstat(far).st_ino
    monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino == inode)
    locked = folder / "sub" / "locked"
    locked.mkdir()
    if "too large" in case:
        monkeypatch.setattr(session_module, "MIRROR_LIMITS", {m: 2 for m in MODES})
    if case == "no copy":
        _force(monkeypatch, cow.MODE_FALLBACK)
    if "not listed" in case:
        locked.chmod(0)
    try:
        _events, results = await play(Chosen(folder, home), "grep -r FAR .", "cat z/deep/far.txt")
    finally:
        locked.chmod(0o700)
    assert "FAR AWAY" not in results[0]
    assert "FAR AWAY" in results[1]


OPENS_ALL = [
    "grep -r CLOUD z | tee /dev/null",
    "cat $(find z -name '*.txt')",
    "find z -type f | xargs cat",
    "for f in z/*; do cat $f; done",
    "cp -r z sub/c",
]


@pytest.fixture
def cloud(folder, monkeypatch):
    (folder / "z").mkdir()
    (folder / "z" / "far.txt").write_text("CLOUD")
    inode = os.lstat(folder / "z" / "far.txt").st_ino
    monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino == inode)


@pytest.mark.parametrize("mode", [*MODES, cow.MODE_FALLBACK])
@pytest.mark.parametrize("option", ["-d recurse", "-drecurse", "--directories=recurse"])
async def test_every_way_to_search_a_whole_folder_is_a_wide_read(
    folder, home, play, monkeypatch, cloud, mode, option
):
    _force(monkeypatch, mode)
    _events, results = await play(Chosen(folder, home), f"grep {option} CLOUD z")
    assert "CLOUD" not in results[0] and "[exit code 0]" not in results[0]


@pytest.mark.parametrize("command", OPENS_ALL)
async def test_the_card_says_what_a_command_without_a_copy_may_download(
    folder, home, play, monkeypatch, cloud, command
):
    _force(monkeypatch, cow.MODE_FALLBACK)
    events, _results = await play(Chosen(folder, home), command)
    sentences = [s["key"] for s in events[-1]["calls"][0]["explanation"]["sentences"]]
    assert sentences == ["unknown", "may_download"]


@pytest.mark.parametrize("case", ["nothing online", "allowed", "not seen whole", "a copy"])
async def test_the_card_speaks_of_downloads_only_when_there_may_be_some(
    folder, home, play, monkeypatch, case
):
    looked = []
    holds = cow.holds_online
    monkeypatch.setattr(cow, "holds_online", lambda *a, **k: looked.append(1) or holds(*a, **k))
    if case == "not seen whole":
        monkeypatch.setattr(session_module, "ONLINE_LOOK_S", 0.0)
    _force(monkeypatch, MODES[-1] if case == "a copy" else cow.MODE_FALLBACK)
    store = _Store(mode=MODE_NEVER_ASK) if case == "allowed" else None
    events, _results = await play(Chosen(folder, home, store), "rm -r sub")
    if case == "allowed":
        assert not (folder / "sub").exists() and not looked  # nobody to tell
        return
    keys = [s["key"] for s in events[-1]["calls"][0]["explanation"]["sentences"]]
    assert ("may_download" in keys) is (case == "not seen whole")


@pytest.mark.parametrize(
    "command,wide",
    [
        ("ls *.txt", False),
        ("ls sub/*.txt | head -3", False),
        ("find . -name *.txt", False),
        ("[ -d sub ] && ls sub", False),
        ("echo done?", False),
        ("stat *.txt; du -s *; basename *.txt", False),
        ("ls *.txt; cat report.txt", False),
        ("cat *.txt", True),
        ("cat {report,other}.txt", True),
        ("ls; head -1 sub/*", True),
        ("grep -r x .", True),
        ("grep -d recurse x sub", True),
        ("grep -id recurse x sub", True),
        ("egrep --directories recurse x sub", True),
        ("grep x report.txt", False),
        ("wc --files0-from=list", True),
        ("diff -r sub other", True),
        ("rg x", True),
    ],
)
def test_which_reads_open_files_they_do_not_name(command, wide):
    from bashkit import Bash

    assert reads_widely(command, Bash().analyze(command)) is wide


async def test_a_large_folder_is_listed_by_a_glob(folder, home, play, monkeypatch):
    _force(monkeypatch, cow.MODE_FALLBACK)
    monkeypatch.setattr(session_module, "ONLINE_LOOK_S", 0.0)
    _events, results = await play(Chosen(folder, home), "ls *.txt", "[ -d sub ] && ls sub")
    assert "report.txt" in results[0] and "notes.txt" in results[1]


# ------------------------------------------------- two at once


async def test_two_conversations_in_one_folder_take_their_turn(folder, home):
    """Both rewrite the same file from what they read: neither loses the
    other's line."""
    stores = [_Store(mode=MODE_NEVER_ASK), _Store(mode=MODE_NEVER_ASK)]
    turns = [Chosen(folder, home, s).turn for s in stores]
    turns.append(Chosen(folder / "sub", home, _Store(mode=MODE_NEVER_ASK)).turn)
    commands = [
        "cat report.txt > /tmp/r; sleep 0.3; echo one >> /tmp/r; cat /tmp/r > report.txt",
        "cat report.txt > /tmp/r; sleep 0.3; echo two >> /tmp/r; cat /tmp/r > report.txt",
        "echo more >> notes.txt",
    ]
    try:
        await asyncio.gather(
            *(t.call(c, f"c{i}", {}) for i, (t, c) in enumerate(zip(turns, commands)))
        )
    finally:
        for t in turns:
            t.end_run()
    assert sorted((folder / "report.txt").read_text().splitlines()) == [
        "one",
        "the user's report",
        "two",
    ]
    assert (folder / "sub" / "notes.txt").read_text() == "notes\nmore\n"
    await mirrors.drain(timeout=10)


async def test_a_stopped_commands_restore_spares_a_nested_folders_change(folder):
    R0 = cow.scan(folder)
    done = []
    pending = mirrors.PendingRestore(folder, R0, lambda f, r, t, skip: done.append(skip), 0)
    mirrors.add_restore(pending)
    try:
        mirrors.note_applied(folder / "sub", {"notes.txt"})
    finally:
        assert mirrors.take_restore(pending)
    pending.run()
    assert done == [frozenset({"sub/notes.txt"})]


@pytest.mark.parametrize("command", ["rm report.txt", "echo v2 > report.txt"])
async def test_nothing_is_applied_when_the_trash_would_lose_it(
    folder, home, play, monkeypatch, fake_trash, command
):
    """Even in Never ask: the Trash is what makes a delete safe there."""
    from src.utils import trash

    monkeypatch.setattr(trash, "keeps", lambda place, size: size < 5)
    shell = Chosen(folder, home, _Store(mode=MODE_NEVER_ASK))
    _events, results = await play(shell, command, "mv report.txt sub/")
    assert "lost for good" in results[0]
    assert (folder / "sub" / "report.txt").read_text() == "the user's report\n"
    assert fake_trash.items == []
