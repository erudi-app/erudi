"""Folders the shell may not read or write (#541): the user's own, or locked
by the command itself. On macOS the mirror clones their modes and flags, on
Linux it takes them. Whatever the lock: no exception reaches the turn, no
mirror stays behind, and no folder of the user's has its mode changed.
"""

# ruff: noqa: F811 -- the fixtures imported from test_shell_turns
from __future__ import annotations

import os
import stat

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.permissions import MODE_NEVER_ASK
from src.agents.runner import AgentRunner
from src.shell import cow, mirrors
from src.shell import session as session_module
from tests.test_shell_turns import (  # noqa: F401
    Shell,
    _bash,
    _engine,
    _model,
    _Store,
    _tool_results,
    _turn,
    home,
)

pytestmark = pytest.mark.unit

MODES = ["hardlinks"] + (["clone"] if cow.clone_supported() else [])
posix = pytest.mark.skipif(os.name == "nt", reason="a folder has no POSIX mode on Windows")


def _modes(folder) -> dict:
    """Every folder's and file's mode, unlocking nothing: a locked folder's
    own mode is read from its parent."""
    out = {}
    for base, dirs, files in os.walk(folder):
        for name in dirs + files:
            path = os.path.join(base, name)
            try:
                out[os.path.relpath(path, folder)] = stat.S_IMODE(os.lstat(path).st_mode)
            except PermissionError:
                pass  # a folder that lists its names and refuses the rest
    return out


@pytest.fixture
def unlocked_after(tmp_path):
    """pytest deletes its folders later: nothing stays locked in them."""
    yield
    for _ in range(4):  # one more level can be listed each time
        for base, dirs, files in os.walk(tmp_path):
            for name in dirs + files:
                path = os.path.join(base, name)
                if hasattr(os, "chflags"):
                    os.chflags(path, 0, follow_symlinks=False)
                if name in dirs and not os.path.islink(path):
                    os.chmod(path, 0o755)


async def _play(monkeypatch, home, mode, prepare, *commands):
    """A whole turn of ``commands`` that never asks: the shell, what the model
    read for each command, and the modes before and after."""
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: mode)
    _model(
        monkeypatch,
        *[AIMessage(content="", tool_calls=[_bash(c, f"c{i}")]) for i, c in enumerate(commands)],
        AIMessage("Done."),
    )
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    shell.user_file("keep.txt")
    prepare(shell)
    before = _modes(shell.folder)
    checkpointer = InMemorySaver()
    events = await _turn(AgentRunner(checkpointer=checkpointer), shell)
    assert [e["t"] for e in events][-1] == "answer", events
    await mirrors.drain(timeout=10)
    assert list(mirrors.mirrors_root().iterdir()) == []
    assert not [n for n in os.listdir(shell.folder) if n.startswith(".erudi-apply-")]
    results = [m.content for m in await _tool_results(checkpointer)]
    after = _modes(shell.folder)
    assert {p: after.get(p) for p in before} == before
    return shell, results


def _locked(name, mode):
    def prepare(shell):
        shell.user_file(f"{name}/mine.txt", "mine")
        os.chmod(shell.folder / name, mode)

    return prepare


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ["ro", "deep/er/ro"])
async def test_a_folder_that_cannot_be_written_stops_nothing(
    monkeypatch, home, unlocked_after, mode, name
):
    shell, results = await _play(
        monkeypatch,
        home,
        mode,
        _locked(name, 0o555),
        f"cat {name}/mine.txt && echo a > a.txt",
        "echo b > b.txt",
    )
    assert "mine" in results[0]
    assert [r.splitlines()[-1] for r in results] == ["[exit code 0]"] * 2
    assert (shell.folder / "a.txt").read_text() == "a\n"
    assert (shell.folder / "b.txt").read_text() == "b\n"
    assert (shell.folder / name / "mine.txt").read_text() == "mine"


@posix
@pytest.mark.parametrize("mode", MODES)
async def test_the_command_meets_the_lock_a_folder_really_has(
    monkeypatch, home, unlocked_after, mode
):
    # The mirror keeps the folder's mode: the command fails there as it would
    # on the folder, instead of passing and failing at the apply.
    shell, results = await _play(
        monkeypatch, home, mode, _locked("ro", 0o555), "rm ro/mine.txt", "echo x > ro/n.txt"
    )
    assert not any(r.endswith("[exit code 0]") for r in results), results
    assert os.listdir(shell.folder / "ro") == ["mine.txt"]


@posix
@pytest.mark.parametrize("mode", MODES)
async def test_a_folder_that_cannot_be_moved_stays_and_the_model_is_told(
    monkeypatch, home, unlocked_after, mode
):
    shell, results = await _play(
        monkeypatch, home, mode, _locked("ro", 0o555), "echo n > n.txt && mkdir d && mv ro d/ro"
    )
    assert (shell.folder / "ro" / "mine.txt").read_text() == "mine"
    assert not results[0].endswith("[exit code 0]")
    # All or nothing, unless the command itself failed on the mirror.
    if "Not applied" in results[0]:
        assert not (shell.folder / "n.txt").exists()


@posix
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("lock", [0o000, 0o333, 0o444])
@pytest.mark.parametrize("name", ["secret", "deep/secret"])
async def test_a_folder_that_cannot_be_read_refuses_the_command_and_says_which(
    monkeypatch, home, unlocked_after, mode, lock, name
):
    shell, results = await _play(
        monkeypatch, home, mode, _locked(name, lock), "echo a > a.txt", "rm -rf ."
    )
    assert all(r.startswith("Not run: ") and f'"{name}"' in r for r in results), results
    assert not any(str(home) in r for r in results)  # no path of the computer
    assert (shell.folder / "keep.txt").exists() and not (shell.folder / "a.txt").exists()


@posix
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("lock", ["000", "333", "444", "555"])
@pytest.mark.parametrize("target", ["d", "d/e", "."])
async def test_a_folder_the_command_locks_stops_nothing(
    monkeypatch, home, unlocked_after, mode, lock, target
):
    shell, results = await _play(
        monkeypatch,
        home,
        mode,
        lambda shell: shell.user_file("d/e/mine.txt", "mine"),
        f"echo a > a.txt; mkdir made; chmod {lock} made; chmod {lock} {target}",
        "echo b > b.txt; cat d/e/mine.txt",
    )
    # The first command is applied whole, the real folders keep their modes
    # and the next command finds them open.
    assert (shell.folder / "a.txt").read_text() == "a\n"
    assert (shell.folder / "made").is_dir()
    assert (shell.folder / "b.txt").read_text() == "b\n"
    assert "mine" in results[1]
    if target != ".":
        assert f"chmod had no effect on the folder {target}" in results[0]


@posix
@pytest.mark.parametrize("mode", MODES)
async def test_a_command_that_locks_the_folder_and_is_refused_changes_nothing(
    monkeypatch, home, unlocked_after, mode
):
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: mode)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm keep.txt; chmod 000 d", "c1")]),
    )
    shell = Shell(home, _Store())
    shell.user_file("keep.txt")
    shell.user_file("d/mine.txt")
    before = _modes(shell.folder)
    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)
    assert events[-1]["t"] == "approval_request"
    await mirrors.drain(timeout=10)
    assert list(mirrors.mirrors_root().iterdir()) == []
    assert _modes(shell.folder) == before


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="the Finder's lock is macOS's")
@pytest.mark.parametrize("name", ["d/mine.txt", "d", "keep.txt"])
async def test_what_the_finder_locked_stays_locked_and_leaves_no_mirror(
    monkeypatch, home, unlocked_after, name
):
    def lock(shell):
        shell.user_file("d/mine.txt", "mine")
        os.chflags(shell.folder / name, stat.UF_IMMUTABLE)

    shell, results = await _play(
        monkeypatch, home, "clone", lock, "echo a > a.txt", f"rm -rf {name}"
    )
    assert (shell.folder / "a.txt").read_text() == "a\n"
    assert (shell.folder / name).exists()
    assert os.lstat(shell.folder / name).st_flags & stat.UF_IMMUTABLE
    assert not results[1].endswith("[exit code 0]")


@pytest.mark.parametrize("lock", [0o000, 0o555])
def test_the_start_sweep_deletes_a_mirror_with_locked_folders(home, unlocked_after, lock):
    left = mirrors.new_mirror_dir()
    (left / "d" / "e").mkdir(parents=True)
    (left / "d" / "e" / "f.txt").write_text("x")
    os.chmod(left / "d" / "e", lock)
    os.chmod(left / "d", lock)
    os.chmod(left, lock)

    assert mirrors.sweep_at_start() == 1

    assert not left.exists()


@posix
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "command, note",
    [
        ("echo a > x; chmod 000 x", "x"),
        ("echo a > x; chmod 200 x", "x"),
        ("chmod 000 keep.txt", "keep.txt"),
        ("mv keep.txt k2.txt; chmod 000 k2.txt", "k2.txt"),
        ("mkdir n; echo a > n/x; chmod 000 n/x", "n/x"),
    ],
)
async def test_a_command_cannot_lock_the_shell_with_a_file_nobody_reads(
    monkeypatch, home, unlocked_after, mode, command, note
):
    # On a clone, one unreadable file refuses every later command, the chmod
    # that would undo it included.
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: mode)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash(command, "c1")]),
        AIMessage(content="", tool_calls=[_bash(f"cat {note}; chmod 644 {note}", "c2")]),
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    shell.user_file("keep.txt")
    await _turn(AgentRunner(checkpointer=checkpointer), shell)
    first, second = [m.content for m in await _tool_results(checkpointer)]
    assert f"Note: {note} stays readable" in first
    assert second.endswith("[exit code 0]"), second
    assert stat.S_IMODE(os.stat(shell.folder / note).st_mode) == 0o644


@posix
@pytest.mark.parametrize("mode", MODES)
async def test_a_file_made_read_only_is_kept_so_and_can_be_undone(monkeypatch, home, mode):
    # Taking the right to write is the command's to do: it locks nothing.
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: mode)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo a > x; chmod 444 x keep.txt", "c1")]),
        AIMessage("Done."),
        AIMessage(content="", tool_calls=[_bash("chmod 644 x keep.txt && echo b > x", "c2")]),
        AIMessage("Done."),
    )
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    shell.user_file("keep.txt")
    runner = AgentRunner(checkpointer=InMemorySaver())
    await _turn(runner, shell)
    modes = [stat.S_IMODE(os.stat(shell.folder / n).st_mode) for n in ("x", "keep.txt")]
    assert modes == [0o444, 0o444]
    await _turn(runner, shell)
    assert (shell.folder / "x").read_text() == "b\n"


@posix
@pytest.mark.parametrize("mode", MODES)
async def test_a_file_the_user_made_unreadable_keeps_its_mode(
    monkeypatch, home, unlocked_after, mode
):
    shell, results = await _play(
        monkeypatch,
        home,
        mode,
        lambda s: os.chmod(s.user_file("secret.txt"), 0o000),
        "ls; touch secret.txt",
    )
    assert "Note" not in results[0]
