"""A file of the work folder open in another program (#541).

Windows keeps such a file from being moved, replaced or deleted. Whatever
the command: the turn goes on, the file stays as it is, nothing is half
applied, and the model reads which file is open.
"""

# ruff: noqa: F811 -- the fixtures imported from test_shell_turns
from __future__ import annotations

import contextlib
import os
import subprocess
import sys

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

windows = pytest.mark.skipif(os.name != "nt", reason="only Windows keeps an open file in place")
# How another program holds the file: Python's open(); Word (others may read
# it); a program that shares nothing.
HOLDS = ["open", "word", "nothing-shared"]


@contextlib.contextmanager
def _held(path, how):
    if how == "open":
        with open(path, "r+b"):
            yield
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        wintypes.DWORD, wintypes.HANDLE,
    ]  # fmt: skip
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    share = 0x1 if how == "word" else 0
    handle = kernel32.CreateFileW(str(path), 0xC0000000, share, None, 3, 0x80, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        kernel32.CloseHandle(handle)


def _tree(folder):
    return sorted(
        os.path.relpath(os.path.join(b, n), folder) for b, d, f in os.walk(folder) for n in d + f
    )


async def _play(monkeypatch, shell, *commands):
    _model(
        monkeypatch,
        *[AIMessage(content="", tool_calls=[_bash(c, f"c{i}")]) for i, c in enumerate(commands)],
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    events = await _turn(AgentRunner(checkpointer=checkpointer), shell)
    assert events[-1]["t"] == "answer" and "Done." in events[-1]["text"], events
    return [m.content for m in await _tool_results(checkpointer)]


@windows
@pytest.mark.parametrize("how", HOLDS)
async def test_an_open_file_the_command_leaves_alone_stops_nothing(monkeypatch, home, how):
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    report = shell.user_file("docs/report.docx", "months of work")
    with _held(report, how):
        results = await _play(
            monkeypatch, shell, "ls docs", "cd docs && echo a > a.txt", "echo b > b.txt; pwd"
        )
        await mirrors.drain(timeout=10)
        assert list(mirrors.mirrors_root().iterdir()) == []
    assert "report.docx" in results[0]
    assert all(r.endswith("[exit code 0]") for r in results), results
    assert "/workspace/docs" in results[2]
    assert (shell.folder / "docs" / "a.txt").read_text() == "a\n"
    assert (shell.folder / "docs" / "b.txt").read_text() == "b\n"
    assert report.read_text() == "months of work"


@windows
@pytest.mark.parametrize("how", HOLDS)
@pytest.mark.parametrize(
    "command",
    [
        "echo x > docs/report.docx",
        "cp other.txt docs/report.docx",
        "mv other.txt docs/report.docx",
        "mv docs/report.docx r2.docx",
        "rm -f docs/report.docx",
        "rm -r docs",
        "mv docs d2",
        "echo n > n.txt; mv other.txt o2.txt; rm docs/notes.txt docs/report.docx",
    ],
)
async def test_an_open_file_the_command_touches_stays_and_the_model_is_told(
    monkeypatch, home, fake_trash, how, command
):
    # Under the default rules: no card for what cannot be done.
    shell = Shell(home, _Store())
    report = shell.user_file("docs/report.docx", "months of work")
    shell.user_file("docs/notes.txt", "notes")
    shell.user_file("other.txt", "other")
    before = _tree(shell.folder)
    with _held(report, how):
        (result,) = await _play(monkeypatch, shell, command)
    assert result.startswith("Not applied: docs/report.docx is open in another program"), result
    # Nothing half applied, no apply folder, nothing in the Trash.
    assert _tree(shell.folder) == before and fake_trash.items == []
    assert report.read_text() == "months of work"
    assert (shell.folder / "other.txt").read_text() == "other"


@windows
async def test_a_file_opened_while_the_command_is_applied_rolls_everything_back(
    monkeypatch, home, fake_trash
):
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    report = shell.user_file("report.docx", "months of work")
    shell.user_file("other.txt", "other")
    before = _tree(shell.folder)
    seen = []
    real = cow.held_open

    def late(path):
        # Word opens it right after the command was measured.
        if not seen:
            seen.append(open(report, "r+b"))
            return False
        return real(path)

    monkeypatch.setattr(cow, "held_open", late)
    try:
        (result,) = await _play(
            monkeypatch, shell, "mv other.txt o2.txt; echo n > n.txt; rm report.docx"
        )
    finally:
        seen[0].close()
    assert "Not applied: report.docx is open in another program" in result
    assert _tree(shell.folder) == before and fake_trash.items == []
    assert report.read_text() == "months of work"


async def test_an_open_file_is_named_on_every_system(monkeypatch, home, fake_trash):
    # The same path, the lock simulated.
    monkeypatch.setattr(cow, "held_open", lambda path: os.path.basename(path) == "report.docx")
    shell = Shell(home, _Store())
    shell.user_file("docs/report.docx", "months of work")
    results = await _play(monkeypatch, shell, "rm -r docs", "cat docs/report.docx")
    assert results[0].startswith("Not applied: docs/report.docx is open in another program")
    assert "months of work" in results[1] and fake_trash.items == []


@pytest.mark.parametrize("mode", ["hardlinks"] + (["clone"] if cow.clone_supported() else []))
async def test_a_mirror_that_cannot_be_emptied_is_left_and_the_shell_goes_on(
    monkeypatch, home, caplog, mode
):
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: mode)
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    shell.user_file("d/report.docx", "months of work")
    shell.user_file("report.docx", "months of work")
    real_rename, real_unlink = os.rename, os.unlink
    stuck = [True]

    def refuse(real):
        def call(path, *a, **k):
            if stuck[0] and "mirrors" in str(path) and os.path.basename(path) == "report.docx":
                raise PermissionError(13, "used by another process (simulated)", str(path))
            return real(path, *a, **k)

        return call

    monkeypatch.setattr(os, "rename", refuse(real_rename))
    monkeypatch.setattr(os, "unlink", refuse(real_unlink))
    with caplog.at_level("WARNING"):
        results = await _play(
            monkeypatch, shell, "cd d && echo a > a.txt", "echo b > b.txt; pwd", "ls"
        )
    assert "/workspace/d" in results[1] and "b.txt" in results[2]
    assert (shell.folder / "d" / "a.txt").exists() and (shell.folder / "d" / "b.txt").exists()
    assert (shell.folder / "report.docx").read_text() == "months of work"
    warned = [r for r in caplog.records if "mirror" in r.getMessage().lower()]
    assert 1 <= len(warned) <= 3

    # Once the file is let go, the next release deletes what was left.
    stuck[0] = False
    await _play(monkeypatch, shell, "ls")
    await mirrors.drain(timeout=10)
    assert list(mirrors.mirrors_root().iterdir()) == []


@pytest.mark.skipif(sys.platform != "darwin", reason="an access list that refuses to delete")
async def test_a_file_that_refuses_to_be_deleted_never_fails_the_turn(monkeypatch, home):
    # A real refusal, on a hard-link mirror: its name shares the file's list.
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: "hardlinks")
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    kept = shell.user_file("kept.txt", "mine")
    subprocess.run(["chmod", "+a", "everyone deny delete", str(kept)], check=True)
    try:
        results = await _play(monkeypatch, shell, "echo a > a.txt", "ls")
        assert "a.txt" in results[1] and kept.read_text() == "mine"
    finally:
        subprocess.run(["chmod", "-N", str(kept)], check=True)
    await _play(monkeypatch, shell, "ls")
    await mirrors.drain(timeout=10)
    assert list(mirrors.mirrors_root().iterdir()) == []
