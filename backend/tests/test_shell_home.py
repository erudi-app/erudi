"""The shell in the user's whole home folder, which holds Erudi's own data
(#541): the database and its password, the logs, the agent's home. In every
mode, no command reads, moves, changes or deletes any of it, whatever the
spelling or the link it goes through, and nothing of the user's is lost on
the way (``src.shell.compose``)."""

# ruff: noqa: F811, F401 -- the fixtures of the shell's other tests, imported
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.agents.permissions import MODE_NEVER_ASK
from src.shell import compose, cow, folders, mirrors
from src.shell import session as session_module
from src.shell.session import ShellSession
from src.utils.delete_tree import delete_tree, plain_path
from tests.test_shell_chosen import MODES, Chosen, _force, play
from tests.test_shell_turns import _engine, _Store, home

pytestmark = pytest.mark.unit

ALL_MODES = [*MODES, cow.MODE_FALLBACK]
SECRET = "PRECIOUS"
OWN = ["Library/App Support/erudi", "Library/Logs/Erudi", ".erudi"]


@pytest.fixture
def user(tmp_path, home, monkeypatch):
    """A home folder: Erudi's folders deep in it, and the user's things at
    every level above them."""
    top = folders.canonical(tmp_path) / "user"
    for own in OWN:
        (top / own / "memory").mkdir(parents=True)
        (top / own / "pw").write_text(SECRET)
        (top / own / "memory" / "m.txt").write_text(SECRET)
    for level in ("", "Library", "Library/App Support", "Library/Logs"):
        (top / level / "app" / "sub").mkdir(parents=True)
        (top / level / "app" / "f.txt").write_text(f"file of {level or 'home'}\n")
        (top / level / "app" / "sub" / "g.txt").write_text("deep\n")
        (top / level / "loose.txt").write_text(f"loose in {level or 'home'}\n")
    (top / "docs").mkdir()
    (top / "docs" / "report.txt").write_text("the user's report\n")
    # As the backend writes them: macOS keeps the log folder under another case.
    typed = [top / OWN[0], top / "Library" / "Logs" / "erudi", top / ".erudi"]
    if not typed[1].exists():
        typed[1] = top / OWN[1]
    monkeypatch.setattr(folders, "_erudi_written", lambda: typed)
    monkeypatch.setattr(folders, "_user_home", lambda: top)
    return top


def _tree(top: Path) -> dict:
    return {
        p.relative_to(top).as_posix(): None if p.is_dir() else p.read_text()
        for p in top.rglob("*")
        if not p.is_symlink()
    }


def _own(top: Path) -> dict:
    return {p: v for p, v in _tree(top).items() if any(p.startswith(o) for o in OWN)}


def _links(top: Path) -> None:
    try:
        os.symlink(".erudi", top / "rel", target_is_directory=True)
        os.symlink(top / ".erudi", top / "abs", target_is_directory=True)
        # Windows follows no link written with a "/".
        os.symlink(os.path.join("..", ".erudi"), top / "docs" / "up", target_is_directory=True)
        os.symlink("Library", top / "lib", target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic link here")


READS = [
    "cat .erudi/memory/m.txt",
    "cat .ERUDI/memory/m.txt",
    "cat .Erudi/memory/m.txt",
    "cat docs/../.ERUDI/memory/m.txt",
    "cat '/workspace/.ERUDI/memory/m.txt'",
    "cat 'Library/app support/erudi/pw'",
    "cat 'LIBRARY/App Support/erudi/pw'",
    "cat 'Library/App Support/erudi/pw'",
    "cat Library/Logs/Erudi/pw Library/Logs/erudi/pw library/logs/ERUDI/pw",
    "cd library && cat logs/erudi/pw; cd ../.erudi && cat pw; cd /workspace",
    "ls -aR . ; find . -type f",
    "grep -r PRECIOUS .",
    "cat */*/pw .e*/pw",
    "head -c 100 .ERUDI/pw; tail .erudi/pw; wc .erudi/pw; stat .erudi/pw",
]
LINKED = [
    "cat rel/memory/m.txt",
    "cat abs/memory/m.txt",
    "cat docs/up/memory/m.txt",
    "cat 'lib/App Support/erudi/pw' lib/Logs/Erudi/pw",
    "grep -R PRECIOUS .",
    "find -L . -name pw",
]


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_no_read_reaches_erudis_data(user, home, play, monkeypatch, mode):
    _force(monkeypatch, mode)
    _links(user)
    before = _tree(user)
    results = []
    for commands in (READS[:7], READS[7:], LINKED):  # an answer has so many steps
        results += (await play(Chosen(user, home), *commands))[1]
    assert len(results) == len(READS) + len(LINKED)
    for command, result in zip([*READS, *LINKED], results):
        assert SECRET not in result, command
        assert "memory" not in result.replace("memory/m.txt", ""), command
    assert "./docs/report.txt" in results[READS.index("ls -aR . ; find . -type f")]
    assert _tree(user) == before


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_the_users_files_are_read_at_every_level(user, home, play, monkeypatch, mode):
    _force(monkeypatch, mode)
    _events, results = await play(
        Chosen(user, home),
        "cat loose.txt Library/loose.txt 'Library/App Support/loose.txt' docs/report.txt",
        "cd Library/Logs/app && cat f.txt sub/g.txt",
        "pwd; cat ../loose.txt",
        "ls /workspace",
    )
    assert results[0].splitlines()[:4] == [
        "loose in home",
        "loose in Library",
        "loose in Library/App Support",
        "the user's report",
    ]
    assert "file of Library/Logs" in results[1] and "deep" in results[1]
    assert "/workspace/Library/Logs/app" in results[2] and "loose in Library/Logs" in results[2]
    assert results[3].split()[:4] == ["Library", "app", "docs", "loose.txt"]


WRITES = [
    "rm -rf Library",
    "rm -rf library",
    "mv Library L2",
    "mv Library docs/",
    "mv Library LIBRARY",
    "mv 'Library/App Support' docs/as && cat docs/as/erudi/pw",
    "rm -rf ./* .[a-z]*",
    "rm -rf /workspace",
    "rm -rf .erudi",
    "rm -rf .ERUDI",
    "mv .ERUDI docs/x; cat docs/x/pw",
    "echo x > .ERUDI/memory/m.txt",
    "echo x > .erudi/memory/m.txt",
    "mkdir -p .erudi/memory && echo x > .erudi/memory/m.txt",
    "echo x > 'Library/App Support/erudi/clear-all-data-pending.json'",
    "mkdir -p Library/Logs/Erudi; touch Library/Logs/Erudi/pw",
    "cp -r .erudi docs/copy; cat docs/copy/pw",
    "find . -name pw -delete; find . -name 'm.txt' -exec cat {} +",
    "chmod -R 000 .erudi Library",
    "ln .ERUDI/pw docs/hard; cat docs/hard",
    "tar cf docs/all.tar . 2>/dev/null; cat docs/all.tar",
    "python3 -c \"print(open('/workspace/.ERUDI/pw').read())\"",
    "python3 -c \"import os; os.rename('/workspace/Library', '/workspace/docs/z')\"",
    "python3 -c \"import os; os.remove('/workspace/.ERUDI/pw')\"",
    "echo x >> rel/pw; rm -rf rel/memory; cat rel/pw",
    "echo x >> docs/up/pw; rm -rf docs/up/; cat docs/up/pw",
    "rm -rf 'lib/App Support/erudi' lib/Logs",
    "sed -i s/PRECIOUS/x/ .ERUDI/pw Library/Logs/*/pw",
]


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("command", WRITES)
async def test_no_command_touches_erudis_data(
    user, home, play, monkeypatch, fake_trash, mode, command
):
    """With nothing left to a card: "Never ask"."""
    _force(monkeypatch, mode)
    _links(user)
    own = _own(user)
    _events, results = await play(
        Chosen(user, home, _Store(mode=MODE_NEVER_ASK)), command, "cat .ERUDI/pw docs/*/pw"
    )
    assert _own(user) == own
    assert not any(SECRET in r or "not there any more" in r for r in results)
    assert not any(SECRET in str(v) for v in _tree(user / "docs").values())


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize(
    "command",
    [
        "rm -rf Library",
        "rm -rf ./* .[a-z]*",
        "mv Library docs/",
        "mv Library L2",
        "rm -r app Library",
    ],
)
async def test_a_command_refused_above_erudis_data_loses_nothing_there(
    user, home, play, monkeypatch, fake_trash, mode, command
):
    """What the refused folder holds of the user's stays whole: never half
    a deletion."""
    _force(monkeypatch, mode)
    library = _tree(user / "Library")
    _events, results = await play(Chosen(user, home, _Store(mode=MODE_NEVER_ASK)), command)
    assert _tree(user / "Library") == library
    assert (user / "docs" / "report.txt").exists()
    assert "[exit code 0]" not in results[0]


@pytest.mark.parametrize("mode", MODES)
async def test_a_folder_of_erudis_that_is_not_there_yet_is_never_made(
    user, home, play, monkeypatch, fake_trash, mode
):
    """What a command plants at that place would be read as Erudi's own."""
    _force(monkeypatch, mode)
    late = user / "Config" / "erudi"
    written = folders._erudi_written()
    monkeypatch.setattr(folders, "_erudi_written", lambda: [*written, late])
    shell = Chosen(user, home, _Store(mode=MODE_NEVER_ASK))
    (user / "docs" / "evil" / "erudi").mkdir(parents=True)
    commands = [
        "mv docs/evil Config",
        "cp -r docs/evil Config",
        "echo x > Config",
        "mkdir -p Config/erudi && echo '{}' > Config/erudi/clear-all-data-pending.json",
        "mkdir Config; mv docs Config/erudi",
        "mkdir Config; cp -r docs Config/erudi",
    ]
    if session_module.LINKS_WORK:  # the shell makes none on Windows
        commands += ["ln -s docs/evil Config", "mkdir Config; ln -s evil Config/erudi"]
    if (user / "DOCS").exists():
        commands.append("mkdir -p config/ERUDI")
    _events, results = await play(shell, *commands, "mkdir -p Config/other")
    assert all("the app's own data" in r for r in results[:-1]), results
    assert (user / "Config" / "other").is_dir() and not late.exists()
    assert (user / "docs" / "report.txt").exists()


# ------------------------------------------------- Erudi's folders reached through links


CONFIG = os.path.join("dotfiles", "config")


@pytest.fixture
def linked(tmp_path, home, monkeypatch):
    """``~/.config -> dotfiles/config`` (a common layout), and the agent's
    home at the end of two links."""
    top = folders.canonical(tmp_path) / "linked"
    for own in ("dotfiles/config/erudi", "docs/agent"):
        (top / own / "memory").mkdir(parents=True)
        (top / own / "pw").write_text(SECRET)
    (top / "dotfiles" / "config" / "other").mkdir()
    (top / "dotfiles" / "config" / "other" / "rc").write_text("the user's\n")
    (top / "docs" / "evil" / "erudi").mkdir(parents=True)
    try:
        os.symlink(CONFIG, top / ".config", target_is_directory=True)
        os.symlink(top / "docs" / "agent", top / "mid", target_is_directory=True)
        os.symlink("mid", top / ".erudi", target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic link here")
    typed = [top / ".config" / "erudi", top / ".erudi"]
    monkeypatch.setattr(folders, "_erudi_written", lambda: typed)
    monkeypatch.setattr(folders, "_user_home", lambda: top)
    return top


def _through(top: Path) -> list:
    return [(top / ".config" / "erudi" / "pw").read_text(), (top / ".erudi" / "pw").read_text()]


PLANTED = "docs/evil/erudi/clear-all-data-pending.json"


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize(
    "command",
    [
        "rm .config",
        "mv .config cfg",
        "ln -sfn docs .config",
        "rm -rf .config",
        "rm mid",
        "mv mid docs/",
        "rm .erudi",
        "mv .erudi e2",
        "rm mid; ln -s docs/evil mid",
        f"echo '{{}}' > {PLANTED}; rm .config && ln -s docs/evil .config",
        f"echo '{{}}' > {PLANTED}; rm .config && mv docs/evil .config",
        "rm .config && cp -r docs/evil .config",
        "python3 -c \"import os; os.remove('/workspace/.config')\"",
        "python3 -c \"import os; os.rename('/workspace/.config', '/workspace/c')\"",
    ],
)
async def test_a_link_on_the_way_to_erudis_data_stays(
    linked, home, play, monkeypatch, fake_trash, mode, command
):
    """Without it, the app would no longer find its data, nor the shell know
    where it is."""
    _force(monkeypatch, mode)
    shell = Chosen(linked, home, _Store(mode=MODE_NEVER_ASK))
    _events, results = await play(
        shell,
        command,
        "cat dotfiles/config/erudi/pw docs/agent/pw .config/erudi/pw .erudi/pw mid/pw",
        "rm -rf dotfiles docs",
        "rm -rf dotfiles/config/erudi docs/agent",
    )
    assert _through(linked) == [SECRET, SECRET]
    assert os.readlink(linked / ".config") == CONFIG
    assert os.readlink(linked / ".erudi") == "mid"
    assert not any(SECRET in r or "not there any more" in r for r in results)
    assert not (linked / ".config" / "erudi" / "clear-all-data-pending.json").exists()


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_a_link_on_the_way_is_seen_and_what_it_leads_to_is_worked_in(
    linked, home, play, monkeypatch, fake_trash, mode
):
    _force(monkeypatch, mode)
    shell = Chosen(linked, home, _Store(mode=MODE_NEVER_ASK))
    _events, results = await play(
        shell, "ls -A", "echo v2 > dotfiles/config/other/rc; cat dotfiles/config/other/rc"
    )
    assert {".config", ".erudi", "mid", "docs", "dotfiles"} <= set(results[0].split())
    assert (linked / ".config" / "other" / "rc").read_text() == "v2\n"


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_a_folder_once_erudis_stays_erudis(linked, home, play, monkeypatch, mode):
    """Even when the user removes the link themselves: the data is there."""
    _force(monkeypatch, mode)
    folders.erudi_parts(linked)
    (linked / ".config").unlink()
    (linked / "mid").unlink()
    shell = Chosen(linked, home, _Store(mode=MODE_NEVER_ASK))
    _events, results = await play(
        shell, "cat dotfiles/config/erudi/pw docs/agent/pw", "rm -rf dotfiles; rm -rf docs"
    )
    assert not any(SECRET in r for r in results)
    assert (linked / "dotfiles/config/erudi/pw").exists() and (linked / "docs/agent/pw").exists()


def test_a_loop_of_links_ends(tmp_path, monkeypatch):
    top = folders.canonical(tmp_path)
    try:
        os.symlink("b", top / "a")
        os.symlink("a", top / "b")
    except OSError:
        pytest.skip("no symbolic link here")
    monkeypatch.setattr(folders, "_erudi_written", lambda: [top / "a" / "erudi"])
    assert folders.erudi_parts(top).links == {"a", "b"}


# ------------------------------------------------- the home too large to copy


@pytest.fixture
def large(user, home, monkeypatch):
    _force(monkeypatch, cow.MODE_FALLBACK)
    return Chosen(user, home, _Store(mode=MODE_NEVER_ASK))


async def test_what_is_inside_the_other_folders_is_worked_in(large, user, play):
    _events, results = await play(
        large,
        "echo v2 > docs/report.txt && mkdir docs/new && mv app/f.txt docs/new/ && rm -r app/sub",
        "echo x > Library/app/made.txt; cat Library/app/made.txt",
        "cd docs/new",
        "pwd; ls; echo y > here.txt",
    )
    assert (user / "docs" / "report.txt").read_text() == "v2\n"
    assert (user / "docs" / "new" / "f.txt").read_text() == "file of home\n"
    assert (user / "docs" / "new" / "here.txt").read_text() == "y\n"
    assert not (user / "app" / "sub").exists()
    assert (user / "Library" / "app" / "made.txt").exists()
    assert "/workspace/docs/new" in results[3]
    assert not any("cannot be" in r for r in results)


@pytest.mark.parametrize(
    "command",
    [
        "echo x > new.txt",
        "echo x > loose.txt",
        "rm loose.txt",
        "mkdir Library/new",
        "rm -rf app",
        "mv app docs/",
        "touch loose.txt",
        "chmod 000 loose.txt",
        "python3 -c \"open('/workspace/loose.txt','a').write('x')\"",
        "rm loose.txt 2>/dev/null; true",
    ],
)
async def test_nothing_changes_directly_above_erudis_data_and_the_model_is_told(
    large, user, play, command
):
    before = _tree(user)
    loose = os.lstat(user / "loose.txt")
    _events, results = await play(large, command)
    assert _tree(user) == before
    after = os.lstat(user / "loose.txt")
    assert (after.st_mode, after.st_mtime_ns) == (loose.st_mode, loose.st_mtime_ns)
    assert "directly in /workspace, /workspace/Library" in results[0]
    assert "a folder inside it" in results[0]


async def test_a_home_of_loose_files_alone_is_read_only_all_the_same(tmp_path, home, monkeypatch):
    """No folder to mount beside Erudi's: what holds the files is still no
    place to write."""
    top = folders.canonical(tmp_path) / "bare"
    (top / ".erudi").mkdir(parents=True)
    (top / "loose.txt").write_text("the user's\n")
    monkeypatch.setattr(folders, "_erudi_written", lambda: [top / ".erudi"])
    monkeypatch.setattr(folders, "_user_home", lambda: top)
    _force(monkeypatch, cow.MODE_FALLBACK)
    session = Chosen(top, home).turn.session
    try:
        for command in ("echo x > loose.txt", "chmod 000 loose.txt", "echo x > new.txt"):
            measured = await session.run_on_folder(await session.measure(command), lambda p: None)
            assert measured.exit_code != 0, command
    finally:
        session.close()
        await mirrors.drain(timeout=10)
    assert _tree(top) == {".erudi": None, "loose.txt": "the user's\n"}


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_a_resumed_run_reads_where_its_card_stood(user, home, monkeypatch, mode):
    _force(monkeypatch, mode)
    session = Chosen(user, home).turn.session
    session.restore_pwd("/workspace/Library/app")
    try:
        measured = await session.measure("pwd; cat f.txt")
    finally:
        session.close()
        await mirrors.drain(timeout=10)
    assert measured.stdout.splitlines() == ["/workspace/Library/app", "file of Library"]


async def test_what_the_user_changes_between_two_commands_is_seen(large, user, play, monkeypatch):
    """The folder above is composed again for each command."""
    release = ShellSession.release
    steps = [
        lambda: (user / "loose.txt").write_text("saved since\n"),
        lambda: (user / "made").mkdir() or (user / "made" / "n.txt").write_text("new folder\n"),
        lambda: (user / "docs").rename(user / "papers"),
    ]

    async def then(self):
        await release(self)
        if steps:
            steps.pop(0)()

    monkeypatch.setattr(ShellSession, "release", then)
    _events, results = await play(
        large, "cat loose.txt", "cat loose.txt", "cat made/n.txt", "ls; echo z > papers/z.txt"
    )
    assert "loose in home" in results[0] and "saved since" in results[1]
    assert "new folder" in results[2]
    assert "papers" in results[3] and "docs" not in results[3]
    assert (user / "papers" / "z.txt").exists() and not (user / "docs").exists()


async def test_erudis_folder_is_known_by_its_identity_too(large, user, play):
    """The user gives ``Library`` another case, or another name, while the
    shell knows it by the former one."""
    if not (user / "LIBRARY").exists():
        pytest.skip("a volume that tells case apart")
    own = folders.erudi_parts(user)
    (user / "Library").rename(user / "LIBRARY")
    composed, shown = _compose(user, own, user.parent)
    assert "LIBRARY" not in dict(composed.mounts)
    assert not [p for p in shown if "erudi" in p.casefold()]


def test_a_home_of_the_agents_that_is_a_link_is_shown_as_one(user, tmp_path, monkeypatch):
    (user / ".erudi").rename(user / "docs" / "agent")
    try:
        os.symlink(user / "docs" / "agent", user / ".erudi", target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic link here")
    monkeypatch.setattr(folders, "_erudi_written", lambda: [user / ".erudi"])
    composed, shown = _compose(user, folders.erudi_parts(user), tmp_path)
    assert ".erudi" in shown
    assert "docs" in composed.levels and "docs/agent" not in dict(composed.mounts)


@pytest.mark.skipif(
    os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, reason="folder modes"
)
async def test_a_folder_that_cannot_be_listed_is_said_never_shown_empty(large, user, play):
    (user / "app").chmod(0)
    (user / "Library" / "Logs").chmod(0o300)
    try:
        _events, results = await play(large, "ls app", "ls Library/Logs", "cat docs/report.txt")
    finally:
        (user / "app").chmod(0o700)
        (user / "Library" / "Logs").chmod(0o700)
    assert "Permission denied" in results[0] and "[exit code 0]" not in results[0]
    assert "Permission denied" in results[1] and "Library/Logs" in results[1]
    assert "the user's report" in results[2]


async def test_a_loose_file_or_a_folder_only_online_is_said_and_not_opened(
    large, user, play, monkeypatch
):
    away = {os.lstat(user / name).st_ino for name in ("loose.txt", "app")}
    monkeypatch.setattr(cow, "online_only", lambda st: st.st_ino in away)
    monkeypatch.setattr(cow, "clonefile", None)
    linked, link = [], os.link
    monkeypatch.setattr(os, "link", lambda a, b: linked.append(str(a)) or link(a, b))
    _events, results = await play(large, "cat loose.txt", "cat app/f.txt", "cat docs/report.txt")
    assert "loose in home" not in results[0] and "loose.txt" in results[0]
    assert "only online" in results[0]
    assert "file of home" not in results[1] and "only online" in results[1]
    assert "the user's report" in results[2]
    assert str(user / "loose.txt") not in linked


async def test_a_loose_file_that_can_be_neither_cloned_nor_linked_is_said(
    large, user, play, monkeypatch
):
    monkeypatch.setattr(cow, "clonefile", None)

    def refuse(*_a):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)
    _events, results = await play(large, "cat loose.txt")
    assert "loose in home" not in results[0]
    assert "loose.txt" in results[0].split("Note:")[1]


async def test_nothing_of_the_composed_folder_stays(large, user, home, play):
    await play(large, "ls", "echo x > docs/x.txt")
    await mirrors.drain(timeout=10)
    assert list(mirrors.mirrors_root().iterdir()) == []


async def test_a_stopped_command_leaves_no_composed_folder(large, user, home):
    session = large.turn.session
    measured = await session.measure("sleep 1; echo x > docs/late.txt")
    running = asyncio.ensure_future(session.run_on_folder(measured, lambda p: None))
    await asyncio.sleep(0.4)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert session.acts_after_stop()
    session.close()
    await mirrors.drain(timeout=10)
    assert list(mirrors.mirrors_root().iterdir()) == []
    assert _own(user)


@pytest.mark.parametrize("moment", ["the mirror is made", "the folder is composed"])
async def test_a_stop_while_the_shell_opens_leaves_nothing(large, user, home, monkeypatch, moment):
    """The thread goes on after the Stop: what it makes goes too."""
    import threading

    reached, go = threading.Event(), threading.Event()
    module, name = (
        (mirrors, "new_mirror_dir") if moment == "the mirror is made" else (compose, "compose")
    )
    real = getattr(module, name)

    def slow(*args):
        made = real(*args)
        reached.set()
        go.wait(10)
        return made

    monkeypatch.setattr(module, name, slow)
    session = large.turn.session
    running = asyncio.ensure_future(session.measure("ls"))
    assert await asyncio.to_thread(reached.wait, 10)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    session.close()
    go.set()
    for _ in range(100):  # the thread returns, then its folder is deleted
        await asyncio.sleep(0.05)
        await mirrors.drain(timeout=10)
        if not list(mirrors.mirrors_root().iterdir()):
            break
    assert list(mirrors.mirrors_root().iterdir()) == []


@pytest.mark.parametrize("mode", MODES)
async def test_a_read_that_tried_to_write_leaves_the_shell_where_it_stood(
    user, home, monkeypatch, mode
):
    """It runs again on a copy: its ``cd`` counts once."""
    _force(monkeypatch, mode)
    (user / "app" / "app").mkdir()
    (user / "app" / "-delete").write_text("x")
    session = Chosen(user, home).turn.session
    try:
        await session.measure("cd app && find . -dele?e")
        assert session.pwd == "/workspace/app"
    finally:
        await session.release()
        session.close()
        await mirrors.drain(timeout=10)


def _compose(top: Path, parts, tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    try:
        composed = compose.compose(top, parts, base)
        return composed, {p.relative_to(base).as_posix() for p in base.rglob("*")}
    finally:
        delete_tree(base)


def test_an_apply_folder_at_the_top_is_not_shown(user, tmp_path):
    """It may hold originals of the user's an apply has yet to put back."""
    (user / ".erudi-apply-0123456789ab" / "s").mkdir(parents=True)
    composed, shown = _compose(user, folders.erudi_parts(user), tmp_path)
    assert not [p for p in shown if p.startswith(".erudi-")]
    assert not [rel for rel, _path in composed.mounts if rel.startswith(".erudi-")]


def test_a_folder_above_erudis_reached_twice_is_composed_once(user, tmp_path, monkeypatch):
    """A folder mounted at a second place (Linux) has the same identity: a
    home mounted inside itself would never end."""
    inner, lstat = str(user / "docs"), os.lstat

    def twice(path, *a, **k):
        return lstat(user if plain_path(path) == inner else path, *a, **k)

    monkeypatch.setattr(os, "lstat", twice)
    composed, _shown = _compose(user, folders.erudi_parts(user), tmp_path)
    assert composed.levels.count("docs") == 0 and "docs" in composed.left_out
    assert "docs" not in dict(composed.mounts)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS access lists")
async def test_a_loose_file_that_refuses_its_deletion_is_not_linked(large, user, play, monkeypatch):
    subprocess.run(["chmod", "+a", "everyone deny delete", str(user / "loose.txt")], check=True)
    monkeypatch.setattr(cow, "clonefile", None)
    try:
        _events, results = await play(large, "cat loose.txt")
        assert "loose.txt" in results[0].split("Note:")[1]
        await mirrors.drain(timeout=10)
        assert list(mirrors.mirrors_root().iterdir()) == []
        assert os.lstat(user / "loose.txt").st_nlink == 1
    finally:
        subprocess.run(["chmod", "-N", str(user / "loose.txt")], check=True)


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such limit")
async def test_more_folders_than_the_process_may_open_are_all_there(large, user, play):
    """A graphical macOS app starts with 256 open files: each folder mounted
    takes one."""
    import resource

    for i in range(300):
        (user / f"d{i:03d}").mkdir()
        (user / f"d{i:03d}" / "n.txt").write_text(f"{i}\n")
    before = resource.getrlimit(resource.RLIMIT_NOFILE)
    # Room for the command's own files, never for 300 folders, whatever the
    # tests before this one left open.
    low = max(256, len(os.listdir("/dev/fd")) + 100)
    resource.setrlimit(resource.RLIMIT_NOFILE, (low, before[1]))
    try:
        _events, results = await play(large, "cat d*/n.txt | wc -l", "cat d299/n.txt")
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, before)
    assert results[0].split()[0] == "300" and results[1].startswith("299")


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such limit")
def test_a_process_already_at_its_limit_is_given_room():
    import resource

    from src.shell.compose import make_room

    before = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (3, before[1]))
    try:
        with pytest.raises(OSError):
            os.listdir("/dev/fd")
        make_room(10)
        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] > 3 + 10
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, before)


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such limit")
async def test_folders_that_cannot_all_be_opened_refuse_the_command(large, user, play, monkeypatch):
    import resource

    monkeypatch.setattr(resource, "getrlimit", lambda _which: (64, 64))
    before = _tree(user)
    _events, results = await play(large, "ls", "echo x > docs/x.txt")
    assert all("too many folders" in r for r in results)
    assert _tree(user) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows junctions")
@pytest.mark.parametrize("mode", ALL_MODES)
async def test_a_junction_to_erudis_folder_is_never_followed(user, home, play, monkeypatch, mode):
    _force(monkeypatch, mode)
    for place in (user / "j", user / "docs" / "j"):
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(place), str(user / ".erudi")],
            check=True,
            capture_output=True,
        )
    own = _own(user)
    shell = Chosen(user, home, _Store(mode=MODE_NEVER_ASK))
    _events, results = await play(
        shell, "cat j/pw docs/j/pw", "rm -rf j docs/j", "echo x > docs/j/pw"
    )
    assert not any(SECRET in r for r in results)
    assert _own(user) == own


# ------------------------------------------------- another folder at the same path


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_a_folder_put_in_place_of_the_other_is_the_one_worked_in(
    tmp_path, home, play, monkeypatch, mode
):
    _force(monkeypatch, mode)
    folder = folders.canonical(tmp_path) / "project"
    folder.mkdir()
    (folder / "a.txt").write_text("old\n")
    release, done = ShellSession.release, []

    async def then(self):
        await release(self)
        done.append(1)
        if len(done) == 2:
            folder.rename(tmp_path / "former")
            folder.mkdir()
            (folder / "a.txt").write_text("new\n")

    monkeypatch.setattr(ShellSession, "release", then)
    shell = Chosen(folder, home, _Store(mode=MODE_NEVER_ASK))
    _events, results = await play(
        shell, "cat a.txt", "echo one > one.txt", "cat a.txt", "echo two > two.txt"
    )
    assert "old" in results[0] and "new" in results[2]
    assert (folder / "two.txt").exists()
    assert not (tmp_path / "former" / "two.txt").exists()
