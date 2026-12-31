"""``src/mcp_client/command.py``: a typed line, its program and its environment."""

from __future__ import annotations

import os
import signal
import stat
import sys
import time

import pytest

from src.mcp_client import command

pytestmark = pytest.mark.unit
posix = pytest.mark.skipif(sys.platform == "win32", reason="a login shell")


class TestWords:
    def test_words_quotes_and_the_users_folder(self):
        home = os.path.expanduser("~")
        assert command.split_command('uvx server --db "~/a b.db" ~/data/x.db --at=~/x') == [
            "uvx",
            "server",
            "--db",
            f"{home}/a b.db" if sys.platform != "win32" else os.path.expanduser("~/a b.db"),
            os.path.expanduser("~/data/x.db"),
            "--at=~/x",
        ]

    def test_a_shells_characters_are_ordinary_ones(self):
        line = "server ; rm -rf / | cat $HOME `id` #x && y"
        assert command.split_command(line) == line.split()

    def test_windows_paths_keep_their_backslashes(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        assert command.split_command(r'"C:\Program Files\s.exe" --at C:\new\table') == [
            r"C:\Program Files\s.exe",
            "--at",
            r"C:\new\table",
        ]

    def test_an_apostrophe_is_a_letter_of_a_windows_path(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        line = r"C:\Users\O'Brien\s.exe --who O'Neil"
        assert command.split_command(line) == [r"C:\Users\O'Brien\s.exe", "--who", "O'Neil"]

    @pytest.mark.parametrize("line", ["", "   ", '""', 'server "open'])
    def test_a_line_that_starts_nothing_is_refused(self, line):
        with pytest.raises(command.InvalidCommand):
            command.split_command(line)


@pytest.mark.parametrize("word", ["https://h/mcp?a=1&b=2", "%PATH%", "a|b", "x^y", "a!b!", 'q"'])
def test_a_line_that_cmd_would_change_is_refused_for_a_batch_file_only(monkeypatch, word):
    npx = r"C:\Program Files (x86)\nodejs\npx.CMD"
    monkeypatch.setattr(sys, "platform", "win32")
    command.check_batch_file([npx, "-y", "mcp-remote", "https://h/mcp?a=1", "a b"])
    command.check_batch_file([r"C:\uvx.exe", word])
    with pytest.raises(command.ReadByCmd):
        command.check_batch_file([npx, "-y", word])
    monkeypatch.setattr(sys, "platform", "darwin")
    command.check_batch_file(["/bin/x.cmd", word])


@pytest.mark.parametrize(
    ("program", "label"),
    [
        ("uvx", "uv"),
        ("/opt/homebrew/bin/uv", "uv"),
        ("npx.cmd", "Node.js"),
        ("node", "Node.js"),
        ("my-server", "my-server"),
    ],
)
def test_what_is_missing_has_the_name_the_user_installs_it_by(program, label):
    assert command.program_label(program) == label


def test_a_server_never_sees_the_backends_secrets(monkeypatch):
    for name in ("HF_TOKEN", "ERUDI_SESSION_TOKEN", "ERUDI_DATA_ROOT", "PYTHONPATH", "AWS_KEY"):
        monkeypatch.setenv(name, "secret")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:1")
    env = command.child_environment({"GITHUB_TOKEN": "theirs"}, "/bin")
    assert "secret" not in env.values()
    assert env["GITHUB_TOKEN"] == "theirs"
    assert env["PATH"] == "/bin"
    assert env["HTTPS_PROXY"] == "http://proxy:1"


@posix
class TestSearchPath:
    @pytest.fixture(autouse=True)
    def fresh(self, monkeypatch):
        monkeypatch.setattr(command, "_path", None)
        monkeypatch.setenv("PATH", "/usr/bin:/bin")

    @pytest.fixture
    def shell(self, tmp_path, monkeypatch):
        def write(body: str):
            path = tmp_path / "shell"
            path.write_text(f"#!/bin/sh\n{body}\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            monkeypatch.setenv("SHELL", str(path))
            return path

        return write

    def test_the_login_shells_folders_come_first(self, shell):
        shell('echo "welcome"; PATH="/mine:$PATH"; export PATH; exec /bin/sh -c "$2"')
        folders = command.search_path().split(":")
        assert folders[0] == "/mine"
        assert "/usr/bin" in folders and os.path.expanduser("~/.local/bin") in folders
        assert len(folders) == len(set(folders))

    def test_it_is_asked_once_and_again_on_demand(self, shell, tmp_path):
        shell(f'echo x >> {tmp_path}/asked; exec /bin/sh -c "$2"')
        command.search_path()
        command.search_path()
        assert (tmp_path / "asked").read_text().count("x") == 1
        command.search_path(refresh=True)
        assert (tmp_path / "asked").read_text().count("x") == 2

    def test_a_shell_that_hangs_or_fails_leaves_the_usual_folders(self, shell, monkeypatch):
        monkeypatch.setattr(command, "LOGIN_SHELL_TIMEOUT_S", 0.3)
        for body in ("sleep 30", "exit 3"):
            shell(body)
            assert "/usr/bin" in command.search_path(refresh=True).split(":")
        monkeypatch.setenv("SHELL", "/no/such/shell")
        assert "/usr/bin" in command.search_path(refresh=True).split(":")

    @pytest.mark.parametrize("apart", [True, False])
    def test_a_program_left_in_the_background_holds_nothing(self, shell, tmp_path, apart):
        # It keeps the output open, in the shell's group or in a session of its own.
        left = tmp_path / "left"
        code = f"import os,time; {'os.setsid();' if apart else ''} open({str(left)!r}, 'w').write(str(os.getpid())); time.sleep(20)"
        shell(
            f'{sys.executable} -c "{code}" & PATH="/mine:$PATH"; export PATH; exec /bin/sh -c "$2"'
        )
        started = time.monotonic()
        assert command.search_path().split(":")[0] == "/mine"
        assert time.monotonic() - started < 2
        deadline = time.monotonic() + 5
        while not (left.exists() and left.read_text()):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        os.kill(int(left.read_text()), signal.SIGKILL)  # It was left alone.

    def test_a_program_is_found_on_it(self, tmp_path):
        program = tmp_path / "uvx"
        program.write_text("#!/bin/sh\n")
        assert command.find_program("uvx", str(tmp_path)) is None
        program.chmod(0o755)
        assert command.find_program("uvx", str(tmp_path)) == str(program)
        assert command.find_program(str(program), "/bin") == str(program)
