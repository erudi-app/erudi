"""The command line of a local MCP server: its words, its program, its environment.

The user types one line (``uvx mcp-server-sqlite --db-path ~/data/sales.db``). It is
split into words and started as they are, without a shell: ``;``, ``|`` and ``$`` are ordinary
characters. One exception, which is Windows' own: it runs a ``.cmd`` file (``npx`` is one) with
``cmd.exe``, whatever starts it, so a line that holds a character ``cmd.exe`` would read as its
own is refused (``check_batch_file``).

**The program is looked for where the user's own terminal finds it.** An app started from
the Finder or a desktop menu has the system's bare ``PATH``, without Homebrew, ``~/.local/bin``
or a version manager's folder. On macOS and Linux the user's login shell is asked for its
``PATH`` once (``LOGIN_SHELL_TIMEOUT_S``), and the usual folders of ``uv`` and Node.js are
added to it. Erudi installs neither: ``program_label`` names what is missing.

**The environment is an allowlist**, not the backend's own: a server never sees
``HF_TOKEN``, the session token or any ``ERUDI_*`` variable. It gets what a program needs to
run, the variables the user gave it, and nothing else.
"""

from __future__ import annotations

import contextlib
import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Mapping, Optional

LOGIN_SHELL_TIMEOUT_S = 5.0
_MARK = "__erudi_path__"
_MAX_PRINTED = 1024 * 1024
# What cmd.exe gives a meaning of its own to, quoted or not.
_READ_BY_CMD = frozenset('&|<>^%!"\r\n')

_PASSED_ON_POSIX = ("HOME", "LOGNAME", "SHELL", "TERM", "USER", "LANG", "LC_ALL", "TMPDIR")
_PASSED_ON_WINDOWS = (
    "APPDATA",
    "COMSPEC",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERNAME",
    "USERPROFILE",
)
# ``uvx`` and ``npx`` download packages: behind a proxy they need it too.
_PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")

_USUAL_FOLDERS_POSIX = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "~/.local/bin",
    "~/.cargo/bin",
    "~/.volta/bin",
    "~/.bun/bin",
    "~/.deno/bin",
)
_USUAL_FOLDERS_WINDOWS = ("~/.local/bin", "~/AppData/Roaming/npm", "~/.cargo/bin")

#: What the user has to install for a program: the name they know it by.
_LABELS = {
    "uv": "uv",
    "uvx": "uv",
    "node": "Node.js",
    "npm": "Node.js",
    "npx": "Node.js",
    "docker": "Docker",
    "deno": "Deno",
    "bun": "Bun",
    "bunx": "Bun",
}


class InvalidCommand(ValueError):
    """The line is empty, or a quote in it is never closed."""


def split_command(line: str) -> list[str]:
    """The words of a command line, ``~`` at the start of one standing for the
    user's folder. Quotes group, as in a terminal; on Windows a backslash is an
    ordinary character, the separator of its paths."""
    words = shlex.shlex(line, posix=True, punctuation_chars=False)
    words.whitespace_split = True
    words.commenters = ""
    if sys.platform == "win32":
        words.escape = ""
        words.quotes = '"'  # An apostrophe is a letter of a path there.
    try:
        found = list(words)
    except ValueError as exc:
        raise InvalidCommand(str(exc)) from exc
    if not found or not found[0]:
        raise InvalidCommand("no program")
    return [os.path.expanduser(w) if w == "~" or w.startswith(("~/", "~\\")) else w for w in found]


class ReadByCmd(ValueError):
    """``cmd.exe`` would change the line, or run a part of it."""


def check_batch_file(argv: list[str]) -> None:
    """Raise :class:`ReadByCmd` for a Windows batch file whose line would not reach it as
    it is written."""
    if sys.platform == "win32" and argv[0].lower().endswith((".cmd", ".bat")):
        if any(_READ_BY_CMD & set(word) for word in argv):
            raise ReadByCmd()


def program_label(program: str) -> str:
    """What the user must install to have ``program``: ``uvx`` is uv."""
    name = Path(program).name
    stem = name.lower().removesuffix(".exe").removesuffix(".cmd")
    return _LABELS.get(stem, name)


def find_program(program: str, path: str) -> Optional[str]:
    """Where ``program`` is, on ``path`` unless it is a path itself, or None."""
    return shutil.which(program, path=path)


def child_environment(variables: Mapping[str, str], path: str) -> dict[str, str]:
    """The whole environment of a local server."""
    passed = _PASSED_ON_WINDOWS if sys.platform == "win32" else _PASSED_ON_POSIX
    names = [*passed, *_PROXIES, *(name.lower() for name in _PROXIES)]
    inherited = {name: os.environ[name] for name in names if name in os.environ}
    return {**inherited, "PATH": path, **variables}


_path_lock = threading.Lock()
_path: Optional[str] = None


def search_path(*, refresh: bool = False) -> str:
    """The ``PATH`` local servers are found on and given. Blocking the first time,
    and when ``refresh`` asks for it again (the user installed what was missing)."""
    global _path
    with _path_lock:
        if _path is None or refresh:
            _path = _build_path()
        return _path


def _build_path() -> str:
    windows = sys.platform == "win32"
    login = None if windows else _login_shell_path()
    usual = _USUAL_FOLDERS_WINDOWS if windows else _USUAL_FOLDERS_POSIX
    folders = [
        *(login or "").split(os.pathsep),
        *os.environ.get("PATH", "").split(os.pathsep),
        *(os.path.expanduser(folder) for folder in usual),
    ]
    return os.pathsep.join(dict.fromkeys(folder for folder in folders if folder))


def _login_shell_path() -> Optional[str]:
    """The ``PATH`` of the user's login shell, or None when it does not say."""
    shell = os.environ.get("SHELL")
    if not shell or not os.path.isabs(shell):
        return None
    ask = f'printf "%s%s%s" {_MARK} "$PATH" {_MARK}'
    try:
        child = subprocess.Popen(
            [shell, "-ilc", ask],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=child_environment({}, os.environ.get("PATH", "")),
            # An interactive shell takes the terminal of the session it is in.
            start_new_session=True,
        )
    except OSError:
        return None
    try:
        path = _printed_path(child.stdout.fileno())
    finally:
        child.stdout.close()
    if path is None:
        # Hung: with what its start-up files started in its group. Refused by macOS
        # when nothing but dead processes is left there.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(child.pid, signal.SIGKILL)
    try:
        child.wait(1)
    except subprocess.TimeoutExpired:
        child.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(1)
    return path


def _printed_path(output: int) -> Optional[str]:
    """What is printed between the two marks. Read up to the second, not to the
    end: a program a start-up file left in the background may hold the pipe."""
    deadline = time.monotonic() + LOGIN_SHELL_TIMEOUT_S
    printed = b""
    with selectors.DefaultSelector() as ready:
        ready.register(output, selectors.EVENT_READ)
        while printed.count(_MARK.encode()) < 2:
            left = deadline - time.monotonic()
            if left <= 0 or len(printed) > _MAX_PRINTED or not ready.select(left):
                return None
            chunk = os.read(output, 65536)
            if not chunk:
                return None
            printed += chunk
    return printed.decode("utf-8", "replace").split(_MARK)[1]
