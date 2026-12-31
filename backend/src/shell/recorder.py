"""Commands of the shell that ask for a change and make none (#578, #542).

``remember``, ``note``, ``forget`` (``src.memory.shelf``) and ``install-skill``
(``src.skills.shelf``) write nothing: each adds a change to the list of the
command being measured. The tool (``src.shell.tool``) then decides on that list
as it does on the files a command changes, under the changes' rule keys
(``keys_of``), and has it written (``apply``) in the step that applies the files,
after them. So a command that is refused, stopped, detached or not applied
changes nothing: its list is dropped with it.

A command Erudi cannot foresee (the shell's fallback mode) runs only once it is
allowed; these commands then refuse to run among others.
"""

from __future__ import annotations

from typing import Iterable, Optional

ALONE = "{name}: run this command on its own, in a call without any other command\n"


def keys_of(changes: Iterable) -> dict:
    """The rule keys the changes fall under (``change.key``), each with their
    fingerprints (what a card approves), one per change: two of the same are
    two changes."""
    keys: dict = {}
    for change in changes:
        keys.setdefault(change.key, []).append(change.fingerprint())
    return {key: sorted(prints) for key, prints in keys.items()}


def operands(argv: Iterable[str]) -> Optional[list]:
    """The texts a command is given; None when one looks like an option: these
    commands have none, and a text that starts with a dash goes after ``--``."""
    argv = list(argv)
    end = argv.index("--") if "--" in argv else len(argv)
    if any(arg.startswith("-") for arg in argv[:end]):
        return None
    return argv[:end] + argv[end + 1 :]


def failed(message: str):
    from bashkit import BuiltinResult

    return BuiltinResult(stdout="", stderr=message, exit_code=1)


class Recorder:
    """What such commands share, and a conversation's shell calls. One command
    at a time records in it (``ShellTurn``'s lock): ``open`` before it runs,
    ``taken`` once it returned. A command a Stop detached goes on adding to a
    list nobody reads any more."""

    # The rule keys of its changes.
    keys: frozenset = frozenset()
    # ``(folder it shows read-only, how to change what is there)``: what a write
    # refused there answers (``refusal_of``).
    instead: tuple = ()

    def __init__(self):
        self._changes: Optional[list] = None
        # ``(path in the shell, folder)`` of what the running instance mounts.
        self.places: list = []

    def folders(self) -> tuple:
        """What the shell shows of it (``src.shell.readonly``)."""
        return ()

    def refusal_of(self, attempt: str) -> str:
        """How to do what a write in one of its read-only folders meant;
        ``attempt``: the command, where it ran and its errors."""
        return "".join(f"{how}\n" for folder, how in self.instead if folder in attempt)

    def builtins(self) -> dict:
        raise NotImplementedError

    def apply(self, changes: Iterable) -> list:
        """Write what an allowed command asked for; one line for the model on
        each change, said once it is done. Blocking; the caller shields it
        from a Stop."""
        raise NotImplementedError

    def open(self) -> None:
        self._changes = []

    def taken(self) -> tuple:
        """What the command asked for since ``open``; the commands then run
        only in the next one opened."""
        changes, self._changes = self._changes or [], None
        return tuple(changes)
