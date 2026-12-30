"""The memory in the agent's shell: folders to read, commands to write (#578).

**Reading.** ``/erudi/memory`` and ``/erudi/notes`` are the two folders
themselves, mounted read-only: the file system refuses every write there,
whatever the command (a redirection, ``mv``, ``sed -i``, ``python3``;
``tests/test_memory_shell.py``).

**Writing.** ``remember``, ``note`` and ``forget`` are builtins of the shell
that write nothing: each adds a ``Change`` to the list of the command being
measured. The tool (``src.shell.tool``) then decides on that list as it does
on the files a command changes, under two rule keys (``keys_of``), and writes
it (``apply``) in the step that applies the files, after them. So a command
that is refused, stopped, detached or not applied changes no memory: its list
is dropped with it.

A command Erudi cannot foresee (the shell's fallback mode) runs only once it
is allowed; the three commands then refuse to run among others.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from src.core.logging import logger
from src.memory import files
from src.memory.access import MemoryAccess
from src.memory.index import NOTES_MOUNT, SHARED_MOUNT

MEMORY_GLOBAL = "memory.global"
MEMORY_CONVERSATION = "memory.conversation"

REMEMBER, NOTE, FORGET = "remember", "note", "forget"
MEMORY_COMMANDS = frozenset({REMEMBER, NOTE, FORGET})
# Past this a command is a loop gone wrong.
MAX_CHANGES = 20

USAGE = '{name}: usage: {name} "title" "detail"\n'
FORGET_USAGE = "forget: usage: forget <id>\n"
NO_GLOBAL = (
    'remember: the global memory is off in this conversation; note "title" "detail" keeps it '
    "for this conversation\n"
)
ALONE = "{name}: run this command on its own, in a call without any other command\n"
TOO_MANY = f"{{name}}: at most {MAX_CHANGES} memories change in one command\n"


@dataclass(frozen=True)
class Change:
    """One memory a command adds (``forget`` False) or forgets."""

    key: str
    forget: bool
    id: str
    title: str
    detail: str = ""

    def fingerprint(self) -> str:
        """What a card approves: the text of an added memory (its id is
        drawn anew when the command runs again), or the forgotten one."""
        if self.forget:
            return f"forget:{self.id}"
        text = f"{self.title}\0{self.detail}".encode("utf-8", errors="replace")
        return f"add:{hashlib.sha256(text).hexdigest()[:24]}"


def keys_of(changes: Iterable[Change]) -> dict:
    """The rule keys the changes fall under, each with their fingerprints."""
    keys: dict = {}
    for change in changes:
        keys.setdefault(change.key, set()).add(change.fingerprint())
    return {key: sorted(prints) for key, prints in keys.items()}


# (key, forget) -> the card's template (``permissions:explain.shell.<name>``).
_SENTENCES = {
    (MEMORY_GLOBAL, True): "forgets_global",
    (MEMORY_CONVERSATION, True): "forgets_note",
    (MEMORY_GLOBAL, False): "remembers",
    (MEMORY_CONVERSATION, False): "notes",
}
SENTENCE_KEYS = tuple(k for name in _SENTENCES.values() for k in (name, f"{name}_many"))
COUNTED_KEYS = frozenset(f"{name}_many" for name in _SENTENCES.values())


def sentences_of(changes: Iterable[Change], asking_keys: Iterable[str]) -> list:
    """The card's sentences for the changes under an asking key, what is
    forgotten first: one memory by its title, several by their count."""
    asking = set(asking_keys)
    out = []
    for (key, forget), name in _SENTENCES.items():
        titles = [c.title for c in changes if c.key == key and c.forget == forget]
        if key not in asking or not titles:
            continue
        if len(titles) == 1:
            out.append({"key": name, "params": {"title": titles[0]}})
        else:
            out.append({"key": f"{name}_many", "params": {"count": len(titles)}})
    return out


def _state(folder: Optional[Path]):
    """What tells a folder from another put at its place; None: absent."""
    try:
        st = folder.stat() if folder is not None else None
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if st is not None else None


class Shelf:
    """The memory of one conversation, in its shell. One command at a time
    records in it (``ShellTurn``'s lock): ``open`` before it runs, ``taken``
    once it returned. A command a Stop detached goes on adding to a list
    nobody reads any more."""

    def __init__(self, access: MemoryAccess, root: Path):
        self.access = access
        self._root = root
        self._changes: Optional[list] = None

    # ------------------------------------------------------------ reading

    def _folders(self) -> tuple:
        return (self.access.shared, self.access.notes)

    def state(self) -> tuple:
        """What the mount shows: it is made again when this changes."""
        return tuple(_state(folder) for folder in self._folders())

    def mount(self, bash) -> tuple:
        """Mount the folders in ``bash``, read-only; the ``state`` mounted.
        They are mounted in an instance of their own, whose file system is
        then mounted whole: a folder that appears later is mounted the same
        way, which the constructor of the shell's instance cannot do."""
        from bashkit import Bash

        state = self.state()
        mounts = [
            {"host_path": str(folder), "vfs_path": path, "writable": False}
            for folder, path, there in zip(self._folders(), ("/memory", "/notes"), state)
            if there is not None
        ]
        holder = Bash(mounts=mounts, allowed_mount_paths=[str(self._root)])
        for path, shown, there in zip(
            ("/memory", "/notes"), (self.access.shared is not None, True), state
        ):
            if shown and there is None:
                holder.mkdir(path)
        bash.mount("/erudi", holder.fs(), read_only=True)
        return state

    # ------------------------------------------------------------ writing

    def open(self) -> None:
        self._changes = []

    def taken(self) -> tuple:
        """What the command asked for since ``open``; the commands then run
        only in the next one opened."""
        changes, self._changes = self._changes or [], None
        return tuple(changes)

    def builtins(self) -> dict:
        return {REMEMBER: self._add, NOTE: self._add, FORGET: self._forget}

    def _add(self, context):
        name, argv = context.name, list(context.argv)
        changes = self._changes
        if changes is None:
            return _failed(ALONE.format(name=name))
        if len(argv) == 1 and context.stdin:
            argv.append(context.stdin)
        if not 1 <= len(argv) <= 2 or argv[0].startswith("--"):
            return _failed(USAGE.format(name=name))
        if name == REMEMBER and self.access.shared is None:
            return _failed(NO_GLOBAL)
        if len(changes) >= MAX_CHANGES:
            return _failed(TOO_MANY.format(name=name))
        try:
            title, detail = files.checked(argv[0], argv[1] if len(argv) == 2 else "")
        except files.InvalidMemory as exc:
            return _failed(f"{name}: {exc}\n")
        key = MEMORY_GLOBAL if name == REMEMBER else MEMORY_CONVERSATION
        change = Change(key, False, files.new_id(), title, detail)
        changes.append(change)
        return f"Kept as {change.id}\n"

    def _forget(self, context):
        changes = self._changes
        if changes is None:
            return _failed(ALONE.format(name=FORGET))
        if len(context.argv) != 1:
            return _failed(FORGET_USAGE)
        asked = context.argv[0]
        name = asked.rsplit("/", 1)[-1].removesuffix(files.SUFFIX)
        found = [
            (key, entry)
            for key, folder, mount in (
                (MEMORY_CONVERSATION, self.access.notes, NOTES_MOUNT),
                (MEMORY_GLOBAL, self.access.shared, SHARED_MOUNT),
            )
            if folder is not None and ("/" not in asked or asked.startswith(f"{mount}/"))
            for entry in [files.find(folder, name)]
            if entry is not None
        ]
        if not found:
            return _failed(f"forget: no memory {name}\n")
        if len(found) > 1:
            return _failed(
                f"forget: {name} is in both memories; name it whole: "
                f"{NOTES_MOUNT}/{name}.md or {SHARED_MOUNT}/{name}.md\n"
            )
        if len(changes) >= MAX_CHANGES:
            return _failed(TOO_MANY.format(name=FORGET))
        key, entry = found[0]
        changes.append(Change(key, True, entry.id, files.title_of(entry)))
        return f"Forgotten: {entry.id}\n"

    def apply(self, changes: Iterable[Change]) -> list:
        """Write what an allowed command asked for; what could not be, for
        the model. Blocking; the caller shields it from a Stop."""
        failed = []
        for change in changes:
            shared = change.key == MEMORY_GLOBAL
            folder = self.access.shared if shared else self.access.notes
            try:
                if change.forget:
                    files.forget(folder, change.id)
                else:
                    (self.access.make_shared if shared else self.access.make_notes)()
                    files.add(folder, change.title, change.detail, wanted=change.id)
            except files.UnknownMemory:
                continue  # forgotten meanwhile, by the user or twice here
            except (OSError, files.NoTrash) as exc:
                logger.warning(
                    f"Memory not {'forgotten' if change.forget else 'written'}: "
                    f"key={change.key}, id={change.id}",
                    exc_info=True,
                )
                failed.append(f"{change.id} ({type(exc).__name__})")
                continue
            logger.info(
                f"Memory {'forgotten' if change.forget else 'written'}: "
                f"key={change.key}, id={change.id}"
            )
        return failed


def _failed(message: str):
    from bashkit import BuiltinResult

    return BuiltinResult(stdout="", stderr=message, exit_code=1)
