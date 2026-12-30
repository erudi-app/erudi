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
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from src.core.logging import logger
from src.core.logutils import truncate_for_log
from src.memory import files
from src.memory.access import MemoryAccess
from src.memory.index import NOTES_MOUNT, SHARED_MOUNT

MEMORY_GLOBAL = "memory.global"
MEMORY_CONVERSATION = "memory.conversation"

REMEMBER, NOTE, FORGET = "remember", "note", "forget"
MEMORY_COMMANDS = frozenset({REMEMBER, NOTE, FORGET})
# Past this a command is a loop gone wrong. The card shows all of them.
MAX_CHANGES = 20
# What one command may keep, titles and details together: a card shows it
# whole, and its row and the answer's trace store it.
MAX_COMMAND_BYTES = 16 * 1024

USAGE = '{name}: usage: {name} "title" "detail"\n'
FORGET_USAGE = "forget: usage: forget <id>\n"
NO_GLOBAL = (
    'remember: the global memory is off in this conversation; note "title" "detail" keeps it '
    "for this conversation\n"
)
ALONE = "{name}: run this command on its own, in a call without any other command\n"
TOO_LONG = (
    f"{{name}}: too long, a command keeps at most {MAX_COMMAND_BYTES // 1024} KB; "
    "keep the essential\n"
)
TOO_MANY = f"{{name}}: at most {MAX_CHANGES} memories change in one command\n"


@dataclass(frozen=True)
class Change:
    """One memory a command adds (``forget`` False) or forgets, at the
    ``revision`` it had when the command was measured."""

    key: str
    forget: bool
    id: str
    title: str
    detail: str = ""
    revision: str = ""

    def fingerprint(self) -> str:
        """What a card approves: the text of an added memory (its id is
        drawn anew when the command runs again), or the forgotten one."""
        if self.forget:
            return f"forget:{self.id}:{self.revision}"
        text = f"{self.title}\0{self.detail}".encode("utf-8", errors="replace")
        return f"add:{hashlib.sha256(text).hexdigest()[:24]}"


def keys_of(changes: Iterable[Change]) -> dict:
    """The rule keys the changes fall under, each with their fingerprints,
    one per change: two of the same are two memories."""
    keys: dict = {}
    for change in changes:
        keys.setdefault(change.key, []).append(change.fingerprint())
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


def shown(changes: Iterable[Change], asking_keys: Iterable[str]) -> list:
    """What the card shows of the changes under an asking key: each by its
    whole title, and the whole detail of one that is added, as they will be
    written."""
    asking = set(asking_keys)
    out = []
    for change in changes:
        if change.key in asking:
            item = {"key": _SENTENCES[(change.key, change.forget)], "title": change.title}
            out.append(item if change.forget else {**item, "detail": change.detail})
    return out


def loggable_command(command: str) -> str:
    """A command for a log line: one that names a memory command by its
    length alone, since its words are the memory."""
    if MEMORY_COMMANDS & set(re.findall(r"\w+", command)):
        return f"({len(command)} characters, with a memory command)"
    return truncate_for_log(command, 200)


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

    def refresh(self, bash, mounted) -> tuple:
        """``mount`` unless ``bash`` already shows the folders of now
        (``mounted``: the state it was given)."""
        return mounted if mounted == self.state() else self.mount(bash)

    def mount(self, bash) -> tuple:
        """Mount the folders in ``bash``, read-only; the ``state`` mounted.
        They are mounted in an instance of their own, whose file system is
        then mounted whole: a folder that appears later is mounted the same
        way, which the constructor of the shell's instance cannot do. One
        that is a link (a synced folder of the user's) is mounted where it
        leads."""
        from bashkit import Bash

        state = self.state()
        real = [
            os.path.realpath(folder) if folder is not None else None for folder in self._folders()
        ]
        mounts = [
            {"host_path": place, "vfs_path": path, "writable": False}
            for place, path, there in zip(real, ("/memory", "/notes"), state)
            if there is not None
        ]
        holder = Bash(mounts=mounts, allowed_mount_paths=[str(self._root), *(p for p in real if p)])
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
        if not 1 <= len(argv) <= 2 or argv[0].startswith("--"):
            return _failed(USAGE.format(name=name))
        if name == REMEMBER and self.access.shared is None:
            return _failed(NO_GLOBAL)
        if len(changes) >= MAX_CHANGES:
            return _failed(TOO_MANY.format(name=name))
        try:
            title = files.checked_title(files.visible(argv[0]))
        except files.InvalidMemory as exc:
            return _failed(f"{name}: {exc}\n")
        detail = files.visible(argv[1].replace("\r\n", "\n")).strip("\n") if argv[1:] else ""
        kept = sum(len(f"{c.title}{c.detail}".encode()) for c in changes)
        if kept + len(f"{title}{detail}".encode()) > MAX_COMMAND_BYTES:
            return _failed(TOO_LONG.format(name=name))
        key = MEMORY_GLOBAL if name == REMEMBER else MEMORY_CONVERSATION
        changes.append(Change(key, False, files.new_id(), title, detail))
        return ""  # what is kept is said once it is (``apply``)

    def _forget(self, context):
        changes = self._changes
        if changes is None:
            return _failed(ALONE.format(name=FORGET))
        if len(context.argv) != 1:
            return _failed(FORGET_USAGE)
        asked = context.argv[0]
        name = asked.rsplit("/", 1)[-1].removesuffix(files.SUFFIX)
        found = [
            (key, folder, entry)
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
        key, folder, entry = found[0]
        try:
            memory = files.read(folder, entry.id)
        except files.UnknownMemory:
            return _failed(f"forget: no memory {name}\n")
        change = Change(key, True, entry.id, files.visible(memory.title), "", memory.revision)
        if change not in changes:
            changes.append(change)
        return ""

    def apply(self, changes: Iterable[Change]) -> list:
        """Write what an allowed command asked for; one line for the model on
        each change, said once it is done. Blocking; the caller shields it
        from a Stop."""
        said = []
        for change in changes:
            shared = change.key == MEMORY_GLOBAL
            folder = self.access.shared if shared else self.access.notes
            verb = "forgotten" if change.forget else "kept"
            try:
                if change.forget:
                    files.forget(folder, change.id, change.revision)
                    said.append(f"Forgotten: {change.id}")
                else:
                    (self.access.make_shared if shared else self.access.make_notes)()
                    made = files.add(folder, change.title, change.detail, wanted=change.id)
                    said.append(f"Kept as {made}")
            except files.UnknownMemory:
                said.append(f"Already gone: {change.id}")
            except files.ChangedMeanwhile:
                said.append(f"Not forgotten: {change.id} was changed meanwhile")
            except (OSError, files.NoTrash, files.InvalidMemory) as exc:
                reason = type(exc).__name__
                logger.warning(f"Memory not {verb}: key={change.key}, reason={reason}")
                said.append(f"Not {verb} ({reason}): {change.title}")
            else:
                logger.info(f"Memory {verb}: key={change.key}, id={files.loggable_id(change.id)}")
        return said


def _failed(message: str):
    from bashkit import BuiltinResult

    return BuiltinResult(stdout="", stderr=message, exit_code=1)
