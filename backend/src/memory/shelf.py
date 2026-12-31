"""The memory in the agent's shell: folders to read, commands to write (#578).

**Reading.** ``/erudi/memory`` and ``/erudi/notes`` are the two folders
themselves, mounted read-only: the file system refuses every write there,
whatever the command (a redirection, ``mv``, ``sed -i``, ``python3``;
``tests/test_memory_shell.py``).

**Writing.** ``remember``, ``note`` and ``forget`` are builtins of the shell
that write nothing (``src.shell.recorder``): each asks for a ``Change``, decided
under two rule keys and written with the files of its command, after them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

from src.core.logging import logger
from src.memory import files
from src.memory.access import MemoryAccess
from src.memory.index import NOTES_MOUNT, SHARED_MOUNT
from src.shell.readonly import Shown
from src.shell.recorder import ALONE, Recorder, failed, operands

MEMORY_GLOBAL = "memory.global"
MEMORY_CONVERSATION = "memory.conversation"

REMEMBER, NOTE, FORGET = "remember", "note", "forget"
MEMORY_COMMANDS = frozenset({REMEMBER, NOTE, FORGET})
# Past this a command is a loop gone wrong. The card shows all of them.
MAX_CHANGES = 20
# What one command may keep, titles and details together: a card shows it
# whole, and its row and the answer's trace store it.
MAX_COMMAND_BYTES = 16 * 1024

USAGE = (
    '{name}: usage: {name} "title" "detail" (before a text that starts with a dash, write --). '
    "What is kept: ls {mount}\n"
)
FORGET_USAGE = "forget: usage: forget <id> (before an id that starts with a dash, write --)\n"
NO_GLOBAL = (
    'remember: the global memory is off in this conversation; note "title" "detail" keeps it '
    "for this conversation\n"
)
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
        if isinstance(change, Change) and change.key in asking:
            item = {"key": _SENTENCES[(change.key, change.forget)], "title": change.title}
            out.append(item if change.forget else {**item, "detail": change.detail})
    return out


class Shelf(Recorder):
    """The memory of one conversation, in its shell."""

    keys = frozenset({MEMORY_GLOBAL, MEMORY_CONVERSATION})
    instead = tuple(
        (mount, f'To keep something there: {name} "title" "detail"; to delete one: {FORGET} <id>')
        for mount, name in ((SHARED_MOUNT, REMEMBER), (NOTES_MOUNT, NOTE))
    )

    def __init__(self, access: MemoryAccess):
        super().__init__()
        self.access = access

    def folders(self) -> tuple:
        shared = self.access.shared
        return (*([Shown("memory", shared)] if shared else []), Shown("notes", self.access.notes))

    # ------------------------------------------------------------ writing

    def builtins(self) -> dict:
        return {REMEMBER: self._add, NOTE: self._add, FORGET: self._forget}

    def _add(self, context):
        name, texts = context.name, operands(context.argv)
        changes = self._changes
        if changes is None:
            return failed(ALONE.format(name=name))
        if texts is None or not 1 <= len(texts) <= 2:
            mount = SHARED_MOUNT if name == REMEMBER else NOTES_MOUNT
            return failed(USAGE.format(name=name, mount=mount))
        if name == REMEMBER and self.access.shared is None:
            return failed(NO_GLOBAL)
        if len(changes) >= MAX_CHANGES:
            return failed(TOO_MANY.format(name=name))
        try:
            title = files.checked_title(files.visible(texts[0]))
        except files.InvalidMemory as exc:
            return failed(f"{name}: {exc}\n")
        detail = files.visible(texts[1].replace("\r\n", "\n")).strip("\n") if texts[1:] else ""
        kept = sum(len(f"{c.title}{c.detail}".encode()) for c in changes)
        if kept + len(f"{title}{detail}".encode()) > MAX_COMMAND_BYTES:
            return failed(TOO_LONG.format(name=name))
        key = MEMORY_GLOBAL if name == REMEMBER else MEMORY_CONVERSATION
        changes.append(Change(key, False, files.new_id(), title, detail))
        return ""  # what is kept is said once it is (``apply``)

    def _forget(self, context):
        changes = self._changes
        if changes is None:
            return failed(ALONE.format(name=FORGET))
        ids = operands(context.argv)
        if ids is None or len(ids) != 1:
            return failed(FORGET_USAGE)
        asked = ids[0]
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
            return failed(f"forget: no memory {name}\n")
        if len(found) > 1:
            return failed(
                f"forget: {name} is in both memories; name it whole: "
                f"{NOTES_MOUNT}/{name}.md or {SHARED_MOUNT}/{name}.md\n"
            )
        if len(changes) >= MAX_CHANGES:
            return failed(TOO_MANY.format(name=FORGET))
        key, folder, entry = found[0]
        try:
            memory = files.read(folder, entry.id)
        except files.UnknownMemory:
            return failed(f"forget: no memory {name}\n")
        change = Change(key, True, entry.id, files.visible(memory.title), "", memory.revision)
        if change not in changes:
            changes.append(change)
        return ""

    def apply(self, changes: Iterable[Change]) -> list:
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
