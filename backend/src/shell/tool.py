"""The ``bash`` tool and its permission step (#541, #902).

One tool, ``bash(command)``, on the conversation's work folder mounted at
``/workspace`` (``src.shell.session``). A call is decided from what the
command DOES, so it runs first, on a mirror, and only then:

* its effects fall under the file rule keys (``src.shell.effects.keys_of``);
  the strictest rule wins: a ``refuse`` refuses the call, ``allow`` on
  every key runs it, and an ``ask`` follows the mode (``permissions.decide``:
  ``never_ask`` runs, ``auto`` runs when the asking effects touch only what
  the agent created in this conversation or what the user named, ``ask``
  asks);
* a call that runs is applied to the folder (copy-on-write: moves are
  renames, what is destroyed or replaced goes to the Trash), and Auto mode's
  set of agent-created paths follows (``created_changes``);
* a call that asks records its row (``tool_approvals``, with its effects
  and the card's sentences) and pauses the turn on ONE ``interrupt()``, the
  card the interface shows like any other. The answer resumes the tools
  node: the call runs again from its start, on a fresh mirror, and is
  applied only if what it does is still within what the user approved;
  otherwise nothing is applied and the model is told.

The permission step (``permission_middleware``) leaves the shell's calls to
this tool (``SELF_DECIDING_TOOLS``). The calls of one step run one at a time,
in order (``ShellTurn``'s lock); a card is only ever asked for by the first
shell call of its step that needs one, before any other shell call of that
step changed the folder: a later call that would ask is not run, and the
model is told to call it again on its own. So a settled card (Stop, a new
message) never hides a change another call of its step already applied.

What the model reads is addressed to it, ASCII.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import stat
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Union

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from src.agents.permission_middleware import (
    NOT_AUTHORIZED,
    PERMISSION_REFUSED_BY_RULE,
    CallVerdict,
    _refusal_text,
)
from src.agents.permissions import (
    KIND_COMMAND,
    MODE_ASK,
    RULE_ASK,
    RULE_REFUSE,
    SHELL_TOOL,
    VERDICT_ASK,
    VERDICT_REFUSE,
    VERDICT_RUN,
    AutoScope,
    FileEffects,
    PermissionSettings,
    RecordedCall,
    always_asks,
    decide,
    effective_rule,
    explanation,
)
from src.agents.tools import TurnToolContext
from src.core.logging import logger
from src.entities.ToolApproval import APPROVAL_APPROVED, APPROVAL_PENDING
from src.memory import shelf as memory_shelf
from src.memory.shelf import Shelf
from src.shell import cow, mirrors
from src.shell.documents import Documents
from src.shell.effects import (
    WHERE_CONVERSATION,
    WHERE_FOLDER,
    FILES_MOVE,
    IN_THE_TRASH,
    ShellEffects,
    auto_paths,
    changed_line,
    created_changes,
    files_asked,
    keys_of,
    named_paths,
    sentences_of,
    strictest,
)
from src.shell.folders import FolderTurn
from src.shell import recorder
from src.shell.session import ChosenSpace, Measured, ShellSession, held_error
from src.skills import shelf as skill_shelf
from src.skills.shelf import SkillShelf

BASH_DESCRIPTION = (
    "Run a bash command in this conversation's work folder, mounted at /workspace "
    "(each run of yours starts there). It is a sandboxed bash: the usual commands "
    "(ls, cat, grep, find, sed, awk, sort, mkdir, cp, mv, rm, tar...) and python3 "
    "without packages; no network. Files you write stay in this folder, which the "
    "user can open. Moving, deleting or overwriting a file of the user's may need their approval: "
    "the command then waits for it. Run one command per call (chain steps with && "
    "in one command). Each call stops after 30 seconds; a long output is cut in the "
    "middle."
)

BASH_FOLDER_DESCRIPTION = (
    "Run a bash command in the folder of the user's computer they chose for this "
    "conversation, mounted at /workspace (each run of yours starts there). The files are "
    "the user's own: change only what they ask for. It is a sandboxed bash: the usual "
    "commands (ls, cat, grep, find, sed, awk, sort, mkdir, cp, mv, rm, tar...) and python3 "
    "without packages; no network; nothing outside the folder is reachable. Moving, "
    "deleting or overwriting a file may need the user's approval: the command then waits for it. Run "
    "one command per call (chain steps with && in one command), and keep a command that "
    "only reads apart from one that writes: it is faster. Each call stops after 30 "
    "seconds; a long output is cut in the middle."
)

# What every description ends with, then what a model that sees images reads.
DOCUMENTS_LINE = (
    " /erudi/attachments (read-only) holds the files and images the user attached to this "
    "conversation. Command of this shell: doc <file> [5-9] prints the text of a PDF, Word or "
    "Excel file (pages of a PDF, lines of the others)."
)
LOOK_LINE = " Command of this shell: look <image> shows you an image again."

# What a rule refuses, by its key: the shell itself stays usable.
_REFUSED_ACTIONS = {
    "files.read": "reading files",
    "files.create": "creating files",
    "files.move": "moving or renaming files",
    "files.overwrite": "overwriting files",
    "files.delete": "deleting files",
    "memory.global": "changing the global memory",
    "memory.conversation": "changing this conversation's notes",
    "skill.install": "installing a skill",
}


def refused_by_rule(keys) -> str:
    """What the model reads when rules of the user's refuse a command: the
    actions they refuse, so that it does not try them another way."""
    actions = ", ".join(_REFUSED_ACTIONS[key] for key in keys)
    return (
        f"Refused: the user's permission settings do not allow {actions} here. "
        "Do not try it another way: tell the user."
    )


NOT_RUN_AFTER_CARD = (
    "Not run: an earlier shell command of this step waits for the user's approval. "
    "Run it again once that one is answered."
)
NEEDS_OWN_STEP = (
    "Not run: this command needs the user's approval, which only the first shell "
    "command of a step can ask for. Call it again on its own."
)
NOT_APPLIED_CHANGED = (
    "Not applied: run again, the command now does something other than what the "
    "user approved. Nothing was changed; running it again asks again."
)
NOT_APPLIED_CONFLICT = (
    "Not applied: the folder changed while the command ran. Nothing was changed; " "run it again."
)
APPLY_FAILED = (
    "Not applied: the command's changes could not be written to the folder "
    "({reason}). Nothing that was there is lost."
)
APPLIED_TRASH_PENDING = (
    "Applied, except that {count} item(s) the command removed could not go to the Trash "
    "({reason}); Erudi sends them there at the next start. Until then: {where}."
)
APPLY_UNFINISHED = (
    "Not applied whole: the command's changes could not be written to the folder, nor "
    "undone ({reason}). Erudi finishes applying them at the next start."
)
# The keys of what a command asks for beside its files (``src.shell.recorder``).
RECORDED_KEYS = Shelf.keys | SkillShelf.keys


def _message_of(state: Any, call_id: str) -> str:
    """The id of the AI message that holds the call ``call_id``."""
    for message in reversed(list((state or {}).get("messages") or [])):
        if getattr(message, "type", None) != "ai":
            continue
        if any((c.get("id") or "") == call_id for c in getattr(message, "tool_calls", []) or []):
            return str(getattr(message, "id", "") or "")
    return ""


def _sentences(measured: Measured, asking: list) -> list:
    """The card's sentences: the skills', the files', then the memories'."""
    files = [key for key in asking if key not in RECORDED_KEYS]
    return [
        *skill_shelf.sentences_of(measured.changes),
        *(sentences_of(measured.effects, files) if files else []),
        *memory_shelf.sentences_of(measured.changes, asking),
    ]


def _payload(measured: Measured, keys: dict, asking: list, pwd: str, folder: Optional[str]) -> dict:
    """What a card's row records of a command (``ToolApproval.effects``),
    where the shell stood when it ran (``pwd``: the resume starts there), and
    the name of the folder the user chose (``folder``), if any."""
    effects = measured.effects
    return {
        "pwd": pwd,
        "effects": effects.measured.to_dict() if effects.measured is not None else None,
        "unknown": effects.unknown,
        "safe": effects.safe,
        "keys": {key: list(paths) for key, paths in keys.items()},
        "asked_keys": list(asking),
        "files_asked": _digest(files_asked(effects, asking)),
        "sentences": _sentences(measured, asking),
        "memories": memory_shelf.shown(measured.changes, asking),
        "skills": skill_shelf.shown(measured.changes),
        "where": WHERE_FOLDER if folder else WHERE_CONVERSATION,
        "folder": folder,
    }


def _digest(paths) -> str:
    """What stands in a row for the files a folder takes along, however many."""
    return hashlib.sha256("\0".join(paths).encode("utf-8", "surrogatepass")).hexdigest()


def _within_approval(keys: dict, asking: list, effects: ShellEffects, approved: dict) -> bool:
    """Whether what a command does now is within what its card approved."""
    if effects.unknown != bool(approved.get("unknown")):
        return False
    granted = approved.get("keys") or {}
    for key in asking:
        if key not in granted or Counter(keys.get(key, [])) - Counter(granted[key]):
            return False
    # The files its card counted and named in a folder: one put there since
    # was never shown.
    if _digest(files_asked(effects, asking)) != approved.get("files_asked"):
        return False
    if FILES_MOVE in asking and effects.measured is not None:
        # Each item to the place the card said, not only the same places.
        shown = {tuple(pair) for pair in (approved.get("effects") or {}).get("moved") or []}
        return set(effects.moves()[0]) <= shown
    return True


class ShellTurn:
    """The shell of one conversation turn: its work folder and where it
    reads the permissions. ``begin_run`` (the runner, as it builds the
    turn's agent: a turn and each of its resumes is a run) gives it the run's
    verdicts, read when the call's ``tool_call`` event goes out, and a fresh
    session; ``end_run`` closes it. Before its first run it has no session, and
    a call is refused."""

    def __init__(
        self,
        conversation_id: int,
        workdir: Path,
        *,
        ensure_workdir,
        home: Path,
        store,
        chosen: Optional[ChosenSpace] = None,
        memory: Optional[Shelf] = None,
        skills: Optional[SkillShelf] = None,
        documents: Optional[Documents] = None,
        hidden: frozenset = frozenset(),
    ):
        self.memory = memory
        self.skills = skills
        self.documents = documents or Documents()
        self._hidden = hidden
        # The folder the user chose (``workdir`` is then theirs), or None:
        # the conversation's own work folder.
        self.chosen = chosen
        self.conversation_id = conversation_id
        self.workdir = workdir
        self.store = store
        self._ensure_workdir = ensure_workdir
        self._home = home
        self.session = None

    def begin_run(self, verdicts: dict) -> None:
        self.end_run()
        self.verdicts = verdicts
        self.session = ShellSession(
            self.workdir,
            ensure_workdir=self._ensure_workdir,
            allowed_root=self._home,
            chosen=self.chosen,
            recorders=tuple(one for one in (self.memory, self.skills) if one is not None),
            documents=self.documents,
            hidden=self._hidden,
        )
        self._lock = asyncio.Lock()
        self._asked = False
        self._changed_steps: set = set()

    def end_run(self) -> None:
        """Close the run's session (its mirror folder goes in the
        background). On the event loop; safe while an exit is in flight."""
        if self.session is not None:
            self.session.close()

    # ------------------------------------------------------------ a call

    async def call(self, command: str, call_id: str, state: Any) -> Union[str, list]:
        """What the model reads of the command: its text, followed by the
        images it showed (``look``)."""
        if self.session is None:
            return NOT_AUTHORIZED
        if self.chosen is None:
            return await self._call(command, call_id, state)
        # The user's folder may be another conversation's too: one command at
        # a time in it, from its measure to its apply.
        async with FolderTurn(self.workdir) as turn:
            try:
                return await self._call(command, call_id, state)
            except asyncio.CancelledError:
                if self.session.acts_after_stop():
                    turn.release_after(self.session._detached)
                raise

    async def _call(self, command: str, call_id: str, state: Any) -> Union[str, list]:
        async with self._lock:
            if self._asked:
                return NOT_RUN_AFTER_CARD
            message_id = _message_of(state, call_id)
            recorded = await self.store.call_row(self.conversation_id, message_id, call_id)
            approved = None
            if recorded is not None:
                row, payload = recorded
                if row.status == APPROVAL_PENDING:
                    # Resumed while the card still waits (the route flips
                    # first, so never): ask again on the same card.
                    settings = await self.store.settings(self.conversation_id)
                    self._asked = True
                    self._interrupt(row.approval_id, settings.mode, call_id, command, payload)
                if row.status != APPROVAL_APPROVED:
                    return _refusal_text(row.reason)
                approved = payload or {}
                self.session.restore_pwd(approved.get("pwd"))
            pwd = self.session.pwd
            measured = await self.session.measure(command)
            try:
                return await self._decide_and_run(measured, call_id, message_id, approved, pwd)
            finally:
                if not measured.applied:
                    await self.session.undo_metadata(measured)
                await self.session.release()

    async def _decide_and_run(
        self, measured: Measured, call_id: str, message_id: str, approved, pwd: str
    ) -> Union[str, list]:
        if measured.error:
            self._log(measured, "not applied")
            return measured.error
        settings: PermissionSettings = await self.store.settings(self.conversation_id)
        effects = measured.effects.measured
        if effects is not None and (effects.moved or measured.effects.folders_lost):
            # Moving what the agent made here is no move of the user's items,
            # and a card names only theirs among what a folder takes along.
            created = await self.store.created_paths(self.conversation_id)
            measured.effects = replace(
                measured.effects, agents=_still_the_agents(created, measured.R0)
            )
        keys = {**keys_of(measured.effects), **recorder.keys_of(measured.changes)}
        rules = {
            key: effective_rule(key, settings.conversation_rules, settings.global_rules)
            for key in keys
        }
        if RULE_REFUSE in rules.values():
            refused = refused_by_rule(key for key, rule in rules.items() if rule == RULE_REFUSE)
            self.verdicts[call_id] = CallVerdict(
                VERDICT_REFUSE, PERMISSION_REFUSED_BY_RULE, refused
            )
            self._log(measured, "refused by a rule")
            return refused
        asking = [key for key, rule in rules.items() if rule == RULE_ASK]
        permission = None
        if approved is not None:
            if asking and not _within_approval(keys, asking, measured.effects, approved):
                self._log(measured, "changed since its approval")
                return NOT_APPLIED_CHANGED
        elif asking:
            verdict = decide(
                RULE_ASK,
                # Installing a skill asks whatever the mode.
                MODE_ASK if any(map(always_asks, asking)) else settings.mode,
                # What Auto measures is files: a memory's rule always asks.
                effects=None
                if RECORDED_KEYS & set(asking)
                else _file_effects(measured.effects, asking),
                scope=AutoScope(
                    created=_still_the_agents(
                        await self.store.created_paths(self.conversation_id), measured.R0
                    ),
                    named=named_paths(await self.store.user_texts(self.conversation_id)),
                ),
            )
            if verdict.action == VERDICT_ASK:
                if message_id in self._changed_steps:
                    self._log(measured, "not run, needs its own step")
                    return NEEDS_OWN_STEP
                await self._ask(measured, call_id, message_id, settings, keys, asking, pwd)
            permission = verdict.by if verdict.by in ("never_ask", "auto") else None
        self.verdicts[call_id] = CallVerdict(VERDICT_RUN, permission)
        text = await self._run(measured, message_id)
        if not measured.images:
            return text
        shown = [{"type": "image_url", "image_url": {"url": url}} for url in measured.images]
        return [{"type": "text", "text": text}, *shown]

    async def _ask(self, measured, call_id, message_id, settings, keys, asking, pwd) -> None:
        if measured.effects.unknown and self.chosen is not None:
            online = await self.session.holds_online()
            measured.effects = replace(measured.effects, downloads=online)
        folder = (self.workdir.name or str(self.workdir)) if self.chosen is not None else None
        payload = _payload(measured, keys, asking, pwd, folder)
        approval_id = await self.store.record_call(
            self.conversation_id,
            message_id,
            RecordedCall(
                call_id,
                SHELL_TOOL,
                strictest(asking),
                {"command": measured.command},
                APPROVAL_PENDING,
                None,
                effects=payload,
            ),
        )
        self._asked = True
        self._log(measured, f"asked (approval_id={approval_id})")
        self._interrupt(approval_id, settings.mode, call_id, measured.command, payload)

    def _interrupt(self, approval_id, mode, call_id, command, payload) -> None:
        from langgraph.types import interrupt

        args = {"command": command}
        interrupt(
            {
                "approval_id": approval_id,
                "mode": mode,
                "calls": [
                    {
                        "tool_call_id": call_id,
                        "tool": SHELL_TOOL,
                        "tool_key": strictest((payload or {}).get("asked_keys") or []),
                        "kind": KIND_COMMAND,
                        "args": args,
                        "explanation": explanation(SHELL_TOOL, args, payload),
                    }
                ],
            }
        )

    async def _run(self, measured: Measured, message_id: str) -> str:
        if not measured.ran:  # the fallback mode: it runs on the folder now
            measured = await self.session.run_on_folder(measured, _trash)
            measured.applied = True
            self._changed_steps.add(message_id)
            self._log(measured, "ran on the folder (fallback mode)")
            if measured.error:
                return f"{measured.output()}\n{measured.error}"
            # A proven read changed nothing; what any other did is not known.
            return measured.output(*([] if measured.effects.unknown else [_said(measured)]))
        # Shielded: a Stop that lands here waits for the apply and its
        # record to finish whole (a short, journaled step), never cuts them;
        # the mirror is emptied only after.
        task = asyncio.get_running_loop().create_task(self._apply_and_record(measured, message_id))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError:
                    continue
            raise

    async def _apply_and_record(self, measured: Measured, message_id: str) -> str:
        note = ""
        effects = measured.effects.measured
        said = [await asyncio.to_thread(_said, measured)]
        if effects is not None and effects.trashed:
            said.append(IN_THE_TRASH)
        try:
            await self.session.apply(measured, _trash)
        except cow.Conflict:
            self._log(measured, "not applied, the folder changed")
            return f"{measured.output()}\n{NOT_APPLIED_CONFLICT}"
        except cow.HeldOpen as exc:
            self._log(measured, "not applied, open in another program")
            return f"{measured.output()}\n{held_error(exc.paths)}"
        except cow.TrashIncomplete as exc:
            # Every rename and creation is done: the command is applied, and
            # what it removed waits in the apply folder for the next start.
            logger.warning(
                f"Shell command of conversation {self.conversation_id} applied, "
                f"Trash incomplete: {exc}",
                exc_info=True,
            )
            said.remove(IN_THE_TRASH)
            note = "\n" + APPLIED_TRASH_PENDING.format(
                count=len(exc.pending),
                reason=type(exc.__cause__ or exc).__name__,
                where=_trash_pending_where(exc, measured.effects.measured),
            )
        except cow.RollbackIncomplete as exc:
            # Part of it reached the folder, and recover finishes it.
            logger.warning(
                f"Shell command of conversation {self.conversation_id} not applied whole: {exc}",
                exc_info=True,
            )
            measured.applied = True
            self._changed_steps.add(message_id)
            return f"{measured.output()}\n{APPLY_UNFINISHED.format(reason=type(exc).__name__)}"
        except (cow.ApplyError, OSError) as exc:
            logger.warning(
                f"Shell command of conversation {self.conversation_id} not applied: {exc}",
                exc_info=True,
            )
            return f"{measured.output()}\n{APPLY_FAILED.format(reason=type(exc).__name__)}"
        measured.applied = True
        if effects is not None:
            mirrors.note_applied(self.workdir, _touched_paths(effects))
        if effects is not None and effects.any:
            self._changed_steps.add(message_id)
            agents = _still_the_agents(
                await self.store.created_paths(self.conversation_id), measured.R0
            )
            add, remove, moves = await asyncio.to_thread(
                created_changes, effects, measured.R0, measured.plan.new_paths, agents
            )
            identities = await asyncio.to_thread(_identities, self.workdir, add)
            await self.store.update_created_paths(self.conversation_id, identities, remove, moves)
        self._log(measured, "applied" if not note else "applied, Trash incomplete")
        if measured.changes:
            self._changed_steps.add(message_id)
            kept = await asyncio.to_thread(self.session.apply_changes, measured.changes)
            note += "".join(f"\n{line}" for line in kept)
        return measured.output(*said) + note

    def _log(self, measured: Measured, outcome: str) -> None:
        """One line per command: what it did, never its text, which holds what
        it writes (a file, a memory, a skill); the conversation keeps it."""
        effects = measured.effects
        summary = (
            "unknown"
            if effects.unknown
            else (effects.measured.summary() if effects.measured is not None else effects.safe)
        )
        logger.info(
            f"Shell command: conversation={self.conversation_id}, "
            f"command_chars={len(measured.command)}, exit={measured.exit_code}, "
            f"effects={summary}, changes={len(measured.changes)}, outcome={outcome}"
        )


def _said(measured: Measured) -> str:
    """What an applied command changed, as the model reads it."""
    return changed_line(measured.effects.measured or cow.Effects(), measured.R0, measured.M1)


def _identity(st) -> tuple:
    """What tells the agent's version of a path from a later one: the
    object (inode), and for a file its size and date."""
    is_dir = stat.S_ISDIR(st.st_mode)
    return (st.st_ino, 0 if is_dir else st.st_size, 0 if is_dir else st.st_mtime_ns)


def _identities(folder: Path, paths) -> dict:
    out = {}
    for rel in paths:
        try:
            out[rel] = _identity(os.lstat(os.path.join(str(folder), *rel.split("/"))))
        except OSError:
            continue
    return out


def _touched_paths(effects) -> set:
    """Every path an applied command changed (its metadata included)."""
    paths = {
        *effects.created,
        *effects.deleted,
        *effects.unlinked,
        *effects.modified,
        *effects.metadata_only,
        *effects.inplace_writes,
    }
    for pair in (*effects.moved, *effects.overwritten, *effects.linked):
        paths.update(pair)
    return paths


def _trash_pending_where(exc, effects) -> str:
    """Where what the Trash refused waits: a deleted path at its place or in
    the apply folder, a replaced file's previous version in the apply
    folder (the new version is at its place)."""
    replaced = set(effects.modified) | {p for p, _by in effects.overwritten} if effects else set()
    parts = [
        f"the previous version of {p} is in {exc.folder}"
        if p in replaced
        else f"{p} is at its place or in {exc.folder}"
        for p in exc.pending
    ]
    return "; ".join(parts)


def _still_the_agents(created: dict, R0: dict) -> frozenset:
    """The created paths whose object is still the agent's version: a file
    the user re-saved or replaced there is the user's again."""
    out = set()
    for path, identity in created.items():
        node = R0.get(path)
        if node is None or identity is None:
            continue
        current = (
            node.ino,
            0 if node.kind == "d" else node.size,
            0 if node.kind == "d" else node.mtime_ns,
        )
        if tuple(identity) == current:
            out.add(path)
    return frozenset(out)


def _file_effects(effects: ShellEffects, asking: list) -> Optional[FileEffects]:
    paths = auto_paths(effects, asking)
    return FileEffects(paths) if paths is not None else None


def _trash(path: str) -> None:
    from src.utils.trash import send_to_trash

    send_to_trash(Path(path))


async def _bash(command: str, runtime: ToolRuntime[TurnToolContext]) -> Union[str, list]:
    shell: Optional[ShellTurn] = getattr(runtime.context, "shell", None)
    if shell is None:
        return "The shell is not available in this conversation."
    return await shell.call(command, runtime.tool_call_id, runtime.state)


@tool(SHELL_TOOL, description=BASH_DESCRIPTION + DOCUMENTS_LINE)
async def bash(command: str, runtime: ToolRuntime[TurnToolContext]) -> Union[str, list]:
    """See ``BASH_DESCRIPTION`` (what the model reads)."""
    return await _bash(command, runtime)


@tool(SHELL_TOOL, description=BASH_FOLDER_DESCRIPTION + DOCUMENTS_LINE)
async def bash_in_folder(command: str, runtime: ToolRuntime[TurnToolContext]) -> Union[str, list]:
    """The same tool in a folder the user chose (``BASH_FOLDER_DESCRIPTION``)."""
    return await _bash(command, runtime)


def bash_tool(shell: Any):
    """The ``bash`` tool as the model reads it for this conversation."""
    offered = bash_in_folder if getattr(shell, "chosen", None) is not None else bash
    documents = getattr(shell, "documents", None)
    if documents is None or not documents.vision:
        return offered
    return offered.model_copy(update={"description": offered.description + LOOK_LINE})
