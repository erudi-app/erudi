"""One shell for one run of a conversation turn (#541).

A ``ShellSession`` holds one bashkit instance (``Bash``), created at the
run's first command and kept for its others, so a ``cd`` or a variable
lasts from one call to the next within the run. Where the shell stands
(``pwd``) is read from bashkit's state after every command; a card records it, and the resumed
run starts there again (``restore_pwd``); variables do not survive a card. Network is off (bashkit
answers ``curl``/``wget`` with "network access not configured" when no
network is given), embedded Python (Monty) is on, and every call is bounded
by ``SHELL_TIMEOUT_S``.

bashkit mounts one folder at ``/workspace``, chosen when the instance is
built (a mount anchors to the folder it opened), so the session mounts its
own mirror folder (``mirrors.new_mirror_dir``) and each command (``measure``):

1. fills the mirror from the work folder (``cow.build_mirror``: an APFS clone
   where the system has one, else hard links);
2. runs the command there;
3. measures what it did (``cow.diff``): the effects the permissions decide on;
4. is applied (``apply``) or dropped, and the mirror is emptied either way
   (``release``), its entries deleted in the background.

The work folder is created only when a command's effects are applied to it:
a folder never written stays absent (``workdirs.ensure_workdir``).

**A folder the user chose** (``ChosenSpace``, #541) is worked in the same way,
with what a real folder asks for:

* it is never created: one that is not there is an error of the call
  (``MISSING_ERROR``), and an apply a crash cut short in it is finished first
  (``src.shell.applies``);
* a command that only reads (``src.shell.reads``) runs on the folder itself,
  mounted read-only, and copies nothing. One that turns out to write was
  refused by the mount, and runs again as any other;
* past ``mirror_limit`` entries, or on another volume than the home, it gets
  the fallback mode;
* a file that is only online is never downloaded by a copy: the mirror holds
  an unreadable stand-in. Naming the file in a command that reads downloads
  it, as opening it would; one that would read them all is not run there. In
  the fallback mode a command that is no pure read may download them: its
  card says so (``holds_online``);
* Erudi's own folders, inside the user's home folder chosen whole, are left
  out of the mirror, and that folder is never mounted itself: what runs on
  it runs on a composed one without them (``src.shell.compose``).

What runs on the chosen folder itself (a read, and in the fallback mode every
command) gets an instance of its own, opened for that one command
(``_in_place``): it sees the folder that is at the path now, and holds none of
the user's folders open between two commands. The run's instance, on the empty
mirror, keeps the shell's state (where it stands, its variables), given to the
other and taken back; the scratch folders are the same in both.

**Stop.** Cancelling a call cancels the instance (``Bash.cancel``), which
takes effect at the next command boundary only: a running ``sleep`` (any
blocking builtin) goes on until it ends or reaches its timeout. The call
returns at once all the same; the command is detached: whatever it does
stays in the mirror and is NEVER applied, and the mirror is deleted once it
returns (``SHELL_TIMEOUT_S`` at most, plus a second).

**Fallback mode** (no mirror possible on the folder's volume: FAT, exFAT,
some network shares): a command is classified from its text before it runs
(``src.shell.fallback``: only a proven read escapes the rules, and none
once a command outside the proof ran in this instance or while it holds an
alias or ``CDPATH``), and then acts on the folder directly; a Stop cannot
hold back what it already did. The work folder is mounted only
once a command that is not a read runs (a read of a folder not created yet
reads the empty mirror folder). A command that names a name Erudi reserves
is refused; one that computed such a name and made it at the folder's top
gets it sent to the Trash at once, and is told so.

Every file system step (the mirror, the scans, the diff and its effects,
the apply) runs in a thread; the instance's calls are awaited on the event
loop, which they never block.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import stat
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable, Optional

from src.core.logging import logger
from src.shell import applies, compose, cow, folders, mirrors, readonly
from src.shell.documents import Documents, holds_bytes
from src.shell.effects import (
    FILES_READ,
    ShellEffects,
    destroyed_subtree,
    folders_lost,
    moved_folders,
)
from src.shell.fallback import RESERVED, classify
from src.shell.hidden import ignores_case, names_one
from src.shell.reads import (
    DOCUMENT_COMMANDS,
    RECORDING_COMMANDS,
    hides_errors,
    reads_only,
    reads_widely,
    refused_a_write,
)
from src.shell.recorder import Recorder
from src.utils import trash

# Bound of one command, in seconds (bashkit's own timeout: exit code 124).
SHELL_TIMEOUT_S = 30
# A detached command (Stop) has returned by then; its mirror goes after it.
DETACHED_WAIT_S = SHELL_TIMEOUT_S + 1
# How long a folder may be looked through for files that are only online.
ONLINE_LOOK_S = 5.0
# What the model reads of a command's output: its beginning and its end.
OUTPUT_HEAD_CHARS = 6000
OUTPUT_TAIL_CHARS = 2000

MODE_CLONE = cow.MODE_CLONE
MODE_HARDLINKS = cow.MODE_HARDLINKS
MODE_FALLBACK = cow.MODE_FALLBACK
probe_mode = cow.probe_mode


# Past this many entries a chosen folder is not copied: what a copy costs
# (listing, linking or cloning, comparing) is what each writing command waits
# for: about 2 s at the limit on ext4, 7 s on NTFS, whose links cost ten times
# more (docs/guides/shell.md, "How large a folder").
MIRROR_LIMITS = {MODE_CLONE: 50_000, MODE_HARDLINKS: 20_000 if os.name == "nt" else 50_000}


def mirror_limit(mode: str) -> int:
    return MIRROR_LIMITS[mode]


@dataclass(frozen=True)
class ChosenSpace:
    """The folder the user chose for the conversation: the mount point of its
    volume."""

    volume: Optional[str]


def cap_output(text: str, head: int = OUTPUT_HEAD_CHARS, tail: int = OUTPUT_TAIL_CHARS) -> str:
    """``text`` kept whole up to ``head + tail`` characters, else its first
    ``head`` and last ``tail`` with the number of characters left out."""
    if len(text) <= head + tail:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}"


WORKSPACE = "/workspace"
# What bashkit answers to a write under ``/erudi`` (``src.shell.readonly``).
REFUSED_WRITE = "filesystem is read-only"
RESERVED_ERROR = (
    "Names starting with "
    + cow.RESERVED_PREFIX
    + " are reserved at the top of /workspace{detail}; "
    "nothing the command did was kept."
)


UNREADABLE_ERROR = (
    "Not run: the {kind} {name} cannot be read (its permissions refuse it), and every "
    "command first runs on a copy of the work folder. Nothing was changed. Only the user "
    "can give the right to read it."
)
UNMEASURED_ERROR = (
    "Not applied: the work folder could not be read or written while the command was "
    "prepared or measured ({reason}). Nothing was changed."
)
HELD_ERROR = (
    "Not applied: {names} open in another program on this computer, which keeps it from "
    "being changed, moved or deleted. Nothing was changed. Ask the user to close it there, "
    "then run the command again."
)
MISSING_ERROR = (
    "Not run: the folder of this conversation is not there any more (moved, deleted, or on "
    "a disk that is not connected). Nothing was changed. Tell the user; commands work again "
    "once the folder is back at its place."
)
PROTECTED_ERROR = (
    "Not applied: {name} is, holds or leads to the app's own data, so it can be neither "
    "created, moved, replaced nor deleted. Nothing was changed."
)
KEPT_ERROR = (
    'Not applied: "notes" and "attachments" at the top of this folder are where the app keeps '
    'this conversation\'s notes (read them in /erudi/notes; add one with: note "title" '
    '"detail") and what the user attached to it (read it in /erudi/attachments). Nothing was '
    "changed. Use another folder name."
)
TOO_MANY_ERROR = (
    "Not run: the folder holds too many folders for this computer to open at once. Nothing was "
    "changed. Tell the user: a conversation in a folder inside it works."
)
LEVELS_NOTE = (
    "Note: this folder cannot be copied and holds the app's own data, so nothing can be "
    "created, changed, moved or deleted directly in {levels}, nor can the folders directly in "
    "them be moved or deleted, nor a folder be moved from one of them to another; what is "
    "inside each can. For the rest, the user can start a conversation in a folder inside it."
)
LEFT_OUT_NOTE = (
    "Note: {names} cannot be opened from here (only online, or this account may not read or "
    "link it)."
)
ONLINE_WIDE_ERROR = (
    "Not run: this command opens files it does not name, and some files of this folder are "
    "only online (or it is too large to tell): it could download every one of them. Read the "
    "files you need by their names."
)
ONLINE_CHMOD_ERROR = (
    "Not applied: {name} is only online, not on this computer, so its permissions cannot be "
    "changed. Nothing was changed."
)
ONLINE_NOTE = (
    "Note: {names} only online, not on this computer: a command that also writes cannot read "
    "such a file. Reading it by its name in a command that only reads downloads it."
)
NO_TRASH_ERROR = (
    "Not applied: the Trash of this disk is turned off or too small for what the command "
    "would delete or replace, so it would be lost for good. Nothing was changed. Tell the "
    "user: they can delete it themselves, or give the Recycle Bin more room."
)
CHANGING_ERROR = (
    "Not run: the folder keeps changing (another program writes in it), so the command could "
    "not be prepared. Nothing was changed; run it again."
)
# Whether ``ln`` makes links in a mounted folder. On Windows bashkit's answers
# 0 and makes an empty file: there it is replaced by a clear failure.
LINKS_WORK = os.name != "nt"
LN_ERROR = "ln: this shell makes no links on Windows; copy the file instead (cp)\n"


def held_error(paths: list) -> str:
    more = f" and {len(paths) - 1} more file(s)" if len(paths) > 1 else ""
    return HELD_ERROR.format(names=f"{paths[0]}{more} {'are' if more else 'is'}")


def _no_links(_context):
    from bashkit import BuiltinResult

    return BuiltinResult(stdout="", stderr=LN_ERROR, exit_code=1)


@dataclass
class Measured:
    """A command as it ran on the mirror (or, in the fallback mode, as it
    is classified before it runs): its output and its effects. ``error``:
    nothing of it can be applied (a name Erudi reserves, a folder that kept
    changing while it was mirrored)."""

    command: str
    effects: ShellEffects
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    ran: bool = True
    error: Optional[str] = None
    plan: Optional[cow.Plan] = None
    R0: dict = field(default_factory=dict)
    M1: dict = field(default_factory=dict)
    # Whether its effects reached the folder (applied, or run there).
    applied: bool = False
    # The command may give a file a new date (``cow._saved_since``).
    touches: bool = False
    # What its commands ask for beside the files (the memories, the skills:
    # ``src.shell.recorder``), none of it written yet.
    changes: tuple = ()
    # The images it shows the model (``src.shell.documents``).
    images: tuple = ()
    # What the output alone would hide from the model.
    notes: list = field(default_factory=list)

    def output(self, *said: str) -> str:
        """What the model reads: the output, capped, the notes, what is
        ``said`` of its effects, then the exit code."""
        parts = []
        if self.stdout:
            parts.append(cap_output(self.stdout))
        if self.stderr:
            parts.append("[stderr]\n" + cap_output(self.stderr))
        parts.extend(self.notes)
        parts.extend(said)
        parts.append(f"[exit code {self.exit_code}]")
        return "\n".join(parts)


class ShellSession:
    """See the module docstring. ``ensure_workdir`` creates the work folder
    (marked) and returns it; ``allowed_root`` is the folder bashkit may
    mount from (the agent's home). ``recorders``: the commands that ask for
    a change beside the files, with the folders they show (its memory, the
    skills). ``documents``: its ``doc`` and
    ``look``, and the conversation's attachments. ``hidden``: the names of the
    work folder's top that are Erudi's, never the agent's (its notes, its
    attachments)."""

    def __init__(
        self,
        workdir: Path,
        *,
        ensure_workdir: Callable[[], Path],
        allowed_root: Path,
        chosen: Optional[ChosenSpace] = None,
        recorders: tuple = (),
        documents: Optional[Documents] = None,
        hidden: frozenset = frozenset(),
    ):
        self.chosen = chosen
        self.recorders: tuple[Recorder, ...] = recorders
        self.documents = documents or Documents()
        self.hidden = hidden
        self._shown: Optional[tuple] = None  # what ``_bash`` shows at ``/erudi``
        # What is Erudi's in it, read with its presence at each command.
        self._parts = folders.ErudiParts()
        self._no_mirror = False
        self._running = None
        # The composed folder of the command that runs in place, if any.
        self._base: Optional[Path] = None
        self._acting = False
        self._scratch: dict = {}
        # Whether the chosen folder holds what is only online; None: not known.
        self._online: Optional[bool] = None
        self.workdir = workdir
        self._ensure_workdir = ensure_workdir
        self._allowed_root = allowed_root
        self.mode: Optional[str] = None
        self.mirror: Optional[Path] = None
        self.pwd = WORKSPACE
        self._restore: Optional[str] = None
        self._bash = None
        self._on_folder = False
        self._detached: Optional[asyncio.Task] = None
        self._gc = 0
        self._R0: dict = {}
        self._unproven_ran = False

    def restore_pwd(self, pwd: Optional[str]) -> None:
        """Start the run where a card's step stood (a resume)."""
        if pwd and pwd != WORKSPACE:
            self.pwd = pwd
            self._restore = pwd

    # ------------------------------------------------------------ start

    async def _start(self) -> None:
        if self._bash is not None:
            return
        making = asyncio.ensure_future(asyncio.to_thread(mirrors.new_mirror_dir))
        try:
            self.mirror = await asyncio.shield(making)
        except asyncio.CancelledError:  # the thread makes it all the same
            making.add_done_callback(
                lambda made: made.exception() or mirrors.discard(made.result())
            )
            raise
        if self.chosen is None:
            self.workdir.parent.mkdir(parents=True, exist_ok=True)
        place = self.workdir if self.chosen is not None else self.workdir.parent
        self.mode = await asyncio.to_thread(probe_mode, self.mirror.parent, place)
        if self._no_mirror:
            self.mode = MODE_FALLBACK
        elif self.chosen is not None and self.mode != MODE_FALLBACK:
            await asyncio.to_thread(self._survey)
        # The fallback mode mounts the work folder once it exists (S8: a
        # read never creates it); until then the empty mirror folder. The
        # user's folder is mounted for one command at a time (``_in_place``).
        self._on_folder = (
            self.chosen is None and self.mode == MODE_FALLBACK and self.workdir.is_dir()
        )
        mounted = self.workdir if self._on_folder else self.mirror
        self._bash = await asyncio.to_thread(self._make_bash, mounted)
        self._shown = None
        logger.info(f"Shell started: mode={self.mode}, folder={self.workdir.name}")

    def _survey(self) -> None:
        """Whether the chosen folder can be mirrored, before the first
        command needs it: too large, or another volume inside, is the
        fallback mode. One that cannot be read says so at its mirror."""
        try:
            found = cow.survey(self.workdir, exclude=self._parts.own, limit=mirror_limit(self.mode))
            self._online = bool(found.online)
        except cow.MirrorUnsupported as exc:
            self._give_up_mirrors(exc)
        except PermissionError:
            limit = mirror_limit(self.mode)
            if cow.larger_than(self.workdir, limit, self._parts.own):
                self._give_up_mirrors(cow.TooLarge(f"more than {limit} entries"))

    async def holds_online(self) -> bool:
        """Whether reading the whole chosen folder would download files. A
        survey cut short (too large, a folder it could not list) or not made
        (no copy possible) does not say: the folder is looked through then,
        for a command, or a card, that needs to know."""
        if self._online is None:
            look = partial(cow.holds_online, timeout=ONLINE_LOOK_S)
            self._online = await asyncio.to_thread(look, self.workdir, self._parts.own)
        return self._online

    def _give_up_mirrors(self, reason: Exception) -> None:
        logger.info(f"Shell folder {self.workdir.name} is not copied: {reason}")
        self.mode = MODE_FALLBACK
        self._no_mirror = True

    def _make_bash(self, mounted: Path, *, writable: bool = True, inside: Optional[list] = None):
        """An instance on ``mounted``. ``inside``: ``mounted`` is a composed
        folder, read-only, and these are the folders mounted in it."""
        from bashkit import Bash, FileSystem

        mounts = [
            {
                "host_path": str(mounted),
                "vfs_path": WORKSPACE,
                "writable": writable and inside is None,
            }
        ]
        mounts += [
            {"host_path": str(path), "vfs_path": f"{WORKSPACE}/{rel}", "writable": writable}
            for rel, path in inside or ()
        ]
        roots = [self._allowed_root] + ([self.workdir] if self.chosen is not None else [])
        builtins = {} if LINKS_WORK else {"ln": _no_links}
        for recorder in self.recorders:
            builtins.update(recorder.builtins())
        builtins.update(self.documents.builtins())
        bash = Bash(
            cwd=WORKSPACE,
            timeout_seconds=SHELL_TIMEOUT_S,
            python=True,
            mounts=mounts,
            allowed_mount_paths=[str(root) for root in roots],
            custom_builtins=builtins,
        )
        # A mount bashkit refuses only warns and leaves /workspace missing.
        if bash.execute_sync(f"test -d {WORKSPACE}").exit_code != 0:
            raise OSError(f"bashkit did not mount {mounted.name}")
        if self.chosen is not None:
            for path in ("/tmp", "/home"):
                if path not in self._scratch:
                    self._scratch[path] = FileSystem()
                bash.mount(path, self._scratch[path])
            if not bash.exists("/home/sandbox"):
                bash.mkdir("/home/sandbox", recursive=True)
        elif mounted == self.workdir:  # the fallback mode: no copy leaves them out
            for name in self.hidden:
                bash.mount(f"{WORKSPACE}/{name}", FileSystem(), read_only=True)
        return bash

    def _open_folder(self, base: Path, writable: bool):
        """In a thread: ``(instance, composed)`` on the chosen folder as it
        is now; ``composed`` (into ``base``) when it holds Erudi's own
        folders, else None."""
        if not self._parts:
            return self._make_bash(self.workdir, writable=writable), None
        base.mkdir()
        composed = compose.compose(self.workdir, self._parts, base)
        compose.make_room(len(composed.mounts))
        bash = self._make_bash(base, writable=writable, inside=composed.mounts)
        return bash, composed

    async def _in_place(self, command: str, *, writable: bool):
        """Run ``command`` on the chosen folder itself, in an instance opened
        for it; ``(result, composed)``. The shell's state follows, unless the
        command was a read that tried to write."""
        self._gc += 1
        base = self.mirror.parent / f"{self.mirror.name}.base-{self._gc}"
        opening = asyncio.ensure_future(asyncio.to_thread(self._open_folder, base, writable))
        try:
            bash, composed = await asyncio.shield(opening)
        except asyncio.CancelledError:
            opening.add_done_callback(lambda _opened: mirrors.discard(base))
            raise
        except BaseException:
            mirrors.discard(base)
            raise
        finally:
            opening = None  # it holds the instance
        self._base = base
        try:
            self._hand_over(self._bash, bash)
            await self._go_to_pwd(bash)
            if not writable:
                self._open_recorders()
            places = [(WORKSPACE, self.workdir)]
            if composed is not None:
                places = [(WORKSPACE, base)]
                places += [(f"{WORKSPACE}/{rel}", path) for rel, path in composed.mounts]
            result = await self._execute(command, bash, places)
            if writable or not refused_a_write(result.stderr):
                self._hand_over(bash, self._bash)
                self._restore = None
                await self._read_pwd()
            return result, composed
        finally:
            bash = self._running = None  # closed before its folder goes
            if self._base is not None:  # a Stop took it (``_detach``)
                self._base = None
                mirrors.discard(base)

    @staticmethod
    def _hand_over(source, target) -> None:
        """Give ``target`` the shell's state: where it stands, its variables
        and functions; never its files."""
        target.restore_snapshot(source.snapshot(exclude_filesystem=True))

    async def _go_to_pwd(self, bash) -> None:
        """A resumed run, or a new instance: stand where the shell stood
        (where the shell really is when the folder is gone)."""
        if self._restore is not None:
            await bash.execute(f"cd {shlex.quote(self._restore)} 2>/dev/null")
            if bash is self._bash:
                self._restore = None
                await self._read_pwd()

    async def _read_pwd(self) -> None:
        """Where the shell stands: bashkit's own state, never a ``pwd`` a
        function could shadow."""
        cwd = self._bash.shell_state().cwd
        if isinstance(cwd, str) and cwd.startswith("/"):
            self.pwd = cwd

    def _proven_reads_hold(self) -> bool:
        """The fallback mode: whether a command proven a read by its text
        still is one in this instance. Not once a command outside the proof
        ran (it may have defined a function or an alias), nor with an alias
        or a ``CDPATH`` set."""
        if self._unproven_ran:
            return False
        state = self._bash.shell_state()
        return not state.aliases and "CDPATH" not in state.variables and "CDPATH" not in state.env

    # ------------------------------------------------------------ measure

    async def measure(self, command: str) -> Measured:
        """Run ``command`` on the mirror and measure it (the fallback mode:
        classify it, without running it). Cancelling it detaches the
        command (see the module docstring). A folder that refuses to be read
        or written is an ``error`` of the result, never an exception."""
        self._R0 = {}
        try:
            if self.chosen is not None:
                missing = await self._missing(command)
                if missing is not None:
                    return missing
            return await self._measure(command)
        except OSError as exc:
            logger.warning(
                f"Shell command not measured in {self.workdir.name}: {type(exc).__name__}",
                exc_info=True,
            )
            return Measured(
                command,
                ShellEffects(),
                exit_code=1,
                ran=False,
                error=UNMEASURED_ERROR.format(reason=type(exc).__name__),
                R0=self._R0,
            )

    @staticmethod
    def _refused(command: str, error: str) -> Measured:
        return Measured(command, ShellEffects(), exit_code=1, ran=False, error=error)

    async def _missing(self, command: str) -> Optional[Measured]:
        """A chosen folder that is not there; else what is Erudi's in it is
        known, and what a crash left there finished, before anything runs."""
        parts = await asyncio.to_thread(folders.look, self.workdir, self.chosen.volume)
        if parts is None:
            return self._refused(command, MISSING_ERROR)
        self._parts = parts
        await asyncio.to_thread(applies.finish, self.workdir, _to_trash)
        return None

    async def _read_in_place(self, command: str) -> Optional[Measured]:
        """Run a command that only reads on the chosen folder, mounted
        read-only; None when it tried to write (nothing happened)."""
        try:
            result, composed = await self._in_place(command, writable=False)
        except compose.TooManyFolders as exc:
            return self._too_many(command, exc)
        if refused_a_write(result.stderr):
            return None
        return Measured(
            command,
            ShellEffects(safe=FILES_READ),
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            changes=self._recorded(),
            images=self.documents.taken(),
            notes=_left_out_notes(result, composed),
        )

    def _open_recorders(self) -> None:
        """The next command runs to be measured: what it asks for goes to the
        lists its call is decided on."""
        for recorder in self.recorders:
            recorder.open()

    def _recorded(self) -> tuple:
        return tuple(change for recorder in self.recorders for change in recorder.taken())

    def apply_changes(self, changes: tuple) -> list:
        """Write what an applied command asked for beside its files; a line for
        the model on each. Blocking."""
        if self._bash is not None:
            readonly.hide(self._bash)
            self._shown = None
        return [
            line
            for recorder in self.recorders
            for line in recorder.apply([c for c in changes if c.key in recorder.keys])
        ]

    def _too_many(self, command: str, exc: Exception) -> Measured:
        logger.warning(f"Shell folder {self.workdir.name} not opened: {exc}")
        return self._refused(command, TOO_MANY_ERROR)

    async def _measure(self, command: str) -> Measured:
        await self._start()
        analysis = self._bash.analyze(command)
        if self.chosen is not None and reads_only(command, analysis):
            wide = reads_widely(command, analysis) and await self.holds_online()
            if wide and self.mode == MODE_FALLBACK:
                return self._refused(command, ONLINE_WIDE_ERROR)
            if not wide:
                read = await self._read_in_place(command)
                if read is not None:
                    return read
        if self.mode != MODE_FALLBACK:
            measured = await self._measure_on_mirror(command, analysis)
            if measured is not None:
                return measured
            await self._start()  # an instance given up with its mirror
        if self.chosen is None:
            await self._go_to_pwd(self._bash)
        verdict = classify(command, analysis, pwd=self.pwd)
        if verdict == RESERVED:
            return self._refused(command, RESERVED_ERROR.format(detail=""))
        if self.hidden and await asyncio.to_thread(self._names_hidden, command, analysis):
            return self._refused(command, KEPT_ERROR)
        recording = RECORDING_COMMANDS & set(analysis.command_names)
        # One such command alone stays proven whatever ran before: bashkit's
        # analysis tells when a function, an alias or a trap comes with it.
        alone = bool(recording) and len(analysis.commands) == 1
        # In the user's folder a read ran above, read-only: what comes here
        # is left to the rules.
        if self.chosen is not None or not (alone or self._proven_reads_hold()):
            verdict = None
        if verdict == FILES_READ and recording:
            # What it asks for is known only once it ran, and it writes
            # nothing else.
            self._open_recorders()
            result = await self._execute(command, self._bash)
            await self._read_pwd()
            return Measured(
                command,
                ShellEffects(safe=verdict),
                exit_code=result.exit_code,
                stdout=result.stdout,
                stderr=result.stderr,
                changes=self._recorded(),
                images=self.documents.taken(),
            )
        return Measured(command, ShellEffects(unknown=verdict is None, safe=verdict), ran=False)

    def _names_hidden(self, command: str, analysis) -> bool:
        any_case = ignores_case(self.workdir.parent)
        return names_one(command, analysis, self.pwd, self.hidden, any_case)

    async def _measure_on_mirror(self, command: str, analysis) -> Optional[Measured]:
        """Run the command on a mirror; None when the chosen folder turns out
        not to allow one (the fallback mode from now on)."""
        clone = self.mode == MODE_CLONE
        options = {"exclude": self.hidden}
        if self.chosen is not None:
            options = {"exclude": self._parts.own, "limit": mirror_limit(self.mode)}
        try:
            R0, M0 = await asyncio.to_thread(
                partial(cow.build_mirror, self.workdir, self.mirror, clone=clone, **options)
            )
        except cow.MirrorUnreadable as exc:
            await self._release_now()
            name = f'"{exc.path}"' if exc.path else WORKSPACE
            return Measured(
                command,
                ShellEffects(),
                exit_code=1,
                ran=False,
                error=UNREADABLE_ERROR.format(kind=exc.kind, name=name),
            )
        except cow.FolderChanging:
            await self._release_now()
            return self._refused(command, CHANGING_ERROR)
        except cow.MirrorUnsupported as exc:
            await self._release_now()
            if self.chosen is not None:
                self._give_up_mirrors(exc)
                return None
            return Measured(
                command,
                ShellEffects(),
                exit_code=1,
                ran=False,
                error=f"The work folder could not be prepared for the command ({exc}).",
            )
        R0.links = self._parts.links
        self._R0 = R0
        self._online = bool(R0.online)
        await self._go_to_pwd(self._bash)
        self._open_recorders()
        result = await self._execute(command, self._bash)
        try:
            await self._read_pwd()
            measured = Measured(
                command,
                ShellEffects(),
                exit_code=result.exit_code,
                stdout=result.stdout,
                stderr=result.stderr,
                R0=R0,
                touches=_touches(analysis),
                changes=self._recorded(),
                images=self.documents.taken(),
            )
            try:
                await asyncio.to_thread(self._measure_effects, measured, M0, clone)
            except cow.ReservedName as exc:
                measured.error = RESERVED_ERROR.format(detail=f" ({exc})")
        except asyncio.CancelledError:
            # Stopped once the command returned: nothing is applied, so the
            # metadata it gave the shared files goes back (in the background).
            self._restore_later(R0)
            raise
        return measured

    def _measure_effects(self, measured: Measured, M0: dict, clone: bool) -> None:
        """In a thread: scan the mirror, diff it, and what the card needs."""
        after = cow.scan(self.mirror, skip_reserved=False)
        measured.M1 = cow.without_identical_rewrites(
            self.mirror, self.workdir, measured.R0, M0, after
        )
        changed = cow.content_changed_in(self.mirror, self.workdir) if clone else None
        plan = cow.diff(measured.R0, M0, measured.M1, None, changed)
        measured.plan = plan
        measured.notes = _mode_notes(M0, measured.M1)
        if measured.R0.online:
            changed_mode = _chmod_online(M0, measured.M1)
            if changed_mode:
                measured.error = ONLINE_CHMOD_ERROR.format(name=changed_mode)
                return
            if measured.exit_code or measured.stderr:
                names = sorted(measured.R0.online)
                measured.notes.append(
                    ONLINE_NOTE.format(
                        names=f"{names[0]}{_more(names)} {'is' if len(names) == 1 else 'are'}"
                    )
                )
        lost = _trashed_bytes(plan, measured.R0)
        if lost is not None and not trash.keeps(self.workdir, lost):
            measured.error = NO_TRASH_ERROR
            return
        if plan.protected:
            measured.error = (
                PROTECTED_ERROR.format(name=plan.protected[0]) if self.chosen else KEPT_ERROR
            )
            return
        # Before the rules and their card: nothing asks for what cannot be done.
        held = cow.held_paths(self.workdir, plan, measured.R0)
        if held:
            measured.error = held_error(held)
        measured.effects = ShellEffects(
            measured=plan.effects,
            subtree=destroyed_subtree(plan.effects, measured.R0, plan.lost),
            folders_lost=folders_lost(plan.effects, measured.R0, plan.lost),
            moved_folders=moved_folders(plan.effects, measured.R0),
        )

    async def _execute(self, command: str, bash, places: Optional[list] = None):
        """``places``: the folders ``bash`` has mounted, when it is not the
        run's own instance."""
        shown = [
            *(one for recorder in self.recorders for one in recorder.folders()),
            *self.documents.folders(),
        ]
        mounted = self._shown if bash is self._bash else None
        mounted = await asyncio.to_thread(
            readonly.refresh, bash, shown, self._allowed_root, mounted
        )
        if bash is self._bash:
            self._shown = mounted
        if places is None:
            places = [(WORKSPACE, self.workdir if self._on_folder else self.mirror)]
        places = places + [(f"{readonly.MOUNT}/{one.name}", one.folder) for one in shown]
        self.documents.begin(command, places)
        for recorder in self.recorders:
            recorder.places = places
        self._running = bash
        stood = self.pwd
        future = asyncio.ensure_future(bash.execute(command))
        try:
            result = await asyncio.shield(future)
            stdout = result.stdout or ""
            if holds_bytes(stdout):
                words = _words(bash.analyze(command))
                stands = (bash.shell_state().cwd, stood)
                stdout = await asyncio.to_thread(self.documents.readable, stdout, words, stands)
            stderr = result.stderr or ""
            if REFUSED_WRITE in stderr:
                attempt = f"{command}\n{stood}\n{stderr}"
                stderr += "".join(one.refusal_of(attempt) for one in self.recorders)
            return _Ran(result.exit_code, stdout, stderr)
        except asyncio.CancelledError:
            bash.cancel()
            bash = None  # this frame outlives the stop, in its traceback
            self._detach(future)
            raise

    def acts_after_stop(self) -> bool:
        """Whether a stopped command still acts on the folder itself."""
        return self._detached is not None and (self._on_folder or self._acting)

    def _detach(self, future) -> None:
        """Stop: the command goes on until it returns; then the mirror goes,
        and nothing of it is applied (the fallback mode: it acts on the
        folder, which a Stop cannot hold back)."""
        left = [folder for folder in (self.mirror, self._base) if folder is not None]
        self._base = None
        pending = self._pending_restore(self._R0, time.time_ns())
        # The command's own reference: gone with it, before its mirror goes
        # (Windows deletes no folder an instance still has open).
        running, self._bash = [self._running], None
        self._running = None

        async def wait_then_delete() -> None:
            try:
                await asyncio.wait_for(asyncio.shield(future), DETACHED_WAIT_S)
            except BaseException:  # noqa: BLE001 -- the outcome is dropped either way
                pass
            running.clear()
            if pending is not None and mirrors.take_restore(pending):
                await asyncio.to_thread(pending.run)
            for folder in left:
                await asyncio.to_thread(mirrors.delete, folder)

        task = asyncio.get_running_loop().create_task(wait_then_delete())
        mirrors.track(task)
        self._detached = task
        self.mirror = None

    # ------------------------------------------------------------ apply

    async def apply(self, measured: Measured, trash) -> None:
        """Apply what ``measured`` did to the work folder (creating it if it
        does not exist yet), in a thread. Raises ``cow.Conflict`` when the
        folder changed during the command (nothing applied), ``cow.ApplyError``
        or an ``OSError`` when the apply could not finish (rolled back, or
        left for ``recover``). The caller shields it from a Stop."""
        if measured.plan is None or not measured.plan.ops:
            return
        await asyncio.to_thread(self._apply, measured, trash)

    def _apply(self, measured: Measured, trash) -> None:
        self._ensure_workdir()
        token = measured.plan.token
        if self.chosen is not None:
            if not folders.reachable(self.workdir, self.chosen.volume):
                raise cow.Conflict("the folder is not there any more")
            applies.record(self.workdir, self.chosen.volume, token)
        # A process that dies here leaves the record, for ``applies.finish``.
        try:
            cow.apply(
                self.workdir,
                self.mirror,
                measured.plan,
                measured.R0,
                measured.M1,
                trash,
                touches=measured.touches and self.mode == MODE_HARDLINKS,
            )
        finally:
            if self.chosen is not None:
                applies.settle(self.workdir, self.chosen.volume, token)

    async def undo_metadata(self, measured: Measured) -> None:
        """A command not applied on a hard-link mirror: its ``touch`` and
        ``chmod`` reached the real files through the shared inode; give every
        original file its mode and date back, one the command also deleted or
        moved included (only the same object, checked by inode)."""
        if self.mode != MODE_HARDLINKS or not measured.R0:
            return
        await asyncio.to_thread(_restore_metadata, self.workdir, measured.R0, time.time_ns())

    def _pending_restore(self, R0: dict, stopped_ns: int):
        """A hard-link mirror's stopped command: the restore of the real
        files' metadata it owes, registered until it runs."""
        if self.mode != MODE_HARDLINKS or not R0:
            return None
        pending = mirrors.PendingRestore(self.workdir, R0, _restore_metadata, stopped_ns)
        mirrors.add_restore(pending)
        return pending

    def _restore_later(self, R0: dict) -> None:
        pending = self._pending_restore(R0, time.time_ns())
        if pending is None:
            return

        async def restore() -> None:
            if mirrors.take_restore(pending):
                await asyncio.to_thread(pending.run)

        mirrors.track(asyncio.get_running_loop().create_task(restore()))

    async def run_on_folder(self, measured: Measured, trash) -> Measured:
        """The fallback mode: run the classified command on the folder. A
        command that is not a read mounts the work folder first (creating
        it); the user's folder is mounted for it alone (``_in_place``)."""
        self._recorded()  # it is not measured: no list is open for it
        before = await asyncio.to_thread(_reserved_names, self.workdir, self.hidden)
        composed = None
        try:
            if self.chosen is not None:
                self._acting = True
                result, composed = await self._in_place(measured.command, writable=True)
                self._acting = False
            else:
                if not self._on_folder and measured.effects.safe != FILES_READ:
                    await asyncio.to_thread(self._ensure_workdir)
                    await self._mount_folder()
                if measured.effects.safe != FILES_READ:
                    self._unproven_ran = True
                result = await self._execute(measured.command, self._bash)
                await self._read_pwd()
        except compose.TooManyFolders as exc:
            return self._too_many(measured.command, exc)
        except OSError as exc:
            logger.warning(f"Shell folder not opened: {type(exc).__name__}", exc_info=True)
            measured.exit_code = 1
            measured.error = UNMEASURED_ERROR.format(reason=type(exc).__name__)
            return measured
        measured.exit_code = result.exit_code
        measured.stdout = result.stdout
        measured.stderr = result.stderr
        measured.ran = True
        measured.images = self.documents.taken()
        measured.notes = _left_out_notes(result, composed)
        if composed is not None and (
            measured.exit_code or measured.stderr or hides_errors(measured.command)
        ):
            levels = ", ".join(f"{WORKSPACE}/{p}" if p else WORKSPACE for p in composed.levels)
            measured.notes.append(LEVELS_NOTE.format(levels=levels))
        planted = (await asyncio.to_thread(_reserved_names, self.workdir, self.hidden)) - before
        if planted:
            for name in sorted(planted):
                await asyncio.to_thread(trash, str(self.workdir / name))
            measured.error = RESERVED_ERROR.format(
                detail=f" ({', '.join(sorted(planted))})"
            ).replace("nothing the command did was kept", "what it made there went to the Trash")
        return measured

    async def _mount_folder(self) -> None:
        """From the mirror to the work folder itself, standing at the same place."""
        self._bash = await asyncio.to_thread(self._make_bash, self.workdir)
        self._shown = None
        self._on_folder = True
        self._restore = self.pwd
        await self._go_to_pwd(self._bash)

    # ------------------------------------------------------------ release

    async def release(self) -> None:
        """Empty the mirror after a command, whatever became of it; its
        entries are deleted in the background. Never raises."""
        if self.mirror is None or self.mode == MODE_FALLBACK:
            return
        await self._release_now()

    async def _release_now(self) -> None:
        self._gc += 1
        aside = self.mirror.parent / f"{self.mirror.name}.gc-{self._gc}"
        try:
            await asyncio.to_thread(cow.empty_folder, self.mirror, aside)
        except OSError as exc:
            # An entry that refuses to move (another program, an access
            # list): this mirror and its instance are given up, and the next
            # command starts a new one where this one stood.
            logger.warning(
                f"Shell mirror {self.mirror.name} could not be emptied and is replaced: "
                f"{type(exc).__name__}"
            )
            self._bash = None
            if self.pwd != WORKSPACE:
                self._restore = self.pwd
            mirrors.discard(self.mirror)
            self.mirror = None
        mirrors.discard(aside)

    def close(self) -> None:
        """The run is over: its instance, which keeps the folder it mounts
        open (Windows deletes no open folder), then its mirror folder go (a
        detached command's, once it returns). Called on the event loop."""
        self._bash = self._running = None
        if self.mirror is not None:
            mirrors.discard(self.mirror)
            self.mirror = None


@dataclass(frozen=True)
class _Ran:
    """What a command gave, its output as the model may read it."""

    exit_code: int
    stdout: str
    stderr: str


def _words(analysis) -> list:
    """What the commands were given and read from, but for the commands that
    read documents: their output is text already."""
    words = [
        arg
        for simple in analysis.commands
        if simple.name not in DOCUMENT_COMMANDS
        for arg in simple.args
    ]
    words += [r.path for r in analysis.redirects if not r.is_write]
    return [word for word in words if word]


# The commands that may give a file a new date without writing it.
_TOUCHING = {"touch", "python", "python3", "tar", "unzip"}


def _touches(analysis) -> bool:
    return bool(
        analysis.is_opaque
        or analysis.has_dynamic_commands
        or analysis.has_interpreter_reentry
        or any(simple.name in _TOUCHING for simple in analysis.commands)
    )


def _left_out_notes(result, composed) -> list:
    """What a composed folder does not hold, when the command failed on something."""
    if composed is None or not composed.left_out or not (result.exit_code or result.stderr):
        return []
    names = f"{composed.left_out[0]}{_more(composed.left_out)}"
    return [LEFT_OUT_NOTE.format(names=names)]


def _trashed_bytes(plan: cow.Plan, R0: dict) -> Optional[int]:
    """How much a command sends to the Trash; None when nothing goes there."""
    if not plan.effects.trashed:
        return None
    return sum(R0[p].size for p in plan.lost)


def _chmod_online(M0: dict, M1: dict) -> Optional[str]:
    """A file only online whose stand-in the command gave another mode."""
    stand_ins = {M0[p].ino: M0[p].mode for p in getattr(M0, "online", ()) if M0[p].kind == "f"}
    for q, n in M1.items():
        if n.kind == "f" and stand_ins.get(n.ino, n.mode) != n.mode:
            return q
    return None


def _to_trash(path: str) -> None:
    from src.utils.trash import send_to_trash

    send_to_trash(Path(path))


def _mode_notes(M0: dict, M1: dict) -> list:
    """What to tell the model of a ``chmod`` the apply does not follow: a
    folder's mode never changes, and a file keeps its owner's right to read
    it (``cow.kept_mode``)."""
    names = [
        p
        for p, n in M0.items()
        if n.kind == "d" and p in M1 and M1[p].ino == n.ino and M1[p].mode != n.mode
    ]
    notes = []
    if names:
        notes.append(
            f"Note: chmod had no effect on the folder {names[0]}{_more(names)}: this shell "
            "never changes a folder's permissions."
        )
    # A mirror file is found again by its inode, wherever the command moved it.
    was = {n.ino: n for n in M0.values() if n.kind == "f"}
    kept = [
        q for q, n in M1.items() if n.kind == "f" and cow.kept_mode(n, was.get(n.ino)) != n.mode
    ]
    if kept:
        notes.append(
            f"Note: {kept[0]}{_more(kept)} stays readable by its owner: without that, no "
            "later command could run here."
        )
    return notes


def _more(names: list) -> str:
    return f" and {len(names) - 1} more" if len(names) > 1 else ""


def _reserved_names(folder: Path, hidden: frozenset = frozenset()) -> set:
    """The names at the folder's top that Erudi reserves, the marker aside,
    and the ``hidden`` ones that are there, whatever the spelling the disk
    takes for them. None are seen in a folder that cannot be listed."""
    if not folder.is_dir():
        return set()
    try:
        names = os.listdir(folder)
    except PermissionError:
        return set()
    return {
        name
        for name in names
        if name.startswith(cow.RESERVED_PREFIX) and name != ".erudi-workdir.json"
    } | {name for name in hidden if os.path.lexists(folder / name)}


def _restore_metadata(folder: Path, R0: dict, ended_ns: int, skip=frozenset()) -> None:
    """Every original file of ``R0`` still at its place gets its mode and
    date back where they differ (one ``lstat`` each; a file the command
    moved or deleted is at its place in the real folder all the same),
    except the ``skip`` paths, which a later command changed. A file whose
    size changed, or saved since ``ended_ns`` (when the command ended or was
    stopped), keeps its date: the user saved it. A file that refuses is left
    as it is."""
    now = time.time_ns()
    for rel, node in R0.items():
        if node.kind != "f" or rel in skip:
            continue
        target = cow._abs(folder, rel)
        st = cow._lstat(target)
        if st is None or st.st_ino != node.ino or not stat.S_ISREG(st.st_mode):
            continue
        saved = st.st_size != node.size or ended_ns < st.st_mtime_ns <= now
        try:
            if stat.S_IMODE(st.st_mode) != stat.S_IMODE(node.mode):
                os.chmod(target, stat.S_IMODE(node.mode))
            if st.st_mtime_ns != node.mtime_ns and not saved:
                os.utime(target, ns=(st.st_atime_ns, node.mtime_ns))
        except OSError as exc:
            logger.warning(f"Shell: a file's date or mode not restored: {type(exc).__name__}")
