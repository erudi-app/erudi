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
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from src.core.logging import logger
from src.shell import cow, mirrors
from src.shell.effects import FILES_READ, ShellEffects, destroyed_subtree, folder_file_counts
from src.shell.fallback import RESERVED, classify

# Bound of one command, in seconds (bashkit's own timeout: exit code 124).
SHELL_TIMEOUT_S = 30
# A detached command (Stop) has returned by then; its mirror goes after it.
DETACHED_WAIT_S = SHELL_TIMEOUT_S + 1
# What the model reads of a command's output: its beginning and its end.
OUTPUT_HEAD_CHARS = 6000
OUTPUT_TAIL_CHARS = 2000

MODE_CLONE = cow.MODE_CLONE
MODE_HARDLINKS = cow.MODE_HARDLINKS
MODE_FALLBACK = cow.MODE_FALLBACK
probe_mode = cow.probe_mode


def cap_output(text: str, head: int = OUTPUT_HEAD_CHARS, tail: int = OUTPUT_TAIL_CHARS) -> str:
    """``text`` kept whole up to ``head + tail`` characters, else its first
    ``head`` and last ``tail`` with the number of characters left out."""
    if len(text) <= head + tail:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}"


WORKSPACE = "/workspace"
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
    # What the output alone would hide from the model.
    notes: list = field(default_factory=list)

    def output(self) -> str:
        """What the model reads: the output, capped, the notes, then the exit code."""
        parts = []
        if self.stdout:
            parts.append(cap_output(self.stdout))
        if self.stderr:
            parts.append("[stderr]\n" + cap_output(self.stderr))
        parts.extend(self.notes)
        parts.append(f"[exit code {self.exit_code}]")
        return "\n".join(parts)


class ShellSession:
    """See the module docstring. ``ensure_workdir`` creates the work folder
    (marked) and returns it; ``allowed_root`` is the folder bashkit may
    mount from (the agent's home)."""

    def __init__(
        self,
        workdir: Path,
        *,
        ensure_workdir: Callable[[], Path],
        allowed_root: Path,
    ):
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
        self.mirror = await asyncio.to_thread(mirrors.new_mirror_dir)
        self.workdir.parent.mkdir(parents=True, exist_ok=True)
        self.mode = await asyncio.to_thread(probe_mode, self.mirror.parent, self.workdir)
        # The fallback mode mounts the work folder once it exists (S8: a
        # read never creates it); until then the empty mirror folder.
        self._on_folder = self.mode == MODE_FALLBACK and self.workdir.is_dir()
        mounted = self.workdir if self._on_folder else self.mirror
        self._bash = await asyncio.to_thread(self._make_bash, mounted)
        logger.info(f"Shell started: mode={self.mode}, folder={self.workdir.name}")

    def _make_bash(self, mounted: Path):
        from bashkit import Bash

        # A mount bashkit refuses only warns and leaves /workspace missing:
        # a marker proves the mount before any command runs.
        marker = mounted / f"{cow.RESERVED_PREFIX}mount-check-{uuid.uuid4().hex[:8]}"
        marker.write_text("ok", encoding="utf-8")
        try:
            bash = Bash(
                cwd=WORKSPACE,
                timeout_seconds=SHELL_TIMEOUT_S,
                python=True,
                mounts=[{"host_path": str(mounted), "vfs_path": WORKSPACE, "writable": True}],
                allowed_mount_paths=[str(self._allowed_root)],
                custom_builtins=None if LINKS_WORK else {"ln": _no_links},
            )
            check = bash.execute_sync(f"test -f {WORKSPACE}/{marker.name}")
            if check.exit_code != 0:
                raise RuntimeError(f"bashkit did not mount {mounted}")
        finally:
            marker.unlink(missing_ok=True)
        return bash

    async def _go_to_pwd(self) -> None:
        """A resumed run, or a new instance: stand where the shell stood
        (where the shell really is when the folder is gone)."""
        if self._restore is not None:
            await self._bash.execute(f"cd {shlex.quote(self._restore)} 2>/dev/null")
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

    async def _measure(self, command: str) -> Measured:
        await self._start()
        if self.mode == MODE_FALLBACK:
            await self._go_to_pwd()
            analysis = self._bash.analyze(command)
            verdict = classify(command, analysis, pwd=self.pwd)
            if verdict == FILES_READ and not self._proven_reads_hold():
                verdict = None
            if verdict == RESERVED:
                return Measured(
                    command,
                    ShellEffects(),
                    exit_code=1,
                    ran=False,
                    error=RESERVED_ERROR.format(detail=""),
                )
            return Measured(command, ShellEffects(unknown=verdict is None, safe=verdict), ran=False)
        clone = self.mode == MODE_CLONE
        try:
            R0, M0 = await asyncio.to_thread(
                cow.build_mirror, self.workdir, self.mirror, clone=clone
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
        except cow.MirrorUnsupported as exc:
            await self._release_now()
            return Measured(
                command,
                ShellEffects(),
                exit_code=1,
                ran=False,
                error=f"The work folder could not be prepared for the command ({exc}).",
            )
        self._R0 = R0
        await self._go_to_pwd()
        result = await self._execute(command)
        try:
            await self._read_pwd()
            measured = Measured(
                command,
                ShellEffects(),
                exit_code=result.exit_code,
                stdout=result.stdout or "",
                stderr=result.stderr or "",
                R0=R0,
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
        measured.M1 = cow.scan(self.mirror, skip_reserved=False)
        changed = cow.content_changed_in(self.mirror, self.workdir) if clone else None
        plan = cow.diff(measured.R0, M0, measured.M1, None, changed)
        measured.plan = plan
        measured.notes = _mode_notes(M0, measured.M1)
        # Before the rules and their card: nothing asks for what cannot be done.
        held = cow.held_paths(self.workdir, plan, measured.R0)
        if held:
            measured.error = held_error(held)
        measured.effects = ShellEffects(
            measured=plan.effects,
            folder_files=folder_file_counts(plan.effects, measured.R0),
            subtree=destroyed_subtree(plan.effects, measured.R0),
        )

    async def _execute(self, command: str):
        future = asyncio.ensure_future(self._bash.execute(command))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            self._bash.cancel()
            self._detach(future)
            raise

    def _detach(self, future) -> None:
        """Stop: the command goes on until it returns; then the mirror goes,
        and nothing of it is applied (the fallback mode: it acts on the
        folder, which a Stop cannot hold back)."""
        mirror = self.mirror
        pending = self._pending_restore(self._R0, time.time_ns())
        # The command's own reference: gone with it, before its mirror goes
        # (Windows deletes no folder an instance still has open).
        running, self._bash = [self._bash], None

        async def wait_then_delete() -> None:
            try:
                await asyncio.wait_for(asyncio.shield(future), DETACHED_WAIT_S)
            except BaseException:  # noqa: BLE001 -- the outcome is dropped either way
                pass
            running.clear()
            if pending is not None and mirrors.take_restore(pending):
                await asyncio.to_thread(pending.run)
            if mirror is not None:
                await asyncio.to_thread(mirrors.delete, mirror)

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
        await asyncio.to_thread(self._ensure_workdir)
        await asyncio.to_thread(
            cow.apply, self.workdir, self.mirror, measured.plan, measured.R0, measured.M1, trash
        )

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
        command that is not a read mounts the folder first (creating it)."""
        if not self._on_folder and measured.effects.safe != FILES_READ:
            try:
                await asyncio.to_thread(self._ensure_workdir)
                self._bash = await asyncio.to_thread(self._make_bash, self.workdir)
            except OSError as exc:
                logger.warning(f"Shell folder not opened: {type(exc).__name__}", exc_info=True)
                measured.exit_code = 1
                measured.error = UNMEASURED_ERROR.format(reason=type(exc).__name__)
                return measured
            self._on_folder = True
            self._restore = self.pwd
            await self._go_to_pwd()
        before = await asyncio.to_thread(_reserved_names, self.workdir)
        if measured.effects.safe != FILES_READ:
            self._unproven_ran = True
        result = await self._execute(measured.command)
        await self._read_pwd()
        measured.exit_code = result.exit_code
        measured.stdout = result.stdout or ""
        measured.stderr = result.stderr or ""
        measured.ran = True
        planted = (await asyncio.to_thread(_reserved_names, self.workdir)) - before
        if planted:
            for name in sorted(planted):
                await asyncio.to_thread(trash, str(self.workdir / name))
            measured.error = RESERVED_ERROR.format(
                detail=f" ({', '.join(sorted(planted))})"
            ).replace("nothing the command did was kept", "what it made there went to the Trash")
        return measured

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
        self._bash = None
        if self.mirror is not None:
            mirrors.discard(self.mirror)
            self.mirror = None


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


def _reserved_names(folder: Path) -> set:
    """The names at the folder's top that Erudi reserves, the marker and the
    mount check aside. None are seen in a folder that cannot be listed."""
    if not folder.is_dir():
        return set()
    try:
        names = os.listdir(folder)
    except PermissionError:
        return set()
    return {
        name
        for name in names
        if name.startswith(cow.RESERVED_PREFIX)
        and name != ".erudi-workdir.json"
        and not name.startswith(f"{cow.RESERVED_PREFIX}mount-check-")
    }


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
