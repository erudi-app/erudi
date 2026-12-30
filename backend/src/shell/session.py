"""One shell for one run of a conversation turn (#541).

A ``ShellSession`` holds one bashkit instance (``Bash``), created at the
run's first command and kept for its others, so a ``cd`` or a variable
lasts from one call to the next within the run. Network is off (bashkit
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
some network shares): the instance mounts the work folder itself, and a
command is classified before it runs (``src.shell.fallback``); a command
then acts on the folder directly, and a Stop cannot hold back what it
already did.

Every file system step runs in a thread; the instance's calls are awaited
on the event loop.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from src.core.logging import logger
from src.shell import cow, mirrors
from src.shell.effects import ShellEffects
from src.shell.fallback import classify

# Bound of one command, in seconds (bashkit's own timeout: exit code 124).
SHELL_TIMEOUT_S = 30
# A detached command (Stop) has returned by then; its mirror goes after it.
DETACHED_WAIT_S = SHELL_TIMEOUT_S + 1
# What the model reads of a command's output: its beginning and its end.
OUTPUT_HEAD_CHARS = 6000
OUTPUT_TAIL_CHARS = 2000

MODE_CLONE = "clone"
MODE_HARDLINKS = "hardlinks"
MODE_FALLBACK = "fallback"

_mode_cache: dict = {}


def cap_output(text: str, head: int = OUTPUT_HEAD_CHARS, tail: int = OUTPUT_TAIL_CHARS) -> str:
    """``text`` kept whole up to ``head + tail`` characters, else its first
    ``head`` and last ``tail`` with the number of characters left out."""
    if len(text) <= head + tail:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}"


def probe_mode(mirror_parent: Path, workdir: Path) -> str:
    """How this system mirrors a folder of ``workdir``'s volume into
    ``mirror_parent``: a clone, hard links, or neither (the fallback mode).
    Measured once per pair of volumes, with a throwaway file."""
    devices = (os.lstat(mirror_parent).st_dev, os.lstat(workdir.parent).st_dev)
    if devices[0] != devices[1]:
        return MODE_FALLBACK
    if devices in _mode_cache:
        return _mode_cache[devices]
    probe = mirror_parent / f"probe-{uuid.uuid4().hex[:8]}"
    probe.write_bytes(b"probe")
    mode = MODE_FALLBACK
    try:
        for candidate, make in (
            (MODE_CLONE, cow.clonefile),
            (MODE_HARDLINKS, os.link),
        ):
            if make is None:
                continue
            target = Path(f"{probe}.{candidate}")
            try:
                make(str(probe), str(target))
            except OSError:
                continue
            target.unlink()
            mode = candidate
            break
    finally:
        probe.unlink(missing_ok=True)
    _mode_cache[devices] = mode
    return mode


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

    def output(self) -> str:
        """What the model reads: the output, capped, then the exit code."""
        parts = []
        if self.stdout:
            parts.append(cap_output(self.stdout))
        if self.stderr:
            parts.append("[stderr]\n" + cap_output(self.stderr))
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
        self._bash = None
        self._detached: Optional[asyncio.Task] = None
        self._gc = 0

    # ------------------------------------------------------------ start

    async def _start(self) -> None:
        if self._bash is not None:
            return
        self.mirror = await asyncio.to_thread(mirrors.new_mirror_dir)
        self.workdir.parent.mkdir(parents=True, exist_ok=True)
        self.mode = await asyncio.to_thread(probe_mode, self.mirror.parent, self.workdir)
        if self.mode == MODE_FALLBACK:
            mounted = await asyncio.to_thread(self._ensure_workdir)
        else:
            mounted = self.mirror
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
                cwd="/workspace",
                timeout_seconds=SHELL_TIMEOUT_S,
                python=True,
                mounts=[{"host_path": str(mounted), "vfs_path": "/workspace", "writable": True}],
                allowed_mount_paths=[str(self._allowed_root)],
            )
            check = bash.execute_sync(f"test -f /workspace/{marker.name}")
            if check.exit_code != 0:
                raise RuntimeError(f"bashkit did not mount {mounted}")
        finally:
            marker.unlink(missing_ok=True)
        return bash

    # ------------------------------------------------------------ measure

    async def measure(self, command: str) -> Measured:
        """Run ``command`` on the mirror and measure it (the fallback mode:
        classify it, without running it). Cancelling it detaches the
        command (see the module docstring)."""
        await self._start()
        if self.mode == MODE_FALLBACK:
            analysis = self._bash.analyze(command)
            safe = classify(analysis, lambda rel: (self.workdir / rel).exists())
            effects = ShellEffects(unknown=safe is None, safe=safe)
            return Measured(command, effects, ran=False)
        clone = self.mode == MODE_CLONE
        try:
            R0, M0 = await asyncio.to_thread(
                cow.build_mirror, self.workdir, self.mirror, clone=clone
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
        result = await self._execute(command)
        M1 = await asyncio.to_thread(cow.scan, self.mirror, skip_reserved=False)
        changed = cow.content_changed_in(self.mirror, self.workdir) if clone else None
        measured = Measured(
            command,
            ShellEffects(),
            exit_code=result.exit_code,
            stdout=result.stdout or "",
            stderr=result.stderr or "",
            R0=R0,
            M1=M1,
        )
        try:
            plan = await asyncio.to_thread(cow.diff, R0, M0, M1, None, changed)
        except cow.ReservedName as exc:
            measured.error = (
                f"Names starting with {cow.RESERVED_PREFIX} are reserved at the top of "
                f"/workspace ({exc}); nothing the command did was kept."
            )
            return measured
        measured.plan = plan
        measured.effects = ShellEffects(
            measured=plan.effects,
            folder_files=_folder_files(plan.effects, R0),
            subtree=_subtree(plan.effects, R0),
        )
        return measured

    async def _execute(self, command: str):
        future = asyncio.ensure_future(self._bash.execute(command))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            self._bash.cancel()
            self._detach(future)
            raise

    def _detach(self, future) -> None:
        """Stop: the command goes on in the mirror until it returns; then
        the mirror goes, and nothing of it is applied."""
        mirror = self.mirror

        async def wait_then_delete() -> None:
            try:
                await asyncio.wait_for(asyncio.shield(future), DETACHED_WAIT_S)
            except BaseException:  # noqa: BLE001 -- the outcome is dropped either way
                pass
            await asyncio.to_thread(_delete, mirror)

        task = asyncio.get_running_loop().create_task(wait_then_delete())
        mirrors.track(task)
        self._detached = task
        self.mirror = None

    # ------------------------------------------------------------ apply

    async def apply(self, measured: Measured, trash) -> None:
        """Apply what ``measured`` did to the work folder (creating it if it
        does not exist yet). Raises ``cow.Conflict`` when the folder changed
        during the command (nothing applied), ``cow.ApplyError`` or an
        ``OSError`` when the apply could not finish (rolled back, or left
        for ``recover``)."""
        if measured.plan is None or not measured.plan.ops:
            return
        await asyncio.to_thread(self._ensure_workdir)
        await asyncio.to_thread(
            cow.apply, self.workdir, self.mirror, measured.plan, measured.R0, measured.M1, trash
        )

    async def run_on_folder(self, measured: Measured) -> Measured:
        """The fallback mode: run the classified command on the folder."""
        result = await self._execute(measured.command)
        measured.exit_code = result.exit_code
        measured.stdout = result.stdout or ""
        measured.stderr = result.stderr or ""
        measured.ran = True
        return measured

    # ------------------------------------------------------------ release

    async def release(self) -> None:
        """Empty the mirror after a command, whatever became of it; its
        entries are deleted in the background."""
        if self.mirror is None or self.mode == MODE_FALLBACK:
            return
        await self._release_now()

    async def _release_now(self) -> None:
        self._gc += 1
        aside = self.mirror.parent / f"{self.mirror.name}.gc-{self._gc}"
        await asyncio.to_thread(cow.empty_folder, self.mirror, aside)
        mirrors.discard(aside)

    def close(self) -> None:
        """The run is over: its mirror folder goes (after a detached
        command, once it returns). Called on the event loop."""
        if self.mirror is not None:
            mirrors.discard(self.mirror)
            self.mirror = None


def _delete(path: Optional[Path]) -> None:
    import shutil

    if path is not None:
        shutil.rmtree(path, ignore_errors=True)


def _subtree(effects: cow.Effects, R0: dict) -> tuple:
    """Every path the folder held under what the command destroyed or
    replaced (Auto mode checks each one)."""
    roots = [*effects.deleted, *effects.modified, *(p for p, _by in effects.overwritten)]
    return tuple(sorted(p for p in R0 for root in roots if p.startswith(root + "/")))


def _folder_files(effects: cow.Effects, R0: dict) -> tuple:
    """For each destroyed folder, the files it held (the card counts them)."""
    out = []
    for path in effects.deleted:
        node = R0.get(path)
        if node is not None and node.kind == "d":
            count = sum(1 for p, n in R0.items() if n.kind == "f" and p.startswith(path + "/"))
            out.append((path, count))
    return tuple(out)
