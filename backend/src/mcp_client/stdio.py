"""The process of a local MCP server, and the messages it exchanges.

JSON-RPC messages, one per line, on the server's input and output. The transport is ours
rather than the library's: on Windows the backend runs asyncio's selector loop, where the
library waits for the process in a thread nothing can cancel, so a server that ignores the end
of its input would hold the shutdown for good. Here three daemon threads read and write the
pipes, the same way on the three systems, and every wait of the stop has a bound.

**The stop takes the whole tree** (``npx`` and ``uvx`` start the server as a child of their
own): the input is closed, which asks a server to leave, then the process group is ended
(macOS, Linux) or the job (Windows, ``src.core.child_stop``). On macOS and Linux, the children
that left the group for a session of their own are ended one by one; one whose parent is gone
too has nothing left that ties it to the server, and stays.

**A backend killed outright** cannot stop anything. On Windows its own job ends its children.
Elsewhere a server sees its input close, and most leave; ``mcp_children.json``, in the data
folder, lets the next start end one that stayed (``end_orphans``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Iterable, Mapping, Optional

import psutil

from src.core.child_stop import start_child, stop_child_tree
from src.core.logging import logger
from src.core.subprocess_flags import hidden_console_creationflags
from src.launcher.runtime_paths import get_runtime_paths

#: The waits of a stop: for a server to leave by itself, for its group to
#: answer SIGTERM, for SIGKILL to be seen. Their sum is in the shutdown budget.
LEAVE_TIMEOUT_S = 1.0
TERM_TIMEOUT_S = 1.0
KILL_TIMEOUT_S = 0.5

#: A longer line is no message: the server is stopped.
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
ERROR_TAIL_BYTES = 4096
_CHILDREN_FILE = "mcp_children.json"
_POSIX = sys.platform != "win32"


class LocalServer:
    """The process: started, read, written to and stopped. Every method blocks
    for a bounded time but ``error_tail``."""

    def __init__(self, argv: list[str], env: Mapping[str, str]):
        self._argv = argv
        self._env = dict(env)
        self._outgoing: queue.SimpleQueue = queue.SimpleQueue()
        self._errors: deque = deque(maxlen=ERROR_TAIL_BYTES)
        self._proc: Optional[subprocess.Popen] = None

    def start(self, deliver, ended) -> None:
        """Start it. ``deliver(line)`` is called for every line it writes and
        ``ended()`` once its output is over, both on a thread of their own."""
        self._proc = start_child(
            self._argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._env,
            cwd=Path.home(),
            creationflags=hidden_console_creationflags(),
            # A group of its own: what the stop ends, and out of reach of a
            # Ctrl-C meant for a dev backend.
            start_new_session=_POSIX,
        )
        _remember(self._proc.pid)
        for target, args in (
            (self._read, (deliver, ended)),
            (self._write, ()),
            (self._read_errors, ()),
        ):
            threading.Thread(target=target, args=args, name="erudi-mcp", daemon=True).start()

    def send(self, line: bytes) -> None:
        self._outgoing.put(line)

    def exit_code(self) -> Optional[int]:
        return self._proc.poll()

    def error_tail(self) -> str:
        """The end of what it wrote on its standard error."""
        return bytes(self._errors).decode("utf-8", "replace").strip()

    def _read(self, deliver, ended) -> None:
        try:
            while line := self._proc.stdout.readline(MAX_MESSAGE_BYTES + 1):
                if len(line) > MAX_MESSAGE_BYTES:
                    logger.warning("An MCP server wrote a message larger than the limit")
                    break
                deliver(line)
        except (OSError, ValueError):
            pass  # The pipe was closed under the read: the stop does that.
        finally:
            ended()

    def _write(self) -> None:
        try:
            while (line := self._outgoing.get()) is not None:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
        except OSError:
            pass  # The server closed its input or left: its output says so.
        finally:
            with contextlib.suppress(OSError):
                self._proc.stdin.close()

    def _read_errors(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            while chunk := self._proc.stderr.read1(ERROR_TAIL_BYTES):
                self._errors.extend(chunk)

    def stop(self) -> None:
        """Ask it to leave, then end it with everything it started."""
        proc = self._proc
        if proc is None:
            return
        started = _descendants(proc.pid) if _POSIX else []
        self._outgoing.put(None)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=LEAVE_TIMEOUT_S)
        if _POSIX:
            _end_group(proc)
            for child in started:
                # psutil checks that the pid is still the same process.
                with contextlib.suppress(psutil.Error):
                    child.kill()
        else:
            with contextlib.suppress(Exception):
                stop_child_tree(proc)
        _forget(proc.pid)


def _descendants(pid: int) -> list[psutil.Process]:
    with contextlib.suppress(psutil.Error):
        return psutil.Process(pid).children(recursive=True)
    return []


def _signal_group(group: int, number: int) -> bool:
    """Whether the group still had a process to receive it."""
    try:
        os.killpg(group, number)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # macOS says so of a group whose last members are dead, not yet reaped.
        return False


def _end_group(proc: subprocess.Popen) -> None:
    # The server leads its session, so its pid names the group, which outlives it.
    for number, timeout in ((signal.SIGTERM, TERM_TIMEOUT_S), (signal.SIGKILL, KILL_TIMEOUT_S)):
        if not _signal_group(proc.pid, number):
            # Not a proof that it is over: macOS also refuses while a process is
            # being replaced by another (its Python starts that way). `poll`
            # says whether the server left; one that did not is signalled alone.
            if proc.poll() is not None:
                return
            proc.send_signal(number)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None and not _signal_group(proc.pid, 0):
                return
            time.sleep(0.02)


# ------------------------------------------------- the messages, for a session


@contextlib.asynccontextmanager
async def messages_of(server: LocalServer):
    """Start ``server`` and give the two streams an MCP session talks on, with an
    event set when its output ends. Leaving the block stops it."""
    import anyio
    from mcp.shared.message import SessionMessage
    from mcp.types import JSONRPCMessage

    loop = asyncio.get_running_loop()
    ended = asyncio.Event()
    received, incoming = anyio.create_memory_object_stream(0)
    outgoing, to_send = anyio.create_memory_object_stream(0)

    def deliver(line: bytes) -> None:
        try:
            message = SessionMessage(JSONRPCMessage.model_validate_json(line))
        except ValueError:
            # A banner or a log line: some servers write them on their output.
            return
        # Waits for the session to take it: a server that floods is slowed down.
        asyncio.run_coroutine_threadsafe(received.send(message), loop).result()

    def over() -> None:
        with contextlib.suppress(RuntimeError):  # The loop is closed: nobody to tell.
            loop.call_soon_threadsafe(ended.set)
            loop.call_soon_threadsafe(received.close)

    def read_until_closed(line: bytes) -> None:
        try:
            deliver(line)
        except (anyio.BrokenResourceError, anyio.ClosedResourceError, RuntimeError) as exc:
            raise OSError("the session is over") from exc

    async def write() -> None:
        async for message in to_send:
            line = message.message.model_dump_json(by_alias=True, exclude_none=True)
            server.send(line.encode("utf-8") + b"\n")

    try:
        # To its end even when cancelled: the stop below needs a process, or none.
        await _finish(asyncio.to_thread(server.start, read_until_closed, over))
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(write)
            try:
                yield incoming, outgoing, ended
            finally:
                tasks.cancel_scope.cancel()
    finally:
        for stream in (received, incoming, outgoing, to_send):
            stream.close()
        # Shielded: a cancelled connection still leaves no process behind.
        await _finish(asyncio.to_thread(server.stop))


async def _finish(work) -> None:
    """Await ``work`` to its end, then raise the cancellation that came meanwhile."""
    task = asyncio.ensure_future(work)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled
    task.result()


# ------------------------------------------------ what a killed backend left

_children_lock = threading.Lock()


def _children_path() -> Path:
    return get_runtime_paths().data_dir / _CHILDREN_FILE


def _read_children() -> dict[str, float]:
    try:
        return json.loads(_children_path().read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def _write_children(children: Mapping[str, float]) -> None:
    if children:
        _children_path().write_text(json.dumps(children), encoding="utf-8")
    else:
        _children_path().unlink(missing_ok=True)


def _remember(pid: int) -> None:
    if not _POSIX:
        return  # The backend's own job ends its children with it.
    with _children_lock, contextlib.suppress(psutil.NoSuchProcess):
        _write_children({**_read_children(), str(pid): psutil.Process(pid).create_time()})


def _forget(pid: int) -> None:
    if not _POSIX:
        return
    with _children_lock:
        children = _read_children()
        if children.pop(str(pid), None) is not None:
            _write_children(children)


def end_orphans() -> None:
    """End the servers a backend killed outright left running: those whose pid
    is still the process it started (same creation time). Blocking."""
    with _children_lock:
        children = _read_children()
        for pid in _still_ours(children):
            logger.warning(f"Ending a local MCP server a previous run left: pid {pid}")
            _signal_group(pid, signal.SIGKILL)
        _write_children({})


def _still_ours(children: Mapping[str, float]) -> Iterable[int]:
    for pid, created in children.items():
        with contextlib.suppress(psutil.Error):
            if abs(psutil.Process(int(pid)).create_time() - created) < 0.01:
                yield int(pid)
