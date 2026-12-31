"""The connection to one MCP server.

**Two tasks.** The owner (``_live``) decides: when to try, when to try again, when to stop. It
runs nothing of the library, so nothing holds it. Each try is a task of its own (``_hold``),
which enters the transport and the session, lists the tools, and stays there until the session
is over. The library may raise something else than the cancellation it was given, or wait for a
server that never answers, even to say goodbye: whatever ended the session, the owner gives the
try a bounded time to end (``_end``) and goes on.

**The turns borrow the session** (:meth:`Connection.call`), and each session says when it is over
(``_Open.over``): a call never outlives the session it was made on.

A lost connection is opened again by itself, later and later (``RETRY_DELAYS_S``); a state only
the user can change (a sign-in, a missing program, a refused key) waits for them.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Awaitable, Callable, Mapping, Optional

from src.core.exceptions import AppBaseException
from src.core.logging import logger
from src.launcher.log_version import app_version_from_env
from src.mcp_client import command
from src.mcp_client.definitions import (
    INSTRUCTIONS_CHARS,
    MAX_TOOLS,
    Listing,
    short_line,
)

STATE_OFF = "off"
STATE_CONNECTING = "connecting"
STATE_READY = "ready"
STATE_FAILED = "failed"
STATE_SIGN_IN = "sign_in"
STATE_KEY_REFUSED = "key_refused"
STATE_MISSING_PROGRAM = "missing_program"
#: The states that wait for the user: nothing is tried again by itself.
_WAIT_FOR_THE_USER = frozenset({STATE_SIGN_IN, STATE_KEY_REFUSED, STATE_MISSING_PROGRAM})

RETRY_DELAYS_S = (2.0, 5.0, 15.0, 60.0, 300.0)
#: A session that lasted this long was a working one: the next loss starts the delays again.
SETTLED_AFTER_S = 60.0
ONLINE_CONNECT_TIMEOUT_S = 30.0
#: ``uvx`` and ``npx`` download the server the first time they run it.
LOCAL_CONNECT_TIMEOUT_S = 180.0
CALL_TIMEOUT_S = 60.0
REOPEN_TIMEOUT_S = 10.0
#: The waits of a stop: for an online server to be told, then for the try to end once cancelled
#: (the process of a local one included, ``stdio``). Together under ``hub.MCP_STOP_SECONDS``.
GOODBYE_TIMEOUT_S = 1.0
END_TIMEOUT_S = 2.8
#: The tools of a server that says they changed are listed again this long after.
RELIST_AFTER_S = 2.0

ONLINE = "online"
LOCAL = "local"


def config_secret(server_id: int) -> str:
    """The name of the secret that holds a server's key, the query string of its
    address and the values of its variables."""
    return f"mcp/{server_id}/config"


def oauth_secret(server_id: int) -> str:
    """The name of the secret that holds the tokens of a server's sign-in."""
    return f"mcp/{server_id}/oauth"


@dataclass(frozen=True)
class ServerConfig:
    """A server as it is connected to, its secrets included: never logged."""

    id: int
    name: str
    kind: str
    url: Optional[str] = None
    command: Optional[str] = None
    key: Optional[str] = field(default=None, repr=False)
    query: Optional[str] = field(default=None, repr=False)
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    language: str = "en"

    @property
    def address(self) -> str:
        return f"{self.url}?{self.query}" if self.query else self.url or ""


@dataclass(frozen=True)
class Status:
    """Where a connection stands. ``reason`` is a code the interface has words
    for; ``detail`` completes it: the missing program, or what a local server
    said before it left."""

    state: str
    reason: Optional[str] = None
    detail: Optional[str] = None


class ServerUnavailable(Exception):
    """The server has no session to call it on."""


class ServerLost(Exception):
    """The session ended before the call was answered."""


class SignInNotStarted(Exception):
    """The connection ended before the server gave an address to sign in at:
    ``status`` says why."""

    def __init__(self, status: Status):
        super().__init__(status.reason or status.state)
        self.status = status


class _Failed(Exception):
    def __init__(self, status: Status):
        super().__init__(status.reason or status.state)
        self.status = status


class _Open:
    """A session the turns may call on, until it is ``over``."""

    def __init__(self, session: Any):
        self.session = session
        self.over = asyncio.Event()
        self.calls: set = set()
        # The server does not know it any more (404): each call in flight is told so.
        self.forgotten = False


#: Tries that did not end when they were told to: asyncio only keeps a weak reference.
_ABANDONED: set = set()

Listed = Callable[[int, Optional[str], list], Awaitable[None]]


class Connection:
    """See the module docstring. ``listed(server id, instructions, tools)`` is
    awaited after every listing, before the server counts as ready."""

    def __init__(self, config: ServerConfig, listed: Listed):
        self.config = config
        self._status = Status(STATE_CONNECTING)
        self._listed = listed
        self._open: Optional[_Open] = None
        # What the server last said of itself and its tools.
        self._saved: Optional[tuple] = None
        self._task: Optional[asyncio.Task] = None
        self.stopping = False
        # Set once the session of the try is over, with the failure that ended it.
        self._leaving = asyncio.Event()
        self._failure: Optional[Exception] = None
        # Set when an answer of the session was no message, or too large for one.
        self._broken = asyncio.Event()
        # Set to end the try in progress, or the wait before the next one.
        self._again = asyncio.Event()
        self._changed = asyncio.Condition()
        # The sign-in the next try runs, and the one the current try does.
        self._asked_sign_in: Any = None
        self._sign_in: Any = None

    @property
    def status(self) -> Status:
        if self.stopping:
            return Status(STATE_OFF)
        if self._status.state == STATE_READY and self._usable is None:
            return Status(STATE_CONNECTING)  # Just lost: the owner is on its way to say it.
        return self._status

    @property
    def _usable(self) -> Optional[_Open]:
        live = self._open
        return live if live is not None and not live.over.is_set() and not live.forgotten else None

    # ------------------------------------------------------------- its life

    def start(self) -> None:
        self._task = asyncio.create_task(self._live(), name=f"mcp-{self.config.id}")

    async def stop(self) -> None:
        """End the session, and the process with it, within the bounds above."""
        self.stopping = True
        self._drop_asked_sign_in()
        self._again.set()
        if self._task is not None:
            await asyncio.wait({self._task})

    def retry(self) -> None:
        """Try again now, whatever is being waited for."""
        self._again.set()

    async def _live(self) -> None:
        loop = asyncio.get_running_loop()
        failures = 0
        refresh_path = False
        while not self.stopping:
            self._again.clear()
            self._sign_in, self._asked_sign_in = self._asked_sign_in, None
            opened = loop.time()
            await self._set(Status(STATE_CONNECTING))
            status = await self._try(refresh_path)
            self._end_sign_in(status)
            if self._again.is_set():
                continue
            if loop.time() - opened > SETTLED_AFTER_S:
                failures = 0
            delay = None
            if status.state not in _WAIT_FOR_THE_USER:
                delay = RETRY_DELAYS_S[min(failures, len(RETRY_DELAYS_S) - 1)]
                failures += 1
            refresh_path = status.state == STATE_MISSING_PROGRAM
            logger.warning(
                f"MCP server {self.config.id} not connected: state={status.state}, "
                f"reason={status.reason}, "
                f"{'waiting for the user' if delay is None else f'next try in {delay:g} s'}"
            )
            await self._set(status)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._again.wait(), delay)

    async def _try(self, refresh_path: bool) -> Status:
        """One try, until its session is over or ``_again`` is set: how it ended."""
        self._open = self._failure = None
        self._leaving.clear()
        attempt = asyncio.create_task(self._hold(refresh_path))
        waits = [asyncio.create_task(event.wait()) for event in (self._again, self._leaving)]
        await asyncio.wait({attempt, *waits}, return_when=asyncio.FIRST_COMPLETED)
        for wait in waits:
            wait.cancel()
        if not attempt.done():
            await self._end(attempt)
        if self._again.is_set():
            return self.status
        # The session's own failure first: the library may turn it into another.
        failure = self._failure
        if failure is None and attempt.done() and not attempt.cancelled():
            failure = attempt.exception()
        return Status(STATE_FAILED, "protocol") if failure is None else self._status_of(failure)

    async def _end(self, attempt: asyncio.Task) -> None:
        """End a try, whatever it is doing."""
        live = self._open
        if live is not None:
            if live.forgotten and live.calls and not self.stopping:
                await asyncio.wait(live.calls, timeout=GOODBYE_TIMEOUT_S)
            live.over.set()
        if self._leaving.is_set() or (live is not None and self.config.kind == ONLINE):
            # Leaving by itself, the library tells an online server.
            await asyncio.wait({attempt}, timeout=GOODBYE_TIMEOUT_S)
        attempt.cancel()
        _done, late = await asyncio.wait({attempt}, timeout=END_TIMEOUT_S)
        if late:
            logger.warning(f"MCP server {self.config.id}: its connection does not end")
            _ABANDONED.add(attempt)
            attempt.add_done_callback(_ABANDONED.discard)
        # Read, or asyncio reports it as never retrieved.
        attempt.add_done_callback(lambda task: task.cancelled() or task.exception())

    def _end_sign_in(self, status: Status) -> None:
        """The try is over: whoever still waits for an address is told."""
        sign_in, self._sign_in = self._sign_in, None
        if sign_in is not None and not sign_in.address.done():
            sign_in.address.set_exception(SignInNotStarted(status))

    async def _set(self, status: Status) -> None:
        self._status = status
        async with self._changed:
            self._changed.notify_all()

    # ----------------------------------------------------------- one session

    async def _hold(self, refresh_path: bool) -> None:
        """Open a session and keep it until it is over."""
        self._broken = asyncio.Event()
        if self.config.kind == LOCAL:
            async with self._local(refresh_path) as (read, write, ended, server):
                with self._told():
                    try:
                        await self._session_over(read, write, ended, LOCAL_CONNECT_TIMEOUT_S)
                    except Exception as exc:
                        await self._explain_exit(server, ended)
                        raise exc
                    if ended.is_set():
                        await self._explain_exit(server, ended)
        else:
            async with self._online() as (read, write, timeout):
                with self._told():
                    await self._session_over(read, write, asyncio.Event(), timeout)

    @contextlib.contextmanager
    def _told(self):
        """Tell the owner that the session is over, before the transport is left: that may wait
        for the server without an end."""
        try:
            yield
        except Exception as exc:
            self._failure = exc
            raise
        finally:
            self._leaving.set()

    async def _session_over(self, read, write, ended: asyncio.Event, timeout: float) -> None:
        from mcp.types import Implementation, ServerNotification, ToolListChangedNotification

        from src.mcp_client.session import Session

        relist, broken = asyncio.Event(), self._broken

        async def heard(message) -> None:
            if isinstance(message, Exception):
                broken.set()  # An answer that is no message: whoever waits for it waits in vain.
            elif isinstance(message, ServerNotification) and isinstance(
                message.root, ToolListChangedNotification
            ):
                relist.set()

        client = Implementation(name="Erudi", version=app_version_from_env() or "dev")
        async with Session(read, write, client_info=client, message_handler=heard) as session:
            async with asyncio.timeout(timeout):
                hello = await session.initialize()
                await self._list(session, hello.instructions)
            if self._sign_in is not None:
                self._sign_in.finish()
                if not self._sign_in.address.done():
                    self._sign_in.address.set_result(None)
            live = self._open = _Open(session)
            try:
                await self._set(Status(STATE_READY))
                logger.info(f"MCP server {self.config.id} connected")
                ends = (live.over, ended, broken)
                while await _first_of(*ends, relist) is relist:
                    # Once for all the changes of a moment, however many it announces.
                    if await _first_of(*ends, timeout=RELIST_AFTER_S) is not None:
                        break
                    relist.clear()
                    async with asyncio.timeout(ONLINE_CONNECT_TIMEOUT_S):
                        await self._list(session, hello.instructions)
            finally:
                # Before the library closes anything: a call in flight learns it now.
                live.over.set()

    async def _list(self, session, instructions: Optional[str]) -> None:
        reading, kept, seen, cursor = Listing(), [], 0, None
        try:
            while seen < MAX_TOOLS:
                page = await session.list_tools(cursor)
                kept += await asyncio.to_thread(reading.read, page.tools[: MAX_TOOLS - seen])
                seen += len(page.tools)
                cursor = page.nextCursor
                if not cursor:
                    break
        finally:
            # A cancelled wait does not end its thread.
            reading.given_up = True
        listing = short_line(instructions or "", INSTRUCTIONS_CHARS), kept
        if listing == self._saved:
            return
        try:
            await self._listed(self.config.id, *listing)
        except Exception as exc:
            logger.exception(f"The tools of MCP server {self.config.id} could not be saved")
            raise _Failed(Status(STATE_FAILED, "not_saved")) from exc
        self._saved = listing

    @contextlib.asynccontextmanager
    async def _local(self, refresh_path: bool):
        from src.mcp_client.stdio import LocalServer, messages_of

        try:
            program, *arguments = command.split_command(self.config.command or "")
        except command.InvalidCommand as exc:
            raise _Failed(Status(STATE_FAILED, "bad_command")) from exc
        path = await asyncio.to_thread(command.search_path, refresh=refresh_path)
        found = await asyncio.to_thread(command.find_program, program, path)
        if found is None:
            label = command.program_label(program)
            raise _Failed(Status(STATE_MISSING_PROGRAM, "missing_program", label))
        try:
            command.check_batch_file([found, *arguments])
        except command.ReadByCmd as exc:
            raise _Failed(Status(STATE_FAILED, "read_by_cmd")) from exc
        env = command.child_environment(self.config.env, path)
        server = LocalServer([found, *arguments], env)
        async with messages_of(server) as (read, write, ended):
            yield read, write, ended, server

    async def _explain_exit(self, server, ended: asyncio.Event) -> None:
        """Raise what a local server that left said, once it has left."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(ended.wait(), 0.5)
        if ended.is_set():
            # Its last words are read on another thread.
            await asyncio.sleep(0.1)
            detail = self._masked(server.error_tail())
            raise _Failed(Status(STATE_FAILED, "stopped", detail or None))

    def _masked(self, text: str) -> str:
        for value in self.config.env.values():
            if len(value) >= 4:
                text = text.replace(value, "***")
        return text

    @contextlib.asynccontextmanager
    async def _online(self):
        import httpx
        from mcp.client.streamable_http import streamable_http_client

        from src.mcp_client.answers import bound_answers
        from src.mcp_client.oauth import SIGN_IN_TIMEOUT_S, SavedSignIn, ServerSignIn

        config, sign_in = self.config, self._sign_in
        timeout = ONLINE_CONNECT_TIMEOUT_S + (SIGN_IN_TIMEOUT_S if sign_in else 0)
        async with contextlib.AsyncExitStack() as stack:
            if sign_in is not None:
                await stack.enter_async_context(sign_in)
            if config.key:
                access: dict = {"headers": {"Authorization": f"Bearer {config.key}"}}
            else:
                saved = SavedSignIn(oauth_secret(config.id), config.url or "")
                await saved.load()
                access = {"auth": ServerSignIn(config.url or "", saved, sign_in)}
            # The read of a response may wait for a slow tool; the call has its own bound.
            limits = httpx.Timeout(ONLINE_CONNECT_TIMEOUT_S, read=None)
            async with httpx.AsyncClient(timeout=limits, **access) as client:
                bound_answers(client, self._broken.set)
                async with streamable_http_client(config.address, http_client=client) as streams:
                    yield streams[0], streams[1], timeout

    def _status_of(self, exc: BaseException) -> Status:
        """The state a failure leaves the server in. The failure's own words
        may hold an address or a token: only its kind is kept."""
        causes = _leaves(exc)
        for cause in causes:
            if isinstance(cause, _Failed):
                return cause.status
            if isinstance(cause, AppBaseException):
                return Status(STATE_FAILED, "secrets")
        if self.config.kind == LOCAL:
            # A TimeoutError is an OSError too.
            if any(isinstance(cause, TimeoutError) for cause in causes):
                return Status(STATE_FAILED, "timeout")
            started = not any(isinstance(cause, OSError) for cause in causes)
            return Status(STATE_FAILED, "protocol" if started else "not_started")
        return _online_status(
            causes, has_key=bool(self.config.key), signing_in=self._sign_in is not None
        )

    # ------------------------------------------------------------ the sign-in

    async def sign_in(self) -> Optional[str]:
        """Start a sign-in and return the address to open in the browser, or
        ``None`` when the server let Erudi in without one. The rest happens in
        the connection's task. A sign-in that was waiting is dropped. Raises
        :class:`SignInNotStarted` when the server gives no address."""
        from src.mcp_client.oauth import SignIn

        if self.stopping:
            raise ServerUnavailable()
        self._drop_asked_sign_in()
        request = self._asked_sign_in = SignIn(self.config.language)
        self.retry()
        return await request.address

    def _drop_asked_sign_in(self) -> None:
        """One no try has picked up yet: whoever waits for its address is told."""
        dropped, self._asked_sign_in = self._asked_sign_in, None
        if dropped is not None:
            dropped.address.set_exception(SignInNotStarted(self.status))

    # ------------------------------------------------------------- the calls

    async def call(self, tool: str, arguments: Mapping[str, Any]):
        """Call ``tool``: the library's result. Raises what goes wrong."""
        from mcp import McpError

        for last in (False, True):
            live = self._usable
            if live is None:
                raise ServerUnavailable()
            try:
                return await self._answer(live, tool, arguments)
            except McpError as exc:
                if last or exc.error.message != "Session terminated":
                    raise
                # The server forgot the session (404): the call never reached the
                # tool, so it is the one that may be made again.
                await self._reopen(live)

    async def _answer(self, live: _Open, tool: str, arguments: Mapping[str, Any]):
        """What ``live`` answers to a call, or :class:`ServerLost` as soon as it is over."""
        limit = timedelta(seconds=CALL_TIMEOUT_S)
        call = asyncio.ensure_future(
            live.session.call_tool(tool, dict(arguments), read_timeout_seconds=limit)
        )
        over = asyncio.ensure_future(live.over.wait())
        live.calls.add(call)
        try:
            # The library's own bound comes first, with its error.
            await asyncio.wait(
                {call, over}, timeout=CALL_TIMEOUT_S + 5, return_when="FIRST_COMPLETED"
            )
            if call.done():
                return call.result()
            raise ServerLost() if live.over.is_set() else TimeoutError()
        finally:
            over.cancel()
            call.cancel()
            live.calls.discard(call)

    async def _reopen(self, lost: _Open) -> None:
        """Replace ``lost``, unless another call did, and wait for the next session."""
        if self._usable is lost:
            lost.forgotten = True
            self._again.set()
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(REOPEN_TIMEOUT_S), self._changed:
                await self._changed.wait_for(lambda: self.status.state != STATE_CONNECTING)


def _leaves(exc: BaseException) -> list[BaseException]:
    """The exceptions a group holds, itself when it is none."""
    inner = getattr(exc, "exceptions", None)
    return [leaf for held in inner for leaf in _leaves(held)] if inner else [exc]


def _online_status(causes: list, *, has_key: bool, signing_in: bool) -> Status:
    import httpx
    from mcp import McpError
    from mcp.client.auth import OAuthFlowError, OAuthRegistrationError

    from src.mcp_client.oauth import SignInNeeded, SignInRefused, UnsafeAddress

    def among(*kinds) -> Optional[BaseException]:
        return next((cause for cause in causes if isinstance(cause, kinds)), None)

    if among(SignInNeeded):
        return Status(STATE_SIGN_IN)
    if among(SignInRefused):
        return Status(STATE_SIGN_IN, "sign_in_refused")
    if among(OAuthRegistrationError):
        return Status(STATE_SIGN_IN, "registration_refused")
    if signing_in and among(OAuthFlowError, UnsafeAddress, TimeoutError):
        return Status(STATE_SIGN_IN, "sign_in_failed")
    answer = among(httpx.HTTPStatusError)
    if answer is not None:
        code = answer.response.status_code
        if code in (401, 403) and has_key:
            return Status(STATE_KEY_REFUSED, "key_refused")
        if code >= 500 or code == 429:
            return Status(STATE_FAILED, "server_error")
        return Status(STATE_FAILED, "not_mcp")
    if among(httpx.TimeoutException, TimeoutError):
        return Status(STATE_FAILED, "timeout")
    if among(httpx.TransportError):
        return Status(STATE_FAILED, "unreachable")
    if among(McpError):
        return Status(STATE_FAILED, "not_mcp")
    return Status(STATE_FAILED, "protocol")


async def _first_of(
    *events: asyncio.Event, timeout: Optional[float] = None
) -> Optional[asyncio.Event]:
    """The first of ``events`` that is set, None after ``timeout``."""
    waits = [asyncio.create_task(event.wait()) for event in events]
    try:
        await asyncio.wait(waits, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for wait in waits:
            wait.cancel()
    return next((event for event in events if event.is_set()), None)
