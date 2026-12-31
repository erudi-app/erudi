"""The MCP servers of this backend: one connection each, started and stopped here.

A server is connected while someone wants it: its general switch is on, or a conversation
turned it on for itself. The connections start in the background once the backend is ready;
nothing ever waits for them, a turn included.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import defaultdict
from typing import Any, Mapping, Optional, Protocol

from src.core.logging import logger
from src.mcp_client.connection import (
    STATE_OFF,
    Connection,
    ServerConfig,
    ServerUnavailable,
    Status,
)

#: How long the stop of every server may take, together: the waits of one
#: (``stdio``), and the end of an online session. Part of the shutdown budget
#: (backend/tests/fixtures/shutdown_budget.json).
MCP_STOP_SECONDS = 4.0


class ServerStore(Protocol):
    """Where the servers are kept (``src.domains.mcp.store``)."""

    async def wanted(self) -> set: ...

    async def config(self, server_id: int) -> Optional[ServerConfig]: ...

    async def save_listing(
        self, server_id: int, instructions: Optional[str], tools: list
    ) -> None: ...


class Hub:
    def __init__(self, store: ServerStore):
        self._store = store
        self._connections: dict[int, Connection] = {}
        # One each: a server slow to stop holds the changes of no other.
        self._changing: defaultdict = defaultdict(asyncio.Lock)
        self._started = False
        self._stopped = False
        self._syncing: Optional[asyncio.Task] = None

    async def start(self) -> None:
        """Connect every wanted server, and end what a killed backend left."""
        from src.mcp_client.stdio import end_orphans

        await asyncio.to_thread(end_orphans)
        self._started = True
        for server_id in sorted(await self._store.wanted()):
            await self.apply(server_id)

    async def apply(self, server_id: int) -> None:
        """Bring the server in line with what is stored: connected when it is
        wanted, stopped otherwise. Returns once the connection is started, not
        once it is open."""
        async with self._changing[server_id]:
            await self._apply(server_id)

    @contextlib.asynccontextmanager
    async def stopped(self, server_id: int):
        """The server stopped while its setup changes, then as ``apply`` says,
        whether the change was made or not."""
        async with self._changing[server_id]:
            await self._disconnect(server_id)
            try:
                yield
            finally:
                await self._apply(server_id)

    async def _apply(self, server_id: int) -> None:
        wanted = not self._stopped and server_id in await self._store.wanted()
        current = self._connections.get(server_id)
        if current is not None and (current.stopping or not wanted):
            await self._disconnect(server_id)
            current = None
        if current is None and wanted:
            await self._connect(server_id)

    async def _disconnect(self, server_id: int) -> None:
        # Out of the list once it is stopped: until then ``stop`` waits for it too.
        if server_id in self._connections:
            await self._connections[server_id].stop()
            self._connections.pop(server_id, None)

    async def _connect(self, server_id: int) -> None:
        # The library logs what it sends and what a server answers, tokens and
        # addresses included: its failures are told by the connections instead.
        logging.getLogger("mcp").setLevel(logging.CRITICAL + 1)
        try:
            config = await self._store.config(server_id)
        except Exception as exc:
            # The credential store refused: the server stays in the list, failed.
            logger.warning(f"MCP server {server_id}: its secrets could not be read: {exc}")
            self._connections[server_id] = _Unreadable()
            return
        if config is not None and not self._stopped:
            connection = Connection(config, self._store.save_listing)
            self._connections[server_id] = connection
            connection.start()

    def sync_soon(self) -> None:
        """Start and stop, in the background, what the conversations changed: a
        new one that turned a server on for itself, a deleted one that had."""
        if self._started:
            self._syncing = asyncio.create_task(self._sync())

    async def _sync(self) -> None:
        try:
            kept = {i for i, connection in self._connections.items() if not connection.stopping}
            changed = kept ^ await self._store.wanted()
            await asyncio.gather(*(self.apply(server_id) for server_id in changed))
        except Exception:
            logger.exception("The MCP servers could not be brought in line")

    def status(self, server_id: int) -> Status:
        connection = self._connections.get(server_id)
        return connection.status if connection is not None else Status(STATE_OFF)

    async def retry(self, server_id: int) -> None:
        """Try again now: the user installed what was missing, unlocked the store..."""
        connection = self._connections.get(server_id)
        if isinstance(connection, Connection):
            connection.retry()
        else:
            async with self.stopped(server_id):
                pass

    async def sign_in(self, server_id: int) -> Optional[str]:
        connection = self._connections.get(server_id)
        if not isinstance(connection, Connection):
            raise ServerUnavailable()
        return await connection.sign_in()

    async def call(self, server_id: int, tool: str, arguments: Mapping[str, Any]):
        connection = self._connections.get(server_id)
        if not isinstance(connection, Connection):
            raise ServerUnavailable()
        return await connection.call(tool, arguments)

    async def stop(self) -> None:
        """Stop every server, together. A local one leaves with what it started."""
        self._stopped = True
        connections = list(self._connections.values())
        stops = [asyncio.ensure_future(connection.stop()) for connection in connections]
        if not stops:
            return
        _done, late = await asyncio.wait(stops, timeout=MCP_STOP_SECONDS)
        if late:
            logger.warning(f"{len(late)} MCP server(s) still stopping after {MCP_STOP_SECONDS:g} s")


class _Unreadable:
    """A server whose secrets the credential store did not give."""

    stopping = False
    status = Status("failed", "secrets")

    async def stop(self) -> None:
        pass
