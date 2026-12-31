"""What the MCP routes do (#543): the rows, the secrets, and the running servers.

A change is committed first, then the server is brought in line with it (``hub.apply``), which
never waits for the server itself. The keys, the address and the command change while it is
stopped (``hub.stopped``), and a change that is refused leaves the server as it was. The secrets
are written before the row is committed, with the address they are for: whatever stops a change
between the two, no key goes to another address.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Optional

from fastapi.concurrency import run_in_threadpool

from src.agents.permissions import RULE_ASK, effective_rule
from src.core import secret_store
from src.core.exceptions import (
    InvalidInputException,
    McpAddressRefusedException,
    McpCommandRefusedException,
    SecretStoreException,
    StateConflictException,
)
from src.core.logging import logger
from src.domains.conversations.repository import ConversationRepository
from src.domains.mcp.repository import McpRepository
from src.domains.mcp.schemas import (
    ConversationMcpResponse,
    ConversationMcpServer,
    ConversationMcpTool,
    ConversationMcpUpdate,
    McpServerCreate,
    McpServerItem,
    McpServersResponse,
    McpServerUpdate,
    McpToolItem,
)
from src.domains.mcp.store import hub, read_secrets, write_secrets
from src.domains.permissions.repository import PermissionRepository
from src.entities.McpServer import KIND_LOCAL, KIND_ONLINE
from src.mcp_client.address import RefusedAddress, split_address
from src.mcp_client.command import InvalidCommand, split_command
from src.mcp_client.connection import (
    ServerUnavailable,
    SignInNotStarted,
    config_secret,
    oauth_secret,
)
from src.mcp_client.views import default_rule, tool_key

#: Past this many tools on, the screens warn: a small model gets lost among them.
MANY_TOOLS = 20
#: How long a server may take to say where to sign in.
SIGN_IN_ADDRESS_TIMEOUT_S = 45.0


class McpService:
    def __init__(self, db):
        self.db = db
        self.repo = McpRepository(db)

    async def _in_database(self, work):
        """``work()`` on the request's session, in a thread, committed."""

        def run():
            try:
                result = work()
                self.db.commit()
                return result
            except Exception:
                self.db.rollback()
                raise

        return await run_in_threadpool(run)

    @contextlib.asynccontextmanager
    async def _saving(self, work):
        """``work()`` on the request's session, committed at the end of the block, which writes
        the secrets: nothing of it when they are refused."""

        def flushed():
            work()
            self.db.flush()

        try:
            await run_in_threadpool(flushed)
            yield
            await run_in_threadpool(self.db.commit)
        except Exception:
            await run_in_threadpool(self.db.rollback)
            raise

    # ------------------------------------------------------------- the lists

    async def servers(self) -> McpServersResponse:
        location = await secret_store.location()
        return await run_in_threadpool(self._servers, location)

    def _servers(self, location: str) -> McpServersResponse:
        rules = PermissionRepository(self.db).global_rules()
        rows = {row.id: row for row in self.repo.servers()}
        # Read by a query of its own: one added in between comes with the next reading.
        views = [view for view in self.repo.views() if view.id in rows]
        items = []
        for view in views:
            row, status = rows[view.id], hub.status(view.id)
            tools = [
                McpToolItem(
                    id=tool.id,
                    name=tool.name,
                    description=tool.description,
                    enabled=tool.enabled,
                    changed=tool.changed,
                    asks=effective_rule(tool_key(view.id, tool.name), {}, rules, default_rule(tool))
                    == RULE_ASK,
                )
                for tool in view.listed
            ]
            items.append(
                McpServerItem(
                    id=row.id,
                    name=row.name,
                    kind=row.kind,
                    url=row.url,
                    has_query=row.has_query,
                    command=row.command,
                    env_names=row.env_names,
                    has_key=row.has_key,
                    enabled=row.enabled,
                    state=status.state,
                    reason=status.reason,
                    detail=status.detail,
                    tools=tools,
                )
            )
        return McpServersResponse(
            servers=items,
            active_tools=sum(len(view.active) for view in views),
            many_tools=MANY_TOOLS,
            secrets_location=location,
        )

    async def conversation(self, conversation_id: int) -> ConversationMcpResponse:
        return await run_in_threadpool(self._conversation, conversation_id)

    def _conversation(self, conversation_id: int) -> ConversationMcpResponse:
        ConversationRepository(self.db).get_conversation_by_id(conversation_id)
        servers = []
        for view in self.repo.views(conversation_id):
            status = hub.status(view.id)
            servers.append(
                ConversationMcpServer(
                    id=view.id,
                    name=view.name,
                    enabled=view.enabled,
                    general=view.general,
                    state=status.state,
                    reason=status.reason,
                    detail=status.detail,
                    tools=[
                        ConversationMcpTool(id=t.id, name=t.name, enabled=t.enabled)
                        for t in view.listed
                    ],
                )
            )
        return ConversationMcpResponse(servers=servers)

    async def choose(
        self, conversation_id: int, change: ConversationMcpUpdate
    ) -> ConversationMcpResponse:
        def work():
            ConversationRepository(self.db).get_conversation_by_id(conversation_id)
            self.repo.server(change.server_id)
            if change.tool_id is not None:
                self.repo.tool(change.server_id, change.tool_id)
            self.repo.choose(conversation_id, change.server_id, change.tool_id, change.enabled)

        await self._in_database(work)
        await hub.apply(change.server_id)
        return await self.conversation(conversation_id)

    # ----------------------------------------------------------- the servers

    async def add(self, asked: McpServerCreate) -> McpServersResponse:
        fields: dict = {"name": asked.name, "kind": asked.kind}
        secrets: dict = {}
        if asked.kind == KIND_ONLINE:
            fields["url"], secrets["query"] = _address(asked.url)
            secrets["key"] = asked.key
        else:
            fields["command"] = _command(asked.command)
            secrets["env"] = {name: value for name, value in asked.env.items() if value}
            fields["env_names"] = sorted(secrets["env"])
        fields["has_key"] = bool(secrets.get("key"))
        fields["has_query"] = bool(secrets.get("query"))

        def work():
            self.repo.refuse_taken_name(asked.name)
            return self.repo.add(**fields).id

        server_id = await self._in_database(work)
        try:
            await write_secrets(server_id, fields.get("url") or fields["command"], secrets)
        except Exception:
            # Without its secrets the server is not the one that was asked for.
            await self._in_database(lambda: self.repo.delete(self.repo.server(server_id)))
            raise
        logger.info(f"MCP server {server_id} added: kind={asked.kind}")
        await hub.apply(server_id)
        return await self.servers()

    async def update(self, server_id: int, asked: McpServerUpdate) -> McpServersResponse:
        """What is asked, or nothing of it when any part is refused."""
        given = asked.model_fields_set
        row = await run_in_threadpool(self.repo.server, server_id)
        kind, address = row.kind, row.url or row.command
        foreign = {"url", "key"} if kind == KIND_LOCAL else {"command", "env"}
        if given & foreign:
            raise InvalidInputException(sorted(given & foreign)[0])
        fields: dict = {}
        query = None
        if asked.url is not None:
            fields["url"], query = _address(asked.url)
        if asked.command is not None:
            fields["command"] = _command(asked.command)
        # Another address is another server, another command another program: it gets none of
        # the former one's secrets, and nothing the user always allowed there.
        new_address = fields.get("url") or fields.get("command") or address
        moved = new_address != address

        def work():
            server = self.repo.server(server_id)
            if asked.name is not None:
                self.repo.refuse_taken_name(asked.name, except_id=server_id)
                server.name = asked.name
            if asked.enabled is not None:
                server.enabled = asked.enabled
            for name, value in fields.items():
                setattr(server, name, value)
            if moved:
                self.repo.forget_allowed(server_id)

        if not given & {"url", "key", "command", "env"}:
            await self._in_database(work)
            await hub.apply(server_id)
            return await self.servers()
        if asked.name is not None:
            await run_in_threadpool(self.repo.refuse_taken_name, asked.name, server_id)
        # Stopped first: a session still open could write its tokens again.
        async with hub.stopped(server_id):
            secrets = {} if moved else await read_secrets(server_id, address)
            if query:
                secrets["query"] = query
            if asked.key is not None:
                secrets["key"] = asked.key
            if asked.env is not None:
                stored = secrets.get("env", {})
                env = {n: stored.get(n) if v is None else v for n, v in asked.env.items()}
                secrets["env"] = {name: value for name, value in env.items() if value}
            fields["env_names"] = sorted(secrets.get("env", ()))
            fields["has_key"] = bool(secrets.get("key"))
            fields["has_query"] = bool(secrets.get("query"))
            async with self._saving(work):
                await write_secrets(server_id, new_address, secrets)
            if moved:
                try:
                    await secret_store.delete(oauth_secret(server_id))
                except SecretStoreException:
                    # The change is made, and the tokens are of no use at another address.
                    logger.warning(f"MCP server {server_id}: its former sign-in is still stored")
        return await self.servers()

    async def delete(self, server_id: int) -> McpServersResponse:
        await run_in_threadpool(self.repo.server, server_id)
        async with hub.stopped(server_id):
            async with self._saving(lambda: self.repo.delete(self.repo.server(server_id))):
                # The key last: a deletion refused half-way costs a sign-in at most.
                await secret_store.delete(oauth_secret(server_id))
                await secret_store.delete(config_secret(server_id))
        logger.info(f"MCP server {server_id} deleted")
        return await self.servers()

    async def switch_tool(self, server_id: int, tool_id: int, enabled: bool) -> McpServersResponse:
        def work():
            tool = self.repo.tool(server_id, tool_id)
            self.repo.switch_tool(self.repo.server(server_id), tool, enabled)

        await self._in_database(work)
        await hub.apply(server_id)
        return await self.servers()

    async def retry(self, server_id: int) -> McpServersResponse:
        await run_in_threadpool(self.repo.server, server_id)
        await hub.retry(server_id)
        return await self.servers()

    async def sign_in(self, server_id: int) -> Optional[str]:
        await run_in_threadpool(self.repo.server, server_id)
        try:
            return await asyncio.wait_for(hub.sign_in(server_id), SIGN_IN_ADDRESS_TIMEOUT_S)
        except SignInNotStarted as exc:
            reason = exc.status.reason or exc.status.state
        except ServerUnavailable:
            reason = "off"
        except TimeoutError:
            await hub.retry(server_id)
            reason = "timeout"
        raise StateConflictException(
            "The sign-in could not start.", status_code=409, detail={"reason": reason}
        )


def _address(typed: Optional[str]) -> tuple:
    if typed is None:
        raise McpAddressRefusedException("invalid")
    try:
        return split_address(typed)
    except RefusedAddress as exc:
        raise McpAddressRefusedException(exc.reason) from exc


def _command(typed: Optional[str]) -> str:
    try:
        split_command(typed or "")
    except InvalidCommand as exc:
        raise McpCommandRefusedException() from exc
    return typed
