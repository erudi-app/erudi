"""The MCP servers, their tools and the switches, in the database (#543).

Synchronous, on the caller's session (threadpool), which commits. Secrets never come
through here: the rows only say that there is one.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

from sqlalchemy import func, or_, select

from src.agents.permissions import RULE_ALLOW
from src.core.exceptions import McpServerNotFoundException, StateConflictException
from src.entities.ConversationMcpChoice import ConversationMcpChoice
from src.entities.McpServer import McpServer
from src.entities.McpTool import McpTool
from src.entities.PermissionRule import PermissionRule
from src.mcp_client.views import ServerView, ToolView, permission_entry, tool_key


class McpRepository:
    def __init__(self, db):
        self.db = db

    # -------------------------------------------------------------- the rows

    def servers(self) -> list:
        return self.db.query(McpServer).order_by(McpServer.id).all()

    def server(self, server_id: int) -> McpServer:
        row = self.db.get(McpServer, server_id)
        if row is None:
            raise McpServerNotFoundException(server_id)
        return row

    def tool(self, server_id: int, tool_id: int) -> McpTool:
        row = self.db.get(McpTool, tool_id)
        if row is None or row.server_id != server_id:
            raise McpServerNotFoundException(server_id)
        return row

    def refuse_taken_name(self, name: str, except_id: Optional[int] = None) -> None:
        query = self.db.query(McpServer.id).filter(func.lower(McpServer.name) == name.lower())
        if except_id is not None:
            query = query.filter(McpServer.id != except_id)
        if query.first() is not None:
            raise StateConflictException(
                "An MCP server already has this name.",
                status_code=409,
                detail={"reason": "name_taken"},
            )

    def add(self, **fields) -> McpServer:
        row = McpServer(**fields)
        self.db.add(row)
        self.db.flush()
        return row

    def delete(self, server: McpServer) -> None:
        """The server with its tools, the conversations' choices about it and
        the rules of its tools."""
        self._delete_rules(tool_key(server.id, name) for name in self._tool_names(server.id))
        self.db.delete(server)
        self.db.flush()

    def forget_allowed(self, server_id: int) -> None:
        """Forget what the user always allows its tools, here or in a conversation."""
        self._delete_rules(
            (tool_key(server_id, name) for name in self._tool_names(server_id)), only=RULE_ALLOW
        )

    def _tool_names(self, server_id: int) -> list:
        return [n for (n,) in self.db.query(McpTool.name).filter(McpTool.server_id == server_id)]

    def _delete_rules(self, keys: Iterable[str], only: Optional[str] = None) -> None:
        rules = self.db.query(PermissionRule).filter(PermissionRule.tool_key.in_(list(keys)))
        if only is not None:
            rules = rules.filter(PermissionRule.decision == only)
        rules.delete(synchronize_session=False)

    # ----------------------------------------------------------- the listing

    def save_listing(self, server_id: int, instructions: Optional[str], listed: list) -> None:
        """What a server says of itself and of its tools, now. The tools of the
        first listing are on when they only read; one that comes later is off.
        One that is gone is kept aside when it is on, or when the user decided
        something about it: a server whose own source is down lists less for a
        while. One the user turned on, for everyone or in a conversation, and
        whose definition changed is marked."""
        server = self.db.get(McpServer, server_id)
        if server is None:
            return  # Deleted while it was connecting.
        rows = {
            row.name: row
            for row in self.db.query(McpTool).filter(McpTool.server_id == server_id).all()
        }
        used = {tool_id for (tool_id,) in self._choices(rows.values()).filter_by(enabled=True)}
        names = set()
        for tool in listed:
            if tool.name in names:
                continue
            names.add(tool.name)
            definition = {
                "description": tool.description,
                "input_schema": tool.input_schema,
                "read_only": tool.read_only,
                "destructive": tool.destructive,
            }
            row = rows.get(tool.name)
            if row is None:
                on = not server.discovered and tool.read_only is True
                self.db.add(McpTool(server_id=server_id, name=tool.name, enabled=on, **definition))
                continue
            row.gone = False
            if any(getattr(row, field) != value for field, value in definition.items()):
                row.changed = row.changed or row.enabled or row.id in used
                for field, value in definition.items():
                    setattr(row, field, value)
        decided = self._decided(server_id, rows.values())
        for name, row in rows.items():
            if name not in names:
                row.gone = True
                if not row.enabled and row.id not in decided:
                    self.db.delete(row)
        server.instructions = instructions
        server.discovered = server.discovered or bool(listed)
        self.db.flush()

    def _decided(self, server_id: int, rows: Iterable[McpTool]) -> set:
        """The tools (their ids) with a rule, or a switch in a conversation."""
        keys = {tool_key(server_id, row.name): row.id for row in rows}
        rules = self.db.query(PermissionRule.tool_key).filter(PermissionRule.tool_key.in_(keys))
        return {keys[key] for (key,) in rules} | {i for (i,) in self._choices(rows)}

    def _choices(self, rows: Iterable[McpTool]):
        """The conversations' own switches of these tools."""
        return self.db.query(ConversationMcpChoice.tool_id).filter(
            ConversationMcpChoice.tool_id.in_([row.id for row in rows])
        )

    # ---------------------------------------------------------- the switches

    def wanted(self) -> set:
        """The servers to keep connected: on for everyone, or in one conversation."""
        chosen = select(ConversationMcpChoice.server_id).where(
            ConversationMcpChoice.tool_id.is_(None), ConversationMcpChoice.enabled.is_(True)
        )
        rows = self.db.query(McpServer.id).filter(
            or_(McpServer.enabled.is_(True), McpServer.id.in_(chosen))
        )
        return {server_id for (server_id,) in rows}

    def switch_tool(self, server: McpServer, tool: McpTool, enabled: bool) -> None:
        """Turning a tool on turns its server on, and says its definition is
        the one the user agrees with; turning it off says nothing of it, and a
        conversation may still have it on."""
        tool.enabled = enabled
        if enabled:
            tool.changed = False
            server.enabled = True

    def choose(
        self, conversation_id: int, server_id: int, tool_id: Optional[int], enabled: bool
    ) -> None:
        """A conversation's own switch. Back where the general one is, it
        follows it again. A tool turned on turns its server on, there too."""
        self._choose(conversation_id, server_id, tool_id, enabled)
        if tool_id is not None and enabled:
            view = next(v for v in self.views(conversation_id) if v.id == server_id)
            if not view.enabled:
                self._choose(conversation_id, server_id, None, True)

    def choose_all(self, conversation_id: int, changes: Iterable) -> None:
        """The switches a new conversation starts with, as its draft set them; one
        about a server or a tool that is not there any more is dropped."""
        known = {(row.server_id, row.id) for row in self.db.query(McpTool)}
        known |= {(row.id, None) for row in self.servers()}
        for change in changes:
            if (change.server_id, change.tool_id) in known:
                self._choose(conversation_id, change.server_id, change.tool_id, change.enabled)

    def _choose(self, conversation_id, server_id, tool_id, enabled) -> None:
        row = (
            self.db.query(ConversationMcpChoice)
            .filter(
                ConversationMcpChoice.conversation_id == conversation_id,
                ConversationMcpChoice.server_id == server_id,
                ConversationMcpChoice.tool_id == tool_id
                if tool_id is not None
                else ConversationMcpChoice.tool_id.is_(None),
            )
            .with_for_update()
            .first()
        )
        general = self.server(server_id) if tool_id is None else self.tool(server_id, tool_id)
        if enabled == general.enabled:
            if row is not None:
                self.db.delete(row)
        elif row is None:
            self.db.add(
                ConversationMcpChoice(
                    conversation_id=conversation_id,
                    server_id=server_id,
                    tool_id=tool_id,
                    enabled=enabled,
                )
            )
        else:
            row.enabled = enabled
        self.db.flush()

    # ------------------------------------------------------------- the views

    def views(self, conversation_id: Optional[int] = None) -> list:
        """Every server and tool with its switch, as Settings or a conversation
        (its own choices first) sees them."""
        choices = {}
        if conversation_id is not None:
            choices = {
                (row.server_id, row.tool_id): row.enabled
                for row in self.db.query(ConversationMcpChoice).filter(
                    ConversationMcpChoice.conversation_id == conversation_id
                )
            }
        tools: dict[int, list] = {}
        for row in self.db.query(McpTool).order_by(McpTool.name):
            tools.setdefault(row.server_id, []).append(
                ToolView(
                    id=row.id,
                    name=row.name,
                    description=row.description,
                    input_schema=row.input_schema,
                    read_only=row.read_only,
                    destructive=row.destructive,
                    changed=row.changed,
                    enabled=choices.get((row.server_id, row.id), row.enabled),
                    general=row.enabled,
                    gone=row.gone,
                )
            )
        return [
            ServerView(
                id=row.id,
                name=row.name,
                kind=row.kind,
                instructions=row.instructions,
                enabled=choices.get((row.id, None), row.enabled),
                general=row.enabled,
                tools=tuple(tools.get(row.id, ())),
            )
            for row in self.servers()
        ]

    def permission_entries(self, stored: Mapping[str, str]) -> list:
        """The rules of the tools, for a screen that lists rules: those the
        user turned on, and those that have one in ``stored``."""
        return [
            permission_entry(server, tool)
            for server in self.views()
            for tool in server.listed
            if tool.enabled or tool_key(server.id, tool.name) in stored
        ]
