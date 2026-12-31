"""The servers and their tools as one conversation, or the Settings, sees them (#543).

Read from the database (``src.domains.mcp.repository``), never from a server.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Optional

from src.agents.permissions import (
    GROUP_MCP,
    PERMISSION_TOOLS,
    RULE_ALLOW,
    RULE_ASK,
    SELF_DECIDING_TOOLS,
    PermissionTool,
)

_BUILT_IN_NAMES = SELF_DECIDING_TOOLS | {name for e in PERMISSION_TOOLS for name in e.tools}
_PREFIX_CHARS = 24
_NAME_CHARS = 64
_KEY_CHARS = 64


@dataclass(frozen=True)
class ToolView:
    """A tool. ``enabled`` is its switch where it is read (a conversation's own
    choice, else the general one); ``general`` is the general one. ``gone``:
    its server does not list it now, so no screen shows it and no turn has it."""

    id: int
    name: str
    description: str
    input_schema: dict
    read_only: Optional[bool]
    destructive: Optional[bool]
    changed: bool
    enabled: bool
    general: bool
    gone: bool = False


@dataclass(frozen=True)
class ServerView:
    """A server and its tools, by name."""

    id: int
    name: str
    kind: str
    instructions: Optional[str]
    enabled: bool
    general: bool
    tools: tuple = ()

    @property
    def listed(self) -> tuple:
        return tuple(tool for tool in self.tools if not tool.gone)

    @property
    def active(self) -> tuple:
        """The tools a turn may offer."""
        return tuple(tool for tool in self.listed if tool.enabled) if self.enabled else ()


def default_rule(tool: ToolView) -> str:
    """What a tool may do before the user says anything: a tool its server
    declares read-only, or not destructive, runs; one that declares nothing asks,
    and so does one whose definition changed since the user turned it on."""
    declared_harmless = tool.read_only is True or tool.destructive is False
    return RULE_ALLOW if declared_harmless and not tool.changed else RULE_ASK


def tool_key(server_id: int, tool_name: str) -> str:
    """The rule key of a tool: its server's id, so that a renamed server keeps
    its rules and another one under the same name inherits none. A name a key
    cannot hold (capitals, other characters, its length) keeps what it can and
    a digest."""
    prefix = f"mcp:{server_id}/"
    plain = re.sub(r"[^a-z0-9_.\-]", "_", tool_name.lower())
    if plain != tool_name or len(prefix) + len(plain) > _KEY_CHARS:
        plain = _cut(plain, tool_name, _KEY_CHARS - len(prefix))
    return prefix + plain


def _cut(text: str, whole: str, limit: int) -> str:
    digest = hashlib.sha256(whole.encode("utf-8")).hexdigest()[:8]
    return f"{text[: limit - 9]}_{digest}"


def _prefix(server: ServerView) -> str:
    ascii_name = unicodedata.normalize("NFKD", server.name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")
    return slug[:_PREFIX_CHARS].rstrip("_") or f"server{server.id}"


def tool_names(servers: Iterable[ServerView]) -> dict[int, str]:
    """The name the model calls each tool by (``github_get_issue``), by tool id.

    Computed over every known tool, on or off, in the order of the servers' ids:
    a switch never renames a tool a conversation already called. A name already
    taken, by another server or by a tool of Erudi's, gets a number."""
    names: dict[int, str] = {}
    taken = set(_BUILT_IN_NAMES)
    for server in sorted(servers, key=lambda s: s.id):
        for tool in sorted(server.tools, key=lambda t: t.name):
            wanted = re.sub(r"[^A-Za-z0-9_-]", "_", f"{_prefix(server)}_{tool.name}")
            if len(wanted) > _NAME_CHARS - 3:
                wanted = _cut(wanted, tool.name, _NAME_CHARS - 3)
            name, number = wanted, 2
            while name in taken:
                name, number = f"{wanted}_{number}", number + 1
            taken.add(name)
            names[tool.id] = name
    return names


def permission_entry(server: ServerView, tool: ToolView, name: str = "") -> PermissionTool:
    """The rule of a tool, as the permission step and the screens take it."""
    return PermissionTool(
        key=tool_key(server.id, tool.name),
        tools=(name,) if name else (),
        default=default_rule(tool),
        group=GROUP_MCP,
        origin={"server": server.name, "tool": tool.name},
    )
