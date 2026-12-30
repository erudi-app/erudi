"""Schemas of the MCP routes (#543)."""

from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StringConstraints

ServerKind = Literal["online", "local"]
ServerState = Literal[
    "off", "connecting", "ready", "failed", "sign_in", "key_refused", "missing_program"
]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]
Secret = Annotated[str, StringConstraints(strip_whitespace=True, max_length=8192)]
VariableName = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=128)
]


class McpToolItem(BaseModel):
    """A tool, as a screen lists it. ``enabled`` is its switch there; ``asks``:
    it needs the user's approval in Ask mode, by its rule or its default;
    ``changed``: its definition changed since it was turned on."""

    id: int
    name: str
    description: str
    enabled: bool
    asks: bool
    changed: bool


class McpServerItem(BaseModel):
    """A server, as Settings lists it. Never a secret: ``has_key`` and
    ``env_names`` say what is kept, ``has_query`` that the address has a query
    string that is not shown. ``reason`` and ``detail`` complete ``state``."""

    id: int
    name: str
    kind: ServerKind
    url: Optional[str]
    has_query: bool
    command: Optional[str]
    env_names: List[str]
    has_key: bool
    enabled: bool
    state: ServerState
    reason: Optional[str]
    detail: Optional[str]
    tools: List[McpToolItem]


class McpServersResponse(BaseModel):
    """Every server; how many tools a new conversation offers, and past how many
    a screen warns; where the keys are kept (``src.core.secret_store.location``)."""

    servers: List[McpServerItem]
    active_tools: int
    many_tools: int
    secrets_location: Literal["system", "file"]


class McpServerCreate(BaseModel):
    """A server to add: ``url`` (and a ``key``) for an online one, ``command``
    (and its variables, ``env``) for a local one."""

    name: Name
    kind: ServerKind
    url: Optional[Line] = None
    key: Optional[Secret] = None
    command: Optional[Line] = None
    env: Dict[VariableName, Secret] = Field(default_factory=dict, max_length=64)


class McpServerUpdate(BaseModel):
    """What changes of a server; an omitted field is kept. ``key``: "" removes
    it. ``env`` is the whole list of variables, where a null value keeps the
    one already stored."""

    name: Optional[Name] = None
    enabled: Optional[bool] = None
    url: Optional[Line] = None
    key: Optional[Secret] = None
    command: Optional[Line] = None
    env: Optional[Dict[VariableName, Optional[Secret]]] = Field(default=None, max_length=64)


class McpToolUpdate(BaseModel):
    """A tool's general switch. On also says the user agrees with its present
    definition."""

    enabled: bool


class McpSignInResponse(BaseModel):
    """The page to open in the browser, or null: the server asked for none."""

    address: Optional[str]


class ConversationMcpTool(BaseModel):
    """A tool in a conversation: its switch there."""

    id: int
    name: str
    enabled: bool


class ConversationMcpServer(BaseModel):
    """A server in a conversation: its switch there, and the general one."""

    id: int
    name: str
    enabled: bool
    general: bool
    state: ServerState
    reason: Optional[str]
    detail: Optional[str]
    tools: List[ConversationMcpTool]


class ConversationMcpResponse(BaseModel):
    servers: List[ConversationMcpServer]


class ConversationMcpUpdate(BaseModel):
    """A conversation's own switch of a server, or of its tool ``tool_id``;
    a null ``enabled`` puts it back on the general one."""

    server_id: int
    tool_id: Optional[int] = None
    enabled: Optional[bool]
