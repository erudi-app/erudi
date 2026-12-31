"""Routes of the MCP servers (#543), under ``/erudi/mcp``.

No answer ever carries a secret, and none waits for a server: a change comes back with the
server ``connecting``, and the screens ask again until it settles.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path
from sqlalchemy.orm import Session

from src.database.core import get_db
from src.domains.mcp.schemas import (
    ConversationMcpResponse,
    ConversationMcpUpdate,
    McpServerCreate,
    McpServersResponse,
    McpServerUpdate,
    McpSignInResponse,
    McpToolUpdate,
)
from src.domains.mcp.services import McpService

router = APIRouter(prefix="/mcp", tags=["mcp"])

Id = Annotated[int, Path(ge=1, le=2**31 - 1)]


def get_mcp_service(db: Session = Depends(get_db)) -> McpService:
    return McpService(db)


Service = Annotated[McpService, Depends(get_mcp_service)]


@router.get("/servers", response_model=McpServersResponse)
async def list_servers(service: Service):
    """Every server with its state, its tools and their switches."""
    return await service.servers()


@router.post("/servers", response_model=McpServersResponse, status_code=201)
async def add_server(payload: McpServerCreate, service: Service):
    """Add a server and connect to it in the background. 422 with
    ``detail.reason`` for an address (``invalid``, ``insecure``,
    ``credentials``) or a command that cannot be used, 409 for a name taken or
    a credential store that refuses the key."""
    return await service.add(payload)


@router.patch("/servers/{server_id}", response_model=McpServersResponse)
async def update_server(server_id: Id, payload: McpServerUpdate, service: Service):
    """Change a server, or its general switch. It is connected again when its
    address, command, key or variables change."""
    return await service.update(server_id, payload)


@router.delete("/servers/{server_id}", response_model=McpServersResponse)
async def delete_server(server_id: Id, service: Service):
    """Stop a server and forget it: its tools, their rules, its keys."""
    return await service.delete(server_id)


@router.post("/servers/{server_id}/retry", response_model=McpServersResponse)
async def retry_server(server_id: Id, service: Service):
    """Connect to a server now, without waiting for its next try."""
    return await service.retry(server_id)


@router.post("/servers/{server_id}/sign-in", response_model=McpSignInResponse)
async def sign_in_to_server(server_id: Id, service: Service):
    """Start a sign-in: the page the interface opens in the browser. The
    server's state then says how it ended. 409 with ``detail.reason`` when the
    server gives no page."""
    return McpSignInResponse(address=await service.sign_in(server_id))


@router.patch("/servers/{server_id}/tools/{tool_id}", response_model=McpServersResponse)
async def switch_tool(server_id: Id, tool_id: Id, payload: McpToolUpdate, service: Service):
    """A tool's general switch; on turns its server on too."""
    return await service.switch_tool(server_id, tool_id, payload.enabled)


@router.get("/conversations/{conversation_id}", response_model=ConversationMcpResponse)
async def conversation_servers(conversation_id: Id, service: Service):
    """The servers and tools as this conversation has them."""
    return await service.conversation(conversation_id)


@router.patch("/conversations/{conversation_id}", response_model=ConversationMcpResponse)
async def choose_for_conversation(
    conversation_id: Id, payload: ConversationMcpUpdate, service: Service
):
    """A conversation's own switch of a server or a tool, whatever the general
    one says."""
    return await service.choose(conversation_id, payload)
