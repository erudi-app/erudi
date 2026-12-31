"""SQLAlchemy entity for an MCP server the user connected (#543).

A server is ``online`` (an address) or ``local`` (a command Erudi starts on this
computer). The row never holds a secret: the key, the query string of the address
(where some services want the key) and the values of the environment variables are in
the credential store (``src.core.secret_store``), under the server's id.
"""

from sqlalchemy import Boolean, Column, DateTime, Index, Integer, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB

from src.database.core import Base

KIND_ONLINE = "online"
KIND_LOCAL = "local"


class McpServer(Base):
    """One server.

    Attributes:
        id: Primary key; the permission rules of its tools and its secrets are
            named after it, so a renamed server keeps them.
        name: The user's name for it, unique whatever the case.
        kind: ``online`` or ``local``.
        url: The address of an online server, without its query string.
        command: The command line of a local server, as the user typed it.
        env_names: The names of the variables a local server is given.
        has_key: Whether an online server has a key in the credential store.
        has_query: Whether its address has a query string there.
        enabled: The server's general switch. Off keeps the whole setup.
        instructions: What the server says of itself (``initialize``).
        discovered: Whether its tools were listed once: the tools of the first
            listing start on when they only read, later ones start off.
    """

    __tablename__ = "mcp_servers"
    __table_args__ = (Index("uq_mcp_servers_name", text("lower(name)"), unique=True),)

    id = Column(Integer, primary_key=True)
    name = Column(String(60), nullable=False)
    kind = Column(String(8), nullable=False)
    url = Column(Text, nullable=True)
    command = Column(Text, nullable=True)
    env_names = Column(JSONB, nullable=False, server_default="[]", default=list)
    has_key = Column(Boolean, nullable=False, server_default="false", default=False)
    has_query = Column(Boolean, nullable=False, server_default="false", default=False)
    enabled = Column(Boolean, nullable=False, server_default="true", default=True)
    instructions = Column(Text, nullable=True)
    discovered = Column(Boolean, nullable=False, server_default="false", default=False)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
