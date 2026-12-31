"""SQLAlchemy entity for a tool of an MCP server, as the server last described it (#543).

The turns read the definitions here, never from the server: a slow or stopped one never
holds a turn. The definition is the server's own text, cleaned (``src.mcp_client.definitions``).
"""

from sqlalchemy import Boolean, Column, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB

from src.database.core import Base


class McpTool(Base):
    """One tool.

    Attributes:
        id: Primary key.
        server_id: Its server (deleted with it).
        name: The server's name for it, unique in the server.
        description: The server's description.
        input_schema: The JSON schema of its arguments.
        read_only, destructive: What the server declares it to be
            (``readOnlyHint``, ``destructiveHint``), None when it says nothing.
        enabled: The tool's general switch.
        changed: Its definition changed since the user turned it on; it asks
            until they confirm it (``src.mcp_client.views.default_rule``).
            gone: Its server does not list it any more. Kept, and shown nowhere,
            when the user decided something about it: the next listing that has
            it finds their switches and rules again.
    """

    __tablename__ = "mcp_tools"
    __table_args__ = (UniqueConstraint("server_id", "name", name="uq_mcp_tools_server_name"),)

    id = Column(Integer, primary_key=True)
    server_id = Column(Integer, ForeignKey("mcp_servers.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(128), nullable=False)
    description = Column(Text, nullable=False, server_default="", default="")
    input_schema = Column(JSONB, nullable=False)
    read_only = Column(Boolean, nullable=True)
    destructive = Column(Boolean, nullable=True)
    enabled = Column(Boolean, nullable=False, server_default="false", default=False)
    gone = Column(Boolean, nullable=False, server_default="false", default=False)
    changed = Column(Boolean, nullable=False, server_default="false", default=False)
