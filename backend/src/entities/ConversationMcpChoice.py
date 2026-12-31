"""SQLAlchemy entity for a conversation's own switch of an MCP server or tool (#543).

A row wins over the general switch in its conversation, both ways: a server off in
Settings can be on in one conversation. No row: the general switch holds.
"""

from sqlalchemy import Boolean, Column, ForeignKey, Index, Integer, text

from src.database.core import Base


class ConversationMcpChoice(Base):
    """One switch: of the server ``server_id``, or of its tool ``tool_id``
    when there is one. Deleted with the conversation, the server or the tool."""

    __tablename__ = "conversation_mcp_choices"
    __table_args__ = (
        Index(
            "uq_conversation_mcp_choices_server",
            "conversation_id",
            "server_id",
            unique=True,
            postgresql_where=text("tool_id IS NULL"),
        ),
        Index(
            "uq_conversation_mcp_choices_tool",
            "conversation_id",
            "tool_id",
            unique=True,
            postgresql_where=text("tool_id IS NOT NULL"),
        ),
    )

    id = Column(Integer, primary_key=True)
    conversation_id = Column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    server_id = Column(Integer, ForeignKey("mcp_servers.id", ondelete="CASCADE"), nullable=False)
    tool_id = Column(Integer, ForeignKey("mcp_tools.id", ondelete="CASCADE"), nullable=True)
    enabled = Column(Boolean, nullable=False)
