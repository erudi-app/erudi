"""SQLAlchemy entity for a permission rule of the agent's tools (#902).

A rule says what a tool may do: ``allow``, ``ask`` or ``refuse``
(``src.agents.permissions``). A row with no conversation is a global rule
(Settings); a row with one is that conversation's own rule, which wins over
the global one in that conversation. A key with no row keeps the default of
its entry in ``PERMISSION_TOOLS``: rows are only what the user changed, so a
default the registry changes reaches every install that kept it.

Relationships:
    - conversation: many-to-one with Conversation, server-side CASCADE (no
      ORM relationship: deleting a conversation deletes its rules in the
      database).
"""

from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String, text
from sqlalchemy.sql import func

from src.database.core import Base


class PermissionRule(Base):
    """One rule.

    Attributes:
        id: Primary key.
        conversation_id: The conversation the rule belongs to, None for a
            global rule.
        tool_key: The rule key (``src.agents.permissions.tool_key_of``).
        decision: ``allow``, ``ask`` or ``refuse``.
        updated_at: Server-stamped time of the last change.

    Constraints: one global rule per key, and one rule per key in a
    conversation (two partial unique indexes).
    """

    __tablename__ = "permission_rules"
    __table_args__ = (
        Index(
            "uq_permission_rules_global",
            "tool_key",
            unique=True,
            postgresql_where=text("conversation_id IS NULL"),
        ),
        Index(
            "uq_permission_rules_conversation",
            "conversation_id",
            "tool_key",
            unique=True,
            postgresql_where=text("conversation_id IS NOT NULL"),
        ),
    )

    id = Column(Integer, primary_key=True)
    conversation_id = Column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=True
    )
    tool_key = Column(String(64), nullable=False)
    decision = Column(String(8), nullable=False)
    updated_at = Column(DateTime, server_default=func.now(), nullable=False)
