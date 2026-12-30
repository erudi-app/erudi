"""SQLAlchemy entity for a path the agent created in a conversation (#541).

Auto mode lets a shell command that would ask run without a card when what
it overwrites or deletes is only what the agent itself created in this
conversation (or what the user named): this table is that set, one row per
path of the conversation's work folder (relative, '/'-joined), kept in step
by every applied command (``src.shell.effects.created_changes``): what it
creates or replaces is added, what it deletes removed, what it moves
follows its object. Each row keeps the identity of the agent's version
(inode; a file's size and date): a path whose object is no longer that one
(the user re-saved or replaced it) is out of Auto's scope.

Relationships:
    - conversation: many-to-one with Conversation, server-side CASCADE.
"""

from sqlalchemy import BigInteger, Column, ForeignKey, Integer, Text

from src.database.core import Base


class AgentCreatedPath(Base):
    """One path the agent created in a conversation's work folder."""

    __tablename__ = "agent_created_paths"

    conversation_id = Column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True
    )
    path = Column(Text, primary_key=True)
    ino = Column(BigInteger, nullable=False)
    size = Column(BigInteger, nullable=False)
    mtime_ns = Column(BigInteger, nullable=False)
