"""SQLAlchemy entity for a message queued in a conversation behind an answer.

The renderer owns the queue while the app runs (the messages a user sends
while an answer is being written wait their turn there) and mirrors every
change here, so a reload, a closed window or a quit finds them again
(``POST /conversations/queue/settle`` puts them in their conversations as
plain sent messages). A queued message leaves this table in the same
transaction that writes it as a sent message: the hand-off of
``POST /conversations/{id}/query`` (its ``queue_id``), the slip into the
answer being written at a tool boundary (#798) or the settle.

Relationships:
    - conversation: many-to-one with Conversation, server-side CASCADE (no
      ORM relationship: deleting a conversation deletes its queued messages
      in the database).
"""

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.sql import func

from src.database.core import Base


class ConversationQueueItem(Base):
    """One queued message of a conversation.

    Attributes:
        id: The client's name for the queued message, a UUID it generates (36
            characters, lowercase), the ``queue_id`` of the API. A settled
            message keeps it as its ``client_turn_id``.
        conversation_id: Foreign key to Conversation (server-side CASCADE).
        position: Order in the conversation's queue (ascending; the next
            position is the largest plus one).
        question: The typed text, ``''`` when the attachments carry the
            message.
        image_paths: Local paths of the attached images, or None.
        attachments: Local paths of the attached documents or folders, or
            None.
        created_at: Server-stamped creation time.
    """

    __tablename__ = "conversation_queue"
    __table_args__ = (
        Index("ix_conversation_queue_conversation_id_position", "conversation_id", "position"),
    )

    id = Column(String(36), primary_key=True)
    conversation_id = Column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    position = Column(Integer, nullable=False)
    question = Column(Text, nullable=False, server_default="", default="")
    image_paths = Column(JSON, nullable=True)
    attachments = Column(JSON, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)

    def __repr__(self) -> str:
        return (
            f"<ConversationQueueItem(id={self.id}, conversation_id={self.conversation_id}, "
            f"position={self.position})>"
        )
