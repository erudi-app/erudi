"""SQLAlchemy entity for a tool call decided while its turn waited (#902).

When a step of a conversation turn holds a call the rules ask the user
about, every call of that step gets a row, all under one ``approval_id``
(the card), before the turn pauses: ``pending`` for the asked ones, and the
verdict of the others (``approved`` or ``refused`` by a rule). The rows are
the source of truth of the pause: the card answers by flipping its pending
rows (``UPDATE ... WHERE status = 'pending'``), and the resumed step reads
each call's fate from its row, never from the resume value.

Statuses: ``pending`` (the card waits), ``approved``, ``refused`` (by the
user, a rule, or a gesture that refuses the card: Stop, a model or mode
change, a compaction, a new message), ``interrupted`` (Erudi was closed
while the card waited; closed at the next start) and ``superseded`` (the
turn was taken back, regenerated or edited away).

Relationships:
    - conversation: many-to-one with Conversation, server-side CASCADE.
    - assistant message: many-to-one with Message, SET NULL (the paused
      answer row the resumed answer continues).
    - user message: many-to-one with Message, SET NULL (the question of the
      paused turn, which the resumed turn answers).
"""

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.sql import func

from src.database.core import Base

APPROVAL_PENDING = "pending"
APPROVAL_APPROVED = "approved"
APPROVAL_REFUSED = "refused"
APPROVAL_INTERRUPTED = "interrupted"
APPROVAL_SUPERSEDED = "superseded"
APPROVAL_STATUSES = (
    APPROVAL_PENDING,
    APPROVAL_APPROVED,
    APPROVAL_REFUSED,
    APPROVAL_INTERRUPTED,
    APPROVAL_SUPERSEDED,
)


class ToolApproval(Base):
    """One call of a step that asked.

    Attributes:
        id: A UUID (36 characters).
        approval_id: The card the row belongs to, a UUID shared by every
            call of the step.
        conversation_id: Foreign key to Conversation (CASCADE).
        assistant_message_id: The answer row of the paused turn, set once it
            is written (SET NULL).
        user_message_id: The question of the paused turn, set with the
            answer row (SET NULL).
        message_id: The id of the thread's AI message that holds the call.
        tool_call_id: The call's id in that message.
        position: The call's place among the step's recorded calls (what a
            card lists them by).
        tool_name: The tool called.
        tool_key: Its rule key.
        args: The call's arguments, as the model wrote them.
        status: One of APPROVAL_STATUSES.
        decided_by: Who decided: ``rule``, ``user``, or the gesture that
            settled the card (``stop``, ``model_change``, ``mode_change``,
            ``compaction``, ``new_message``, ``quit``, ``superseded``).
        reason: The user's reason for a refusal, or None.
        effects: A shell command's measured effects as its card shows them
            (``src.shell.tool``: the effects, the rule keys they fall under
            with their paths, the keys that asked, the card's sentences),
            or None for any other tool.
        created_at / decided_at: Server-stamped times.
    """

    __tablename__ = "tool_approvals"
    __table_args__ = (
        Index(
            "uq_tool_approvals_call",
            "conversation_id",
            "message_id",
            "tool_call_id",
            unique=True,
        ),
        Index("ix_tool_approvals_conversation_id_status", "conversation_id", "status"),
        Index("ix_tool_approvals_approval_id", "approval_id"),
        Index("ix_tool_approvals_assistant_message_id", "assistant_message_id"),
        Index("ix_tool_approvals_user_message_id", "user_message_id"),
    )

    id = Column(String(36), primary_key=True)
    approval_id = Column(String(36), nullable=False)
    conversation_id = Column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    assistant_message_id = Column(
        Integer, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True
    )
    user_message_id = Column(Integer, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True)
    message_id = Column(String(128), nullable=False)
    tool_call_id = Column(String(128), nullable=False)
    position = Column(Integer, nullable=False, server_default="0")
    tool_name = Column(String(128), nullable=False)
    tool_key = Column(String(64), nullable=False)
    args = Column(JSON, nullable=True)
    status = Column(String(12), nullable=False)
    decided_by = Column(String(16), nullable=True)
    reason = Column(Text, nullable=True)
    effects = Column(JSON, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    decided_at = Column(DateTime, nullable=True)
