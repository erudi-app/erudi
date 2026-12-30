"""SQLAlchemy entity for conversation sessions with LLM generation parameters.

Represents a chat session with a specific LLM, storing messages, generation settings,
and conversation metadata. Enforces parameter validation via SQLAlchemy validators.

Relationships:
    - messages: One-to-many with Message (cascade delete).
    - llm: Many-to-one with Llm (which model is used).

Example:
    from src.entities.Conversation import Conversation

    conv = Conversation(
        llm_id=42,
        name="Python Programming Help",
        temperature=0.7,
        top_p=0.9,
        max_tokens=2048
    )
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional
from sqlalchemy import (
    Column,
    Integer,
    SmallInteger,
    String,
    ForeignKey,
    DateTime,
    Float,
    Text,
    Boolean,
)
from sqlalchemy import text
from sqlalchemy.orm import column_property, query_expression, relationship, validates
from src.agents.reasoning_effort import (
    DEFAULT_REASONING_EFFORT,
    REASONING_EFFORT_LEVELS,
)
from src.engines.working_window import (
    COMPACTION_THRESHOLDS,
    DEFAULT_COMPACTION_THRESHOLD,
    is_compaction_threshold,
)
from src.database.generation_hints import (
    FALLBACK_MAX_TOKENS,
    FALLBACK_TEMPERATURE,
    FALLBACK_TOP_P,
)
from sqlalchemy.ext.hybrid import hybrid_property
from sqlalchemy.sql import exists, expression, func
from src.agents.permissions import PERMISSION_MODES
from src.database.core import Base
from src.entities.ToolApproval import APPROVAL_PENDING, ToolApproval


# Bounds of the sampling values a conversation runs with. The request schemas
# (``src.domains.conversations.schemas.Temperature`` / ``TopP``) read them too.
TEMPERATURE_MIN, TEMPERATURE_MAX = 0.0, 2.0
TOP_P_MIN, TOP_P_MAX = 0.0, 1.0


# The rules of the per-conversation values, shared by every row that stores
# one: a conversation, and the defaults saved for a model (``ModelDefaults``).
def check_temperature(temperature: float) -> float:
    """Return ``temperature``, or raise ValueError outside [0.0, 2.0]."""
    if not TEMPERATURE_MIN <= temperature <= TEMPERATURE_MAX:
        raise ValueError(f"Temperature must be between {TEMPERATURE_MIN} and {TEMPERATURE_MAX}")
    return temperature


def check_top_p(top_p: float) -> float:
    """Return ``top_p``, or raise ValueError outside [0.0, 1.0]."""
    if not TOP_P_MIN <= top_p <= TOP_P_MAX:
        raise ValueError(f"Top_p must be between {TOP_P_MIN} and {TOP_P_MAX}")
    return top_p


def check_reasoning_effort(reasoning_effort: str) -> str:
    """Return the level, or raise ValueError when it is not in REASONING_EFFORT_LEVELS."""
    if reasoning_effort not in REASONING_EFFORT_LEVELS:
        raise ValueError(f"Reasoning effort must be one of {REASONING_EFFORT_LEVELS}")
    return reasoning_effort


def check_compaction_threshold(compaction_threshold: int) -> int:
    """Return the percentage, or raise ValueError when it is not an int in
    COMPACTION_THRESHOLDS (50-90, step 5); a bool, a float or a string is
    rejected."""
    if not is_compaction_threshold(compaction_threshold):
        raise ValueError(f"Compaction threshold must be one of {COMPACTION_THRESHOLDS}")
    return compaction_threshold


def _new_workdir_id() -> str:
    return str(uuid.uuid4())


class Conversation(Base):
    """SQLAlchemy model for conversation sessions with generation parameter validation.

    Stores chat sessions with LLM-specific generation settings. Each conversation maintains
    its own temperature, top_p, and max_tokens parameters. Messages are stored separately
    with cascade delete.

    Attributes:
        id: Primary key (auto-increment).
        llm_id: Foreign key to Llm, NULLABLE (server-side SET NULL on model
            delete). A conversation survives the deletion of its model and can
            be switched to another one (#225).
        created_at: Conversation creation timestamp (server-stamped).
        updated_at: Last modification timestamp (server-stamped, auto-updated).
        temperature: Sampling temperature (0.0-2.0, validated).
        top_p: Nucleus sampling threshold (0.0-1.0, validated).
        max_tokens: Maximum tokens to generate (1-32768, validated).
        custom_prompt: Optional additional system instructions.
        name: Conversation title (default "New Conversation").
        web_search_enabled: Per-conversation web-search toggle.
        reasoning_effort: How much the model may deliberate (validated).
        compaction_threshold: Share of the working window, in percent, at
            which the conversation compacts (50-90 step 5, validated).
        ephemeral: Deleted when the user leaves it (#428); never listed.
        permission_mode: The agent's permission mode here, or None (global).
        global_memory_enabled: Whether the agent reads and writes the global
            memory here (#578); its notes do not depend on it.
        workdir_id: The name of the conversation's work folder in the
            agent's home (``conversations/<workdir_id>``), a UUID set at
            creation; the folder itself is created at the first file the
            agent writes (``src.domains.conversations.workdirs``).
        folder_path: The folder of the computer the conversation works in,
            chosen at creation, or None (its own work folder).
        folder_volume: The mount point that held it then.
        messages: Relationship to Message entities (ordered by id = insertion order).
        llm: Relationship to Llm entity (which model).
        message_count: Hybrid property returning number of messages.
        last_message_time: Hybrid property returning last message timestamp.

    Example:
        >>> conv = Conversation(llm_id=42, name="Debug Session", temperature=0.3, max_tokens=4096)
        >>> print(conv.message_count)  # 0 (messages are added via MessageRepository)
    """

    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    # NULLABLE + ON DELETE SET NULL: a conversation is never permanently bound
    # to one model (#225). Deleting the model nulls this FK server-side (the
    # conversation survives, unbound) instead of cascading the conversation away.
    llm_id = Column(Integer, ForeignKey("llms.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now(), nullable=False)

    # Conversation parameters. Column defaults = the ONE fallback (#388); the
    # service normally resolves the model's own defaults before the row exists.
    temperature = Column(Float, default=FALLBACK_TEMPERATURE)
    top_p = Column(Float, default=FALLBACK_TOP_P)
    max_tokens = Column(Integer, default=FALLBACK_MAX_TOKENS)
    custom_prompt = Column(Text, default="")
    name = Column(String(255), nullable=False, index=True, default="New Conversation")
    # Per-conversation web-search toggle (#310): set at creation from the
    # value saved for the model (#609), else the GLOBAL user-settings default;
    # the conversation owns it afterwards (a later change never retro-affects
    # existing conversations).
    web_search_enabled = Column(Boolean, default=False, nullable=False)
    # How much the model may deliberate before answering (1.1.2), one of
    # REASONING_EFFORT_LEVELS. Same lifecycle as the web-search toggle: the
    # model's saved value, else the GLOBAL user-settings default, at creation;
    # owned by the conversation afterwards.
    reasoning_effort = Column(String(8), default=DEFAULT_REASONING_EFFORT, nullable=False)
    # The share of the working window, in whole percent, at which this
    # conversation compacts (#607), one of COMPACTION_THRESHOLDS. Same
    # lifecycle as the reasoning effort: the model's saved value, else the
    # GLOBAL user-settings default, at creation; owned by the conversation
    # afterwards.
    compaction_threshold = Column(
        SmallInteger, default=DEFAULT_COMPACTION_THRESHOLD, nullable=False
    )
    # An ephemeral conversation (#428), set at creation and never changed: it
    # is never listed or searched, gets no generated title, and is deleted
    # when the user leaves it, when the app stops, or at the next start
    # (``src.domains.conversations.ephemeral``).
    ephemeral = Column(Boolean, default=False, server_default=expression.false(), nullable=False)
    # The permission mode of the agent's tools in this conversation (#902),
    # one of PERMISSION_MODES, or None: the global mode (user settings)
    # applies. Set from the conversation's settings or ``/permissions``.
    permission_mode = Column(String(12), nullable=True)
    # Whether the agent reads and writes the global memory in this conversation
    # (#578, ``src.memory.access``); off, it keeps the conversation's notes.
    global_memory_enabled = Column(
        Boolean, default=True, server_default=expression.true(), nullable=False
    )
    # The conversation's work folder in the agent's home (the shell's
    # /workspace), named by this UUID rather than by the conversation's id:
    # ids are reused after a fresh database, a folder never is.
    workdir_id = Column(
        String(36),
        nullable=False,
        unique=True,
        default=_new_workdir_id,
        server_default=text("gen_random_uuid()::text"),
    )
    # The folder of the computer the conversation works in (#541), chosen at
    # creation and never changed, or None: its own work folder. The path is
    # the resolved one (``src.shell.folders.check_folder``); the volume is the
    # mount point that held it, which tells an unmounted disk from its empty
    # mount point.
    folder_path = Column(Text, nullable=True)
    folder_volume = Column(Text, nullable=True)
    # Whether an approval card waits in this conversation (a pending row of
    # ``tool_approvals``): read with the row, for the history's indicator.
    approval_pending = column_property(
        exists().where(
            ToolApproval.conversation_id == id,
            ToolApproval.status == APPROVAL_PENDING,
        )
    )

    # Relationships — ordered by pk, NOT timestamp: PostgreSQL's now() is
    # frozen per transaction, so a user/assistant pair written in the same
    # request shares a timestamp.
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Message.id",
    )
    llm = relationship("Llm", back_populates="conversations")
    # The newest activity, when the query that loaded the row computed it in
    # SQL (``with_expression``, the history list and the search): reading
    # ``last_message_time`` then loads no message. None otherwise.
    listed_last_activity = query_expression()

    @property
    def folder(self) -> Optional[dict]:
        """The chosen folder as the interface shows it (its path, its name
        and where it is), or None. Never asks the disk: a list of
        conversations must not wait for a network folder."""
        if self.folder_path is None:
            return None
        from src.shell.folders import display

        return {"path": self.folder_path, **display(self.folder_path)}

    @property
    def provider(self) -> Optional[dict]:
        """The cloud provider its messages go to (#901), or None."""
        provider = self.llm.provider if self.llm is not None else None
        if provider is None:
            return None
        from src.cloud.address import reach

        return {"name": provider.name, "reach": reach(provider.base_url)}

    @validates("permission_mode")
    def validate_permission_mode(self, key, value):
        if value is not None and value not in PERMISSION_MODES:
            raise ValueError(f"{key} must be one of {PERMISSION_MODES} or None, got {value!r}")
        return value

    @validates("temperature")
    def validate_temperature(self, key: str, temperature: float) -> float:
        """Validate the temperature (``check_temperature``)."""
        return check_temperature(temperature)

    @validates("top_p")
    def validate_top_p(self, key: str, top_p: float) -> float:
        """Validate top_p (``check_top_p``)."""
        return check_top_p(top_p)

    @validates("max_tokens")
    def validate_max_tokens(self, key: str, max_tokens: int) -> int:
        """Validate max_tokens parameter is within allowed range.

        Args:
            key: Column name ("max_tokens").
            max_tokens: Max_tokens value to validate.

        Returns:
            Validated max_tokens value.

        Raises:
            ValueError: If max_tokens not in range [1, 32768].
        """
        if not 1 <= max_tokens <= 32768:
            raise ValueError("Max tokens must be between 1 and 32768")
        return max_tokens

    @validates("reasoning_effort")
    def validate_reasoning_effort(self, key: str, reasoning_effort: str) -> str:
        """Validate the reasoning effort (``check_reasoning_effort``)."""
        return check_reasoning_effort(reasoning_effort)

    @validates("compaction_threshold")
    def validate_compaction_threshold(self, key: str, compaction_threshold: int) -> int:
        """Validate the compaction threshold (``check_compaction_threshold``)."""
        return check_compaction_threshold(compaction_threshold)

    @hybrid_property
    def message_count(self) -> int:
        """Get total number of messages in this conversation.

        Returns:
            Message count (user + assistant messages).
        """
        return len(self.messages)

    @hybrid_property
    def last_message_time(self) -> Optional[datetime]:
        """Get timestamp of most recent message.

        Returns:
            Last message timestamp, or conversation created_at if no messages.
            The value the query computed in SQL when it did
            (``listed_last_activity``), without loading the messages.
        """
        if self.listed_last_activity is not None:
            return self.listed_last_activity
        if self.messages:
            return max(msg.timestamp for msg in self.messages)
        return self.created_at

    def __repr__(self) -> str:
        """String representation of the conversation."""
        return (
            f"<Conversation(id={self.id}, name='{self.name}', " f"messages={self.message_count})>"
        )
