"""
Repository layer for conversation domain.
Handles all database operations: conversations, messages, queued messages.
"""

import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.orm import Session, with_expression
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

from src.agents.runner import ERROR_SENTINEL
from src.agents.reasoning_effort import DEFAULT_REASONING_EFFORT
from src.engines.working_window import DEFAULT_COMPACTION_THRESHOLD
from src.database.generation_hints import (
    FALLBACK_MAX_TOKENS,
    FALLBACK_TEMPERATURE,
    FALLBACK_TOP_P,
)
from src.entities.Conversation import Conversation
from src.entities.ConversationQueueItem import ConversationQueueItem
from src.entities.Message import Message
from src.entities.Llm import Llm
from src.core.logging import logger
from src.core.exceptions import (
    ConversationNotFoundException,
    ModelNotFoundException,
    DatabaseException,
    MessageNotFoundException,
)

# What a history search returns (#429): the search palette lists this many by
# default, and never more than the maximum: a longer answer is a query too
# short to mean anything.
SEARCH_LIMIT = 20
SEARCH_LIMIT_MAX = 50

# The excerpt a search hit shows of its first matching message: this many
# characters of context before the match and after it, whitespace collapsed.
EXCERPT_BEFORE = 60
EXCERPT_AFTER = 140

_LIKE_ESCAPE = "\\"

# The attachment markers a user message stores (``[file_path:...]``,
# ``[image_path:...]``, ``[image]``): the chat never shows them, so a search
# never reads them. A path inside a marker has its ``]`` encoded as ``%5D``.
_HIDDEN_MARKERS = r"\[(file_path|image_path):[^\]]*\]|\[image\]"


def search_excerpt(text: str, query: str) -> str:
    """The part of ``text`` around the first occurrence of ``query``.

    Case-insensitive, whitespace collapsed to single spaces, cut at word
    boundaries where it can, with an ellipsis on each side that was cut. A
    ``query`` the text does not contain (PostgreSQL and Python fold case a
    little differently) gives the beginning of the text.
    """
    flat = " ".join(text.split())
    found = re.search(re.escape(" ".join(query.split())), flat, re.IGNORECASE)
    start, end = (found.start(), found.end()) if found else (0, 0)
    left = max(0, start - EXCERPT_BEFORE)
    right = min(len(flat), end + EXCERPT_AFTER)
    if left > 0:
        space = flat.find(" ", left, start)
        left = space + 1 if space != -1 else left
    if right < len(flat):
        space = flat.rfind(" ", end, right)
        right = space if space != -1 else right
    excerpt = flat[left:right].strip()
    return f"{'…' if left > 0 else ''}{excerpt}{'…' if right < len(flat) else ''}"


def _last_activity():
    """``Conversation.last_message_time`` in SQL: the newest message's
    timestamp, else the creation time, for the conversation of the row."""
    return func.coalesce(
        select(func.max(Message.timestamp))
        .where(Message.conversation_id == Conversation.id)
        .scalar_subquery(),
        Conversation.created_at,
    )


def _like_pattern(text: str) -> str:
    """``%text%`` with the user's ``\\``, ``%`` and ``_`` taken literally."""
    escaped = (
        text.replace(_LIKE_ESCAPE, _LIKE_ESCAPE * 2)
        .replace("%", _LIKE_ESCAPE + "%")
        .replace("_", _LIKE_ESCAPE + "_")
    )
    return f"%{escaped}%"


class ConversationRepository:
    """Repository for managing conversation database operations."""

    def __init__(self, db: Session):
        """Initialize the repository with a database session."""
        logger.debug("Initializing ConversationRepository")
        self.db = db

    def get_all_conversations(self) -> List[Conversation]:
        """
        Retrieve every conversation the history lists: all but the ephemeral
        ones (#428), which the user never finds again.

        Returns:
            List of the listed Conversation objects

        Raises:
            DatabaseException: If database query fails
        """
        try:
            logger.debug("Retrieving all conversations")
            # One statement: each row's last activity is computed with it, so
            # no conversation's messages are loaded to list it.
            conversations = (
                self.db.query(Conversation)
                .options(with_expression(Conversation.listed_last_activity, _last_activity()))
                .filter(Conversation.ephemeral.is_(False))
                .all()
            )
            logger.debug(f"Retrieved {len(conversations)} conversations")
            return conversations
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve conversations", trace=str(e))

    def get_recent_folders(self, limit: int) -> List[Tuple[str, Optional[str]]]:
        """The folders the listed conversations work in, each with its
        volume, the most recently used first (#541). An ephemeral
        conversation leaves no trace here either."""
        last = func.max(_last_activity())
        try:
            rows = (
                self.db.query(Conversation.folder_path, func.max(Conversation.folder_volume))
                .filter(Conversation.folder_path.isnot(None), Conversation.ephemeral.is_(False))
                .group_by(Conversation.folder_path)
                .order_by(last.desc(), Conversation.folder_path)
                .limit(limit)
                .all()
            )
            return [(path, volume) for path, volume in rows]
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve the recent folders", trace=str(e))

    def search_conversations(
        self, query: str, limit: int = SEARCH_LIMIT
    ) -> List[Tuple[Conversation, Optional[str]]]:
        """
        Find the conversations whose title or message text contains ``query``.

        The match is a case-insensitive substring (``ILIKE``, the query's own
        ``%`` / ``_`` / ``\\`` escaped). Only ``messages.content`` is searched, minus its hidden attachment markers:
        the model's reasoning lives in ``messages.trace`` and never matches, and
        a failed turn (``ERROR_SENTINEL``) is not conversation text. An
        ephemeral conversation (#428) is never found. Most recently active
        first, at most ``limit``; a blank query matches nothing.

        Each hit comes with the excerpt of its first matching message
        (``search_excerpt``), or ``None`` when only its title matched.

        Raises:
            DatabaseException: If database query fails
        """
        text = query.strip()
        if not text:
            return []
        pattern = _like_pattern(text)
        try:
            visible_text = func.regexp_replace(Message.content, _HIDDEN_MARKERS, "", "g")
            matching_message = and_(
                visible_text.ilike(pattern, escape=_LIKE_ESCAPE),
                ~Message.content.contains(ERROR_SENTINEL, autoescape=True),
            )
            in_a_message = exists().where(
                and_(Message.conversation_id == Conversation.id, matching_message)
            )
            last_activity = _last_activity()
            hits = (
                self.db.query(Conversation)
                .options(with_expression(Conversation.listed_last_activity, last_activity))
                .filter(Conversation.ephemeral.is_(False))
                .filter(or_(Conversation.name.ilike(pattern, escape=_LIKE_ESCAPE), in_a_message))
                .order_by(last_activity.desc(), Conversation.id.desc())
                .limit(limit)
                .all()
            )
            first_match: Dict[int, str] = {}
            if hits:
                # One row per conversation: its oldest matching message.
                rows = (
                    self.db.query(Message.conversation_id, visible_text)
                    .filter(Message.conversation_id.in_([c.id for c in hits]))
                    .filter(matching_message)
                    .order_by(Message.conversation_id, Message.id)
                    .distinct(Message.conversation_id)
                    .all()
                )
                first_match = {conversation_id: content for conversation_id, content in rows}
        except SQLAlchemyError as e:
            raise DatabaseException("Could not search conversations", trace=str(e))
        return [
            (conv, search_excerpt(first_match[conv.id], text) if conv.id in first_match else None)
            for conv in hits
        ]

    def get_conversation_by_id(self, conversation_id: int) -> Conversation:
        """
        Retrieve a specific conversation by ID.

        Args:
            conversation_id: ID of the conversation to retrieve

        Returns:
            The Conversation object if found

        Raises:
            ConversationNotFoundException: If conversation not found
            DatabaseException: If database query fails
        """
        try:
            logger.debug(f"Retrieving conversation {conversation_id}")
            conversation = (
                self.db.query(Conversation).filter(Conversation.id == conversation_id).first()
            )

            if not conversation:
                # A 404: the handler logs it at INFO with the request.
                raise ConversationNotFoundException(conversation_id)

            logger.debug(
                f"Retrieved conversation {conversation_id} "
                f"with {len(conversation.messages)} messages"
            )
            return conversation

        except ConversationNotFoundException:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve conversation", trace=str(e))

    def get_llm_by_id(self, llm_id: int) -> Llm:
        """
        Retrieve an LLM by ID.

        Args:
            llm_id: ID of the LLM to retrieve

        Returns:
            The Llm object if found

        Raises:
            ModelNotFoundException: If LLM not found
            DatabaseException: If database error occurs
        """
        try:
            llm = self.db.query(Llm).filter(Llm.id == llm_id).first()
            if not llm:
                raise ModelNotFoundException(f"LLM {llm_id}")
            return llm
        except ModelNotFoundException:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve LLM", trace=str(e))

    def create_conversation(
        self,
        llm_id: int,
        name: str = "New Conversation",
        temperature: float = FALLBACK_TEMPERATURE,
        top_p: float = FALLBACK_TOP_P,
        max_tokens: int = FALLBACK_MAX_TOKENS,
        custom_prompt: str = "",
        web_search_enabled: bool = False,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        compaction_threshold: int = DEFAULT_COMPACTION_THRESHOLD,
        ephemeral: bool = False,
        folder_path: Optional[str] = None,
        folder_volume: Optional[str] = None,
    ) -> Conversation:
        """
        Create a new conversation.

        Args:
            llm_id: ID of the LLM to use
            name: Name for the conversation
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            max_tokens: Maximum tokens to generate
            custom_prompt: Custom system prompt
            web_search_enabled: Per-conversation web-search toggle (#310);
                the service resolves it (the model's saved defaults, else the
                global default) when the caller does not pass an explicit value
            reasoning_effort: Per-conversation reasoning effort (1.1.2), same
                lifecycle as the web-search toggle
            compaction_threshold: Per-conversation compaction threshold in
                percent (#607), same lifecycle
            ephemeral: Deleted when the user leaves it (#428), set here only
            folder_path, folder_volume: The folder it works in (#541), checked
                by the service, set here only; None: a free conversation

        Returns:
            The created Conversation

        Raises:
            DatabaseException: If creation fails
        """
        try:
            conversation = Conversation(
                llm_id=llm_id,
                name=name,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                custom_prompt=custom_prompt,
                web_search_enabled=web_search_enabled,
                reasoning_effort=reasoning_effort,
                compaction_threshold=compaction_threshold,
                ephemeral=ephemeral,
                folder_path=folder_path,
                folder_volume=folder_volume,
            )
            self.db.add(conversation)
            self.db.flush()  # Flush to get ID, no commit
            logger.info(f"Created conversation {conversation.id}")
            return conversation

        except SQLAlchemyError as e:
            raise DatabaseException("Could not create conversation", trace=str(e))

    def update_conversation(
        self,
        conversation_id: int,
        name: Optional[str] = None,
        llm_id: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        custom_prompt: Optional[str] = None,
        web_search_enabled: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        compaction_threshold: Optional[int] = None,
        global_memory_enabled: Optional[bool] = None,
    ) -> Conversation:
        """
        Update an existing conversation.

        Args:
            conversation_id: ID of the conversation to update
            name: New name
            llm_id: New LLM ID
            temperature: New temperature
            top_p: New top_p
            max_tokens: New max_tokens
            custom_prompt: New custom prompt
            web_search_enabled: New per-conversation web-search toggle (#310)
            reasoning_effort: New per-conversation reasoning effort (1.1.2)
            compaction_threshold: New per-conversation compaction threshold
                in percent (#607)
            global_memory_enabled: New use of the global memory here (#578)

        Returns:
            Updated Conversation object

        Raises:
            ConversationNotFoundException: If conversation not found
            DatabaseException: If update fails
        """
        try:
            conversation = self.get_conversation_by_id(conversation_id)

            updated = False

            if name is not None and name != conversation.name:
                conversation.name = name
                updated = True

            if llm_id is not None and llm_id != conversation.llm_id:
                conversation.llm_id = llm_id
                updated = True

            if temperature is not None and temperature != conversation.temperature:
                conversation.temperature = temperature
                updated = True

            if top_p is not None and top_p != conversation.top_p:
                conversation.top_p = top_p
                updated = True

            if max_tokens is not None and max_tokens != conversation.max_tokens:
                conversation.max_tokens = max_tokens
                updated = True

            if custom_prompt is not None and custom_prompt != conversation.custom_prompt:
                conversation.custom_prompt = custom_prompt
                updated = True

            if (
                web_search_enabled is not None
                and web_search_enabled != conversation.web_search_enabled
            ):
                conversation.web_search_enabled = web_search_enabled
                updated = True

            if reasoning_effort is not None and reasoning_effort != conversation.reasoning_effort:
                conversation.reasoning_effort = reasoning_effort
                updated = True

            if (
                compaction_threshold is not None
                and compaction_threshold != conversation.compaction_threshold
            ):
                conversation.compaction_threshold = compaction_threshold
                updated = True

            if (
                global_memory_enabled is not None
                and global_memory_enabled != conversation.global_memory_enabled
            ):
                conversation.global_memory_enabled = global_memory_enabled
                updated = True

            if updated:
                self.db.flush()  # Flush changes, no commit
                logger.info(f"Updated conversation {conversation_id}")

            return conversation

        except ConversationNotFoundException:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Could not update conversation", trace=str(e))

    def get_ephemeral_conversation_ids(self) -> List[int]:
        """The ids of every ephemeral conversation (#428), for the sweeps.

        Raises:
            DatabaseException: If database query fails
        """
        try:
            rows = (
                self.db.query(Conversation.id)
                .filter(Conversation.ephemeral.is_(True))
                .order_by(Conversation.id)
                .all()
            )
            return [row.id for row in rows]
        except SQLAlchemyError as e:
            raise DatabaseException("Could not list ephemeral conversations", trace=str(e))

    def delete_conversation(self, conversation_id: int) -> None:
        """
        Delete a conversation and its messages.

        Args:
            conversation_id: ID of the conversation to delete

        Raises:
            ConversationNotFoundException: If conversation not found
            DatabaseException: If deletion fails
        """
        try:
            conversation = self.get_conversation_by_id(conversation_id)
            self.db.delete(conversation)
            self.db.flush()  # Flush deletion, no commit
            logger.info(f"Deleted conversation {conversation_id}")
        except ConversationNotFoundException:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Could not delete conversation", trace=str(e))

    def update_last_message_time(self, conversation_id: int) -> None:
        """
        Update the last_message_time of a conversation.

        Args:
            conversation_id: ID of the conversation
        """
        try:
            conversation = self.get_conversation_by_id(conversation_id)
            conversation.updated_at = datetime.now(timezone.utc)
            self.db.flush()  # Flush update, no commit
        except ConversationNotFoundException:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Could not update conversation timestamp", trace=str(e))


class MessageRepository:
    """Repository for managing message database operations."""

    def __init__(self, db: Session):
        """Initialize the repository with a database session."""
        logger.debug("Initializing MessageRepository")
        self.db = db

    def get_messages_by_conversation(self, conversation_id: int) -> List[Message]:
        """
        Retrieve all messages for a specific conversation, in insertion order.

        Ordered by primary key: ``timestamp`` is PostgreSQL's ``now()``, frozen
        per transaction, so two rows written in one transaction tie on it.

        Args:
            conversation_id: ID of the conversation

        Returns:
            List of Message objects
        """
        try:
            messages = (
                self.db.query(Message)
                .filter(Message.conversation_id == conversation_id)
                .order_by(Message.id)
                .all()
            )
            logger.debug(f"Retrieved {len(messages)} messages for conversation {conversation_id}")
            return messages
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))

    def get_last_message(
        self,
        conversation_id: int,
        sender: Optional[str] = None,
        before_id: Optional[int] = None,
    ) -> Optional[Message]:
        """The conversation's newest message (by insertion order), only
        among ``sender``'s when given and only among the rows written before
        the row ``before_id`` when given, or ``None``."""
        try:
            query = self.db.query(Message).filter(Message.conversation_id == conversation_id)
            if sender is not None:
                query = query.filter(Message.sender == sender)
            if before_id is not None:
                query = query.filter(Message.id < before_id)
            return query.order_by(Message.id.desc()).first()
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))

    def has_messages(self, conversation_id: int) -> bool:
        """Whether the conversation holds any message (read-only, one row)."""
        try:
            return (
                self.db.query(Message.id).filter(Message.conversation_id == conversation_id).first()
                is not None
            )
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))

    def attached_paths(self, conversation_id: int) -> List[str]:
        """Every path the conversation's messages carry (``question_record``)."""
        try:
            records = (
                self.db.query(Message.attachments)
                .filter(
                    Message.conversation_id == conversation_id,
                    Message.attachments.isnot(None),
                )
                .all()
            )
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))
        return [
            path
            for (record,) in records
            for key in ("image_paths", "attachments")
            for path in (record or {}).get(key) or []
        ]

    def has_client_turn_id(self, conversation_id: int, client_turn_id: str) -> bool:
        """Whether a turn of the conversation already carries this client
        name (read-only, one row)."""
        try:
            return (
                self.db.query(Message.id)
                .filter(
                    Message.conversation_id == conversation_id,
                    Message.client_turn_id == client_turn_id,
                )
                .first()
                is not None
            )
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))

    def get_turn_tail(self, conversation_id: int, client_turn_id: str) -> List[Message]:
        """The user row the client named ``client_turn_id`` and every row of
        the conversation written after it, in insertion order; ``[]`` when no
        row carries that name.

        The user row is locked (``FOR UPDATE``) until the transaction ends:
        an answer being written for it (``create_answer``) is committed
        first and read here, or waits and then finds its question gone."""
        try:
            question = (
                self.db.query(Message.id)
                .filter(
                    Message.conversation_id == conversation_id,
                    Message.client_turn_id == client_turn_id,
                )
                .with_for_update()
                .first()
            )
            if question is None:
                return []
            return (
                self.db.query(Message)
                .filter(Message.conversation_id == conversation_id, Message.id >= question.id)
                .order_by(Message.id)
                .all()
            )
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))

    def get_question_tail(self, conversation_id: int, message_id: int) -> List[Message]:
        """The user row ``message_id`` of the conversation and every row
        written after it, in insertion order; ``[]`` when the conversation
        holds no such user row.

        The user row is locked (``FOR UPDATE``) until the transaction ends,
        as ``get_turn_tail`` locks it: an answer being written for it
        (``create_answer``) is committed first and read here, or waits and
        then finds its question gone."""
        try:
            question = (
                self.db.query(Message.id)
                .filter(
                    Message.id == message_id,
                    Message.conversation_id == conversation_id,
                    Message.sender == "user",
                )
                .with_for_update()
                .first()
            )
            if question is None:
                return []
            return (
                self.db.query(Message)
                .filter(Message.conversation_id == conversation_id, Message.id >= question.id)
                .order_by(Message.id)
                .all()
            )
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))

    def create_answer(
        self,
        conversation_id: int,
        question_id: int,
        content: str,
        trace: Optional[list] = None,
    ) -> Optional[Message]:
        """Write the answer to the user row ``question_id``, only while that
        row exists; ``None`` (nothing written) once it is gone -- a turn
        taken back while its answer was still on its way.

        The question is locked (``FOR UPDATE``) in the transaction that
        inserts the answer, so a take-back (``get_turn_tail``, the same lock)
        either sees the answer and removes it with its question, or runs
        first and leaves no question to answer. Flushed, no commit."""
        try:
            question = (
                self.db.query(Message.id)
                .filter(Message.id == question_id, Message.conversation_id == conversation_id)
                .with_for_update()
                .first()
            )
            if question is None:
                return None
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve messages", trace=str(e))
        return self.create_message(
            conversation_id=conversation_id, content=content, sender="llm", trace=trace
        )

    def delete_messages(self, messages: List[Message]) -> None:
        """Delete ``messages`` (flushed, no commit)."""
        try:
            for message in messages:
                self.db.delete(message)
            self.db.flush()
        except SQLAlchemyError as e:
            raise DatabaseException("Could not delete messages", trace=str(e))

    def get_starred_messages(self, conversation_id: int) -> List[str]:
        """
        Get all starred messages in a conversation.

        Args:
            conversation_id: ID of the conversation

        Returns:
            List of starred message contents, in the conversation's order
            (insertion: the prompt's star budget favours the oldest). A failed turn (its content holds the
            error sentinel) is never one: its apology is not context for the model.
        """
        try:
            messages = (
                self.db.query(Message.content)
                .filter(
                    Message.conversation_id == conversation_id,
                    Message.starred == True,  # noqa: E712
                )
                .order_by(Message.id)
                .all()
            )
            return [msg.content for msg in messages if ERROR_SENTINEL not in msg.content]
        except SQLAlchemyError as e:
            # Degraded, not failed: the turn goes on without the starred
            # context, and the traceback says why it was missing.
            logger.warning(
                f"Could not retrieve the starred messages of conversation {conversation_id}; "
                f"continuing without them: {e}",
                exc_info=True,
            )
            return []

    def create_message(
        self,
        conversation_id: int,
        content: str,
        sender: str,
        trace: Optional[list] = None,
        client_turn_id: Optional[str] = None,
        attachments: Optional[dict] = None,
    ) -> Message:
        """
        Create a new message.

        Args:
            conversation_id: ID of the conversation
            content: Message content
            sender: Message sender ("user" or "llm")
            trace: Optional list of the assistant turn's non-answer stream events
                (thinking / tool_call / tool_result, and the compaction ``done``
                events, #614) for replay on reload (#90).
            client_turn_id: The client's name for the turn, on its user row
                (also the id of the question in the checkpointer thread).
            attachments: What a user row's question carried
                (``{"question", "image_paths", "attachments"}``), on its user
                row.

        Returns:
            The created Message object

        Raises:
            DatabaseException: If creation fails
        """
        try:
            message = Message(
                conversation_id=conversation_id,
                content=content,
                sender=sender,
                trace=trace,
                client_turn_id=client_turn_id,
                attachments=attachments,
            )
            self.db.add(message)
            self.db.flush()  # Flush to get ID, no commit
            logger.debug(f"Created message {message.id} in conversation {conversation_id}")
            return message
        except SQLAlchemyError as e:
            raise DatabaseException("Could not create message", trace=str(e))

    def star_message(self, message_id: int) -> None:
        """
        Star a message by its ID.

        Args:
            message_id: ID of the message to star

        Raises:
            MessageNotFoundException: If message not found
            DatabaseException: If update fails
        """
        try:
            message = self.db.query(Message).filter(Message.id == message_id).first()
            if not message:
                raise MessageNotFoundException(message_id)
            message.starred = True
            self.db.flush()  # Flush update, no commit
            logger.info(f"Starred message {message.id}")
        except MessageNotFoundException:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Failed to star message", trace=str(e))

    def unstar_message(self, message_id: int) -> None:
        """
        Unstar a message by its ID.

        Args:
            message_id: ID of the message to unstar

        Raises:
            MessageNotFoundException: If message not found
            DatabaseException: If update fails
        """
        try:
            message = self.db.query(Message).filter(Message.id == message_id).first()
            if not message:
                raise MessageNotFoundException(message_id)
            message.starred = False
            self.db.flush()  # Flush update, no commit
            logger.info(f"Unstarred message {message.id}")
        except MessageNotFoundException:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Failed to unstar message", trace=str(e))


class ConversationQueueRepository:
    """Database operations on the queued messages (``conversation_queue``).

    Every write flushes and never commits: the service owns the transaction,
    so a hand-off or a settle writes its message rows and deletes the queued
    ones in one commit.
    """

    def __init__(self, db: Session):
        self.db = db

    def get(self, queue_id: str, for_update: bool = False) -> Optional[ConversationQueueItem]:
        """The queued message ``queue_id``, or None. ``for_update`` reads it
        locked until the transaction ends (and fresh, never from the session):
        a hand-off or a settle that takes it meanwhile is waited for, and the
        row it deleted reads as None."""
        try:
            if not for_update:
                return self.db.get(ConversationQueueItem, queue_id)
            return (
                self.db.query(ConversationQueueItem)
                .filter(ConversationQueueItem.id == queue_id)
                .with_for_update()
                .populate_existing()
                .first()
            )
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve the queued message", trace=str(e))

    def list_for(
        self, conversation_id: int, for_update: bool = False
    ) -> List[ConversationQueueItem]:
        """The conversation's queued messages, in queue order. ``for_update``
        locks them until the transaction ends: a hand-off of one of them
        waits, then finds it gone."""
        try:
            query = (
                self.db.query(ConversationQueueItem)
                .filter(ConversationQueueItem.conversation_id == conversation_id)
                .order_by(
                    ConversationQueueItem.position,
                    ConversationQueueItem.created_at,
                    ConversationQueueItem.id,
                )
            )
            if for_update:
                query = query.with_for_update()
            return query.all()
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve the queued messages", trace=str(e))

    def ids_for(self, conversation_id: int) -> frozenset:
        """The ids of the conversation's queued messages."""
        try:
            rows = (
                self.db.query(ConversationQueueItem.id)
                .filter(ConversationQueueItem.conversation_id == conversation_id)
                .all()
            )
            return frozenset(row.id for row in rows)
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve the queued messages", trace=str(e))

    def conversation_ids(self) -> List[int]:
        """The ids of the conversations holding queued messages, ascending."""
        try:
            rows = (
                self.db.query(ConversationQueueItem.conversation_id)
                .distinct()
                .order_by(ConversationQueueItem.conversation_id)
                .all()
            )
            return [row.conversation_id for row in rows]
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve the queued messages", trace=str(e))

    def add(
        self,
        conversation_id: int,
        queue_id: str,
        question: str,
        image_paths: Optional[list] = None,
        attachments: Optional[list] = None,
    ) -> ConversationQueueItem:
        """Queue a message at the end of the conversation's queue (the
        largest position plus one)."""
        try:
            last = (
                self.db.query(func.max(ConversationQueueItem.position))
                .filter(ConversationQueueItem.conversation_id == conversation_id)
                .scalar()
            )
            item = ConversationQueueItem(
                id=queue_id,
                conversation_id=conversation_id,
                position=(last or 0) + 1,
                question=question,
                image_paths=image_paths,
                attachments=attachments,
            )
            self.db.add(item)
            self.db.flush()
            return item
        except IntegrityError:
            # The caller tells a name taken meanwhile from a conversation
            # deleted meanwhile.
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Could not queue the message", trace=str(e))

    def delete(self, queue_id: str) -> bool:
        """Delete the queued message; whether it existed."""
        try:
            deleted = (
                self.db.query(ConversationQueueItem)
                .filter(ConversationQueueItem.id == queue_id)
                .delete(synchronize_session=False)
            )
            self.db.flush()
            return deleted == 1
        except SQLAlchemyError as e:
            raise DatabaseException("Could not delete the queued message", trace=str(e))

    def take_unchanged(
        self,
        conversation_id: int,
        queue_id: str,
        question: str,
        image_paths: Optional[list],
        attachments: Optional[list],
    ) -> bool:
        """Delete the conversation's queued message ``queue_id`` when it is
        still queued exactly as it was read (``question``, ``image_paths``,
        ``attachments``); whether it was. Its row is locked first
        (``FOR UPDATE``): an edit, a delete or another taker of it is waited
        for, and the message they changed or took is not taken. The wait is
        the transaction's ``lock_timeout``: past it, the lock error
        (``OperationalError``) propagates as it is, for the caller to tell
        a busy row from a failure. Flushed, no commit."""
        try:
            item = (
                self.db.query(ConversationQueueItem)
                .filter(
                    ConversationQueueItem.id == queue_id,
                    ConversationQueueItem.conversation_id == conversation_id,
                )
                .with_for_update()
                .populate_existing()
                .first()
            )
        except OperationalError:
            raise
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve the queued message", trace=str(e))
        if item is None or (item.question, item.image_paths, item.attachments) != (
            question,
            image_paths,
            attachments,
        ):
            return False
        return self.delete(queue_id)

    def consume(self, conversation_id: int, queue_id: str) -> bool:
        """Delete the conversation's queued message ``queue_id`` as it is
        sent; whether it was still queued there. Two consumers of one message
        (a hand-off and a settle) are ordered by the row lock: the second
        finds nothing."""
        try:
            deleted = (
                self.db.query(ConversationQueueItem)
                .filter(
                    ConversationQueueItem.id == queue_id,
                    ConversationQueueItem.conversation_id == conversation_id,
                )
                .delete(synchronize_session=False)
            )
            self.db.flush()
            return deleted == 1
        except SQLAlchemyError as e:
            raise DatabaseException("Could not consume the queued message", trace=str(e))

    def image_paths(self) -> List[str]:
        """The image paths every queued message holds, in every conversation."""
        try:
            rows = (
                self.db.query(ConversationQueueItem.image_paths)
                .filter(ConversationQueueItem.image_paths.isnot(None))
                .all()
            )
            return [path for row in rows for path in (row.image_paths or []) if path]
        except SQLAlchemyError as e:
            raise DatabaseException("Could not retrieve the queued messages", trace=str(e))
