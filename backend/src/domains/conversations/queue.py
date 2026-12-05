"""The queued messages of the conversations, mirrored for the renderer.

While an answer is being written, the messages a user sends wait in a queue
the renderer owns, and it mirrors every change here (``conversation_queue``)
so a reload, a closed window or a quit finds them again. Three paths take a
message out of the mirror, each in one transaction with what it writes:

* the hand-off: the query that sends it carries its ``queue_id``, and the
  question's row and the deletion are committed together
  (``ConversationService._persist_user_message``);
* the renderer's own delete (the user took the message back into the
  composer, or the turn was abandoned before its question was written);
* the settle (``ConversationQueueService.settle``), which the renderer asks
  for at every boot and window reload -- never the backend at its own start: a
  backend restarted under a living window (the Settings inference-engine
  switch) finds the queue the window still owns, and nothing is put back.

The settle puts every queued message back in its conversation as a plain sent
message, in queue order, and runs nothing (no answer, no title, no
compaction): the conversation is stopped, and the user answers the last
message again or sends a new one. Its user row shows what the message carried
(the attachment markers of ``ConversationService._user_display_content``) and
keeps the ``queue_id`` as its ``client_turn_id``; the thread gains the typed
text as a ``HumanMessage`` with that id -- the documents are not read, their
content enters the model only when the last message is answered again. An
ephemeral conversation's queued messages are dropped, never put back: the
conversation is deleted when the user leaves it.
"""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional, Tuple

from fastapi.concurrency import run_in_threadpool
from langchain_core.messages import HumanMessage
from sqlalchemy.exc import IntegrityError

from src.agents.runner import AgentRunner

from src.core.exceptions import (
    ConversationNotFoundException,
    InvalidInputException,
    QueueItemNotFoundException,
    StateConflictException,
)
from src.core.logging import logger
from src.domains.conversations.repository import (
    ConversationQueueRepository,
    ConversationRepository,
    MessageRepository,
)
from src.domains.conversations.schemas import has_queued_content
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import conversation_turns
from src.engines.base_engine import wait_shielded
from src.entities.ConversationQueueItem import ConversationQueueItem
from src.utils.attachment_utils import attachment_files

# A queue_id already naming a queued message of another conversation, or a
# turn of this one (a message sent or put back): refused with a 409.
QUEUE_ID_IN_USE = "queue_id_in_use"

# The fields an edit may change (``PATCH /conversations/queue/{queue_id}``).
_EDITABLE = ("question", "image_paths", "attachments")


class ConversationQueueService:
    """The queue mirror's operations: queue, edit, delete, list, settle."""

    def __init__(self, db, checkpointer=None):
        self.db = db
        self.checkpointer = checkpointer
        self.queue_repo = ConversationQueueRepository(db)
        self.conversation_repo = ConversationRepository(db)
        self.message_repo = MessageRepository(db)

    # ===================== CRUD (blocking: run in the threadpool) =====================
    def add(
        self,
        conversation_id: int,
        queue_id: str,
        question: str = "",
        image_paths: Optional[list] = None,
        attachments: Optional[list] = None,
    ) -> Tuple[ConversationQueueItem, bool]:
        """Queue a message at the end of the conversation's queue; returns
        the queued message and whether this call created it.

        Idempotent: a ``queue_id`` already queued in this conversation
        returns that message unchanged. One already queued in another
        conversation, or naming a turn of this one (the message was sent or
        put back), is a 409 (``reason: queue_id_in_use``): a late repeat must
        not queue a sent message a second time.

        Raises:
            ConversationNotFoundException: unknown conversation, or one being
                deleted (``ConversationTurns.is_closing``).
        """
        if conversation_turns.is_closing(conversation_id):
            raise ConversationNotFoundException(conversation_id)
        self.conversation_repo.get_conversation_by_id(conversation_id)
        existing = self._existing(conversation_id, queue_id)
        if existing is not None:
            return existing, False
        try:
            item = self.queue_repo.add(
                conversation_id, queue_id, question, image_paths, attachments
            )
            self.db.commit()
        except IntegrityError:
            # The same queue_id posted twice at once: the other one won.
            self.db.rollback()
            existing = self._existing(conversation_id, queue_id)
            if existing is None:
                raise
            return existing, False
        logger.info(
            f"Message queued: conversation={conversation_id}, position={item.position}, "
            f"chars={len(question)}, images={len(image_paths or [])}, "
            f"attachments={len(attachments or [])}"
        )
        return item, True

    def _existing(self, conversation_id: int, queue_id: str) -> Optional[ConversationQueueItem]:
        """The message ``queue_id`` already queued in this conversation, or
        None; a 409 when the name is taken elsewhere."""
        item = self.queue_repo.get(queue_id)
        if item is not None and item.conversation_id == conversation_id:
            return item
        if item is not None or self.message_repo.has_client_turn_id(conversation_id, queue_id):
            raise StateConflictException(
                "This queued message name is already used.",
                status_code=409,
                detail={"reason": QUEUE_ID_IN_USE},
            )
        return None

    def update(self, queue_id: str, changes: dict) -> ConversationQueueItem:
        """Replace the fields of ``changes`` (a subset of question,
        image_paths, attachments) on the queued message.

        Raises:
            QueueItemNotFoundException: the message is no longer queued.
            InvalidInputException: the edit leaves it with nothing to send.
        """
        item = self.queue_repo.get(queue_id)
        if item is None:
            raise QueueItemNotFoundException(queue_id)
        values = {field: getattr(item, field) for field in _EDITABLE}
        values.update({k: v for k, v in changes.items() if k in _EDITABLE})
        if values["question"] is None:
            values["question"] = ""
        if not has_queued_content(values["question"], values["image_paths"], values["attachments"]):
            raise InvalidInputException("question")
        for field, value in values.items():
            setattr(item, field, value)
        self.db.commit()
        logger.info(f"Queued message edited: conversation={item.conversation_id}")
        return item

    def remove(self, queue_id: str) -> bool:
        """Delete the queued message; whether it was still queued
        (idempotent)."""
        deleted = self.queue_repo.delete(queue_id)
        self.db.commit()
        return deleted

    def list(self, conversation_id: int) -> List[ConversationQueueItem]:
        """The conversation's queued messages, in queue order.

        Raises:
            ConversationNotFoundException: unknown conversation, or one being
                deleted.
        """
        if conversation_turns.is_closing(conversation_id):
            raise ConversationNotFoundException(conversation_id)
        self.conversation_repo.get_conversation_by_id(conversation_id)
        return self.queue_repo.list_for(conversation_id)

    # ===================== Settle =====================
    async def settle(self) -> Dict[int, int]:
        """Put every queued message back in its conversation as a plain
        sent message; returns how many per conversation id (conversations
        with none put back are left out).

        Each conversation is settled as registered work on it
        (``src.domains.conversations.turns``): after the work registered
        before it (a turn stopped by the reload still writes its answer, and
        the messages land after it), before any turn sent after it, and never
        while it is being deleted (its queued messages go with it). Each is
        settled to its end whatever cancellation arrives meanwhile, then the
        cancellation is raised again.
        """
        dumped: Dict[int, int] = {}
        for conversation_id in await run_in_threadpool(self.queue_repo.conversation_ids):
            # Registered as a turn: like a turn, a settle writes user rows.
            work = conversation_turns.begin(conversation_id)
            if work is None:
                logger.info(
                    f"Queue settle: conversation {conversation_id} is being deleted; "
                    f"its queued messages go with it"
                )
                continue
            try:
                await conversation_turns.wait_for_open(conversation_id, exclude=work)
                task = asyncio.ensure_future(self._settle_conversation(conversation_id))
                cancelled = await wait_shielded(task)
                count = task.result()
            finally:
                conversation_turns.end(conversation_id, work)
            if cancelled:
                raise asyncio.CancelledError()
            if count:
                dumped[conversation_id] = count
        logger.info(
            f"Queued messages put back: {sum(dumped.values())} in {len(dumped)} conversation(s)"
        )
        return dumped

    async def _settle_conversation(self, conversation_id: int) -> int:
        """Settle one conversation in one database transaction: its queued
        rows locked, the thread written, then the user rows inserted and the
        queued rows deleted in one commit. Any failure rolls the transaction
        back (the rows stay queued for the next settle; a thread already
        written is rewritten in place then, the questions keeping their
        ids)."""
        try:
            plan = await run_in_threadpool(self._plan, conversation_id)
            if plan is None:
                await run_in_threadpool(self._drop, conversation_id)
                return 0
            # The typed text only: the documents are not read, and a message
            # without text adds nothing the model could read.
            questions = [
                HumanMessage(content=item.question, id=item.id)
                for item, content in plan
                if content is not None and item.question.strip()
            ]
            if questions and self.checkpointer is not None:
                await self._runner().aappend_questions(str(conversation_id), questions)
            return await run_in_threadpool(self._write, conversation_id, plan)
        except BaseException:
            await run_in_threadpool(self.db.rollback)
            raise

    def _plan(self, conversation_id: int):
        """The conversation's queued messages, locked until the commit, each
        with the content of its user row; None for an ephemeral
        conversation (dropped, never put back)."""
        try:
            conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
        except ConversationNotFoundException:
            # Deleted since the ids were read: its rows went with it.
            return []
        items = self.queue_repo.list_for(conversation_id, for_update=True)
        if conversation.ephemeral:
            return None
        plan = []
        for item in items:
            already_sent = self.message_repo.has_client_turn_id(conversation_id, item.id)
            if already_sent or not has_queued_content(
                item.question, item.image_paths, item.attachments
            ):
                # Already a turn of the conversation, or nothing to show:
                # deleted with the others, never written twice.
                plan.append((item, None))
                continue
            image_paths = list(item.image_paths or [])
            content = ConversationService._user_display_content(
                item.question,
                image_paths,
                image_paths,
                attachment_files(item.attachments),
            )
            plan.append((item, content))
        return plan

    def _drop(self, conversation_id: int) -> None:
        items = self.queue_repo.list_for(conversation_id)
        for item in items:
            self.queue_repo.delete(item.id)
        self.db.commit()
        logger.info(
            f"Queue settle: {len(items)} queued message(s) of ephemeral conversation "
            f"{conversation_id} dropped"
        )

    def _write(self, conversation_id: int, plan) -> int:
        written = 0
        for item, content in plan:
            if content is not None:
                self.message_repo.create_message(
                    conversation_id=conversation_id,
                    sender="user",
                    content=content,
                    client_turn_id=item.id,
                )
                written += 1
            self.queue_repo.delete(item.id)
        if written:
            self.conversation_repo.update_last_message_time(conversation_id)
        self.db.commit()
        if written:
            logger.info(
                f"Queue settle: {written} queued message(s) put back in conversation "
                f"{conversation_id}"
            )
        return written

    def _runner(self) -> AgentRunner:
        return AgentRunner(self.checkpointer)
