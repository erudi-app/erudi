"""The queued messages of the conversations, mirrored for the renderer.

While an answer is being written, the messages a user sends wait in a queue
the renderer owns, and it mirrors every change here (``conversation_queue``)
so a reload, a closed window or a quit finds them again. Four paths take a
message out of the mirror, each in one transaction with what it writes:

* the hand-off: the query that sends it carries its ``queue_id``, and the
  deletion and the question's row are committed together
  (``ConversationService._persist_user_message``);
* the slip: at a tool boundary of the answer being written, a message sent
  meanwhile becomes a user row of that answer's conversation
  (``src.domains.conversations.mid_turn``, #798);
* the renderer's own delete (the user took the message back into the
  composer, or the turn was abandoned before its question was written);
* the settle (``ConversationQueueService.settle``), which the renderer asks
  for at every boot and window reload -- never the backend at its own start: a
  backend restarted under a living window (the Settings inference-engine
  switch) finds the queue the window still owns, and nothing is put back.

The settle puts every queued message back in its conversation as a plain sent
message, in queue order, and runs nothing (no answer, no title, no
compaction): the conversation is stopped, and the user answers the last
message again or sends a new one. Each message is one user row and one
``HumanMessage`` in the thread, both named by its ``queue_id`` (the row's
``client_turn_id``, the message's id). The row shows what the message carried
(the attachment markers of ``ConversationService._user_display_content``). The
thread holds the typed text; the documents and images are not read, and a
message without text is written there as the names of its attachments
(``ATTACHED_NOT_READ``). An ephemeral conversation's queued messages are
dropped, never put back: the conversation is deleted when the user leaves it.
A conversation whose approval card waits (#902) keeps its queued messages
until the card is answered: they would otherwise land on the paused step.

The queue rows lock first in every writer (the hand-off deletes its row
before it inserts the question; the settle locks the conversation's rows
before it writes anything), so a hand-off and a settle of one message never
wait for each other in a cycle: the second finds the row gone.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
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
from src.domains.permissions.repository import PermissionRepository
from src.domains.conversations.repository import (
    ConversationQueueRepository,
    ConversationRepository,
    MessageRepository,
)
from src.domains.conversations.regenerate import question_record
from src.domains.conversations.schemas import has_queued_content
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import conversation_turns
from src.engines.base_engine import wait_shielded
from src.entities.Conversation import Conversation
from src.entities.ConversationQueueItem import ConversationQueueItem
from src.utils.attachment_utils import attachment_files

# A queue_id already naming a queued message of another conversation, or a
# turn of this one (a message sent or put back): refused with a 409.
QUEUE_ID_IN_USE = "queue_id_in_use"

# The fields an edit may change (``PATCH /conversations/queue/{queue_id}``).
_EDITABLE = ("question", "image_paths", "attachments")

# How long the settle waits for a conversation's turns in flight before it
# writes anyway (``ConversationTurns.exclusive``, one WARNING past it). A
# turn the reload stopped still closes its thread and writes its answer
# (bounded at 10 s, then a database write); the settle must land after both.
# The conversations are waited for together, so the waits never add up.
SETTLE_OPEN_WORK_WAIT_S = 60.0

# What the thread holds for a put-back message without text: the names of
# its attachments, which the model has not read. ASCII, addressed to the
# model.
ATTACHED_NOT_READ = "[Attached files, not read: {names}]"


@dataclass
class SettleOutcome:
    """What a settle did: the messages put back per conversation id (only
    the conversations with some), and the conversations whose settle failed
    (their messages stay queued for the next settle)."""

    dumped: Dict[int, int] = field(default_factory=dict)
    failed: List[int] = field(default_factory=list)


@dataclass
class _Planned:
    """One queued message as the settle writes it: its user row's content
    and its thread text, both None when it is deleted without being put back
    (already a turn of the conversation, or nothing at all to show)."""

    item: ConversationQueueItem
    content: Optional[str]
    thread_text: Optional[str]
    # What the message carried (``regenerate.question_record``), recorded on
    # its user row as a query records it.
    record: Optional[dict] = None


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
                deleted (``ConversationTurns.is_closing``) or deleted before
                the message was written.
            InvalidInputException: no text, and no image or document path.
        """
        if not has_queued_content(question, image_paths, attachments):
            raise InvalidInputException("question")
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
            # The conversation was deleted since it was read, or the same
            # queue_id was posted twice at once and the other one won.
            self.db.rollback()
            if self.db.get(Conversation, conversation_id) is None:
                raise ConversationNotFoundException(conversation_id)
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

        The row is read locked: a hand-off or a settle that takes it
        meanwhile is waited for, and a message they took is a 404 -- an
        edit never writes a row back.

        Raises:
            QueueItemNotFoundException: the message is no longer queued.
            InvalidInputException: the edit leaves it with nothing to send.
        """
        try:
            item = self.queue_repo.get(queue_id, for_update=True)
            if item is None:
                raise QueueItemNotFoundException(queue_id)
            values = {name: getattr(item, name) for name in _EDITABLE}
            values.update({k: v for k, v in changes.items() if k in _EDITABLE})
            if values["question"] is None:
                values["question"] = ""
            if not has_queued_content(
                values["question"], values["image_paths"], values["attachments"]
            ):
                raise InvalidInputException("question")
            for name, value in values.items():
                setattr(item, name, value)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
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
    async def settle(self) -> SettleOutcome:
        """Put every queued message back in its conversation as a plain
        sent message.

        Each conversation is settled on its own: a failure is one ERROR
        naming the conversation, its messages stay queued, and the others
        are settled all the same (``SettleOutcome.failed``). Each is settled
        in an exclusive section of it (``ConversationTurns.exclusive``, like
        a take-back): after the work registered before it -- a turn the
        reload stopped still writes its answer, and the messages land after
        it -- waited for at most ``SETTLE_OPEN_WORK_WAIT_S``, all
        conversations waiting together; before any turn, title or compaction
        registered after it; never while it is being deleted (its queued
        messages go with it). The database work runs
        one conversation at a time (one session), each to its end whatever
        cancellation arrives meanwhile; the cancellation is raised again
        then.
        """
        ids = await run_in_threadpool(self.queue_repo.conversation_ids)
        # A conversation whose approval card waits keeps its queue until the
        # card is answered (#902): a window reload is not a quit, the card
        # has no timeout, and its messages would land on the paused step.
        # Read here for the conversations already waiting, and again inside
        # each section (``_settle_conversation``) for a turn that pauses
        # while the settle waits for it.
        waiting = await run_in_threadpool(
            lambda: PermissionRepository(self.queue_repo.db).conversations_pending(ids)
        )
        if waiting:
            logger.info(
                f"Queue settle: {len(waiting)} conversation(s) keep their queued messages "
                f"while an approval card waits"
            )
            ids = [cid for cid in ids if cid not in waiting]
        if ids and self.checkpointer is None:
            logger.warning(
                f"Queue settle without a checkpointer: {len(ids)} conversation(s) get "
                f"their rows but no thread messages"
            )
        session = asyncio.Lock()
        results = await asyncio.gather(*(self._settle_one(cid, session) for cid in ids))
        outcome = SettleOutcome(
            dumped={cid: count for cid, count in results if count},
            failed=[cid for cid, count in results if count is None],
        )
        logger.info(
            f"Queued messages put back: {sum(outcome.dumped.values())} in "
            f"{len(outcome.dumped)} conversation(s), failed: {len(outcome.failed)}"
        )
        return outcome

    async def _settle_one(
        self, conversation_id: int, session: asyncio.Lock
    ) -> Tuple[int, Optional[int]]:
        """``(conversation_id, messages put back)``, None for a failure.

        Runs in an exclusive section of the conversation (like a take-back:
        it rewrites the conversation's tail): the work registered before it
        is waited for, at most ``SETTLE_OPEN_WORK_WAIT_S`` for a turn, and the
        work registered after it waits for it."""
        async with conversation_turns.exclusive(
            conversation_id,
            open_work_wait=SETTLE_OPEN_WORK_WAIT_S,
            turns_outcome=(
                "the settle of its queued messages goes on (what those turns still "
                "write may land after the messages put back)"
            ),
        ) as section:
            if section is None:
                logger.info(
                    f"Queue settle: conversation {conversation_id} is being deleted; "
                    f"its queued messages go with it"
                )
                return conversation_id, 0
            async with session:
                task = asyncio.ensure_future(self._settle_conversation(conversation_id))
                cancelled = await wait_shielded(task)
        if cancelled:
            raise asyncio.CancelledError()
        failure = task.exception()
        if failure is not None:
            # Handled here: the settle goes on with the other conversations.
            logger.error(
                f"Queue settle of conversation {conversation_id} failed; its queued "
                f"messages stay queued for the next settle",
                exc_info=failure,
            )
            return conversation_id, None
        return conversation_id, task.result()

    async def _settle_conversation(self, conversation_id: int) -> int:
        """Settle one conversation: its queued rows locked, the thread
        written, then the user rows inserted and the queued rows deleted in
        one commit.

        The thread is written first because it is the store that can be
        taken back: when the rows cannot be written, the questions just
        appended are removed from the thread by id (``aremove_questions``)
        and the transaction is rolled back, so both stores are as before and
        the messages stay queued. Should that removal fail too (one ERROR),
        the rows are still queued and the next settle writes the same ids
        again: the thread's questions are replaced in place, never doubled,
        and the rows follow. Writing the rows first would leave, on a thread
        failure, rows that nothing could bring to the thread any more.
        """
        written_ids: List[str] = []
        if await run_in_threadpool(
            lambda: PermissionRepository(self.db).conversations_pending([conversation_id])
        ):
            # Read again inside the section (#902): the turn it waited for
            # may have paused on a card meanwhile; its queue waits for the
            # card, never lands on the paused step.
            logger.info(
                f"Queue settle: conversation {conversation_id} keeps its queued messages: "
                f"its turn paused on an approval card"
            )
            return 0
        try:
            # A truncation an edit left half-done is finished first (B-1):
            # the settle writes rows and thread questions right after a crash
            # -- exactly when such a truncation exists -- and they must land
            # on a repaired conversation. Never ``cache_clean``: the settle
            # goes on past its bounded wait with turns possibly still open.
            await ConversationService(self.db, self.checkpointer)._settle_pending_truncation(
                conversation_id, cache_clean=False
            )
            plan = await run_in_threadpool(self._plan, conversation_id)
            if plan is None:
                await run_in_threadpool(self._drop, conversation_id)
                return 0
            questions = [
                HumanMessage(content=p.thread_text, id=p.item.id)
                for p in plan
                if p.content is not None
            ]
            if questions and self.checkpointer is not None:
                await self._runner().aappend_questions(str(conversation_id), questions)
                written_ids = [q.id for q in questions]
            return await run_in_threadpool(self._write, conversation_id, plan)
        except BaseException:
            if written_ids:
                await self._take_back(conversation_id, written_ids)
            await run_in_threadpool(self.db.rollback)
            raise

    async def _take_back(self, conversation_id: int, ids: List[str]) -> None:
        try:
            await self._runner().aremove_questions(str(conversation_id), ids)
        except Exception:
            # The settle's own failure is what propagates; this record says
            # the thread is ahead of the rows until the next settle.
            logger.error(
                f"Queue settle of conversation {conversation_id}: the questions it "
                f"appended to the thread could not be taken back; the next settle "
                f"writes them again in place",
                exc_info=True,
            )

    def _plan(self, conversation_id: int) -> Optional[List[_Planned]]:
        """The conversation's queued messages, locked until the commit, each
        with what the settle writes for it; None for an ephemeral
        conversation (dropped, never put back)."""
        try:
            conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
        except ConversationNotFoundException:
            # Deleted since the ids were read: its rows went with it.
            return []
        items = self.queue_repo.list_for(conversation_id, for_update=True)
        if conversation.ephemeral:
            return None
        return [self._planned(conversation_id, item) for item in items]

    def _planned(self, conversation_id: int, item: ConversationQueueItem) -> _Planned:
        if self.message_repo.has_client_turn_id(conversation_id, item.id):
            # Already a turn of the conversation: deleted, never written twice.
            return _Planned(item, None, None)
        # As a turn writes them: the image paths as the client sent them, the
        # documents as ``attachment_files`` lists them (``str(Path(...))``,
        # the platform's separators) -- a folder's own path too, below.
        image_paths = [p for p in item.image_paths or [] if p and p.strip()]
        attached = [str(Path(p.strip())) for p in item.attachments or [] if p and p.strip()]
        files = attachment_files(attached)
        content = ConversationService._user_display_content(
            item.question, image_paths, image_paths, files
        )
        if not content.strip():
            # A folder with no document left (or none supported): its own
            # path shows instead, so the row is never empty. Its record
            # holds no document, as a send of that folder records none.
            content = ConversationService._user_display_content(
                item.question, image_paths, image_paths, attached
            )
        if not content.strip():
            # No text and no path at all: nothing to put back.
            logger.warning(
                f"Queue settle: an empty queued message of conversation {conversation_id} "
                f"was dropped"
            )
            return _Planned(item, None, None)
        thread_text = item.question
        if not thread_text.strip():
            names = [Path(p).name or p for p in [*(files or attached), *image_paths]]
            thread_text = ATTACHED_NOT_READ.format(names=", ".join(names))
        record = question_record(item.question, len(image_paths), image_paths, files)
        return _Planned(item, content, thread_text, record)

    def _drop(self, conversation_id: int) -> None:
        items = self.queue_repo.list_for(conversation_id)
        for item in items:
            self.queue_repo.delete(item.id)
        self.db.commit()
        logger.info(
            f"Queue settle: {len(items)} queued message(s) of ephemeral conversation "
            f"{conversation_id} dropped"
        )

    def _write(self, conversation_id: int, plan: List[_Planned]) -> int:
        written = 0
        for planned in plan:
            if planned.content is not None:
                self.message_repo.create_message(
                    conversation_id=conversation_id,
                    sender="user",
                    content=planned.content,
                    client_turn_id=planned.item.id,
                    attachments=planned.record,
                )
                written += 1
            self.queue_repo.delete(planned.item.id)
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
