"""The messages slipped into an answer at its tool boundaries: the queue's side (#798).

While a conversation's answer is written, the messages the user sends wait in
its queue (``src.domains.conversations.queue``). At each tool boundary of the
answer the runner asks this source for the messages that may slip in
(``ConversationMidTurn.read``) and takes the ones that fit
(``ConversationMidTurn.take``): each leaves the queue and becomes a user row
of the conversation, in one transaction, then a ``HumanMessage`` of its own in
the thread (``src.agents.mid_turn``).

Which messages: only those sent while THIS answer is written, in the order
they were sent. The transaction that commits the turn's question (a send, an
edit, a regenerate) notes the messages already queued then
(``queued_before``): they were sent before the turn -- behind another
conversation's answer, or while the question still read its documents -- and
stay turns of their own, served in order. ``read`` returns the head of the
queue up to the first of them: an earlier message is never overtaken.

What a slipped message is: an ordinary user row, exactly what a send of it
would have written -- its content (the text and one marker per attachment),
its record (``regenerate.question_record``) and, for what the model will not
get from it (an image a model without vision does not see, a document that
could not be read or was shortened), its notices in the row's trace as
``{"t": "notice", "kind", "params"}`` (``src.agents.answer_notices``), so a
reload shows them under its bubble. Its ``client_turn_id`` is its
``queue_id``, the id of its ``HumanMessage``. Nothing else marks it.

The transaction runs on the drain's own engine (``core.drain_engine``: one
connection, a 2-second wait for it, ``SET LOCAL lock_timeout`` as long). Each
queue row is locked in turn (``FOR UPDATE``), compared with what was read and
deleted, in queue order; the first one edited or removed since (a ``PATCH``
or a ``DELETE`` that took its lock first) stops the take there, and it and
every one after it stay queued. The renderer's ``DELETE`` and the take
serialize on that lock, so ``{"deleted": bool}`` always says which one won.
A busy connection or a row lock held past the wait takes nothing: the next
boundary tries again, and at worst the message is its own turn after this
answer. Nothing is said to the user either way. No boundary reads anything
once the backend is stopping (``TurnStop.requested``); a take already started
runs to its end.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import psycopg
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from src.agents.answer_notices import (
    NOTICE_EVENT,
    attachment_notice_answers,
    images_ignored_answer,
    notice_trace_event,
)
from src.agents.mid_turn import SlippedCandidate, SlippedMessage
from src.core.logging import logger
from src.database import core
from src.domains.conversations.attachments import AttachmentKeeper
from src.domains.conversations.regenerate import question_record
from src.domains.conversations.repository import (
    ConversationQueueRepository,
    ConversationRepository,
    MessageRepository,
)
from src.domains.conversations.turns import TurnStop
from src.launcher.postgres_settings import DRAIN_POOL_TIMEOUT_SECONDS
from src.utils.attachment_utils import resolve_attachments

# How long the take waits for a queue row another writer holds.
LOCK_TIMEOUT = f"{DRAIN_POOL_TIMEOUT_SECONDS}s"


@dataclass(frozen=True)
class _Queued:
    """A queued message as read, outside any session."""

    queue_id: str
    question: str
    image_paths: Optional[list]
    attachments: Optional[list]


@dataclass(frozen=True)
class _Facts:
    """What the take needs of a candidate: the queue row as it was read (a
    different one is not taken) and the user row it becomes."""

    queued: _Queued
    content: str
    record: dict
    notices: List[dict]


def _busy(exc: Optional[BaseException]) -> bool:
    """The connection was busy past its wait, or a queue row's lock was: the
    exception or one it was raised from (a repository wraps what it meets)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, PoolTimeoutError):
            return True
        if isinstance(exc, OperationalError) and isinstance(
            getattr(exc, "orig", None), psycopg.errors.LockNotAvailable
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


class ConversationMidTurn:
    """The ``MidTurnSource`` of one conversation turn
    (``src.agents.mid_turn``): ``read`` and ``take``, described above.

    ``queued_before``: the queue ids present when the turn's question was
    committed. ``supports_vision``: the turn's model sees images
    (``True`` only when positively detected). ``sessions``: the drain
    engine's session factory (``core.drain_session_factory``). ``keeper``:
    copies what the messages carry into the conversation's folder;
    ``with_shell``: the turn's model has the shell that reads it."""

    def __init__(
        self,
        conversation_id: int,
        queued_before: frozenset,
        stop: TurnStop,
        supports_vision: Optional[bool],
        sessions: Callable,
        *,
        keeper: AttachmentKeeper,
        with_shell: bool = False,
    ):
        self.keeper = keeper
        self.with_shell = with_shell
        self.conversation_id = conversation_id
        self.queued_before = frozenset(queued_before)
        self.stop = stop
        self.supports_vision = supports_vision
        self.sessions = sessions
        # The queued messages that could not be prepared, said once each per
        # turn: every boundary tries them again.
        self._unprepared: set = set()

    @classmethod
    def for_turn(
        cls,
        conversation_id: int,
        queued_before: frozenset,
        stop: TurnStop,
        supports_vision: Optional[bool],
        *,
        keeper: AttachmentKeeper,
        with_shell: bool,
    ) -> Optional["ConversationMidTurn"]:
        """The source of a conversation turn, or None before the database is
        bound (nothing slips in then)."""
        sessions = core.drain_session_factory()
        if sessions is None:
            return None
        return cls(
            conversation_id,
            queued_before,
            stop,
            supports_vision,
            sessions,
            keeper=keeper,
            with_shell=with_shell,
        )

    # ===================== read =====================
    async def read(self) -> List[SlippedCandidate]:
        """The head of the queue sent while this answer is written, each as
        the model reads it (its documents read and its images loaded here,
        outside any lock); ``[]`` once the backend is stopping, and when the
        database is busy (one INFO line) or failed (one WARNING). A message
        that cannot be prepared ends the head there: one WARNING the first
        time in this turn, each later boundary trying it again in silence
        (DEBUG)."""
        if self.stop.requested:
            return []
        try:
            queued = await run_in_threadpool(self._eligible)
        except Exception as exc:
            self._skipped("read", exc)
            return []
        candidates: List[SlippedCandidate] = []
        for item in queued:
            try:
                candidate = await self._candidate(item)
            except Exception as exc:
                # Never the turn's failure: this message, and every one after
                # it, waits for the next boundary or its own turn.
                self._unprepared_once(item.queue_id, exc)
                break
            if candidate is None:
                break
            candidates.append(candidate)
        return candidates

    def _eligible(self) -> List[_Queued]:
        with self.sessions() as db:
            items = ConversationQueueRepository(db).list_for(self.conversation_id)
            eligible = []
            for item in items:
                if item.id in self.queued_before:
                    # Sent before this turn: its own turn comes first, and
                    # nothing after it overtakes it.
                    break
                eligible.append(
                    _Queued(
                        queue_id=item.id,
                        question=item.question or "",
                        image_paths=item.image_paths,
                        attachments=item.attachments,
                    )
                )
            return eligible

    async def _candidate(self, item: _Queued) -> Optional[SlippedCandidate]:
        """``item`` as it slips in, as a send of it would be read: its
        documents' blocks before its words, its images as the copies the
        model reads (``services._model_message``), its row's content and record,
        and its notices. None for a message with nothing to show (it stays
        queued, with every one after it)."""
        # Imported here: the service imports this module.
        from src.domains.conversations.services import ConversationService, _read_stored_images

        image_paths = [p for p in item.image_paths or [] if p and p.strip()]
        attached = [str(Path(p.strip())) for p in item.attachments or [] if p and p.strip()]
        attachments, image_paths = await run_in_threadpool(self._kept, attached, image_paths)
        images, image_issues = await run_in_threadpool(
            _read_stored_images, image_paths, "Slipped message"
        )
        if image_issues:
            attachments = dataclasses.replace(
                attachments, issues=[*image_issues, *attachments.issues]
            )
        content = ConversationService._user_display_content(
            item.question, image_paths, image_paths, attachments.paths
        )
        if not content.strip():
            # A folder with no document left: its own path shows instead,
            # as the settle shows it.
            content = ConversationService._user_display_content(
                item.question, image_paths, image_paths, attached
            )
        if not content.strip():
            logger.warning(
                f"A queued message of conversation {self.conversation_id} has nothing to "
                f"show; it stays queued"
            )
            return None
        answers = attachment_notice_answers(attachments)
        if image_paths and self.supports_vision is not True:
            answers.insert(0, images_ignored_answer())
        model_content = await run_in_threadpool(
            self._model_message, item.question, attachments, images
        )
        facts = _Facts(
            queued=item,
            content=content,
            record=question_record(item.question, len(image_paths), image_paths, attachments.paths),
            notices=[answer[NOTICE_EVENT] for answer in answers],
        )
        return SlippedCandidate(queue_id=item.queue_id, content=model_content, facts=facts)

    def _model_message(self, question: str, attachments, images):
        # Imported here: the service imports this module.
        from src.domains.conversations.services import _model_message

        with self.sessions() as db:
            return _model_message(db, question, attachments, images, self.with_shell)

    def _kept(self, attached: list, image_paths: list) -> tuple:
        """The documents, read from their copies, and the images' copies."""
        said = len(self.keeper.not_kept)
        attachments = resolve_attachments(
            attached, keep=self.keeper.files, readable_in=self.keeper.folder
        )
        image_paths = self.keeper.stored_images(image_paths)
        return (
            dataclasses.replace(attachments, not_kept=self.keeper.not_kept[said:]),
            image_paths,
        )

    # ===================== take =====================
    async def take(self, candidates: List[SlippedCandidate]) -> List[SlippedMessage]:
        """Take ``candidates`` out of the queue into the conversation, in one
        transaction, as described above; ``[]`` when the database is busy
        (one INFO line) or failed (one WARNING): they stay queued."""
        if not candidates:
            return []
        try:
            return await run_in_threadpool(self._take, candidates)
        except Exception as exc:
            self._skipped("take", exc)
            return []

    def _take(self, candidates: List[SlippedCandidate]) -> List[SlippedMessage]:
        with self.sessions() as db:
            try:
                db.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
                queue = ConversationQueueRepository(db)
                rows = MessageRepository(db)
                taken: List[SlippedMessage] = []
                for candidate in candidates:
                    facts: _Facts = candidate.facts
                    read = facts.queued
                    if not queue.take_unchanged(
                        self.conversation_id,
                        read.queue_id,
                        read.question,
                        read.image_paths,
                        read.attachments,
                    ):
                        break
                    row = rows.create_message(
                        conversation_id=self.conversation_id,
                        sender="user",
                        content=facts.content,
                        client_turn_id=read.queue_id,
                        attachments=facts.record,
                        trace=[notice_trace_event(n) for n in facts.notices] or None,
                    )
                    taken.append(
                        SlippedMessage(
                            queue_id=read.queue_id,
                            user_message_id=row.id,
                            content=facts.content,
                            notices=list(facts.notices),
                        )
                    )
                if taken:
                    ConversationRepository(db).update_last_message_time(self.conversation_id)
                db.commit()
            except BaseException:
                db.rollback()
                raise
            if taken:
                self._drop_pasted(db)
        if taken:
            logger.info(
                f"Queued message(s) slipped into the answer: conversation={self.conversation_id}, "
                f"count={len(taken)} of {len(candidates)}"
            )
        return taken

    def _drop_pasted(self, db) -> None:
        # Imported here: the service imports this module.
        from src.domains.conversations.services import ConversationService

        try:
            ConversationService(db, None).drop_pasted(self.conversation_id, self.keeper)
        except Exception:
            # The messages are in the conversation: a leftover file only.
            logger.warning(
                f"The pasted images of conversation {self.conversation_id} were not removed",
                exc_info=True,
            )

    def _unprepared_once(self, queue_id: str, exc: BaseException) -> None:
        if queue_id in self._unprepared:
            logger.debug(
                f"A queued message of conversation {self.conversation_id} still cannot be "
                f"prepared: {type(exc).__name__}"
            )
            return
        self._unprepared.add(queue_id)
        logger.warning(
            f"A queued message of conversation {self.conversation_id} could not be prepared to "
            f"slip into the answer; it stays queued",
            exc_info=exc,
        )

    def _skipped(self, step: str, exc: BaseException) -> None:
        """The record of a boundary that took nothing: the messages stay
        queued for the next boundary, or their own turn."""
        if _busy(exc):
            logger.info(
                f"Mid-turn {step} of conversation {self.conversation_id} skipped: the database "
                f"was busy ({type(exc).__name__}); the next tool boundary tries again"
            )
            return
        logger.warning(
            f"Mid-turn {step} of conversation {self.conversation_id} failed; its queued "
            f"messages stay queued",
            exc_info=exc,
        )
