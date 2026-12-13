"""Regenerate the answer: which question is answered again, and what it carried.

A regenerate names the question it answers again (its user row). Before the
conversation is rewritten, two things are decided here, from the stored rows
and from the checkpointer thread -- never by position alone:

* **where the question is in the thread** (``locate``): by its turn name
  when its row has one (``client_turn_id``, the id of its ``HumanMessage``),
  else by aligning the thread's questions with the conversation's user rows,
  by their text. A question that never reached the thread (its turn was
  stopped before the agent started) is not there, and the thread's last
  question then belongs to the exchange before -- it must never be removed.
  Anything that cannot be told apart is refused, never guessed;
* **what the question carried** (``rebuild``): its words, and the images and
  documents its send attached -- never a marker-like text the user typed.

A user row records what its question carried in ``messages.attachments``
(``question_record``: the words as typed, the images' paths, the documents'
paths), written by the query and by the queue settle: the question is sent
again from that record. A row stored before the record existed has only its
content -- the words, then one marker per attachment, which a typed text can
imitate: its trailing markers are read as attachments only when the thread's
copy of the question shows they were sent (``StoredQuestion.loose``,
``sent_as``), and otherwise only its words are sent.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Optional, Sequence

from src.agents.runner import NOT_LAST_TURN, ThreadQuestion
from src.core.exceptions import StateConflictException
from src.core.logging import logger
from src.utils.attachment_utils import is_sent_question
from src.utils.pasted_images import decode_marker_path

# Why a regenerate is refused (``refused`` on the stream's ``error`` event, or
# ``detail.reason`` of the endpoint's 409); nothing is written either way.
# The named question is gone (taken back) or is no user row of the
# conversation.
NOTHING_TO_REGENERATE = "nothing_to_regenerate"
# A question came after the named one, in the table or in the thread.
# (``NOT_LAST_TURN``, shared with the take-back.)
# An earlier turn of the conversation is still open past the bounded waits:
# its rows could land after the rewrite.
TURN_IN_PROGRESS = "turn_in_progress"
# The thread cannot be aligned with the rows for a question without a turn
# name: removing anything could remove the wrong exchange.
HISTORY_UNCLEAR = "history_unclear"

# The red line of each refusal (English: the interface translates the reason).
REFUSAL_MESSAGES = {
    NOTHING_TO_REGENERATE: "There is no answer to regenerate here; nothing was changed.",
    NOT_LAST_TURN: (
        "This is no longer the last message of the conversation; its answer was not "
        "regenerated and nothing was changed."
    ),
    TURN_IN_PROGRESS: (
        "An answer is still being written in this conversation; nothing was changed."
    ),
    HISTORY_UNCLEAR: (
        "This older message cannot be matched with the conversation's history, so its "
        "answer cannot be regenerated; nothing was changed."
    ),
}


# The ``nothing_to_regenerate`` line of a regenerate refused right after a
# repair deleted the stale rows a half-done truncation left: "nothing was
# changed" would be false there.
NOTHING_TO_REGENERATE_AFTER_REPAIR_MESSAGE = (
    "This answer is no longer there: an interrupted edit was finished first; "
    "nothing else was changed."
)


def regenerate_conflict(reason: str, message: Optional[str] = None) -> StateConflictException:
    """The refusal of a regenerate: a 409 carrying ``reason``, with
    ``message`` in place of the reason's usual line when given."""
    return StateConflictException(
        message or REFUSAL_MESSAGES[reason], status_code=409, detail={"reason": reason}
    )


_MARKER_TEXT = r"\[image_path:[^\]]*\]|\[image\]|\[file_path:[^\]]*\]"
_MARKER = re.compile(r"\[image_path:([^\]]*)\]|\[image\]|\[file_path:([^\]]*)\]")
# A row's trailing run of markers, whatever separates them.
_TRAILING_MARKERS = re.compile(rf"(?:\s*(?:{_MARKER_TEXT}))+\s*$")


def question_record(
    question: str,
    image_count: int,
    image_paths: Optional[Sequence[str]],
    attachment_paths: Sequence[str],
) -> dict:
    """What a question carried, as ``messages.attachments`` keeps it: its
    words as typed, one image path per image (``""`` for an image sent
    without a file, as ``_user_display_content`` writes ``[image]``), and its
    documents' paths -- the files a folder was expanded into, as the markers
    show them."""
    paths = list(image_paths or [])
    return {
        "question": question,
        "image_paths": [paths[i] if i < len(paths) else "" for i in range(image_count)],
        "attachments": list(attachment_paths),
    }


@dataclasses.dataclass(frozen=True)
class StoredQuestion:
    """A question to send again: its words, the paths of its images (``""``
    when no file was kept) and of its documents."""

    question: str
    image_paths: tuple[str, ...] = ()
    attachment_paths: tuple[str, ...] = ()

    @classmethod
    def recorded(cls, record: dict) -> "StoredQuestion":
        """The question its row's record (``question_record``) holds."""
        return cls(
            question=record.get("question") or "",
            image_paths=tuple(record.get("image_paths") or ()),
            attachment_paths=tuple(record.get("attachments") or ()),
        )

    @classmethod
    def bare(cls, content: str) -> "StoredQuestion":
        """The whole content as words, no attachment."""
        return cls(question=content)

    @classmethod
    def loose(cls, content: str) -> "StoredQuestion":
        """A row stored without a record: its trailing run of markers read
        as attachments -- which a typed text may also be (``rebuild`` checks
        it against the thread)."""
        trailing = _TRAILING_MARKERS.search(content)
        if trailing is None:
            return cls.bare(content)
        images: list[str] = []
        files: list[str] = []
        for marker in _MARKER.finditer(trailing.group(0)):
            if marker.group(2) is not None:
                files.append(decode_marker_path(marker.group(2)))
            else:
                images.append(decode_marker_path(marker.group(1) or ""))
        return cls(
            question=content[: trailing.start()].rstrip(),
            image_paths=tuple(images),
            attachment_paths=tuple(files),
        )

    @property
    def attachments(self) -> int:
        return len(self.image_paths) + len(self.attachment_paths)


@dataclasses.dataclass(frozen=True)
class UserRow:
    """A user row as the regenerate reads it: its content, its turn name,
    and the question its record holds (None for a row stored without one)."""

    content: str
    client_turn_id: Optional[str] = None
    recorded: Optional[StoredQuestion] = None

    @classmethod
    def of(cls, row) -> "UserRow":
        record = row.attachments
        return cls(
            content=row.content,
            client_turn_id=row.client_turn_id,
            recorded=StoredQuestion.recorded(record) if record is not None else None,
        )


def sent_as(question: ThreadQuestion, stored: StoredQuestion) -> bool:
    """Whether the thread's ``question`` is what a send of ``stored`` gave
    the model: its words after its documents' block, and as many images."""
    return question.image_count == len(stored.image_paths) and is_sent_question(
        question.text, stored.question, stored.attachment_paths
    )


def matches(question: ThreadQuestion, row: UserRow) -> bool:
    """Whether the thread's ``question`` is the row's: by the turn name when
    the row has one, else by its text -- its record's, or, without one, its
    content with its trailing markers read as attachments or as words."""
    if row.client_turn_id is not None:
        return question.id == row.client_turn_id
    if row.recorded is not None:
        return sent_as(question, row.recorded)
    return sent_as(question, StoredQuestion.loose(row.content)) or sent_as(
        question, StoredQuestion.bare(row.content)
    )


def _aligned(thread: Sequence[ThreadQuestion], rows: Sequence[UserRow]) -> bool:
    """Whether the thread's questions are the last of ``rows``, one for one
    from the end (a compaction summarizes the earlier ones away)."""
    return len(thread) <= len(rows) and all(
        matches(question, row) for question, row in zip(reversed(thread), reversed(rows))
    )


def locate(thread: Sequence[ThreadQuestion], rows: Sequence[UserRow]) -> Optional[ThreadQuestion]:
    """The thread's copy of the question to regenerate -- the last of the
    conversation's user rows ``rows`` -- or None when it never reached the
    thread; raises ``regenerate_conflict`` when that cannot be told.

    * A row with a turn name: the question of that id, which must be the
      thread's last (``not_last_turn`` otherwise). Absent, the thread's last
      question must be one of the earlier rows' (``not_last_turn``
      otherwise: the thread holds a later question the table does not).
    * A row without one: the thread's questions are aligned with the rows,
      by their text, once with the question in the thread and once without.
      Exactly one of the two must hold (``history_unclear`` otherwise: the
      same words asked twice, a question missing in the middle).
    """
    target, earlier = rows[-1], rows[:-1]
    if target.client_turn_id is not None:
        for index, question in enumerate(thread):
            if question.id == target.client_turn_id:
                if index != len(thread) - 1:
                    raise regenerate_conflict(NOT_LAST_TURN)
                return question
        if thread and not any(matches(thread[-1], row) for row in earlier):
            raise regenerate_conflict(NOT_LAST_TURN)
        return None
    reached = bool(thread) and _aligned(thread, rows)
    missing = _aligned(thread, earlier)
    if reached == missing:
        raise regenerate_conflict(HISTORY_UNCLEAR)
    return thread[-1] if reached else None


def rebuild(row: UserRow, reached: Optional[ThreadQuestion]) -> StoredQuestion:
    """The question to send again (``locate`` gave ``reached``, its thread
    copy): only the attachments its send carried are read again.

    * A row with a record: the question it holds.
    * A row without one: the reading its thread copy confirms (its trailing
      markers as attachments, or as typed words); when the question never
      reached the thread, nothing confirms the markers: its words only,
      nothing read from disk.
    """
    if row.recorded is not None:
        return row.recorded
    loose = StoredQuestion.loose(row.content)
    if reached is not None:
        if sent_as(reached, loose):
            return loose
        return StoredQuestion.bare(row.content)
    if loose.attachments:
        logger.info(
            f"Regenerated question: {loose.attachments} attachment(s) of an older message "
            f"not read again (nothing shows it sent them)"
        )
    return StoredQuestion(question=loose.question)
