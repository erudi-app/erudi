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
  documents a send attached -- never a marker-like text the user typed.

The stored row is the question's words followed by one marker per
attachment (``ConversationService._user_display_content``): images first
(``[image_path:<path>]``, or ``[image]`` when no file was kept), then
documents (``[file_path:<path>]``), one space apart. A marker-like text in the
words themselves is written with a WORD JOINER after its ``[``
(``neutralize_markers``): it reads the same, and no reader takes it for a
marker. So in a row written with a turn name, every marker is an attachment
(``StoredQuestion.exact``). A row written before turn names existed may hold
typed markers: its attachments are read only when the thread's copy of the
question shows they were sent (``StoredQuestion.loose``, ``sent_as``).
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


def regenerate_conflict(reason: str) -> StateConflictException:
    """The refusal of a regenerate: a 409 carrying ``reason``."""
    return StateConflictException(
        REFUSAL_MESSAGES[reason], status_code=409, detail={"reason": reason}
    )


_MARKER_TEXT = r"\[image_path:[^\]]*\]|\[image\]|\[file_path:[^\]]*\]"
_MARKER = re.compile(r"\[image_path:([^\]]*)\]|\[image\]|\[file_path:([^\]]*)\]")
_BLOCK = re.compile(rf"(?:{_MARKER_TEXT})(?: (?:{_MARKER_TEXT}))*")
# A legacy row's trailing run of markers, whatever separates them.
_TRAILING_MARKERS = re.compile(rf"(?:\s*(?:{_MARKER_TEXT}))+\s*$")
# What starts a marker, and the same text as written in the words.
_MARKER_START = re.compile(r"\[(?=image_path:|file_path:|image\])")
_WORD_JOINER = "⁠"
_NEUTRALIZED_START = re.compile(rf"\[{_WORD_JOINER}(?=image_path:|file_path:|image\])")


def neutralize_markers(words: str) -> str:
    """The words of a question as stored: a WORD JOINER (U+2060, invisible)
    after the ``[`` of any marker-like text, so it is shown as typed and
    never read as an attachment."""
    return _MARKER_START.sub(f"[{_WORD_JOINER}", words)


def restore_markers(words: str) -> str:
    """The words as typed (the inverse of ``neutralize_markers``)."""
    return _NEUTRALIZED_START.sub("[", words)


@dataclasses.dataclass(frozen=True)
class StoredQuestion:
    """A user row read back as a question: its words, the paths of its
    images (``""`` for a bare ``[image]``: no file was kept) and of its
    documents."""

    question: str
    image_paths: tuple[str, ...] = ()
    attachment_paths: tuple[str, ...] = ()

    @classmethod
    def bare(cls, content: str) -> "StoredQuestion":
        """The whole content as words, no attachment."""
        return cls(question=restore_markers(content))

    @classmethod
    def exact(cls, content: str) -> "StoredQuestion":
        """A row written with a turn name: the block of markers
        ``_user_display_content`` writes after the words, as written --
        markers one space apart, images first, then documents, after
        exactly one space (or alone). Typed markers were neutralized, so
        the first marker starts the block; a content that does not have
        that exact shape is read as words only (nothing is read from
        disk)."""
        first = _MARKER.search(content)
        if first is None:
            return cls.bare(content)
        words, block = content[: first.start()], content[first.start() :]
        markers = list(_MARKER.finditer(block))
        kinds = ["file" if m.group(2) is not None else "image" for m in markers]
        if (
            (words and not words.endswith(" "))
            or not _BLOCK.fullmatch(block)
            or kinds != sorted(kinds, key=lambda kind: kind == "file")
        ):
            logger.warning("A stored question has markers out of their written shape; read as text")
            return cls.bare(content)
        return cls._from_markers(restore_markers(words[:-1] if words else words), markers)

    @classmethod
    def loose(cls, content: str) -> "StoredQuestion":
        """A row written before turn names: the trailing run of markers,
        whatever their order and separators -- which a typed text may also
        be (``rebuild`` checks it against the thread)."""
        trailing = _TRAILING_MARKERS.search(content)
        if trailing is None:
            return cls.bare(content)
        return cls._from_markers(
            content[: trailing.start()].rstrip(), list(_MARKER.finditer(trailing.group(0)))
        )

    @classmethod
    def _from_markers(cls, words: str, markers) -> "StoredQuestion":
        images: list[str] = []
        files: list[str] = []
        for marker in markers:
            if marker.group(2) is not None:
                files.append(decode_marker_path(marker.group(2)))
            else:
                images.append(decode_marker_path(marker.group(1) or ""))
        return cls(question=words, image_paths=tuple(images), attachment_paths=tuple(files))

    @property
    def attachments(self) -> int:
        return len(self.image_paths) + len(self.attachment_paths)


@dataclasses.dataclass(frozen=True)
class UserRow:
    """A user row as the regenerate reads it."""

    content: str
    client_turn_id: Optional[str] = None


def sent_as(question: ThreadQuestion, stored: StoredQuestion) -> bool:
    """Whether the thread's ``question`` is what a send of ``stored`` gave
    the model: its words after its documents' block, and as many images."""
    return question.image_count == len(stored.image_paths) and is_sent_question(
        question.text, stored.question, stored.attachment_paths
    )


def matches(question: ThreadQuestion, row: UserRow) -> bool:
    """Whether the thread's ``question`` is the row's: by the turn name when
    the row has one, else by its text (with its trailing markers read as
    attachments, or as typed words)."""
    if row.client_turn_id is not None:
        return question.id == row.client_turn_id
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
    """The question to send again, from its row and its thread copy
    (``locate``): only the attachments a send produced are read again.

    * A row with a turn name: its exact block (``StoredQuestion.exact``). A
      thread copy that shows the markers were typed instead (a row written
      before typed markers were neutralized) wins.
    * A row without one: the reading its thread copy confirms (markers as
      attachments, or as typed words); when the question never reached the
      thread, nothing confirms the markers: its words only, nothing read
      from disk.
    """
    if row.client_turn_id is not None:
        stored = StoredQuestion.exact(row.content)
        if reached is not None and stored.attachments and not sent_as(reached, stored):
            bare = StoredQuestion.bare(row.content)
            if sent_as(reached, bare):
                return bare
        return stored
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
