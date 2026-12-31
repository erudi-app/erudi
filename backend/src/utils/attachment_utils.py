"""Question attachments: local files and folders turned into model-visible text.

A question can carry local filesystem paths (#492). Erudi runs on
the same machine as the files, so nothing is uploaded: the renderer sends the
paths and this module reads them.

Contract:
  * every file goes through the Knowledge Base's ``DocumentReader`` facade -
    there is exactly one parser in the app, and this is not a second one;
  * a directory is expanded into the supported files it holds;
  * the extracted text becomes one delimited block per file, injected BEFORE
    the user's own words in the turn;
  * the total is capped per question (``ATTACHMENT_TOKEN_BUDGET``, in the
    compaction counter's tokens), and an overflowing file keeps its longest
    head within what is left, with an explicit marker, rather than silently
    blowing the context;
  * a turn whose model has the shell also reads where the rest of a shortened
    file is, and the command that reads on (``ResolvedAttachments.shell_block``);
  * a file that cannot be read never fails the turn: it is reported back to the
    caller and its block says, in the model's own view, that it was unreadable.

Layering: services call ``resolve_attachments``; the reader stays the only
parser. The work is blocking (pypdf, python-docx, openpyxl), so callers on the
event loop must run it through ``run_in_threadpool``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

from src.agents.token_accounting import counter_head, counter_text_tokens
from src.core.exceptions import (
    DocumentTooLargeException,
    InvalidInputException,
    UnreadableDocumentException,
)
from src.core.logging import logger
from src.ingestion.reader import IMAGE_EXTENSIONS, DocumentReader
from src.ingestion.types import ExtractedDocument

# One question's attachment text is capped so a single large document cannot
# crowd the model's context out of the answer. The cap is in TOKENS as the
# compaction counter counts them (``token_accounting.counter_text_tokens``:
# chars/4 times the text's own script weight -- an ASCII digit one token, a
# CJK character one token -- and never under 1.2 times chars/4), because
# characters are not a size: 24 000 characters of short French lines dense in
# numbers are about 13 000 tokens on a tokenizer that splits digits one by
# one, where 24 000 characters of prose are about 6 000. The counter needs no
# tokenizer (the only one the backend loads is the e5 retrieval tokenizer, not
# the chat model's), and it is an estimate, not a bound: on those digit-dense
# lines it still reads about 30 % under Qwen's count (6 000 counted, about
# 7 900 real), on English prose about 50 % over.
#
# 6 000 tokens is about 20 000 characters of Latin prose, about 14 000 of
# digit-dense lines. It is the most a question carries: on a window too small
# for it, known once the model is loaded, the turn shortens the text further
# (``ResolvedAttachments.within``, ``src.agents.result_room.attachments_room``).
ATTACHMENT_TOKEN_BUDGET = 6_000

# Upper bound on the files one question may carry once folders are expanded.
# It bounds the wall-clock cost of a dropped folder; the token budget above
# already bounds what reaches the model.
MAX_ATTACHMENT_FILES = 50

# How deep a dropped folder is walked: the folder itself plus one level below
# it. Deeper trees are a Knowledge Base, which is the tool for that job.
ATTACHMENT_DIR_MAX_DEPTH = 2

TRUNCATION_MARKER = "[truncated: file too large to include fully]"

# Where the shell shows the conversation's copies, read-only
# (``src.shell.readonly``), and what a turn that carries it is told of a file
# shortened, or of a type the reader does not know.
ATTACHMENTS_MOUNT = "/erudi/attachments"
_READ_ON = '[{total} in all. Read on with bash: doc "{path}" {start}-]'
_ITSELF = '[The file itself: "{path}"]'
# Said of the first files only: a dropped folder may hold fifty.
MAX_POINTERS = 5
OTHERS_WHOLE = f"[Every file above is whole in {ATTACHMENTS_MOUNT}: doc reads it, or cat]"

# What stands around the skill a question names with ``/name``.
SKILL_HEADER = "[Skill the user chose: {name}]"
SKILL_FOOTER = "[End of the skill]"

_BLOCK_HEADER = "[Attached file: {name}]"
_BLOCK_FOOTER = "[End of attached file]"

# What the model sees in place of a file that could not be read. Kept explicit
# so the model does not invent content for a document it never received.
_UNREADABLE_BODY = "[This file could not be read: {reason}]"

# Why a file could not be read, by reason code: what the model's block says
# and what the answer's notice names (``src.agents.answer_notices``). The
# interface shows ``common:fileReasons.<reason>``, whose English is these very
# texts (``tests/fixtures/answer_notices.json`` holds both sides to it).
REASON_TEXT = {
    "missing": "no longer at that location",
    "unsupported": "a file type that is not supported",
    "pending_vision": (
        "no extractable text (a scan or an image), and text recognition is not bundled yet"
    ),
    "empty": "no text",
    "unreadable": "damaged, protected by a password, or not the format its extension says",
    "failed": "the app could not extract its text",
    "empty_folder": "no supported document in this folder",
    "too_many": "only the first {limit} files were attached",
    # Too much for the reader, or for the conversation to keep.
    "too_large": "too large",
    # Why the conversation keeps no copy
    # (``src.domains.conversations.attachments``).
    "conversation_full": "this conversation already keeps as many files as it can",
    "disk_full": "the disk is nearly full",
    "no_access": "it could not be read",
    "not_saved": "its copy could not be saved",
}


def reason_text(reason: str, limit: Optional[int] = None) -> str:
    """The English text of a reason code, with ``limit`` (the file cap by
    default) for ``too_many``."""
    return REASON_TEXT[reason].format(limit=MAX_ATTACHMENT_FILES if limit is None else limit)


@dataclass(frozen=True)
class AttachmentIssue:
    """One file that could not be turned into text."""

    name: str
    path: str
    # A key of ``REASON_TEXT``; ``too_many`` has no name and no path.
    reason: str


@dataclass(frozen=True)
class _Read:
    """One file as it was read: its document, or the reason there is none.
    ``shown_at``: where the shell shows it, if it does."""

    name: str
    document: Optional[ExtractedDocument]
    reason: Optional[str]
    shown_at: Optional[str]


@dataclass(frozen=True)
class ResolvedAttachments:
    """What the service needs after resolution.

    Attributes:
        block: The delimited attachment text, empty when nothing was attached.
        paths: Absolute path of every file the question carries, in order,
            including the ones that failed - they are what the conversation
            records as attached.
        issues: One entry per file that could not be read, for the UI.
        truncated_names: Files whose text was cut to fit the budget.
        shell_block: ``block``, with where the rest of each file is, for a turn
            that carries the shell.
        not_kept: ``(name, reason)`` of the files the conversation could not
            keep a copy of.
        read: What was read of each file, to write the blocks again.
    """

    block: str = ""
    shell_block: str = ""
    paths: list[str] = field(default_factory=list)
    issues: list[AttachmentIssue] = field(default_factory=list)
    truncated_names: list[str] = field(default_factory=list)
    not_kept: list[tuple] = field(default_factory=list)
    read: list[_Read] = field(default_factory=list, repr=False, compare=False)

    def within(self, budget: int) -> ResolvedAttachments:
        """The same attachments, their text within ``budget`` tokens."""
        block, shell_block, truncated = _blocks(self.read, budget)
        return replace(self, block=block, shell_block=shell_block, truncated_names=truncated)


def _supported_extensions() -> set[str]:
    """Extensions worth expanding a folder for: everything the reader parses,
    minus images (they have their own vision path and hold no text)."""
    return DocumentReader().supported_extensions - IMAGE_EXTENSIONS


def _walk_directory(directory: Path) -> list[Path]:
    """Supported files in ``directory`` and in its immediate subdirectories.

    Sorted so the same folder always yields the same order, and hidden entries
    (dotfiles, dot-directories) are skipped: a dropped folder is a document
    folder, not a checkout.
    """
    supported = _supported_extensions()
    found: list[Path] = []

    def scan(current: Path, depth: int) -> None:
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            logger.warning(f"Attachment folder {current.name} could not be listed: {exc}")
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if depth + 1 < ATTACHMENT_DIR_MAX_DEPTH:
                    scan(entry, depth + 1)
            elif entry.suffix.lower() in supported:
                found.append(entry)

    scan(directory, 0)
    return found


def _expand(paths: Sequence[str]) -> tuple[list[Path], list[AttachmentIssue]]:
    """Turn the attached paths into a de-duplicated, capped list of files."""
    files: list[Path] = []
    seen: set[str] = set()
    issues: list[AttachmentIssue] = []
    overflow = False

    def add(candidate: Path) -> None:
        nonlocal overflow
        key = str(candidate)
        if key in seen:
            return
        if len(files) >= MAX_ATTACHMENT_FILES:
            overflow = True
            return
        seen.add(key)
        files.append(candidate)

    for raw in paths:
        if not raw or not raw.strip():
            continue
        path = Path(raw.strip())
        if path.is_dir():
            walked = _walk_directory(path)
            if not walked:
                issues.append(
                    AttachmentIssue(
                        name=path.name,
                        path=str(path),
                        reason="empty_folder",
                    )
                )
                continue
            for entry in walked:
                add(entry)
        else:
            add(path)

    if overflow:
        issues.append(
            AttachmentIssue(
                name="",
                path="",
                reason="too_many",
            )
        )
    return files, issues


def attachment_files(paths: Optional[Iterable[str]]) -> list[str]:
    """The files the attached ``paths`` stand for, as a turn lists them
    (``ResolvedAttachments.paths``: a folder walked, duplicates dropped, the
    count capped), without reading any of them. Blocking (a folder walk)."""
    if not paths:
        return []
    files, _issues = _expand(list(paths))
    return [str(p) for p in files]


def document_parts(document: ExtractedDocument) -> tuple[str, list[str]]:
    """What a document is read by, and those parts: the ``pages`` of a PDF, the
    ``lines`` of anything else."""
    if document.pages is not None:
        return "pages", [page.text for page in document.pages]
    return "lines", document.markdown.strip().split("\n")


def counted(count: int, unit: str) -> str:
    """``count`` of ``document_parts``'s unit, in words."""
    return f"{count} {unit[:-1] if count == 1 else unit}"


def _reached(unit: str, parts: list[str], shown: int) -> int:
    """The number of the part the first ``shown`` characters end in."""
    # Between two pages with text the reader leaves a blank line.
    joint = 2 if unit == "pages" else 1
    end = 0
    for number, part in enumerate(parts, start=1):
        if unit == "pages" and not part:
            continue
        end += len(part) + joint
        if shown < end:
            return number
    return len(parts)


def _read_one(
    reader: DocumentReader, path: Path
) -> tuple[Optional[ExtractedDocument], Optional[str]]:
    """Extract one file. Returns ``(document, reason)``; ``reason`` is None on
    success and a key of ``REASON_TEXT`` otherwise. Never raises."""
    if not path.exists() or not path.is_file():
        return None, "missing"
    try:
        document = reader.read(path)
    except InvalidInputException:
        # Expected outcome of dropping, say, a .zip: the app degraded on its
        # own and tells the user, so a WARNING with no traceback is the record.
        logger.warning(f"Attachment {path.name}: unsupported document type, skipped")
        return None, "unsupported"
    except DocumentTooLargeException as e:
        logger.warning(f"Attachment {path.name}: skipped: {e.reason}")
        return None, "too_large"
    except UnreadableDocumentException as e:
        # The user's file is not what its extension says (a text renamed
        # .docx, a PDF locked by a password): the same WARNING, no traceback.
        logger.warning(f"Attachment {path.name}: skipped: {e.reason}")
        return None, "unreadable"
    except Exception:
        # Anything else is the extractor's own failure: a defect.
        logger.exception(f"Attachment {path.name}: extraction failed")
        return None, "failed"

    if document.status == "pending_vision":
        logger.info(f"Attachment {path.name}: no text layer (pending_vision), skipped")
        return None, "pending_vision"
    if not document.markdown.strip():
        logger.warning(f"Attachment {path.name}: extraction returned no text")
        return None, "empty"
    return document, None


def resolve_attachments(
    paths: Optional[Iterable[str]],
    keep: Optional[Callable[[Sequence[Path]], List[Path]]] = None,
    readable_in: Optional[Path] = None,
) -> ResolvedAttachments:
    """Read every attached path into one delimited, budgeted text block.

    Blocking (real file I/O and parsing): call it through
    ``run_in_threadpool`` from async code.

    Args:
        paths: Local filesystem paths of the attached files and folders.
        keep: Copies the files, folders expanded, and gives the paths to read
            and record in their place (``AttachmentKeeper.files``).
        readable_in: The folder the shell shows at ``ATTACHMENTS_MOUNT``.

    Returns:
        A ``ResolvedAttachments``; never raises on a per-file problem.
    """
    if not paths:
        return ResolvedAttachments()

    files, issues = _expand(list(paths))
    if not files:
        return ResolvedAttachments(issues=issues)
    if keep is not None:
        files = keep(files)

    reader = DocumentReader()
    read: list[_Read] = []
    for path in files:
        document, reason = _read_one(reader, path)
        kept = readable_in is not None and path.parent == readable_in
        read.append(
            _Read(path.name, document, reason, f"{ATTACHMENTS_MOUNT}/{path.name}" if kept else None)
        )
        if reason is not None:
            issues.append(AttachmentIssue(name=path.name, path=str(path), reason=reason))

    block, shell_block, truncated = _blocks(read, ATTACHMENT_TOKEN_BUDGET)
    logger.info(
        f"Attachments resolved: files={len(files)}, chars={len(block)}, "
        f"tokens={counter_text_tokens(block)}, "
        f"issues={len(issues)}, truncated={len(truncated)}"
    )
    return ResolvedAttachments(
        block=block,
        shell_block=shell_block,
        paths=[str(p) for p in files],
        issues=issues,
        truncated_names=truncated,
        read=read,
    )


def _blocks(read: Sequence[_Read], budget: int) -> tuple[str, str, list[str]]:
    """The delimited text of the files within ``budget`` tokens, the same with
    where the rest of each is, and the names of the ones cut short."""
    blocks: list[str] = []
    shell_blocks: list[str] = []
    truncated: list[str] = []
    remaining = budget
    pointed = 0

    for file in read:
        pointer = None
        if file.reason is not None:
            body = _UNREADABLE_BODY.format(reason=reason_text(file.reason))
            if file.reason == "unsupported":
                pointer = _ITSELF.format(path=file.shown_at)
        else:
            text = file.document.markdown.strip()
            cost = counter_text_tokens(text)
            if cost > remaining:
                # The longest head of the file the budget left holds.
                text = counter_head(text, remaining)
                truncated.append(file.name)
                body = f"{text}\n{TRUNCATION_MARKER}" if text else TRUNCATION_MARKER
                remaining = 0
                unit, parts = document_parts(file.document)
                pointer = _READ_ON.format(
                    total=counted(len(parts), unit),
                    path=file.shown_at,
                    start=_reached(unit, parts, len(text)),
                )
            else:
                remaining -= cost
                body = text
        header = _BLOCK_HEADER.format(name=file.name)
        blocks.append(f"{header}\n{body}\n{_BLOCK_FOOTER}")
        pointed += bool(pointer and file.shown_at)
        more = f"\n{pointer}" if pointer and file.shown_at and pointed <= MAX_POINTERS else ""
        shell_blocks.append(f"{header}\n{body}{more}\n{_BLOCK_FOOTER}")

    if pointed > MAX_POINTERS:
        shell_blocks.append(OTHERS_WHOLE)
    return "\n\n".join(blocks), "\n\n".join(shell_blocks), truncated


def prepend_attachment_block(block: str, question: str) -> str:
    """The text the model sees: attachment blocks first, the question last, so
    the question is the most recent thing in the turn."""
    if not block:
        return question
    return f"{block}\n\n{question}" if question else block


def _behind_skill(sent: str, question: str) -> str:
    """``sent`` without the skill ``question`` names (``src.skills.forced``)."""
    first = question.split(maxsplit=1)[0] if question else ""
    if not first.startswith("/"):
        return sent
    header, _, rest = sent.partition("\n")
    if header.casefold() != SKILL_HEADER.format(name=first[1:]).casefold():
        return sent
    # The question and its files follow the last footer the skill can hold.
    return rest.rpartition(f"\n{SKILL_FOOTER}\n\n")[2]


def is_sent_question(sent: str, question: str, attachment_paths: Sequence[str]) -> bool:
    """Whether ``sent`` -- a question's text as the model received it -- is
    what ``prepend_attachment_block`` made of ``question`` and the files
    ``attachment_paths``, whatever their text was then: the question alone
    without files; with files, the first file's block header first and the
    question (or, without words, the last block's footer) last. A skill the
    question names comes before all of it. Surrounding whitespace is not
    compared."""
    question = question.strip()
    sent = _behind_skill(sent.strip(), question)
    if not attachment_paths:
        return sent == question
    if not sent.startswith(_BLOCK_HEADER.format(name=Path(attachment_paths[0]).name)):
        return False
    return sent.endswith(question or _BLOCK_FOOTER)
