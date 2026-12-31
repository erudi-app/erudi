"""Services for conversation management and streaming AI generation.

Business logic for the conversation lifecycle and streaming generation. Since the
LangChain refactor, generation goes through ``AgentRunner`` (one ``create_agent``
per turn, history persisted in the LangGraph checkpointer) instead of the
hand-rolled prompt/engine loop. The SQLAlchemy ``Message``/``Conversation`` tables
remain the source of truth for display (fetch_messages, starred, timestamps); the
checkpointer holds the agent's working state and rolling summary.

Layering: streaming methods are async generators (the FastAPI ``StreamingResponse``
consumes them directly on the event loop); all synchronous SQLAlchemy work is
wrapped in ``run_in_threadpool`` so DB commits never block the loop.
"""

import asyncio
import contextlib
import dataclasses
import functools
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncGenerator, Optional, Sequence

from fastapi.concurrency import run_in_threadpool

from src.core.error_detail import error_detail
from src.core.logging import logger
from src.core.logutils import truncate_for_log
from src.agents.curated_turns import CURATED_ERROR_EVENT, curated_trace_event
from src.agents.image_costs import ImagePricer
from src.agents.kb_mode import calls_tools, plan_turn
from src.agents.language import (
    LANGUAGE_NAMES,
    TITLE_LANGUAGE_LINES,
    is_greeting,
    language_code,
    strip_foreign_scripts,
)
from src.agents.prompts import attachments_listing
from src.agents.answer_notices import (
    NOTICE_EVENT,
    attachment_notice_answers,
    images_ignored_answer,
    notice_trace_event,
)
from src.agents.reasoning_effort import plan_reasoning_effort
from src.agents.result_room import PART_TOKENS, answer_reserve, attachments_room
from src.agents.runner import (
    ANSWER_RETRACTED_EVENT,
    AgentRunner,
    COMPACTION_EVENT,
    COMPACTION_REMOVED_FROM,
    ERROR_DETAIL_EVENT,
    FittedTurn,
    GenParams,
    ERROR_MESSAGE,
    ERROR_SENTINEL,
    INTERRUPTED_ANSWER_MESSAGE,
    PENDING_CLEAR_SETTLED_TIMEOUT_S,
    TurnPermissions,
    not_last_turn_conflict,
    summary_cap,
    without_retracted,
)
from src.agents.token_accounting import (
    COUNTER_DENSE_TOKENS,
    COUNTER_WEIGHT_FLOOR,
    counter_text_tokens,
    overhead_tokens,
    request_overhead,
)
from src.core import config
from src.database.generation_hints import (
    FALLBACK_MAX_TOKENS,
    resolve_sampling_defaults,
    trained_context_window,
)
from src.agents.mid_turn import USER_INJECTED_EVENT
from src.domains.conversations import approvals, workdirs
from src.domains.conversations.attachments import (
    ATTACHMENTS_FOLDER,
    AttachmentKeeper,
    attachments_folder,
    names_of,
    tidy,
)
from src.shell import folders
from src.domains.conversations.approvals import (
    APPROVAL_DECISION_EVENT,
    APPROVAL_PENDING_MESSAGE,
    APPROVAL_REQUEST_EVENT,
)
from src.domains.conversations.checkpoint_prunes import checkpoint_prunes
from src.agents.permissions import (
    RULE_REFUSE,
    effective_rule,
    kb_retrieval_refused,
    shell_refused,
)
from src.domains.mcp.repository import McpRepository
from src.domains.mcp.schemas import ConversationMcpUpdate
from src.domains.mcp.store import hub as mcp_hub
from src.domains.permissions.repository import PermissionRepository
from src.domains.permissions.store import DbPermissionStore
from src.domains.user_settings.repository import User_Settings_Repository
from src.memory.access import NOTES_FOLDER, memory_access
from src.memory.index import memory_section
from src.memory.shelf import MEMORY_CONVERSATION, MEMORY_GLOBAL, Shelf
from src.skills.forced import with_skill
from src.skills.index import skills_section
from src.skills.shelf import SkillShelf
from src.domains.conversations.mid_turn import ConversationMidTurn
from src.domains.skills.repository import all_skills, record_installed
from src.domains.conversations.repository import (
    ConversationQueueRepository,
    ConversationRepository,
    MessageRepository,
)
from src.cloud.model import CloudModel
from src.domains.llms.conversation_defaults import SOURCE_SAVED, read_conversation_defaults
from src.domains.llms.repository import detect_reads_one_image, sees_images
from src.domains.conversations.regenerate import (
    HISTORY_UNCLEAR,
    NOTHING_TO_REGENERATE,
    NOTHING_TO_REGENERATE_AFTER_REPAIR_MESSAGE,
    TURN_IN_PROGRESS,
    StoredQuestion,
    UserRow,
    locate,
    question_record,
    rebuild,
    regenerate_conflict,
)
from src.domains.conversations.truncation import (
    NOTHING_TO_EDIT,
    NOTHING_TO_EDIT_AFTER_REPAIR_MESSAGE,
    SUMMARIZED_ZONE,
    SUMMARIZED_ZONE_AFTER_REPAIR_MESSAGE,
    edit_conflict,
    in_summarized_zone,
    locate_at,
)
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.turns import TurnStopped, conversation_turns
from src.engines.base_engine import wait_shielded
from src.entities.Conversation import Conversation
from src.entities.Llm import Llm, is_cloud
from src.entities.Message import Message
from src.core.exceptions import (
    CompactionSeparatorException,
    ConversationNotFoundException,
    DatabaseException,
    EmbeddingModelMissingException,
    FolderRefusedException,
    ModelNotFoundException,
    StateConflictException,
)
from src.core.request_context import get_request_id
from src.launcher.runtime_paths import pasted_images_dir
from src.utils.attachment_utils import (
    ATTACHMENT_TOKEN_BUDGET,
    AttachmentIssue,
    ResolvedAttachments,
    prepend_attachment_block,
    resolve_attachments,
)
from src.utils.image_files import read_image_data_url
from src.utils.model_images import build_user_message
from src.utils.kb_utils import KbExcerpt, retrieve_kb_excerpts
from src.utils.pasted_images import PastedImage, pasted_images_in, remove_pasted_images
from src.utils.prompt_utils import get_prompting_strategy, prompting_size


# Serialized-trace cap (#90): persisted traces are bounded so a runaway
# thinking/tool turn can't bloat the messages row. Drop-oldest past the cap and
# prepend a ``{"t":"truncated"}`` marker so the UI can show reasoning was elided.
TRACE_MAX_BYTES = 32 * 1024

# A title needs the head of the message, not its whole body; the prefill cost
# otherwise doubles on a long first message.
TITLE_QUESTION_MAX_CHARS = 2000
_TITLE_EXAMPLES_EN = (
    "give me pizza recipe -> Pizza Recipe\n"
    "google founding team members -> Google Founding Team\n"
    "what's the capital of japan -> Japan Capital\n"
    "female of the pig -> Pig Female Name\n"
)
_TITLE_EXAMPLE_FR = "combien de pommes me reste-t-il -> Compte De Pommes\n"

# The stored name of a conversation with no title (a new one, a greeting, a
# title that did not come out). One language-neutral value: the frontend
# translates it at display time (``chat:conversation.untitled``), so the
# stored name stays right when the interface language changes.
DEFAULT_CONVERSATION_NAME = "New Conversation"

# A query whose ``client_turn_id`` already names a turn of its conversation:
# refused before anything is written (a 409 from the endpoint, or this
# ``refused`` reason on the stream's ``error`` event when the earlier turn
# wrote its question after the endpoint looked). The interface translates the
# reason (``chat:errors.turnIdReused``); the English line is for other clients.
TURN_ID_REUSED = "turn_id_reused"
TURN_ID_REUSED_MESSAGE = (
    f"{ERROR_SENTINEL} This message was already sent in this conversation; "
    f"it was not sent again."
)

# A query whose ``queue_id`` names no message queued in its conversation (it
# was sent already, put back by the settle, deleted, or never queued):
# refused before anything is written, like a reused turn id (a 409 from the
# endpoint, or this ``refused`` reason on the stream's ``error`` event when
# the queued message went after the endpoint looked).
QUEUE_ITEM_GONE = "queue_item_gone"
# The line of a message refused because the conversation holds a waiting
# card or an open step while earlier work still runs on it: nothing written.
TURN_IN_PROGRESS_MESSAGE = (
    f"{ERROR_SENTINEL} The conversation is still busy; this message was not sent."
)
# The line of a card's answer refused because the card no longer waits (an
# answer, a Stop or a gesture got there first): nothing was changed.
APPROVAL_GONE_MESSAGE = f"{ERROR_SENTINEL} This request was already answered; nothing was changed."
QUEUE_ITEM_GONE_MESSAGE = (
    f"{ERROR_SENTINEL} This queued message was already sent or put back in the "
    f"conversation; it was not sent again."
)


class _QueueItemGone(Exception):
    """The queued message a question was to consume is no longer queued:
    nothing was written (``ConversationService._persist_user_message``)."""


# The pending truncations ``fetch_messages`` already said a WARNING for
# (conversation id, the pending key's turn name): detection says each once.
_PENDING_TRUNCATION_WARNED: set = set()


def _read_stored_images(
    paths, what: str = "Regenerated question"
) -> tuple[list[str], list[AttachmentIssue]]:
    """The data URLs of a regenerated question's images (or of ``what``: a
    message slipped into an answer, ``src.domains.conversations.mid_turn``),
    read back from disk (``read_image_data_url``), and one issue per image
    that could not be: a bare ``[image]`` marker (no file was kept), or a
    file gone, changed or no longer an image. Blocking: threadpool."""
    images: list[str] = []
    issues: list[AttachmentIssue] = []
    for path in paths:
        data_url, reason = read_image_data_url(path) if path else (None, "missing")
        if data_url is not None:
            images.append(data_url)
            continue
        name = Path(path).name if path else ""
        logger.info(f"{what}: an image was not read again ({reason})")
        issues.append(AttachmentIssue(name=name, path=path, reason=reason))
    return images, issues


def _later_question(tail: list) -> bool:
    """Whether the rows ``tail`` (a user row and every row after it) hold a
    later question: a user row after an answer row. The user rows before the
    first answer are the messages that slipped into the turn's answer at its
    tool boundaries (#798): its answer is written after them."""
    answered = False
    for row in tail[1:]:
        if row.sender != "user":
            answered = True
        elif answered:
            return True
    return False


def _ndjson(event: dict) -> str:
    """Serialize one stream event as a single NDJSON line.

    ``ensure_ascii`` defaults to True, so non-ASCII answer/thinking text is
    ``\\uXXXX``-escaped on the wire (ASCII-safe) and decoded by the client's
    ``JSON.parse``.
    """
    return json.dumps(event) + "\n"


async def _write_shielded(write, *args):
    """Run the blocking database write ``write(*args)`` in the threadpool to
    its end, whatever cancellation is in flight; returns its result and
    raises its exception.

    Starlette ends the stream of a client that left by cancelling the task
    group that drives it (an anyio scope, re-delivered at every await): an
    awaited threadpool call is then cancelled before its thread starts, and a
    turn would keep its question without its answer. The write runs in a task
    of its own, waited for shielded (``wait_shielded``); a native cancellation
    absorbed meanwhile is raised again once the write has run.
    """
    task = asyncio.ensure_future(run_in_threadpool(write, *args))
    if await wait_shielded(task):
        if not task.cancelled() and task.exception() is not None:
            # The cancellation wins and would hide the failure: recorded here.
            logger.error("A turn's database write failed", exc_info=task.exception())
        raise asyncio.CancelledError()
    return task.result()


def _done_event(user_message_id: Optional[int], assistant_message_id: Optional[int]) -> dict:
    """A turn's terminal event: the ids of its question and answer rows, each
    None when that row was not written."""
    return {
        "t": "done",
        "user_message_id": user_message_id,
        "assistant_message_id": assistant_message_id,
    }


def _stopping_refusal(conversation_id: int) -> dict:
    """The ``error`` event of a turn refused because the backend is stopping
    (#817), logged: an outcome the app asked for, not a defect."""
    logger.info(f"Query refused: the backend is stopping (conversation {conversation_id})")
    return {"t": "error", "text": ERROR_MESSAGE, "request_id": get_request_id()}


def build_stream_error_event(answer_event: dict) -> dict:
    """The wire ``error`` event for a sentinel-carrying answer event.

    The renderer has always read ``{"t": "error", "text": ...}`` and renders it
    as the red turn. A failure the engine could identify adds two keys the
    renderer acts on rather than displays: ``code`` (one of
    ``src.engines.cuda_compatibility.CUDA_FAILURE_CODES``) and ``raw`` (the
    child's captured output, shown in the copyable block of the decision
    dialog). Both are omitted for every other failure, so the untyped path
    keeps exactly the shape it had. A curated turn carries ``curated_error``
    (its kind and numbers, ``src.agents.curated_turns``), from which the
    renderer translates it.
    """
    error_event: dict = {"t": "error", "text": answer_event["text"]}
    for key in ("code", "raw", "detail", "request_id", CURATED_ERROR_EVENT):
        value = answer_event.get(key)
        if value:
            error_event[key] = value
    if answer_event.get("curated"):
        # Words the app chose (a prompt that does not fit, a timeout):
        # the renderer does not count the turn as a bug.
        error_event["curated"] = True
    return error_event


def _is_compaction(event: dict) -> bool:
    return event.get("t") == COMPACTION_EVENT


def _is_pinned(event: dict) -> bool:
    """What an error turn keeps of its trace and what a cap never drops: its
    compactions, the cleaned cause of its failure, the kind of its curated
    line and of its notices (what the interface translates them from), its
    approval cards with their decisions, and the MCP servers it went without."""
    return _is_compaction(event) or event.get("t") in (
        ERROR_DETAIL_EVENT,
        CURATED_ERROR_EVENT,
        NOTICE_EVENT,
        APPROVAL_REQUEST_EVENT,
        APPROVAL_DECISION_EVENT,
        MCP_UNAVAILABLE_EVENT,
    )


def _append_failure(partial: str, failure: str) -> str:
    """The red line of a failed turn goes below what streamed before it, after
    exactly one blank line (a notice already ends with one)."""
    head = partial.rstrip("\n")
    return f"{head}\n\n{failure}" if head else failure


def _error_detail_event(detail: str, request_id: Optional[str]) -> dict:
    return {"t": ERROR_DETAIL_EVENT, "text": detail, "request_id": request_id}


# The stream and trace event that names the MCP servers a turn went without (#543).
MCP_UNAVAILABLE_EVENT = "mcp_unavailable"


def _cap_trace(events: list) -> Optional[list]:
    """Cap the serialized trace at ``TRACE_MAX_BYTES`` (drop-oldest).

    Returns ``None`` for an empty trace (nothing to persist). When the trace fits,
    it is returned unchanged. Otherwise the oldest events are dropped -- with the
    ``{"t":"truncated"}`` marker counted in the budget -- until the marker plus the
    remaining events fit, always keeping at least the newest event.

    Compaction events (#614), the failure's ``error_detail`` (#615), a
    curated turn's ``curated_error`` (#690) and the answer's ``notice`` events
    (#764; bounded at ``NOTICE_FILES_SHOWN`` files each) are pinned: a reasoning turn emits one event per token, so a compaction
    announced at the first model call would be the first dropped. They lead the
    capped trace, in their order, and are never dropped;
    the other events are capped against what they leave -- all of them may go,
    and the marker follows the compactions only when one of them did. With a
    known window a summary is capped at ``summary_cap`` tokens and a turn's
    compactions fit easily; without one the summary client runs on the
    conversation's output budget, so compactions alone can exceed the cap --
    they are kept whole all the same.
    """
    if not events:
        return None
    if len(json.dumps(events)) <= TRACE_MAX_BYTES:
        return list(events)
    marker = {"t": "truncated"}
    pinned = [e for e in events if _is_pinned(e)]
    others = [e for e in events if not _is_pinned(e)]
    capped = list(others)
    floor = 0 if pinned else 1
    while len(capped) > floor and len(json.dumps([*pinned, marker, *capped])) > TRACE_MAX_BYTES:
        capped.pop(0)
    if len(capped) == len(others):
        # Nothing elided: only the compactions themselves exceed the cap.
        return [*pinned, *capped]
    return [*pinned, marker, *capped]


# A leading label a small model writes before the title it was asked for
# ("Titre : Les Volcans", "Suggested title: ...", "标题：..."). The word "title"
# in the languages a title prompt asks for (the interface's English, French,
# Spanish and Chinese, and the other languages of ``TITLE_LANGUAGE_LINES``),
# as a whole word at the start of the title, with at most one of the few
# words that make a label of it ("Suggested title", "Titre proposé",
# "Título sugerido", "建议标题"), then a colon (ASCII or full-width). Anything
# else keeps the word as part of the title ("Title IX: ...", "Job Title:
# ...", "Subtitle: ..."). Chinese writes no space between the words.
_TITLE_LABEL_WORDS = ("title", "titre", "título", "titulo", "titel", "titolo")
_TITLE_LABEL_LEADS = ("suggested", "proposed", "conversation", "chat")
_TITLE_LABEL_TAILS = (
    "proposé",
    "suggéré",
    "de la conversation",
    "propuesto",
    "sugerido",
    "de la conversación",
)
_TITLE_LABEL_CJK = ("标题", "標題")
_TITLE_LABEL_CJK_LEADS = ("建议", "推荐", "对话", "建議", "推薦", "對話")
_TITLE_LABEL_RE = re.compile(
    r"^(?:"
    rf"(?:(?:{'|'.join(_TITLE_LABEL_LEADS)})\s+)?"
    rf"(?:{'|'.join(_TITLE_LABEL_WORDS)})"
    rf"(?:\s+(?:{'|'.join(_TITLE_LABEL_TAILS)}))?"
    rf"|(?:{'|'.join(_TITLE_LABEL_CJK_LEADS)})?(?:{'|'.join(_TITLE_LABEL_CJK)})"
    r")\s*[:：]\s*",
    re.IGNORECASE,
)
# A sentence announcing the title instead of being it ("Sure! Here is a title
# for you", "Voici un titre court :", "以下是标题："): it opens with a "here is"
# and speaks of a title, or of its being short (a sentence the token cap cut
# before the word "title"). "Voici Les Volcans" announces nothing.
_TITLE_ANNOUNCEMENT_RE = re.compile(
    r"^(?:(?:sure|certainly|of course|okay|ok|bien sûr|claro|好的|当然)[\s,.!，。！]*)?"
    r"(?:(?:here(?:['’]s| is| are)\b|voici\b|voilà\b|aquí (?:está|tienes|va)\b|以下是|这是|這是)"
    rf".*?(?:\b(?:{'|'.join(_TITLE_LABEL_WORDS)}|short|concise|brief|descriptive|court|bref"
    rf"|concis|corto|breve)\b|{'|'.join(_TITLE_LABEL_CJK)})"
    rf"|(?:{'|'.join(_TITLE_LABEL_CJK)})如下)",
    re.IGNORECASE,
)
_TITLE_COLONS = (":", "：")
# What wraps a title: quotes (ASCII, French and CJK), heading and list
# markers, bold markers.
_TITLE_WRAPPING = " \"'#*-•.«»《》「」"


def _title_line(lines: list[str]) -> str:
    """The title among the lines a model wrote. An announcement gives what
    follows its colon, if anything does; otherwise it is skipped, as is a line
    ending with a colon when another line follows."""
    for index, line in enumerate(lines):
        head = line.lstrip(_TITLE_WRAPPING)
        if _TITLE_ANNOUNCEMENT_RE.match(head):
            rest = re.split("[:：]", head, maxsplit=1)[1:]
            if rest and rest[0].strip(_TITLE_WRAPPING):
                return rest[0]
        elif index + 1 == len(lines) or not line.rstrip(_TITLE_WRAPPING).endswith(_TITLE_COLONS):
            return line
    return ""


def _sanitize_title(raw: str, *, max_words: int = 6, max_chars: int = 48) -> str:
    """Clean a model-generated conversation title.

    Tiny local models occasionally emit markdown noise on instruction-style first
    messages (e.g. a repeated ```json fence). Strip code fences / backticks /
    wrapping quotes / list markers and a leading label ("Titre :", "Title:"),
    keep the line that is the title (``_title_line``) without a colon after
    it, collapse consecutive duplicate words, and cap length.
    Returns "" when nothing usable remains so the caller can fall back to the
    default name.
    """
    if not raw:
        return ""
    # Remove fenced-code markers (```lang) and stray backticks.
    text = re.sub(r"```[a-zA-Z0-9]*", " ", raw).replace("`", " ")
    # Titles are single-line.
    text = _title_line([ln.strip() for ln in text.splitlines() if ln.strip()])
    # Drop wrapping quotes and leading list/heading punctuation, then a
    # leading label and what wrapped it ("**Titre :** Les Volcans").
    text = text.strip(_TITLE_WRAPPING).strip()
    text = _TITLE_LABEL_RE.sub("", text, count=1).strip(_TITLE_WRAPPING)
    text = text.rstrip("".join(_TITLE_COLONS)).strip(_TITLE_WRAPPING).strip()
    # Collapse consecutive duplicate words ("json json json" -> "json").
    out: list[str] = []
    for word in text.split():
        if not out or out[-1].lower() != word.lower():
            out.append(word)
    text = " ".join(out[:max_words])[:max_chars].strip()
    # Reject leftovers that are only a fence language tag / generic noise.
    if text.lower() in {"", "json", "code", "markdown", "text", "title"}:
        return ""
    return text


def _checked_title(raw: str, question: str) -> str:
    """A generated title once cleaned and checked against the user's message:
    sanitized, then stripped of the letters of any script the message does not
    use. Stripping can leave punctuation behind ("« »", a leading hyphen), so
    a changed title is trimmed and sanitized again, and "" (the caller keeps
    the default name) is returned unless a letter or a digit remains."""
    sanitized = _sanitize_title(raw)
    stripped = strip_foreign_scripts(sanitized, question)
    if stripped != sanitized:
        stripped = _sanitize_title(re.sub(r"^[\W_]+|[\W_]+$", "", stripped))
    return stripped if any(c.isalnum() for c in stripped) else ""


def _no_kb_retrieval() -> list:
    """The systematic retrieval a Refuse rule on the knowledge base stops."""
    logger.info("Knowledge base not retrieved: a permission rule refuses it")
    return []


@dataclasses.dataclass(frozen=True)
class ApprovalAnswer:
    """The answer to a card, checked by ``answer_approval`` and applied by
    ``resume_turn_stream`` (the flip happens in the stream)."""

    approval_id: str
    decision: str
    reason: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class ResumedTurn:
    """A paused turn its card's answer resumes (``answer_approval``): the
    card, the turn's question and answer rows as stored, the decision event
    the resumed stream starts with, and the value it resumes the graph
    with."""

    approval_id: str
    user_message_id: Optional[int]
    assistant_message_id: Optional[int]
    question: str
    stored_content: str
    stored_trace: list
    decision: dict
    flipped_call_ids: frozenset = frozenset()


# The folders the home page offers again, and how long they may take to answer.
RECENT_FOLDERS = 5
RECENT_FOLDERS_WAIT_S = 1.0


class ConversationService:
    """Service for managing conversations and message processing."""

    def __init__(self, db, checkpointer=None):
        """Initialize the service.

        Args:
            db: SQLAlchemy session for repository operations.
            checkpointer: LangGraph checkpointer (app-wide ``AsyncPostgresSaver``)
                that holds the threads. ``None`` answers no turn (tests that
                run none).
        """
        logger.debug("Initializing ConversationService")
        self.conversation_repo = ConversationRepository(db)
        self.message_repo = MessageRepository(db)
        self.queue_repo = ConversationQueueRepository(db)
        self.checkpointer = checkpointer
        self.runner = AgentRunner(checkpointer)
        self.db = db

    # ===================== Synchronous CRUD =====================
    def create_conversation(
        self,
        llm_id: int,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        custom_prompt: Optional[str] = None,
        web_search_enabled: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        compaction_threshold: Optional[int] = None,
        ephemeral: bool = False,
        permission_mode: Optional[str] = None,
        global_memory_enabled: bool = True,
        folder_path: Optional[str] = None,
        mcp_choices: Sequence[ConversationMcpUpdate] = (),
    ) -> Conversation:
        """Create a new conversation with the given LLM and generation params.

        Every value left ``None`` is resolved for the model by
        ``resolve_conversation_defaults`` (#609): the value saved for it with
        ``/config global``, else the global user setting (effort, web search,
        threshold) or the model's recommendation (temperature, top_p), else a
        constant; custom instructions default to empty. ``max_tokens`` comes
        from the model's own defaults (#388). An explicit value always wins.
        The conversation owns its values afterwards -- later changes to the
        model's saved values or to the settings never retro-affect it.
        ``ephemeral`` (#428) is set here and never changed.
        ``permission_mode`` is the mode the draft's settings window set
        (#902); None: the conversation follows the global mode.
        ``global_memory_enabled`` is its switch of the same window (#578).
        ``mcp_choices`` are the switches of the MCP servers the same window
        changed (#543); one about a server deleted meanwhile is dropped.
        ``folder_path`` is the folder it works in (#541), resolved and
        checked here whatever the interface did, and never changed.

        Raises:
            ModelNotFoundException: If ``llm_id`` does not exist.
            FolderRefusedException: If the folder cannot be worked in.
        """
        logger.info(f"Creating new conversation with LLM {llm_id}")
        llm = self.conversation_repo.get_llm_by_id(llm_id)
        folder = self.check_folder(folder_path) if folder_path is not None else None
        resolved = read_conversation_defaults(self.db, llm)
        sent = {
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "top_p": top_p,
            "compaction_threshold": compaction_threshold,
            "web_search_enabled": web_search_enabled,
            "custom_prompt": custom_prompt,
        }
        values = {
            field: resolved[field].value if value is None else value
            for field, value in sent.items()
        }
        if max_tokens is None:
            max_tokens = resolve_sampling_defaults(llm).max_tokens
        conversation = self.conversation_repo.create_conversation(
            llm_id=llm_id,
            name=DEFAULT_CONVERSATION_NAME,
            max_tokens=max_tokens,
            ephemeral=ephemeral,
            folder_path=str(folder.path) if folder else None,
            folder_volume=folder.volume if folder else None,
            **values,
        )
        if permission_mode is not None:
            conversation.permission_mode = permission_mode
        conversation.global_memory_enabled = global_memory_enabled
        if mcp_choices:
            self.db.flush()
            McpRepository(self.db).choose_all(conversation.id, mcp_choices)
        return conversation

    @staticmethod
    def check_folder(raw: str) -> folders.ChosenFolder:
        """``src.shell.folders.check_folder``, its refusal as the API's error."""
        try:
            return folders.check_folder(raw)
        except folders.FolderRefused as exc:
            raise FolderRefusedException(exc.reason) from exc

    def recent_folders(self) -> list:
        """The folders of the latest conversations that are there now, the
        most recently used first (``RECENT_FOLDERS`` at most)."""
        known = self.conversation_repo.get_recent_folders(RECENT_FOLDERS * 2)
        away = set(folders.missing_among(known, RECENT_FOLDERS_WAIT_S))
        there = [path for i, (path, _volume) in enumerate(known) if i not in away]
        return [{"path": path, **folders.display(path)} for path in there[:RECENT_FOLDERS]]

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
        """Partial update of conversation metadata (only non-None fields).

        Switching model (#609, the ``/model`` command): when ``llm_id`` differs
        from the stored one (an unbound conversation's included), the new
        model brings its own values in the same transaction:

        - every value saved for it with ``/config global`` replaces the
          conversation's, whatever this update carries for that field;
        - ``temperature`` and ``top_p`` it has not saved take its
          recommendation (``resolve_sampling_defaults``), and the
          ``temperature`` / ``top_p`` of this update are ignored;
        - ``reasoning_effort``, ``compaction_threshold``,
          ``web_search_enabled`` and ``custom_prompt`` it has not saved take
          this update's value when it carries one, else stay as they are;
        - ``max_tokens``, when this update does not carry one, takes the new
          model's fallback budget (``resolve_sampling_defaults``), as at
          creation.

        An update whose ``llm_id`` equals the stored one is an ordinary
        partial update: nothing of the model is re-applied.

        Once the repository has written the update, one INFO line names the
        fields written (``Conversation updated``), and a switch adds one
        naming what the new model brought.

        Raises:
            ConversationNotFoundException: If the conversation does not exist.
            ModelNotFoundException: If the new ``llm_id`` does not exist
                (nothing is changed).
        """
        logger.info(f"Updating conversation {conversation_id}")
        conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
        resolved = None
        if llm_id is not None and llm_id != conversation.llm_id:
            new_llm = self.conversation_repo.get_llm_by_id(llm_id)
            resolved = read_conversation_defaults(self.db, new_llm)
            temperature = resolved["temperature"].value
            top_p = resolved["top_p"].value
            if max_tokens is None:
                max_tokens = resolve_sampling_defaults(new_llm).max_tokens
            if resolved["reasoning_effort"].source == SOURCE_SAVED:
                reasoning_effort = resolved["reasoning_effort"].value
            if resolved["compaction_threshold"].source == SOURCE_SAVED:
                compaction_threshold = resolved["compaction_threshold"].value
            if resolved["web_search_enabled"].source == SOURCE_SAVED:
                web_search_enabled = resolved["web_search_enabled"].value
            if resolved["custom_prompt"].source == SOURCE_SAVED:
                custom_prompt = resolved["custom_prompt"].value
        written = {
            "name": name,
            "llm_id": llm_id,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "custom_prompt": custom_prompt,
            "web_search_enabled": web_search_enabled,
            "reasoning_effort": reasoning_effort,
            "compaction_threshold": compaction_threshold,
            "global_memory_enabled": global_memory_enabled,
        }
        updated = self.conversation_repo.update_conversation(
            conversation_id=conversation_id, **written
        )
        logger.info(
            f"Conversation updated: id={conversation_id}, "
            f"fields={[field for field, value in written.items() if value is not None]}"
        )
        if resolved is not None:
            saved = [f for f, r in resolved.items() if r.source == SOURCE_SAVED]
            logger.info(
                f"Conversation {conversation_id} switched to model {llm_id}: "
                f"saved=[{', '.join(saved)}], "
                f"temperature={temperature} ({resolved['temperature'].source}), "
                f"top_p={top_p} ({resolved['top_p'].source}), "
                f"max_tokens={max_tokens}"
            )
        return updated

    # ============ Deletion (rows, thread, pasted images, work folder) ============
    async def delete_conversation(self, conversation_id: int) -> None:
        """Delete a conversation, its checkpointer thread, its pasted images
        and its work folder (to the Trash; gone for good for an ephemeral
        conversation). A folder of the user's it worked in is left as it is.

        Both stores must be cleared: ids can be reused after a fresh start or a
        sequence reset, so a stale checkpointer thread would otherwise leak a deleted
        conversation's agent context into a future one with the same id (BLOCKER B3).

        Its queued messages go with its rows (``conversation_queue``, ON DELETE
        CASCADE). The pasted images its messages and its queued messages
        reference go too: only files whose real
        path is inside the app's pasted-images folder
        (``src.utils.pasted_images``), never a file the user picked from the
        disk, and never one another conversation or a queued message still references.

        Nothing is deleted while a turn, a title, a compaction or a take-back
        still writes to the conversation: the delete closes it first
        (``src.domains.conversations.turns``), waiting for that work to end and
        refusing new work, so no write lands after it -- an ephemeral
        conversation left mid-answer included, whose turn persists its partial
        answer after the generation lock is released.
        """
        logger.info(f"Deleting conversation {conversation_id}")
        async with conversation_turns.closing(conversation_id):
            images = await run_in_threadpool(self._pasted_images_of, conversation_id)
            workdir = await run_in_threadpool(self._workdir_of, conversation_id)
            await run_in_threadpool(self._delete_conversation_db, conversation_id)
            await self._purge_thread(conversation_id)
            if images:
                await run_in_threadpool(self._remove_pasted_images, conversation_id, images)
            await run_in_threadpool(self._dispose_workdir, conversation_id, *workdir)
        # A server it had on for itself alone has no reason left to run.
        mcp_hub.sync_soon()

    def workdir_of(self, conversation_id: int) -> dict:
        """Where the conversation's shell works: the folder the user chose
        and whether it is there now, or its own work folder and whether it
        exists yet."""
        conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
        if conversation.folder_path is not None:
            return {
                "path": conversation.folder_path,
                "exists": folders.reachable(conversation.folder_path, conversation.folder_volume),
                "chosen": True,
            }
        folder = workdirs.workdir_path(conversation.workdir_id)
        return {"path": str(folder), "exists": folder.is_dir()}

    def _workdir_of(self, conversation_id: int) -> tuple[str, bool]:
        conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
        return conversation.workdir_id, bool(conversation.ephemeral)

    @staticmethod
    def _dispose_workdir(conversation_id: int, workdir_id: str, ephemeral: bool) -> None:
        """The conversation's work folder, after its rows: to the Trash, or
        gone for good for an ephemeral one (``workdirs.dispose_workdir``). A
        failure leaves it to the next start's sweep, with one WARNING."""
        try:
            outcome = workdirs.dispose_workdir(workdir_id, ephemeral=ephemeral)
        except OSError:
            logger.warning(
                f"Work folder of conversation {conversation_id} could not be disposed of; "
                f"the next start tries again",
                exc_info=True,
            )
            return
        if outcome != workdirs.DISPOSED_ABSENT:
            logger.info(f"Work folder of conversation {conversation_id}: {outcome}")

    def _pasted_images_of(self, conversation_id: int) -> list[PastedImage]:
        # The images of its queued messages too: they go with it.
        queued = [
            self._user_display_content("", item.image_paths, item.image_paths)
            for item in self.queue_repo.list_for(conversation_id)
            if item.image_paths
        ]
        return self._pasted_images_in_rows(
            self.message_repo.get_messages_by_conversation(conversation_id), queued
        )

    @staticmethod
    def _image_markers_of(row) -> str:
        """The image markers of a user row: from what its question carried
        (``messages.attachments``) when it is recorded -- a marker-like text
        the user typed is never an image of theirs -- else its content."""
        record = row.attachments
        if record is None:
            return row.content
        paths = [path for path in record.get("image_paths") or [] if path]
        return ConversationService._user_display_content("", paths, paths)

    @staticmethod
    def _pasted_images_in_rows(rows, extra_contents=()) -> list[PastedImage]:
        """The pasted images the user rows among ``rows`` reference
        (``_image_markers_of``), and those of ``extra_contents`` (marker
        strings: a queue's images)."""
        contents = [
            ConversationService._image_markers_of(m) for m in rows if m.sender == "user"
        ] + list(extra_contents)
        if not any("[image_path:" in c for c in contents):
            return []
        return pasted_images_in(contents, pasted_images_dir())

    def _remove_pasted_images(self, conversation_id: int, images: list[PastedImage]) -> None:
        """Remove the images no remaining message and no remaining queued
        message references (read after the conversation's own rows are
        gone)."""
        queued_paths = self.queue_repo.image_paths()
        queued = {
            image.path
            for image in pasted_images_in(
                [self._user_display_content("", queued_paths, queued_paths)],
                pasted_images_dir(),
            )
        }
        unshared = [
            image
            for image in images
            if image.path not in queued
            and not self.db.query(Message.id)
            .filter(Message.content.contains(image.marker, autoescape=True))
            .first()
        ]
        removed = remove_pasted_images(unshared, conversation_id)
        logger.info(
            f"Pasted images of conversation {conversation_id} deleted: {removed} "
            f"(kept, still shown elsewhere: {len(images) - len(unshared)})"
        )

    def _settle_attachments(
        self, conversation_id: int, keeper: AttachmentKeeper, *, from_composer: bool
    ) -> None:
        """Once a turn's question is written: the pasted images it copied go
        from the pasted-images folder. On a message sent from the composer
        (``from_composer``), so does every copy of the conversation no message
        names any more: what the composer held is in that message, or given up.
        On any other turn it may still hold a message taken back, whose copies
        may be all that is left of its files. Never the turn's failure."""
        try:
            self.drop_pasted(conversation_id, keeper)
            if from_composer and keeper.folder.is_dir():
                queued = self.queue_repo.list_for(conversation_id)
                tidy(
                    keeper.workdir_id,
                    [
                        *self.message_repo.attached_paths(conversation_id),
                        *(
                            p
                            for q in queued
                            for p in [*(q.image_paths or []), *(q.attachments or [])]
                        ),
                    ],
                )
        except Exception:
            self.db.rollback()
            logger.warning(
                f"The attachments of conversation {conversation_id} could not be tidied; "
                f"the next message sent tries again",
                exc_info=True,
            )

    def _history_kept(self, conversation_id: int, question_id: int, window: int) -> int:
        """The tokens of the conversation before ``question_id`` that a request
        still carries once compacted: a summary and the last answer, or the whole
        when it is shorter."""
        before = [
            message
            for message in self.message_repo.get_messages_by_conversation(conversation_id)
            if message.id < question_id
        ]
        last = next((m.content for m in reversed(before) if m.sender == "llm"), "")
        most = summary_cap(window) + counter_text_tokens(last or "")
        total = 0
        for message in before:
            total += counter_text_tokens(message.content or "")
            if total >= most:
                return most
        return total

    def _attachments_listing(
        self, conversation_id: int, workdir_id: str, *, with_shell: bool, vision: bool
    ) -> str:
        """What a summary says of the attachments: the copies the messages
        name, never one only a message taken back did, with the command that
        reads each again when the model has the shell."""
        from src.shell.documents import reading_command

        reads = functools.partial(reading_command, vision=vision) if with_shell else None
        try:
            paths = self.message_repo.attached_paths(conversation_id)
            return attachments_listing(names_of(workdir_id, paths), reads)
        except OSError as exc:
            logger.warning(f"Attachments not listed for a summary: {type(exc).__name__}")
            return ""

    def drop_pasted(self, conversation_id: int, keeper: AttachmentKeeper) -> None:
        """The pasted images the conversation now has a copy of, but for the
        ones another message still names."""
        copied, keeper.copied_images = keeper.copied_images, []
        marked = [self._user_display_content("", copied, copied)]
        images = pasted_images_in(marked, pasted_images_dir())
        if images:
            self._remove_pasted_images(conversation_id, images)

    def _keep_stored(self, keeper: AttachmentKeeper, message_id: int, stored: StoredQuestion):
        """``stored`` with the copies of what it carried; a message whose files
        had none yet (put back from the queue, or written before copies were
        made) names them from now on."""
        kept = dataclasses.replace(
            stored,
            image_paths=tuple(keeper.stored_images(stored.image_paths)),
            attachment_paths=tuple(str(p) for p in keeper.files(stored.attachment_paths)),
        )
        if kept == stored:
            return stored
        try:
            row = self.db.get(Message, message_id)
            images = list(kept.image_paths)
            row.content = self._user_display_content(
                kept.question, images, images, list(kept.attachment_paths)
            )
            row.attachments = question_record(
                kept.question, len(images), images, list(kept.attachment_paths)
            )
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return kept

    def _delete_conversation_db(self, conversation_id: int) -> None:
        self.conversation_repo.delete_conversation(conversation_id)
        self.db.commit()

    async def _purge_thread(self, conversation_id: int) -> None:
        if self.checkpointer is None:
            return
        try:
            await self.checkpointer.adelete_thread(str(conversation_id))
        except Exception:
            logger.exception(
                f"Failed to purge checkpointer thread for conversation {conversation_id}"
            )

    # ============ Take back a turn (both stores, title, pasted images) ============
    async def retract_turn(self, conversation_id: int, client_turn_id: str) -> dict:
        """Take back the turn the client named ``client_turn_id`` (its
        question and everything after it); returns ``{"removed",
        "title_reset"}``.

        The client stops the turn's stream first, then asks for this. It runs
        in an exclusive section of the conversation
        (``ConversationTurns.exclusive``): it waits -- bounded -- for the work
        already open on it, the stopped turn persisting its answer included,
        and new work on it (a query sent right after, a title, a
        compaction) waits for it instead of being refused. A conversation
        being deleted, or unknown, is ``ConversationNotFoundException``.

        Then, by the turn's identity, never by position:

        * the thread loses the question (the ``HumanMessage`` whose id is the
          turn's name) and every message after it, or is not written at all
          when the question never reached it (``AgentRunner.aremove_turn``,
          which also marks a prefix cache this conversation owns as stale);
        * the table loses the user row carrying the name and every row after
          it (the answer, an interrupted marker, an error); a compaction marker
          one of the removed answers carried moves to the trace of the
          answer before the question, where ``/compact`` saves its separator,
          because the thread keeps the summary;
        * a conversation left with no message takes the default name back
          (``title_reset``);
        * the pasted images the removed questions referenced are deleted, a
          picked file never (``_remove_pasted_images``).

        Only the conversation's last question can be taken back: a turn
        followed by another question, in either store, is a 409
        (``reason: not_last_turn``) and nothing is written, so the two
        stores never lose different exchanges. The messages that slipped
        into the turn's answer at its tool boundaries (#798) are not later
        questions: they lie between the question and its answer, in both
        stores, and go with the turn -- a live take-back gives back the
        question and every message that slipped in. A later question is a
        user message after an answer of the tail (``_later_question``), so
        any user rows with no answer between them and the turn go with it --
        also, through the API alone, the messages a settle put back after a
        turn whose answer was never written (a killed process): the window
        only ever takes back the live turn or the last user row. A turn above the
        summarized-zone boundary -- its question absorbed by a summary, or a
        marker that cannot say (``truncation.in_summarized_zone``) -- is a
        409 (``reason: summarized_zone``) and nothing is written: the thread
        only holds the summary, and removing the rows would make the screen
        forget what the model still remembers. An automatic compaction never
        absorbs the conversation's last question, so the first take-back
        after one runs; repeated take-backs then stop at the boundary. A
        ``/compact`` separator (no ``kept_from``) freezes everything above
        its answer, the kept last exchange included: the take-back after it
        is refused at once.

        A stopped turn may outlive the section's wait (a model load is not
        cancellable): its late answer is written only while its question
        exists (``MessageRepository.create_answer``, under the same row lock
        as the take-back), and its thread closure has nothing to close once
        the question is gone. A title still generating for a conversation
        this empties is not saved (``ConversationTurns.supersede_titles``);
        the client also stops its title request before taking back.

        ``removed`` is False when neither store held the turn (the client
        stopped it before its question was written, or it was already taken
        back): nothing else is changed, but an empty conversation still takes
        the default name back. The thread is written before the table and
        the turn's user row stays locked meanwhile; a failure between the two
        leaves the turn in the table, where a new take-back request removes
        it (nothing retries on its own). The writes run to their end
        whatever cancellation is in flight (``wait_shielded``).

        Once the section is over, when the thread was written (even if the
        table then failed), the thread's older checkpoints, which still hold
        the turn, are deleted (``_forget_thread_history``), shielded too: the
        work waiting for the section does not wait for it.
        """
        written: list = []
        async with conversation_turns.exclusive(conversation_id) as section:
            if section is None:
                # The user deleted it, or left it (an ephemeral conversation):
                # an outcome the client asked for, not a defect.
                logger.info(f"Retract refused: conversation {conversation_id} is being deleted")
                raise ConversationNotFoundException(conversation_id)
            task = asyncio.get_running_loop().create_task(
                self._retract(conversation_id, client_turn_id, section, written)
            )
            cancelled = await wait_shielded(task)
        if written:
            cancelled = await self._forget_thread_history(conversation_id) or cancelled
        if cancelled:
            raise asyncio.CancelledError()
        return task.result()

    async def _forget_thread_history(self, conversation_id: int) -> bool:
        """Delete the thread's older checkpoints after a take-back or a
        regenerate wrote it (``AgentRunner.aforget_older_checkpoints``,
        bounded, never raising), run to its end whatever cancellation is in
        flight; returns whether one was absorbed meanwhile."""
        task = asyncio.get_running_loop().create_task(
            self.runner.aforget_older_checkpoints(str(conversation_id))
        )
        return await wait_shielded(task)

    async def _retract(
        self, conversation_id: int, client_turn_id: str, section: asyncio.Event, written: list
    ) -> dict:
        await run_in_threadpool(self.conversation_repo.get_conversation_by_id, conversation_id)
        # A truncation an edit left half-done is finished first (B-1). Never
        # ``cache_clean``: a take-back goes on past its bounded waits with
        # earlier work possibly still open.
        _pending, repaired = await self._settle_pending_truncation(
            conversation_id, cache_clean=False
        )
        # The user row stays locked from here to the table's commit.
        try:
            tail, empties = await run_in_threadpool(
                self._lock_turn_tail, conversation_id, client_turn_id
            )
        except StateConflictException as exc:
            if repaired and (exc.detail or {}).get("reason") == SUMMARIZED_ZONE:
                # The repair just deleted rows: "nothing was changed" would
                # be false.
                raise edit_conflict(SUMMARIZED_ZONE, message=SUMMARIZED_ZONE_AFTER_REPAIR_MESSAGE)
            raise
        if empties:
            # Before any write: a title that checks after this is not saved,
            # one already saving is overwritten by the default name below.
            conversation_turns.supersede_titles(conversation_id, before=section)
        try:
            thread_removed = await self.runner.aremove_turn(str(conversation_id), client_turn_id)
        except BaseException:
            await run_in_threadpool(self.db.rollback)
            raise
        if thread_removed:
            written.append(thread_removed)
        images, title_reset = await run_in_threadpool(self._retract_rows, conversation_id, tail)
        if tail or thread_removed:
            # A card the taken-back turn waited on goes with it.
            await approvals.settle(
                self.db, self.runner, conversation_id, approvals.CAUSE_SUPERSEDED
            )
        if images:
            await run_in_threadpool(self._remove_pasted_images, conversation_id, images)
        logger.info(
            f"Turn taken back in conversation {conversation_id}: rows_removed={len(tail)}, "
            f"thread_messages_removed={thread_removed}, title_reset={title_reset}"
        )
        # ``repaired``: the entry's repair deleted the stale rows a half-done
        # truncation left (the named turn may have been among them) -- the
        # conversation DID change, and ``removed: false`` would say it did not.
        return {"removed": bool(tail or thread_removed or repaired), "title_reset": title_reset}

    def _lock_turn_tail(self, conversation_id: int, client_turn_id: str) -> tuple[list, bool]:
        """The turn's rows (``get_turn_tail``, its user row locked) and
        whether removing them leaves the conversation empty; a turn followed
        by another question (a user row after an answer of the tail: the
        rows that slipped into its answer come before it) is
        ``not_last_turn_conflict``, one above the
        summarized-zone boundary a 409 ``summarized_zone``
        (``in_summarized_zone``, the rule the edit and the regenerate share,
        on the row's position in the table: the summary holds the question,
        so taking it back would make the screen forget what the model still
        remembers; nothing is written) -- the lock released either way."""
        try:
            tail = self.message_repo.get_turn_tail(conversation_id, client_turn_id)
            if _later_question(tail):
                raise not_last_turn_conflict()
            if tail and in_summarized_zone(
                self.message_repo.get_messages_by_conversation(conversation_id), tail[0].id
            ):
                raise edit_conflict(SUMMARIZED_ZONE)
            if tail:
                empties = (
                    self.message_repo.get_last_message(conversation_id, before_id=tail[0].id)
                    is None
                )
            else:
                empties = not self.message_repo.has_messages(conversation_id)
            return tail, empties
        except Exception:
            self.db.rollback()
            raise

    def _retract_rows(self, conversation_id: int, tail: list) -> tuple[list[PastedImage], bool]:
        """Delete the turn's rows ``tail`` and, when no message is left, give
        the conversation the default name back; commit. Returns the pasted
        images the rows referenced and whether the conversation is empty."""
        try:
            images = self._pasted_images_in_rows(tail)
            self._move_compaction_markers(conversation_id, tail)
            self.message_repo.delete_messages(tail)
            title_reset = not self.message_repo.has_messages(conversation_id)
            if title_reset:
                conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
                if conversation.name != DEFAULT_CONVERSATION_NAME:
                    conversation.name = DEFAULT_CONVERSATION_NAME
            self.db.commit()
            return images, title_reset
        except Exception:
            self.db.rollback()
            raise

    def _move_compaction_markers(self, conversation_id: int, tail: list) -> None:
        """Move the compaction markers the rows among ``tail`` (a turn's
        rows, about to be removed) carry to the trace of the answer before
        the turn's question, where ``/compact`` saves its separator -- or,
        when no answer remains, to the last remaining row whatever its
        sender: the thread keeps the summary, so the boundary must survive.
        Appended AFTER the events that row already carries, so the latest
        compaction's event stays the one the zone rule reads
        (``truncation.summarized_zone_boundary_row_id``). Each moved copy is
        stamped with where this deletion starts
        (``COMPACTION_REMOVED_FROM = tail[0].id``): when the truncation
        deletes the row ``kept_from`` names, the zone rule falls back to that
        point -- an absorbed question without an answer row can survive
        after the marker's new row, and every row written later gets a
        greater id, so the point freezes exactly what predates the deletion.
        Flushed with the session, no commit."""
        markers = [
            {**event, COMPACTION_REMOVED_FROM: tail[0].id}
            for row in tail
            for event in (row.trace or [])
            if _is_compaction(event)
        ]
        if not markers:
            return
        previous = self.message_repo.get_last_message(
            conversation_id, sender="llm", before_id=tail[0].id
        ) or self.message_repo.get_last_message(conversation_id, before_id=tail[0].id)
        if previous is not None:
            previous.trace = [*(previous.trace or []), *markers]
        else:
            # Nothing precedes the deleted rows: no surviving row can be in
            # the zone, so there is nothing for the markers to bound and
            # they go -- whatever is written next (a rewritten question, a
            # new turn) gets a higher id and was never absorbed.
            logger.info(
                f"Conversation {conversation_id}: no row precedes the removed rows to "
                f"hold its {len(markers)} compaction marker(s); they go with it"
            )

    # ============ Regenerate an answer (truncation after its source message) ============
    async def refuse_stale_regenerate(
        self, conversation_id: int, payload: ConversationQuery
    ) -> None:
        """Before a regenerate's stream starts: an unknown conversation is
        ``ConversationNotFoundException`` (404); a named message that is no
        user row of it (taken back meanwhile) a 409 ``nothing_to_regenerate``,
        one above the summarized-zone boundary a 409 ``summarized_zone``, one
        without a turn name followed by another message a 409
        ``history_unclear``; nothing is written. The section re-checks under
        the lock. Any other query passes."""
        if not payload.regenerate:
            return
        await run_in_threadpool(self.conversation_repo.get_conversation_by_id, conversation_id)
        reason = await run_in_threadpool(
            self._stale_regenerate_reason, conversation_id, payload.regenerate_user_message_id
        )
        if reason is not None:
            raise regenerate_conflict(reason)

    def _stale_regenerate_reason(self, conversation_id: int, message_id: int) -> Optional[str]:
        source = self.db.get(Message, message_id)
        if source is None or source.conversation_id != conversation_id or source.sender != "user":
            return NOTHING_TO_REGENERATE
        return self._regenerate_refusal(
            self.message_repo.get_messages_by_conversation(conversation_id), source
        )

    @staticmethod
    def _regenerate_refusal(rows, source) -> Optional[str]:
        """Why the answer to the user row ``source`` cannot be regenerated,
        from the conversation's ``rows`` (insertion order), or None: above the
        summarized-zone boundary (``summarized_zone``, the edit's rule); stored
        without a turn name and followed by another message
        (``history_unclear``: such a row is matched with the thread by its
        text, from the end, as the last message only)."""
        if in_summarized_zone(rows, source.id):
            return SUMMARIZED_ZONE
        if source.client_turn_id is None and any(
            row.sender == "user" and row.id > source.id for row in rows
        ):
            return HISTORY_UNCLEAR
        return None

    async def _take_back_for_regenerate(
        self,
        conversation_id: int,
        turn: asyncio.Event,
        section: Optional[asyncio.Event],
        message_id: int,
        client_turn_id: str,
        adopt_question,
    ) -> tuple[StoredQuestion, bool]:
        """Truncate the conversation at the named message (the user row
        ``message_id``, the answer's source message): it and everything after
        it -- later messages included -- leave both stores, and the message
        is written again, word for word, as the new turn ``client_turn_id``;
        returns the message to send again (``regenerate.rebuild``) and
        whether the conversation holds messages before it.
        ``adopt_question`` is called with the new row's id as soon as it is
        committed.

        The edit's truncation (``_truncation_section``: the same exclusive
        section, waits, bounds, pending key and deletion of the older
        checkpoints). Refused with ``StateConflictException``
        (``regenerate_conflict``), nothing written: an earlier turn or
        section still open past the bounded waits (``turn_in_progress``); the
        message gone or no user row (``nothing_to_regenerate``); above the
        summarized-zone boundary (``summarized_zone``, the edit's rule); a row
        without a turn name that is not the last message, or one the thread
        cannot be aligned with (``history_unclear``)."""
        return await self._truncation_section(
            conversation_id,
            turn,
            section,
            regenerate_conflict,
            lambda written: self._regenerate_rewrite(
                conversation_id, message_id, client_turn_id, adopt_question, written
            ),
        )

    async def _truncation_section(
        self,
        conversation_id: int,
        turn: asyncio.Event,
        section: Optional[asyncio.Event],
        conflict,
        rewrite,
    ):
        """Run ``rewrite(written)`` -- a truncation's writes -- in the
        conversation's exclusive section, and return what it returns.

        The section is the one the turn registered together with itself
        (``ConversationTurns.begin_section``): it waits for the work
        registered before the turn only, and everything registered after the
        turn -- a title, a compaction, a query -- waits for the section. A
        conversation being deleted is ``ConversationNotFoundException``; an
        earlier turn, compaction or rewrite still open past the bounded waits
        is refused ``conflict(TURN_IN_PROGRESS)`` (it could write after the
        rewrite), a backend that began stopping meanwhile ``TurnStopped``:
        nothing written. The writes run to their end whatever cancellation is
        in flight (``wait_shielded``); ``rewrite`` records a thread write in
        ``written``.

        Once the section is over, when the thread was written: the pending
        key (``erudi_pending_truncation``, set with the thread write) is
        cleared when the table committed -- out of the section, so its bound
        stays ``OPEN_WORK_WAIT_S`` plus one thread write; a clear that fails
        is one WARNING, the next gesture or turn clears it
        (``_settle_pending_truncation``) -- and the thread's older
        checkpoints, which still hold what was removed, are deleted
        (``_forget_thread_history``), before the turn runs."""
        written: list = []
        async with conversation_turns.exclusive(
            conversation_id, exclude=turn, section=section
        ) as held:
            if held is None:
                raise ConversationNotFoundException(conversation_id)
            # Anything that writes the thread or the rows: a turn, a
            # compaction, another rewrite.
            if conversation_turns.open_before(conversation_id, turn):
                raise conflict(TURN_IN_PROGRESS)
            stop = conversation_turns.stop_of(turn)
            if stop is not None and stop.requested:
                # The backend began stopping while the section waited (#817):
                # nothing is written.
                raise TurnStopped()
            task = asyncio.get_running_loop().create_task(rewrite(written))
            cancelled = await wait_shielded(task)
            if not task.cancelled() and task.exception() is None:
                # A card the removed turn waited on goes with it.
                supersede = asyncio.get_running_loop().create_task(
                    approvals.settle(
                        self.db, self.runner, conversation_id, approvals.CAUSE_SUPERSEDED
                    )
                )
                cancelled = await wait_shielded(supersede) or cancelled
                if not supersede.cancelled() and supersede.exception() is not None:
                    logger.error(
                        f"Could not drop the approval card of the rewritten turn of "
                        f"conversation {conversation_id}",
                        exc_info=supersede.exception(),
                    )
        if written:
            if not task.cancelled() and task.exception() is None:
                # The table is committed: the pending key has done its work.
                # Cleared out of the section, run to its end whatever
                # cancellation is in flight (a Stop right after the rewrite
                # must not leave a stale key); a clear that fails leaves the
                # key for the next gesture or turn, which deletes nothing
                # (its target is gone).
                clear = asyncio.get_running_loop().create_task(
                    self._clear_pending_after_commit(conversation_id)
                )
                cancelled = await wait_shielded(clear) or cancelled
            cancelled = await self._forget_thread_history(conversation_id) or cancelled
        if cancelled:
            raise asyncio.CancelledError()
        return task.result()

    async def _regenerate_rewrite(
        self,
        conversation_id: int,
        message_id: int,
        client_turn_id: str,
        adopt_question,
        written: list,
    ) -> tuple[StoredQuestion, bool]:
        """The body of ``_take_back_for_regenerate``. The message's row stays
        locked from the read to the table's commit. The thread anchor is
        found by identity, never by position: for a row with a turn name,
        the edit's (``truncation.locate_at``: its own question, else the
        first later question that reached the thread, else nothing); for a
        row without one -- the last message only -- the question its text
        aligns with (``regenerate.locate``). Then the edit's two writes
        (``_truncate_and_write``): the thread first, with the pending key;
        the table in one transaction -- the message written again word for
        word, from its record, as the new turn, its star kept; the
        compaction markers of the removed answers moved to the answer
        before -- and the pasted images only the removed rows referenced
        deleted (the message protects its own). The title is left as it is.

        A truncation left half-done is finished first (B-1). When its target
        is this very message (the same regenerate replayed), the repair
        deletes the message's row with the rest: what the row holds is read
        before, and the message is written again from it on the repaired
        state instead of a ``nothing_to_regenerate`` refusal that would lose
        it.
        """
        thread_id = str(conversation_id)
        replayed = await self._pending_target_row(conversation_id, message_id)
        # This gesture holds the conversation alone.
        _pending, repaired = await self._settle_pending_truncation(conversation_id)
        if repaired and replayed is not None:
            # Both stores already end before the message (the thread since
            # the failed rewrite, the table since the repair above): only
            # the message remains to write, and the turn runs on it. A stale
            # key whose work was done never comes here (nothing repaired):
            # replaying on it would write the message a second time.
            stored = rebuild(UserRow.of(replayed), None)
            has_earlier = await run_in_threadpool(self.message_repo.has_messages, conversation_id)
            await run_in_threadpool(
                self._replace_question_rows,
                conversation_id,
                [],
                client_turn_id,
                replayed.content,
                self._regenerated_record(replayed, stored),
                replayed.starred,
                adopt_question,
            )
            logger.info(
                f"Answer to regenerate in conversation {conversation_id} (replayed on a "
                f"repaired truncation): rows_removed=0, thread_messages_removed=0"
            )
            return stored, has_earlier
        try:
            tail, rows, has_earlier = await run_in_threadpool(
                self._lock_regenerate_source, conversation_id, message_id
            )
        except StateConflictException as exc:
            if repaired and (exc.detail or {}).get("reason") == NOTHING_TO_REGENERATE:
                # The repair just deleted rows (the named message may have
                # been among them): "nothing was changed" would be false.
                raise regenerate_conflict(
                    NOTHING_TO_REGENERATE, message=NOTHING_TO_REGENERATE_AFTER_REPAIR_MESSAGE
                )
            raise
        source = tail[0]
        try:
            anchor, reached = self._regenerate_anchor(
                await self.runner.athread_questions(thread_id), tail, rows
            )
            stored = rebuild(UserRow.of(source), reached)
        except BaseException:
            await run_in_threadpool(self.db.rollback)
            raise
        removed = await self._truncate_and_write(
            conversation_id,
            tail,
            anchor,
            client_turn_id,
            source.content,
            self._regenerated_record(source, stored),
            source.starred,
            adopt_question,
            written,
            failure="the answer was not regenerated",
        )
        logger.info(
            f"Answer to regenerate in conversation {conversation_id}: rows_removed={len(tail)}, "
            f"thread_messages_removed={removed}"
        )
        return stored, has_earlier

    async def _pending_target_row(self, conversation_id: int, message_id: int):
        """What the user row ``message_id`` holds (its content, record, star
        and turn name, detached from the session) when it is the target of
        the thread's pending truncation key, else None: read before the
        entry's repair deletes the row."""
        if self.checkpointer is None:
            return None
        pending = await self.runner.apending_truncation(str(conversation_id))
        if not pending or pending.get("message_id") != message_id:
            return None

        def read():
            row = self.db.get(Message, message_id)
            if row is None or row.conversation_id != conversation_id or row.sender != "user":
                return None
            return SimpleNamespace(
                content=row.content,
                attachments=row.attachments,
                starred=row.starred,
                client_turn_id=row.client_turn_id,
            )

        return await run_in_threadpool(read)

    @staticmethod
    def _regenerated_record(row, stored: StoredQuestion) -> dict:
        """The record the regenerated row keeps: its own, word for word; a
        row stored before the record existed gets the record of the message
        this regenerate sends (``regenerate.rebuild``), so the next
        regenerate sends the same."""
        if row.attachments is not None:
            return dict(row.attachments)
        return question_record(
            stored.question, len(stored.image_paths), stored.image_paths, stored.attachment_paths
        )

    def _lock_regenerate_source(self, conversation_id: int, message_id: int) -> tuple:
        """The named message's rows (``get_question_tail``, its user row
        locked until the table's commit), the conversation's rows, and
        whether any row precedes it. Refused (lock released): a message that
        is gone or no user row (``nothing_to_regenerate``), and the reasons
        of ``_regenerate_refusal``."""
        try:
            tail = self.message_repo.get_question_tail(conversation_id, message_id)
            if not tail:
                raise regenerate_conflict(NOTHING_TO_REGENERATE)
            rows = self.message_repo.get_messages_by_conversation(conversation_id)
            reason = self._regenerate_refusal(rows, tail[0])
            if reason is not None:
                raise regenerate_conflict(reason)
            return tail, rows, any(row.id < tail[0].id for row in rows)
        except Exception:
            self.db.rollback()
            raise

    @staticmethod
    def _regenerate_anchor(thread, tail: list, rows: list) -> tuple:
        """The thread question a regenerate of ``tail[0]`` truncates from
        (None: the thread is not written) and the message's own copy in the
        thread (None when it never reached it). ``thread`` is
        ``AgentRunner.athread_questions``; ``rows`` the conversation's rows."""
        source = tail[0]
        if source.client_turn_id is not None:
            try:
                anchor = locate_at(
                    thread,
                    source.client_turn_id,
                    [row.client_turn_id for row in tail[1:] if row.sender == "user"],
                )
            except StateConflictException as exc:
                # The edit's refusal, with the regenerate's own line.
                raise regenerate_conflict(
                    (exc.detail or {}).get("reason", HISTORY_UNCLEAR)
                ) from None
            reached = next((q for q in thread if q.id == source.client_turn_id), None)
            return anchor, reached
        # Stored without a turn name: the last message (``_regenerate_refusal``),
        # found by aligning the thread's questions with the rows by their text.
        reached = locate(
            thread,
            [UserRow.of(row) for row in rows if row.sender == "user" and row.id <= source.id],
        )
        return (reached.id if reached is not None else None), reached

    async def _truncate_and_write(
        self,
        conversation_id: int,
        tail: list,
        anchor: Optional[str],
        client_turn_id: str,
        content: str,
        record: dict,
        starred: bool,
        adopt_question,
        written: list,
        *,
        failure: str,
    ) -> int:
        """The two writes of a truncation at the user row ``tail[0]`` (an
        edit, a regenerate), whose row lock the caller holds; returns how
        many thread messages were removed. ``failure`` is what the gesture
        did not do, said in the error of a thread write past its bound.

        The thread first, from the question ``anchor`` and every message
        after it (``AgentRunner.atruncate_thread``; nothing at all when
        ``anchor`` is None -- the table write alone is atomic, no key is
        needed), with ``erudi_pending_truncation`` in the same checkpoint:
        the target's identity and the repair's ceiling, ``tail[-1].id`` (rows
        written after this, by a writer that could not repair first, are in
        the thread and must survive a repair); a thread write is recorded in
        ``written``. A thread write that fails releases the row lock, the
        table untouched. Then the table, in one transaction
        (``_replace_question_rows``), and the pasted images only the removed
        rows referenced are deleted: the new row protects the ones it shows
        again."""
        target = tail[0]
        try:
            removed = (
                await self.runner.atruncate_thread(
                    str(conversation_id),
                    anchor,
                    pending={
                        "message_id": target.id,
                        "client_turn_id": target.client_turn_id,
                        "ceiling": tail[-1].id,
                    },
                    failure=failure,
                )
                if anchor is not None
                else 0
            )
        except BaseException:
            await run_in_threadpool(self.db.rollback)
            raise
        if removed:
            written.append(removed)
        images = await run_in_threadpool(
            self._replace_question_rows,
            conversation_id,
            tail,
            client_turn_id,
            content,
            record,
            starred,
            adopt_question,
        )
        if images:
            await run_in_threadpool(self._remove_pasted_images, conversation_id, images)
        return removed

    def _replace_question_rows(
        self,
        conversation_id: int,
        tail: list,
        client_turn_id: str,
        content: str,
        record: dict,
        starred: bool,
        adopt_question,
    ) -> list[PastedImage]:
        """Delete the rows ``tail`` (a user row and every row after it) and
        write the message ``content`` (its record ``record``, starred or not)
        in their place as the turn ``client_turn_id``, in one transaction:
        the conversation never shows a moment without a message there. The
        compaction markers the removed answers carry move to the answer
        before. Commits, then hands the new row's id to ``adopt_question``,
        with the ids of the messages still queued at the commit (none of
        them slips into this turn's answer, as for a send).
        Returns the pasted images the removed rows referenced (the caller
        removes the ones nothing references any more)."""
        try:
            images = self._pasted_images_in_rows(tail)
            self._move_compaction_markers(conversation_id, tail)
            self.message_repo.delete_messages(tail)
            message = self.message_repo.create_message(
                conversation_id=conversation_id,
                sender="user",
                content=content,
                client_turn_id=client_turn_id,
                attachments=record,
            )
            message.starred = starred
            question_id = message.id
            self.conversation_repo.update_last_message_time(conversation_id)
            queued = self.queue_repo.ids_for(conversation_id)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        adopt_question(question_id, queued)
        return images

    # ============ Edit a message (truncation of both stores) ============
    async def refuse_stale_edit(self, conversation_id: int, payload: ConversationQuery) -> None:
        """Before an edit's stream starts: an unknown conversation is
        ``ConversationNotFoundException`` (404); a named message that is no
        user row of it a 409 ``nothing_to_edit``, one above the
        summarized-zone boundary a 409 ``summarized_zone``, one without a
        turn name a 409 ``history_unclear``; nothing is written. The section
        re-checks under the lock. Any other query passes."""
        if payload.edit_of_message_id is None:
            return
        await run_in_threadpool(self.conversation_repo.get_conversation_by_id, conversation_id)
        reason = await run_in_threadpool(
            self._stale_edit_reason, conversation_id, payload.edit_of_message_id
        )
        if reason is not None:
            raise edit_conflict(reason)

    def _stale_edit_reason(self, conversation_id: int, message_id: int) -> Optional[str]:
        target = self.db.get(Message, message_id)
        if target is None or target.conversation_id != conversation_id or target.sender != "user":
            return NOTHING_TO_EDIT
        rows = self.message_repo.get_messages_by_conversation(conversation_id)
        if in_summarized_zone(rows, target.id):
            return SUMMARIZED_ZONE
        if target.client_turn_id is None:
            return HISTORY_UNCLEAR
        return None

    async def _truncate_for_edit(
        self,
        conversation_id: int,
        turn: asyncio.Event,
        section: Optional[asyncio.Event],
        payload: ConversationQuery,
        attachments,
        adopt_question,
    ) -> bool:
        """Remove the named message (the user row ``edit_of_message_id``) and
        everything after it from both stores, and write the edited message as
        the new turn ``client_turn_id``; returns whether the conversation
        holds messages before it. ``adopt_question`` is called with the new
        row's id as soon as it is committed.

        Runs in the conversation's exclusive section, registered with the
        turn, like a regenerate's (``_truncation_section``: same waits, same
        ``turn_in_progress`` refusal of earlier work still open, same
        shielded writes, same clear of the pending key and deletion of the
        older checkpoints once the section is over). Refused with
        ``StateConflictException`` (``truncation.edit_conflict``), nothing
        written: the message gone or no user row (``nothing_to_edit``); above
        the summarized-zone boundary (``summarized_zone``, decided on the
        row's position in the table: a question that never reached the thread
        but sits below the boundary stays editable); without a turn name, or
        unalignable with the thread (``history_unclear``).

        The writes are a regenerate's (``_truncate_and_write``): the thread
        first, with ``erudi_pending_truncation`` set in the same checkpoint;
        the table in one transaction (the tail deleted, the edited message
        inserted: the conversation never shows a moment without a message
        there); the key cleared after the section. A truncation left
        half-done is finished first; when its target is this very message
        (the same edit replayed), the edit goes on from the repaired state
        instead of a ``nothing_to_edit`` refusal. The new row starts
        unstarred (editing drops the star); the title is never touched; the
        pasted images only the removed rows referenced are deleted after the
        commit -- the new row protects the ones it reuses.
        """
        return await self._truncation_section(
            conversation_id,
            turn,
            section,
            edit_conflict,
            lambda written: self._edit_rewrite(
                conversation_id, payload, attachments, adopt_question, written
            ),
        )

    async def _clear_pending_after_commit(self, conversation_id: int) -> None:
        """Clear the pending key once a truncation's table write (an edit's, a
        regenerate's) is committed, with the out-of-section bound (nothing
        waits on it; it may queue behind #815 prune batches); a failure is
        one WARNING, never the gesture's."""
        try:
            await self.runner.aclear_pending_truncation(
                str(conversation_id), timeout=PENDING_CLEAR_SETTLED_TIMEOUT_S
            )
        except Exception:
            logger.warning(
                f"Conversation {conversation_id}: the pending-truncation key could "
                f"not be cleared after the truncation; the next gesture or turn clears it",
                exc_info=True,
            )

    async def _edit_rewrite(
        self, conversation_id: int, payload: ConversationQuery, attachments, adopt_question, written
    ) -> bool:
        """The body of ``_truncate_for_edit``."""
        thread_id = str(conversation_id)
        message_id = payload.edit_of_message_id
        await run_in_threadpool(self.conversation_repo.get_conversation_by_id, conversation_id)
        pending, repaired = await self._settle_pending_truncation(conversation_id)
        content = self._user_display_content(
            payload.question, payload.images, payload.image_paths or [], attachments.paths
        )
        record = question_record(
            payload.question, len(payload.images or []), payload.image_paths, attachments.paths
        )
        if repaired and pending is not None and pending.get("message_id") == message_id:
            # The same edit replayed on the target of the pending key, whose
            # stale rows the repair above just deleted: only the edited
            # message remains to write, and the turn runs on the repaired
            # state. A stale key whose work was already done never comes
            # here: replaying on it would append the message a second time.
            has_earlier = await run_in_threadpool(self.message_repo.has_messages, conversation_id)
            await run_in_threadpool(
                self._replace_question_rows,
                conversation_id,
                [],
                payload.client_turn_id,
                content,
                record,
                False,
                adopt_question,
            )
            logger.info(
                f"Message edited in conversation {conversation_id} (replayed on a repaired "
                f"truncation): rows_removed=0, thread_messages_removed=0"
            )
            return has_earlier
        try:
            tail, has_earlier = await run_in_threadpool(
                self._lock_edit_target, conversation_id, message_id
            )
        except StateConflictException as exc:
            if repaired and (exc.detail or {}).get("reason") == NOTHING_TO_EDIT:
                # The repair just deleted rows: "nothing was changed" would
                # be false.
                raise edit_conflict(NOTHING_TO_EDIT, message=NOTHING_TO_EDIT_AFTER_REPAIR_MESSAGE)
            raise
        try:
            anchor = locate_at(
                await self.runner.athread_questions(thread_id),
                tail[0].client_turn_id,
                [row.client_turn_id for row in tail[1:] if row.sender == "user"],
            )
        except BaseException:
            await run_in_threadpool(self.db.rollback)
            raise
        # Editing drops the star: the new row starts unstarred.
        removed = await self._truncate_and_write(
            conversation_id,
            tail,
            anchor,
            payload.client_turn_id,
            content,
            record,
            False,
            adopt_question,
            written,
            failure="the message was not edited",
        )
        logger.info(
            f"Message edited in conversation {conversation_id}: rows_removed={len(tail)}, "
            f"thread_messages_removed={removed}"
        )
        return has_earlier

    def _lock_edit_target(self, conversation_id: int, message_id: int) -> tuple[list, bool]:
        """The edited message's rows (``get_question_tail``, its user row
        locked until the table's commit) and whether any row precedes it.
        Refused (lock released): a message that is gone or no user row
        (``nothing_to_edit``), one above the summarized-zone boundary
        (``summarized_zone``), one without a turn name (``history_unclear``)."""
        try:
            tail = self.message_repo.get_question_tail(conversation_id, message_id)
            if not tail:
                raise edit_conflict(NOTHING_TO_EDIT)
            rows = self.message_repo.get_messages_by_conversation(conversation_id)
            if in_summarized_zone(rows, tail[0].id):
                raise edit_conflict(SUMMARIZED_ZONE)
            if tail[0].client_turn_id is None:
                raise edit_conflict(HISTORY_UNCLEAR)
            return tail, any(row.id < tail[0].id for row in rows)
        except Exception:
            self.db.rollback()
            raise

    async def _settle_pending_truncation(
        self, conversation_id: int, *, cache_clean: bool = True
    ) -> tuple[Optional[dict], bool]:
        """Finish the truncation an edit or a regenerate left half-done (B-1), from the
        thread's ``erudi_pending_truncation`` key; returns the key's value
        (None when there was none) and whether this call deleted the target's
        stale rows. Run where no gesture can be writing the conversation
        alongside it: the entry of every gesture (edit, regenerate,
        take-back), the start of a turn, and the queue settle, before any of
        them writes anything; only a caller that holds the conversation
        alone past its bounded waits caches a clean read (``cache_clean``).

        The predicate is the key's target row: still there, the table was
        never written -- the target's rows up to the key's ceiling (the
        conversation's greatest row id when the thread was truncated) are
        deleted, one WARNING (the app finishing on its own what the gesture's
        already-logged failure left), and the key is cleared; rows above the
        ceiling were written since, by a writer that could not repair first,
        and stay -- they are in the thread. A target gone means the table was
        written and only the clear had failed: the key is cleared, nothing is
        deleted. The pasted images of the deleted rows are left on disk: a
        replayed edit or regenerate may reuse them, and a conversation delete
        cleans its folder."""
        if self.checkpointer is None:
            return None, False
        pending = await self.runner.apending_truncation(
            str(conversation_id), cache_clean=cache_clean
        )
        if not pending:
            return None, False
        doomed = await run_in_threadpool(
            self._pending_truncation_rows,
            conversation_id,
            pending.get("message_id"),
            pending.get("ceiling"),
        )
        if doomed:
            logger.warning(
                f"Conversation {conversation_id}: a truncation (an edit or a regenerate) had "
                f"removed the thread side but not the table's (the gesture had not happened); "
                f"finishing it now: rows_removed={len(doomed)}"
            )
            await run_in_threadpool(self._finish_truncation_rows, conversation_id, doomed)
        else:
            logger.info(
                f"Conversation {conversation_id}: a pending-truncation key whose work was "
                f"done is cleared; nothing is removed"
            )
            # The lookups above opened a transaction (and a row lock when the
            # target exists without a ceiling): released, nothing written.
            await run_in_threadpool(self.db.rollback)
        try:
            await self.runner.aclear_pending_truncation(str(conversation_id))
        except Exception:
            logger.warning(
                f"Conversation {conversation_id}: the pending-truncation key could not be "
                f"cleared; the next gesture or turn clears it",
                exc_info=True,
            )
        return pending, bool(doomed)

    def _pending_truncation_rows(self, conversation_id: int, message_id, ceiling) -> list:
        """The rows a half-done truncation removed from the thread: the
        pending target's rows (its user row locked) up to the key's ceiling,
        or ``[]``. A key without a ceiling deletes nothing (never written by
        the app; cleared all the same)."""
        if message_id is None or ceiling is None:
            return []
        try:
            tail = self.message_repo.get_question_tail(conversation_id, message_id)
            return [row for row in tail if row.id <= ceiling]
        except Exception:
            self.db.rollback()
            raise

    def _finish_truncation_rows(self, conversation_id: int, tail: list) -> None:
        """Delete the rows a half-done truncation left behind; commit."""
        try:
            self._move_compaction_markers(conversation_id, tail)
            self.message_repo.delete_messages(tail)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    async def warn_pending_truncation(self, conversation_id: int) -> None:
        """Say -- once per pending key, never writing anything -- that the
        conversation holds rows a half-done truncation already removed from
        the thread (``GET /{id}/fetch_messages`` detects, the next gesture or
        turn repairs). A read can run alongside a gesture: detection only,
        and only while no work is open on the conversation -- an edit or a
        regenerate in flight shows its key with its target still present
        between its two writes, which is not a defect (and its own flow
        clears or repairs it)."""
        if self.checkpointer is None:
            return
        if conversation_turns.open_work(conversation_id):
            return
        try:
            pending = await self.runner.apending_truncation(str(conversation_id))
        except Exception:
            # A read-only diagnostic never fails the fetch; the state read
            # failing would fail the next turn, which reports it.
            logger.debug(
                f"Conversation {conversation_id}: the pending-truncation key could not be read",
                exc_info=True,
            )
            return
        if not pending:
            return
        # By the target row: a row stored before turn ids existed has none.
        key = (conversation_id, pending.get("message_id"))
        if key in _PENDING_TRUNCATION_WARNED:
            return
        target_exists = await run_in_threadpool(
            lambda: self.db.query(Message.id)
            .filter(
                Message.id == pending.get("message_id"),
                Message.conversation_id == conversation_id,
            )
            .first()
            is not None
        )
        if not target_exists:
            return
        if len(_PENDING_TRUNCATION_WARNED) > 256:
            # Bounded: the keys are one per crashed rewrite, so this never fills
            # in practice; a cleared set warns a key once more at worst.
            _PENDING_TRUNCATION_WARNED.clear()
        _PENDING_TRUNCATION_WARNED.add(key)
        logger.warning(
            f"Conversation {conversation_id}: rows below message {pending.get('message_id')} "
            f"were removed from the model's memory by an edit or a regenerate whose "
            f"truncation did not finish; the next gesture or turn finishes it"
        )

    # ===================== Streaming generation =====================
    def _retrieve_kb_excerpts(self, llm: Llm, query: str) -> list[KbExcerpt]:
        """Adaptive KB excerpts for this question, or [] (no KB / disabled / error).

        A retrieval failure degrades to no-context instead of erroring — a
        broken vector store must not sink an ongoing conversation.
        """
        if not llm.is_attached_to_kb:
            return []

        strategy = get_prompting_strategy(prompting_size(llm))
        if not strategy.get("use_kb_context", False):
            return []

        try:
            return retrieve_kb_excerpts(query, llm.kb_id, token_budget=strategy["kb_token_budget"])
        except EmbeddingModelMissingException:
            # A state the interface owns (#594 banner/gate), not a per-turn
            # warning: the turn is answered without the documents.
            logger.info(
                f"KB retrieval skipped: the embedding model is not downloaded "
                f"(kb_id={llm.kb_id})"
            )
            return []
        except Exception as e:
            # Degraded, not failed: the turn is answered without the excerpts.
            logger.warning(
                f"KB retrieval failed for kb {llm.kb_id} (llm {getattr(llm, 'id', '?')}); "
                f"continuing without context: {e}",
                exc_info=True,
            )
            return []

    async def refuse_reused_turn_id(
        self, conversation_id: int, client_turn_id: Optional[str]
    ) -> None:
        """Refuse a query whose ``client_turn_id`` already names a turn of the
        conversation, before its stream starts: a 409 (``reason:
        turn_id_reused``), nothing written. A reused name would replace the
        earlier question in place in the thread (``add_messages`` replaces by
        id) and give the table two questions for one turn."""
        if client_turn_id is None:
            return
        if await run_in_threadpool(
            self.message_repo.has_client_turn_id, conversation_id, client_turn_id
        ):
            raise StateConflictException(
                "This message was already sent in this conversation.",
                status_code=409,
                detail={"reason": TURN_ID_REUSED},
            )

    async def refuse_gone_queue_item(self, conversation_id: int, queue_id: Optional[str]) -> None:
        """Refuse a query whose ``queue_id`` names no message queued in the
        conversation, before its stream starts: a 409 (``reason:
        queue_item_gone``), nothing written. The message was sent already,
        put back by the settle or deleted: sending it would write it twice."""
        if queue_id is None:
            return
        if not await run_in_threadpool(self._is_queued, conversation_id, queue_id):
            raise StateConflictException(
                "This queued message was already sent or put back in the conversation.",
                status_code=409,
                detail={"reason": QUEUE_ITEM_GONE},
            )

    def _is_queued(self, conversation_id: int, queue_id: str) -> bool:
        item = self.queue_repo.get(queue_id)
        return item is not None and item.conversation_id == conversation_id

    @staticmethod
    def _queue_item_gone_event() -> dict:
        """The stream's refusal of a queued message no longer queued."""
        return {
            "t": "error",
            "text": QUEUE_ITEM_GONE_MESSAGE,
            "refused": QUEUE_ITEM_GONE,
            "request_id": get_request_id(),
        }

    async def query_and_respond_stream(
        self,
        conversation_id: int,
        payload: ConversationQuery,
    ) -> AsyncGenerator[str, None]:
        """The turn of ``_stream_turn``, registered as work on the
        conversation from its first statement to its last persistence
        (``src.domains.conversations.turns``): a delete waits for it to end.

        A conversation being deleted takes no new turn, and neither does a
        backend that is stopping (#817): the stream is the ``error`` event
        and ``done`` (no ids), and nothing is written.
        """
        if conversation_turns.is_stopping():
            yield _ndjson(_stopping_refusal(conversation_id))
            yield _ndjson(_done_event(None, None))
            return
        turn = conversation_turns.begin(conversation_id)
        if turn is None:
            # The user left it (an ephemeral conversation) or deleted it: an
            # outcome the client asked for, not a defect.
            logger.info(f"Query refused: conversation {conversation_id} is being deleted")
            yield _ndjson({"t": "error", "text": ERROR_MESSAGE, "request_id": get_request_id()})
            yield _ndjson(_done_event(None, None))
            return
        # A regenerate or an edit rewrites the conversation: its exclusive
        # section is registered with the turn, before anything can come
        # between them.
        section = (
            conversation_turns.begin_section(conversation_id)
            if payload.regenerate or payload.edit_of_message_id is not None
            else None
        )
        try:
            # ``aclosing``: closing this generator closes the turn's first, so
            # its ``finally`` (the persistence) has run when the turn ends.
            async with contextlib.aclosing(
                self._stream_turn(conversation_id, payload, turn, section)
            ) as lines:
                async for line in lines:
                    yield line
        finally:
            if section is not None:
                conversation_turns.end(conversation_id, section)
            conversation_turns.end(conversation_id, turn)

    async def _stream_turn(
        self,
        conversation_id: int,
        payload: ConversationQuery,
        turn: asyncio.Event,
        section: Optional[asyncio.Event] = None,
        resume: Optional[ResumedTurn] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the agent's turn as NDJSON events (``application/x-ndjson``).

        The turn first waits for the conversation's work registered before it
        (``turn``, its own registration, is left out) to end, bounded
        (``ConversationTurns.wait_for_open``): a stopped turn still persisting
        its answer, a title, or the settle of its queued messages. Its
        question is written after theirs, so the rows keep the order of the
        exchanges.

        A turn that sends a queued message (``payload.queue_id``) deletes it
        from the queue in the transaction that writes its question
        (``_persist_user_message``). A queued message no longer queued -- seen
        once the earlier work has ended, or by that transaction -- is refused
        like a reused turn id, before anything is written: an ``error`` event
        with ``refused: "queue_item_gone"``, then ``done`` without ids.

        A regenerate (``payload.regenerate``) writes no new question: the
        named question and everything after it leave both stores and the
        question is written again under the turn's name
        (``_take_back_for_regenerate``), then runs as sent -- its words, the
        images and documents its send attached, read again -- through the
        same pipeline. A refused regenerate is an ``error`` event carrying
        ``refused`` (``regenerate.REFUSAL_MESSAGES``), then ``done`` with no
        ids, and nothing is written.

        One JSON object per line: ``turn`` (the question is persisted:
        ``user_message_id``, and the ``client_turn_id`` the request carried or
        null), ``answer`` (streamed answer text), ``thinking``
        (streamed reasoning), ``tool_call`` / ``tool_result`` (agent activity),
        ``compaction`` (#614: ``phase: "start"`` while earlier messages are being
        summarized, ``phase: "done"`` with ``summarized``, ``reason`` and ``summary``
        once they were), ``user_injected`` (the messages sent meanwhile that
        slipped into the answer at a tool boundary, #798: rows of their own,
        committed before the event; wire only), ``memory_reload``
        (the model reloads; ``reason`` says why: ``memory`` the memory brake
        unloaded or restarted it, ``idle`` the idle delay unloaded it,
        ``manual`` the user did) / ``memory_warning`` (this
        machine's memory), ``error`` (the mapped ERROR
        sentinel), then a terminal ``done`` (#90) carrying ``user_message_id``
        and ``assistant_message_id``, each null when that row was not written.

        The answer text is accumulated exactly as before and persisted as the
        assistant message ``content``; thinking, tool and compaction-``done``
        events are collected into an ordered ``trace`` (capped, drop-oldest,
        compactions pinned) and persisted alongside so the panel and the
        compaction marker replay on reload. ``compaction`` ``start`` and the
        memory events reach the wire only. Persists the user message up front (so
        it shows immediately); the agent restores prior history from the
        checkpointer.

        Error mapping (#252/#225-D4): the runner yields its curated error as an
        ``answer`` event carrying the ERROR sentinel. Here that answer is (a) still
        appended to ``assistant_response`` so the persisted content is byte-for-byte
        the pre-#90 error turn, and (b) re-framed on the wire as an ``error`` event
        (the frontend renders the red bubble from ``error`` as it did from the
        sentinel substring). Error turns persist only their compaction, error_detail and
        curated_error events (the compaction is checkpointed even when the model call then
        fails).

        A turn the client leaves (Stop, a closed window: the stream is
        cancelled or closed before ``done``) persists what it has in its
        ``finally``: the answer text streamed so far with its trace, or, when
        the model had written no answer text yet, ``INTERRUPTED_ANSWER_MESSAGE``
        -- the line the runner's thread closure writes -- after any notice,
        with the trace (reasoning, tool steps, compactions) kept. An assistant
        row is only ever written after its user row, and only while that row
        exists: a turn left before its question was persisted (waiting for
        the earlier work, reading its attachments) writes nothing, and
        neither does one whose question was taken back meanwhile
        (``retract_turn``).

        A turn the backend stops (#817: the engine switch, a quit; its
        ``TurnStop``, requested by ``ConversationTurns.interrupt_turns``) ends
        the same way, by itself: the runner gets the cancellation a Stop
        delivers and closes the turn in the thread, the answer is persisted
        like a Stop's, and the stream still ends on ``done`` with both ids. A
        turn the backend began stopping before its question was written
        writes nothing: the ``error`` event, then ``done`` without ids.

        A step whose rules ask the user pauses the turn (#902): the stream
        sends ``approval_request`` (the card, also in the trace) and ``done``;
        the answer row holds ``APPROVAL_PENDING_MESSAGE`` and the card's rows
        name it. A card waiting when a new question comes is refused first
        (``approvals.settle``). ``resume`` runs a paused turn again from its
        card's answer (``answer_approval``): no question is written, ``turn``
        carries ``resumed: true`` and the paused turn's question id, the
        ``approval_decision`` event comes next, and the answer row of the
        paused turn is continued (its pending line replaced, its trace
        extended) instead of a new one written.
        """
        start_s = time.perf_counter()
        # Local-first policy: log the question content (bounded), never image
        # bytes — only their count and encoded size.
        image_note = ""
        if payload.images:
            total_b64_chars = sum(len(url) for url in payload.images)
            image_note = f", images={len(payload.images)} ({total_b64_chars} base64 chars)"
        if payload.attachments:
            image_note += f", attachments={len(payload.attachments)}"
        if resume is not None:
            logger.info(
                f"Resuming the paused turn of conversation {conversation_id} "
                f"(approval {resume.approval_id}: {resume.decision.get('decision')})"
            )
        elif payload.regenerate:
            logger.info(
                f"Regenerating the answer to message {payload.regenerate_user_message_id} "
                f"of conversation {conversation_id}"
            )
        elif payload.edit_of_message_id is not None:
            logger.info(
                f"Editing message {payload.edit_of_message_id} of conversation "
                f"{conversation_id}{image_note}: {truncate_for_log(payload.question, 2000)}"
            )
        else:
            logger.info(
                f"Processing query for conversation {conversation_id}{image_note}: "
                f"{truncate_for_log(payload.question, 2000)}"
            )
        if not payload.regenerate and payload.edit_of_message_id is None:
            # A regenerate and an edit wait in their exclusive section
            # instead, once (``_take_back_for_regenerate``,
            # ``_truncate_for_edit``): two waits in a row would let them
            # outlast what the work after them waits for the section.
            await conversation_turns.wait_for_open(conversation_id, exclude=turn)
        stop = conversation_turns.stop_of(turn)
        if stop.requested:
            # The backend began stopping while the turn waited (#817): it
            # writes nothing -- no question, no queued message consumed, no
            # regenerate taken back.
            yield _ndjson(_stopping_refusal(conversation_id))
            yield _ndjson(_done_event(None, None))
            return
        if payload.client_turn_id is not None and await run_in_threadpool(
            self.message_repo.has_client_turn_id, conversation_id, payload.client_turn_id
        ):
            # The earlier turn of that name wrote its question after the
            # endpoint looked (``refuse_reused_turn_id``): the same refusal,
            # on the stream, still before anything is written.
            logger.info(
                f"Query refused: its turn id was already used in conversation {conversation_id}"
            )
            yield _ndjson(
                {
                    "t": "error",
                    "text": TURN_ID_REUSED_MESSAGE,
                    "refused": TURN_ID_REUSED,
                    "request_id": get_request_id(),
                }
            )
            yield _ndjson(_done_event(None, None))
            return
        if payload.queue_id is not None and not await run_in_threadpool(
            self._is_queued, conversation_id, payload.queue_id
        ):
            # The queued message went after the endpoint looked (the settle
            # put it back, another send took it): refused before anything
            # is written. The write below checks again, atomically.
            logger.info(
                f"Query refused: its queued message is no longer queued in "
                f"conversation {conversation_id}"
            )
            yield _ndjson(self._queue_item_gone_event())
            yield _ndjson(_done_event(None, None))
            return

        if resume is None and not payload.regenerate and payload.edit_of_message_id is None:
            # A truncation an edit left half-done is finished before this
            # turn writes anything (B-1), and before the conversation and its
            # model are loaded: the repair's commit (or its released read)
            # would expire them, and their next attribute read would then hit
            # the database on the event loop. The turn holds the conversation
            # alone here (``wait_for_open`` above; later work waits for it).
            # Work still open past the wait defers the repair, which
            # then waits for the next gesture or turn (safe, the
            # ceiling bounds what it deletes -- a manual compaction has no
            # repair of its own). The writes run to their end whatever
            # cancellation is in flight; a repair failure the cancellation
            # would hide is recorded here.
            if not conversation_turns.open_before(conversation_id, turn):
                settle = asyncio.get_running_loop().create_task(
                    self._settle_pending_truncation(conversation_id)
                )
                absorbed = await wait_shielded(settle)
                failure = None if settle.cancelled() else settle.exception()
                if failure is not None:
                    # The response has started (an NDJSON stream), so no
                    # exception handler will see this: the record is written
                    # here, retrieved from the task whether or not a
                    # cancellation would hide it.
                    logger.error(
                        f"The repair of a half-done truncation of conversation "
                        f"{conversation_id} failed; the turn is refused",
                        exc_info=failure,
                    )
                if absorbed:
                    raise asyncio.CancelledError()
                if failure is not None:
                    yield _ndjson(
                        {
                            "t": "error",
                            "text": ERROR_MESSAGE,
                            "detail": error_detail(failure),
                            "request_id": get_request_id(),
                        }
                    )
                    yield _ndjson(_done_event(None, None))
                    return

            # A card that waits in this conversation is refused by the new
            # message (the composer disables sending while one waits; a
            # second window or an older client still sends): its step is
            # closed in the thread before the question is written after it.
            # Read cheaply first (no thread read on an ordinary send), and
            # done only once the work before this turn has ended: never
            # beside a turn that still writes the thread.
            try:
                if await run_in_threadpool(approvals.needs_settle, self.db, conversation_id):
                    if conversation_turns.open_before(conversation_id, turn):
                        # A conflict the client caused (another window still
                        # works on the conversation): nothing is written.
                        logger.info(
                            f"Query refused: conversation {conversation_id} holds an approval "
                            f"card or an open step while earlier work still runs"
                        )
                        yield _ndjson(
                            {
                                "t": "error",
                                "text": TURN_IN_PROGRESS_MESSAGE,
                                "refused": TURN_IN_PROGRESS,
                                "request_id": get_request_id(),
                            }
                        )
                        yield _ndjson(_done_event(None, None))
                        return
                    await approvals.settle(
                        self.db, self.runner, conversation_id, approvals.CAUSE_NEW_MESSAGE
                    )
            except Exception as exc:
                logger.exception(
                    f"Could not refuse the approval card waiting in conversation "
                    f"{conversation_id}; the turn is refused"
                )
                yield _ndjson(
                    {
                        "t": "error",
                        "text": ERROR_MESSAGE,
                        "detail": error_detail(exc),
                        "request_id": get_request_id(),
                    }
                )
                yield _ndjson(_done_event(None, None))
                return

        try:
            conversation, llm = await run_in_threadpool(
                self._load_conversation_and_llm, conversation_id
            )
            workdir_id, ephemeral = conversation.workdir_id, bool(conversation.ephemeral)
        except Exception as exc:
            # The response has started (an NDJSON stream), so no exception
            # handler will see this: the record is written here.
            logger.exception(f"Failed to load conversation {conversation_id} or its LLM for query")
            # No conversation loaded -> nothing to persist; just surface the error.
            yield _ndjson(
                {
                    "t": "error",
                    "text": ERROR_MESSAGE,
                    "detail": error_detail(exc),
                    "request_id": get_request_id(),
                }
            )
            yield _ndjson(_done_event(None, None))
            return

        assistant_response = ""
        # The model's own answer text (``assistant_response`` less the notices
        # the service puts in front of it): what tells an interrupted turn
        # that had started answering from one that had not.
        model_answer = ""
        trace: list = []
        persisted = False
        user_message_id: Optional[int] = None
        assistant_message_id: Optional[int] = None
        # The card this turn paused on, if it did.
        paused_approval_id: Optional[str] = None

        # The two writes of the turn run in the threadpool, each to its end
        # whatever cancellation is in flight (``_write_shielded``), and record
        # their row id there, as soon as the row is committed: a client that
        # leaves while they run never leaves a question without its answer.
        # The messages already queued when the question is committed: sent
        # before this turn, they never slip into its answer.
        queued_before: frozenset = frozenset()

        def _persist_question(content: str, record: dict) -> None:
            nonlocal user_message_id, queued_before
            user_message_id, queued_before = self._persist_user_message(
                conversation_id, content, payload.client_turn_id, payload.queue_id, record
            )

        def _adopt_question(question_id: int, queued: frozenset) -> None:
            # A regenerate's or an edit's question, written again by its section.
            nonlocal user_message_id, queued_before
            user_message_id, queued_before = question_id, queued

        def _persist_answer(content: str, persist_trace: Optional[list]) -> None:
            nonlocal assistant_message_id
            if resume is not None and resume.assistant_message_id is not None:
                # The paused turn's answer row, continued.
                assistant_message_id = self._continue_assistant_message(
                    conversation_id, resume.assistant_message_id, content, persist_trace
                )
            else:
                assistant_message_id = self._persist_assistant_message(
                    conversation_id, user_message_id, content, persist_trace
                )
            if paused_approval_id is not None and assistant_message_id is not None:
                # The card's rows name the answer its resume continues and
                # the question it answers. A gesture that settled the card
                # before this row existed found nothing to mark: marked now.
                self._attach_approval_answer(
                    conversation_id, paused_approval_id, assistant_message_id, user_message_id
                )
                approvals.mark_if_settled(
                    self.db, conversation_id, paused_approval_id, assistant_message_id
                )

        async def _persist_assistant_once(interrupted: bool = False) -> None:
            # The ``done`` event is the client's refetch signal (#303): the
            # assistant row must be committed before that event goes out, or
            # the refetch races the insert and returns rows without the answer.
            # Idempotent so the finally-block safety net (client disconnect
            # mid-stream) never double-writes: once ``persisted`` is set, the
            # write runs to its end, so the net never skips a write that a
            # cancellation stopped.
            nonlocal persisted
            if persisted:
                return
            persisted = True
            if user_message_id is None:
                # The question was never written (the turn was left before,
                # or writing it failed): no answer without its question.
                return
            content = assistant_response
            prior_trace: list = []
            if resume is not None:
                # The paused row's own text (its notices) leads; its pending
                # line goes.
                head = resume.stored_content.replace(APPROVAL_PENDING_MESSAGE, "").rstrip()
                content = f"{head}\n\n{content}" if head and content.strip() else head + content
                prior_trace = list(resume.stored_trace)
            if paused_approval_id is not None and not model_answer.strip():
                # Paused on a card: the row holds the pending line, never
                # shown (the interface shows the card), as a paragraph of its
                # own after any notice.
                content = (
                    f"{content.rstrip()}\n\n{APPROVAL_PENDING_MESSAGE}"
                    if content.strip()
                    else APPROVAL_PENDING_MESSAGE
                )
            elif interrupted and ERROR_SENTINEL not in content and not model_answer.strip():
                # Left before the model wrote a word: the thread closure's
                # line (``runner._interrupted_answer``), after any notice, so
                # the row is never empty. The thread holds the same line only
                # when the agent had started; a turn stopped before (waiting
                # for the lock, loading the model) left the thread untouched.
                content += INTERRUPTED_ANSWER_MESSAGE
            # An error turn persists only its compactions (checkpointed before
            # the model call failed, so their marker must survive a reload) and
            # the cleaned cause of an unexpected failure or the kind of a curated one.
            if ERROR_SENTINEL in content:
                persist_trace = _cap_trace([e for e in prior_trace + trace if _is_pinned(e)])
            else:
                persist_trace = _cap_trace(prior_trace + trace)
            await _write_shielded(_persist_answer, content, persist_trace)

        question = payload.question
        images = payload.images
        # What its messages carry is copied into the conversation's folder.
        keeper = AttachmentKeeper(workdir_id, ephemeral=ephemeral)
        # The turn's shell, once its plan carries one; its run's mirror goes
        # when the turn ends, however it ends.
        shell_turn = None
        try:
            if resume is not None:
                # No question is written: the paused turn's is adopted.
                _adopt_question(resume.user_message_id, frozenset())
                has_turns = True
                question, images = resume.question, None
                attachments = None
            elif payload.regenerate:
                # The named message and everything after it leave both
                # stores, and the message is written again as this turn
                # (``_take_back_for_regenerate``); then it runs as sent: its
                # images read back from disk, its documents read again.
                try:
                    stored, has_turns = await self._take_back_for_regenerate(
                        conversation_id,
                        turn,
                        section,
                        payload.regenerate_user_message_id,
                        payload.client_turn_id,
                        _adopt_question,
                    )
                except StateConflictException as exc:
                    reason = (exc.detail or {}).get("reason", NOTHING_TO_REGENERATE)
                    logger.info(f"Regenerate refused in conversation {conversation_id}: {reason}")
                    yield _ndjson(
                        {
                            "t": "error",
                            # The exception's own line: a refusal right after
                            # a repair carries its special wording.
                            "text": f"{ERROR_SENTINEL} {exc.message}",
                            "refused": reason,
                            "request_id": get_request_id(),
                        }
                    )
                    yield _ndjson(_done_event(None, None))
                    return
                except TurnStopped:
                    # The backend began stopping while the regenerate waited
                    # in its section (#817): nothing was written.
                    yield _ndjson(_stopping_refusal(conversation_id))
                    yield _ndjson(_done_event(None, None))
                    return
                except ConversationNotFoundException:
                    # Deleted (or left, an ephemeral conversation) meanwhile:
                    # an outcome the client asked for, not a defect.
                    logger.info(
                        f"Regenerate refused: conversation {conversation_id} is being deleted"
                    )
                    yield _ndjson(
                        {"t": "error", "text": ERROR_MESSAGE, "request_id": get_request_id()}
                    )
                    yield _ndjson(_done_event(None, None))
                    return
            elif payload.edit_of_message_id is not None:
                # The edited message's documents and images, copied and read
                # like a normal send's, before anything is written. Blocking
                # parsing -> threadpool.
                payload, attachments = await run_in_threadpool(_keep_attachments, keeper, payload)
                if stop.requested:
                    # Stopped while it read its documents: still nothing written.
                    yield _ndjson(_stopping_refusal(conversation_id))
                    yield _ndjson(_done_event(None, None))
                    return
                # The edited row and everything after it leave both stores,
                # and the edited message takes its place as this turn
                # (``_truncate_for_edit``); then it runs as sent, through the
                # same pipeline.
                try:
                    has_turns = await self._truncate_for_edit(
                        conversation_id, turn, section, payload, attachments, _adopt_question
                    )
                except StateConflictException as exc:
                    reason = (exc.detail or {}).get("reason", NOTHING_TO_EDIT)
                    logger.info(f"Edit refused in conversation {conversation_id}: {reason}")
                    yield _ndjson(
                        {
                            "t": "error",
                            # The exception's own line: a refusal right after
                            # a repair carries its special wording.
                            "text": f"{ERROR_SENTINEL} {exc.message}",
                            "refused": reason,
                            "request_id": get_request_id(),
                        }
                    )
                    yield _ndjson(_done_event(None, None))
                    return
                except TurnStopped:
                    # The backend began stopping while the edit waited in its
                    # section (#817): nothing was written.
                    yield _ndjson(_stopping_refusal(conversation_id))
                    yield _ndjson(_done_event(None, None))
                    return
                except ConversationNotFoundException:
                    # Deleted (or left, an ephemeral conversation) meanwhile:
                    # an outcome the client asked for, not a defect.
                    logger.info(f"Edit refused: conversation {conversation_id} is being deleted")
                    yield _ndjson(
                        {"t": "error", "text": ERROR_MESSAGE, "request_id": get_request_id()}
                    )
                    yield _ndjson(_done_event(None, None))
                    return
            else:
                # Documents attached to this question (#492): copied into the
                # conversation's folder (#890), read there through the KB's
                # DocumentReader and injected as delimited blocks ahead of
                # the user's words. Blocking parsing -> threadpool.
                payload, attachments = await run_in_threadpool(_keep_attachments, keeper, payload)
                # Read BEFORE the user message is persisted: a new conversation
                # shows its first-reply hint, not the idle-reload notice.
                has_turns = await run_in_threadpool(self.message_repo.has_messages, conversation_id)
                if stop.requested:
                    # Stopped while it read its documents: still nothing written.
                    yield _ndjson(_stopping_refusal(conversation_id))
                    yield _ndjson(_done_event(None, None))
                    return
                try:
                    await _write_shielded(
                        _persist_question,
                        self._user_display_content(
                            question,
                            images,
                            payload.image_paths or [],
                            attachments.paths,
                        ),
                        question_record(
                            question, len(images or []), payload.image_paths, attachments.paths
                        ),
                    )
                except _QueueItemGone:
                    # Consumed by another writer between the check above and
                    # this transaction: the question was rolled back with it.
                    logger.info(
                        f"Query refused: its queued message was taken meanwhile in "
                        f"conversation {conversation_id}"
                    )
                    yield _ndjson(self._queue_item_gone_event())
                    yield _ndjson(_done_event(None, None))
                    return
            # The question is persisted: its row id, and the client's name for
            # the turn echoed, before anything else the turn says.
            yield _ndjson(
                {
                    "t": "turn",
                    "user_message_id": user_message_id,
                    "client_turn_id": payload.client_turn_id,
                    **({"resumed": True} if resume is not None else {}),
                }
            )
            if resume is not None:
                # The card's answer opens the resumed answer (wire and
                # trace: the folded line of the card).
                trace.append(resume.decision)
                yield _ndjson(resume.decision)
            if payload.regenerate:
                question = stored.question
                stored = await run_in_threadpool(self._keep_stored, keeper, user_message_id, stored)
                images, image_issues = await run_in_threadpool(
                    _read_stored_images, stored.image_paths
                )
                attachments = await run_in_threadpool(
                    functools.partial(
                        resolve_attachments,
                        list(stored.attachment_paths),
                        readable_in=keeper.folder,
                    )
                )
                attachments = dataclasses.replace(attachments, not_kept=list(keeper.not_kept))
                if image_issues:
                    # Named in the answer's notice like a document that could
                    # not be read.
                    attachments = dataclasses.replace(
                        attachments, issues=[*image_issues, *attachments.issues]
                    )
            if resume is None:
                await run_in_threadpool(
                    functools.partial(
                        self._settle_attachments,
                        conversation_id,
                        keeper,
                        from_composer=not payload.regenerate
                        and payload.edit_of_message_id is None
                        and payload.queue_id is None,
                    )
                )
            starred = await run_in_threadpool(
                self.message_repo.get_starred_messages, conversation_id
            )
            # Derive the turn's mode (plain / systematic-KB / agentic-KB) from
            # the model's tool-calling capability and build the runner bundle
            # (#84). Retrieval is injected so it runs only in systematic mode and
            # keeps the conversation's degrade-to-no-context policy.
            # How much this conversation lets the model deliberate (1.1.2). The
            # conversation OWNS its level, like its web toggle; the plan is
            # resolved against the ARTIFACT's lever, so the same level reaches
            # a gpt-oss and a Qwen2.5 through different mechanisms. Blocking
            # (a template probe may read the tokenizer) -> threadpool.
            effort_plan = await run_in_threadpool(
                plan_reasoning_effort, llm, conversation.reasoning_effort
            )
            # The turn's instructions: the payload's when it carries them (an
            # explicit "" runs without any), else the conversation's stored
            # ones, so a client that sends none never drops them.
            custom_prompt = (
                payload.custom_prompt
                if payload.custom_prompt is not None
                else conversation.custom_prompt or ""
            )
            # A Refuse rule on the knowledge base also stops its systematic
            # retrieval (#902): the model then reads no excerpt of it.
            kb_refused = await run_in_threadpool(self._kb_retrieval_refused, conversation_id)
            supports_vision = await run_in_threadpool(sees_images, llm)
            # A resumed turn keeps its shell: the command its card waited on is
            # answered, by the rule if every one now refuses.
            if resume is not None or not await run_in_threadpool(
                self._shell_refused, conversation_id
            ):
                shell_turn = await run_in_threadpool(
                    functools.partial(
                        self._shell_turn_of,
                        conversation,
                        llm,
                        resumed=resume is not None,
                        vision=supports_vision is True,
                    )
                )
            mcp_offer = await run_in_threadpool(
                functools.partial(
                    self._mcp_offer_of,
                    conversation_id,
                    llm,
                    resumed=resume is not None,
                    vision=supports_vision is True,
                )
            )
            make_plan = functools.partial(
                plan_turn,
                llm,
                question=question,
                retrieve=(
                    _no_kb_retrieval
                    if kb_refused
                    else lambda: self._retrieve_kb_excerpts(llm, question)
                ),
                custom_prompt=custom_prompt,
                starred_messages=starred,
                # #310: the conversation OWNS its web toggle (set at creation from
                # the model's saved defaults or the global default, #609).
                web_search_enabled=bool(conversation.web_search_enabled),
                effort_section=effort_plan.prompt_section,
                # #541: the shell on the conversation's work folder.
                shell=shell_turn,
                skills_section=self._skills_section_of(shell_turn),
                memory_section=self._memory_section_of(conversation_id, shell_turn),
                # #543: the tools of the MCP servers it has on.
                mcp=mcp_offer,
            )
            planned_window = _known_window_of(llm)
            plan = await run_in_threadpool(make_plan, window=planned_window)
            if mcp_offer is not None and mcp_offer.unavailable and resume is None:
                # Said in the answer's trace: the turn goes on without them.
                event = {
                    "t": MCP_UNAVAILABLE_EVENT,
                    "servers": list(mcp_offer.unavailable),
                }
                trace.append(event)
                yield _ndjson(event)
            if resume is not None and not plan.tools:
                # The conversation no longer offers a tool (its web search was
                # switched off while the card waited): the paused step cannot
                # run, so it is closed, and the answer ends interrupted.
                logger.warning(
                    f"Paused turn of conversation {conversation_id} not resumed: it offers "
                    f"no tool any more; its step is closed"
                )
                await self.runner.aclose_paused_turn(
                    str(conversation_id),
                    resume.flipped_call_ids,
                    approvals.SETTLE_RESULTS[approvals.CAUSE_UNAVAILABLE],
                    INTERRUPTED_ANSWER_MESSAGE,
                )
                await _persist_assistant_once(interrupted=True)
                yield _ndjson(_done_event(user_message_id, assistant_message_id))
                return
            with_shell = getattr(plan.context, "shell", None) is not None
            # What a summary written during this turn names.
            attached = await run_in_threadpool(
                functools.partial(
                    self._attachments_listing,
                    conversation_id,
                    workdir_id,
                    with_shell=with_shell,
                    vision=supports_vision is True,
                )
            )
            # Every image goes to the model as its reduced copy, made from the
            # original here (``src.utils.model_images``). Blocking -> threadpool.
            user_message = (
                ""
                if resume is not None
                else await run_in_threadpool(
                    _model_message, self.db, question, attachments, images, with_shell
                )
            )

            def fit(window: int, pricer: ImagePricer) -> FittedTurn:
                """The request in the window of the loaded model: planned again
                when it is not the one of the plan (one without tools, that left
                none out, holds nothing sized on it), its files shortened if they
                do not fit."""
                fitted = plan
                if (plan.tools or plan.mcp_left_out) and window != planned_window:
                    fitted = make_plan(window=window)
                carried = attachments is not None and attachments.block
                kept = (
                    self._history_kept(conversation_id, user_message_id, window) if carried else 0
                )
                message, notices = _fitted_message(
                    self.db,
                    question,
                    attachments,
                    user_message,
                    with_shell,
                    window,
                    _tokens_beside(fitted, user_message, pricer) + kept,
                )
                return FittedTurn(fitted.system_prompt, fitted.tools, message, notices)

            params = GenParams(
                temperature=payload.temperature
                if payload.temperature is not None
                else conversation.temperature,
                top_p=payload.top_p if payload.top_p is not None else conversation.top_p,
                # Only the FALLBACK output budget. What the model actually gets
                # is computed per model call from the window it is running in
                # (``src.agents.output_budget``), and that overrides this value
                # whenever the engine reports a window. This one is what an
                # engine that reports none still runs with -- today's behaviour,
                # unchanged. ``payload.max_new_tokens`` is deliberately not read:
                # the control it came from is gone (the field is still accepted
                # so an older client is not rejected).
                max_tokens=conversation.max_tokens or FALLBACK_MAX_TOKENS,
            )
            logger.info(
                f"Turn settings: conversation={conversation_id}, model={llm.id}, "
                f"effort={conversation.reasoning_effort}, temperature={params.temperature}, "
                f"top_p={params.top_p}, threshold={conversation.compaction_threshold}, "
                f"web_search_toggle={bool(conversation.web_search_enabled)}, "
                f"custom_prompt_chars={len(custom_prompt)}"
            )

            # Safety net (#133/#212): unless the model is positively vision-
            # capable, the runner strips images before inference — surface that
            # up front instead of silently dropping the attachment. Same
            # contract for documents (#492): a file the reader could not turn
            # into text, or text cut to fit the budget, is named up front
            # rather than dropped in silence. Each notice is persisted with the
            # answer, its English line in the content and its kind in the
            # trace, what the interface translates it from (#764).
            notices = attachment_notice_answers(attachments) if attachments is not None else []
            if images and supports_vision is not True:
                notices.insert(0, images_ignored_answer())
            for notice in notices:
                assistant_response += notice["text"]
                trace.append(notice_trace_event(notice[NOTICE_EVENT]))
                yield _ndjson(notice)

            # ``aclosing``: whenever THIS generator is closed, the runner is
            # closed with it, inside the guard. Starlette never closes a body
            # iterator itself: a disconnect that cancels the stream unwinds
            # the chain through the cancellation (the runner then closes
            # LangGraph inside the guard, see ``src.agents.isolated_stream``),
            # but a disconnect noticed while ``send()`` is in progress leaves
            # this generator suspended at its yield, and closing it then still
            # depends on its finalization. Each event is read through the
            # turn's stop (#817, ``TurnStop.next_of``): the backend stopping
            # cancels the read in progress the way a Stop does, and the turn
            # then ends below (``TurnStopped``).
            async with contextlib.aclosing(
                self.runner.astream_text(
                    llm=llm,
                    user_message=user_message,
                    system_prompt=plan.system_prompt,
                    params=params,
                    thread_id=str(conversation_id),
                    kb_context_block=plan.kb_context_block,
                    kb_language_line=plan.kb_language_line,
                    tools=plan.tools,
                    context=plan.context,
                    supports_vision=supports_vision,
                    effort_plan=effort_plan,
                    # #607: the conversation OWNS its compaction threshold
                    # (set at creation from the model's saved defaults or the global
                    # default, #609); a lowered
                    # one compacts on this very turn.
                    compaction_threshold=conversation.compaction_threshold,
                    announce_idle_reload=has_turns,
                    # The question's id in the thread: the client's name for
                    # the turn (a generated one when it sent none).
                    turn_id=payload.client_turn_id,
                    # The messages sent while it answers slip in at its tool
                    # boundaries (#798).
                    mid_turn=ConversationMidTurn.for_turn(
                        conversation_id,
                        queued_before,
                        stop,
                        supports_vision,
                        keeper=keeper,
                        with_shell=with_shell,
                    ),
                    # Its tool calls are decided by the conversation's
                    # permissions (#902); a card pauses the turn.
                    permissions=TurnPermissions(conversation_id, DbPermissionStore()),
                    resume={"approval_id": resume.approval_id} if resume is not None else None,
                    attachments=attached,
                    # The question of a resumed turn is in the thread, and its
                    # paused step names a tool a new plan could leave out.
                    fit=fit if resume is None else None,
                )
            ) as events:
                while True:
                    try:
                        event = await stop.next_of(events)
                    except StopAsyncIteration:
                        break
                    if event["t"] == "answer":
                        text = event["text"]
                        # Persistence is unchanged: the full answer text
                        # (including a sentinel error string, if any) is
                        # accumulated for the DB.
                        if text.startswith(ERROR_SENTINEL):
                            # Whatever streamed before the failure is kept; the
                            # red line starts a paragraph of its own.
                            assistant_response = _append_failure(assistant_response, text)
                            if event.get("detail"):
                                trace.append(
                                    _error_detail_event(event["detail"], event.get("request_id"))
                                )
                            if event.get(CURATED_ERROR_EVENT):
                                trace.append(curated_trace_event(event[CURATED_ERROR_EVENT]))
                            yield _ndjson(build_stream_error_event(event))
                        elif event.get(NOTICE_EVENT):
                            assistant_response += text
                            trace.append(notice_trace_event(event[NOTICE_EVENT]))
                            yield _ndjson(event)
                        else:
                            assistant_response += text
                            model_answer += text
                            # An empty-answer line (#554) is a normal answer:
                            # its kind rides the event and the trace (#690).
                            if event.get(CURATED_ERROR_EVENT):
                                trace.append(curated_trace_event(event[CURATED_ERROR_EVENT]))
                            yield _ndjson(event)
                    elif event["t"] == "memory_warning":
                        # Wire only, NEVER the persisted trace (1.1.2): the
                        # warning describes the machine's memory NOW -- an old
                        # conversation reopened on a bigger machine must not
                        # replay it as if it still applied.
                        yield _ndjson(event)
                    elif event["t"] == "memory_reload":
                        # Wire only, never persisted, for the same reason: the
                        # memory brake, the idle delay or the user (``reason``)
                        # unloaded the model, and this turn reloads it -- a
                        # fact about this machine at this moment, not part of
                        # the conversation. ``reason`` passes through as is.
                        yield _ndjson(event)
                    elif event["t"] == ANSWER_RETRACTED_EVENT:
                        # Narration the hop streamed before its tool call
                        # (#297): it leaves the answer and joins the trace
                        # as reasoning, at this point; the stored row and its
                        # trace never hold the event itself.
                        retracted = event["text"]
                        assistant_response = without_retracted(assistant_response, retracted)
                        model_answer = without_retracted(model_answer, retracted)
                        trace.append({"t": "thinking", "text": retracted})
                        yield _ndjson(event)
                    elif event["t"] == USER_INJECTED_EVENT:
                        # Wire only: the messages that slipped into this
                        # answer are rows of their own, committed before the
                        # event, with their notices in their trace.
                        yield _ndjson(event)
                    elif event["t"] == COMPACTION_EVENT and event.get("phase") == "start":
                        # Wire only (#614): the pending answer says the
                        # conversation is being summarized; ``done`` (below)
                        # is what the trace keeps.
                        yield _ndjson(event)
                    else:
                        # thinking / tool_call / tool_result / compaction done
                        # / approval_request -> wire AND replay trace.
                        if event["t"] == APPROVAL_REQUEST_EVENT:
                            paused_approval_id = event.get("approval_id")
                        trace.append(event)
                        yield _ndjson(event)
            await _persist_assistant_once()
            # The thread's older checkpoints, which nothing reads again, go
            # on the prune worker (#815): neither ``done`` nor the next turn
            # waits for it. Only here: a turn stopped by the client or by the
            # backend leaves them to the next turn that ends normally.
            checkpoint_prunes.schedule(self.checkpointer, conversation_id)
            yield _ndjson(_done_event(user_message_id, assistant_message_id))
        except TurnStopped:
            # The backend is stopping (#817): the runner closed the turn in
            # the thread as for a Stop; the answer is persisted the same way
            # (what was streamed, or the interrupted line), and the stream
            # still ends on ``done``, so the client reads a finished turn.
            logger.info(
                f"Turn of conversation {conversation_id} interrupted: the backend is stopping"
            )
            await _persist_assistant_once(interrupted=True)
            yield _ndjson(_done_event(user_message_id, assistant_message_id))
        except Exception as exc:
            logger.exception(f"Query streaming failed for conversation {conversation_id}")
            if ERROR_SENTINEL not in assistant_response:
                # The turn ends red whether or not text had streamed: a partial
                # reply stays above the headline, and the cleaned cause rides
                # the error event and the persisted trace.
                detail, request_id = error_detail(exc), get_request_id()
                assistant_response = _append_failure(assistant_response, ERROR_MESSAGE)
                trace.append(_error_detail_event(detail, request_id))
                yield _ndjson(
                    {
                        "t": "error",
                        "text": ERROR_MESSAGE,
                        "detail": detail,
                        "request_id": request_id,
                    }
                )
            await _persist_assistant_once()
            yield _ndjson(_done_event(user_message_id, assistant_message_id))
        finally:
            if shell_turn is not None:
                shell_turn.end_run()
            keeper.release()
            duration_ms = (time.perf_counter() - start_s) * 1000
            logger.info(
                f"Query completed for conversation {conversation_id}: "
                f"duration_ms={duration_ms:.0f}, "
                f"response_chars={len(assistant_response)}, "
                f"preview={truncate_for_log(assistant_response, 500)}"
            )
            # Safety net: a client that disconnects mid-stream closes the
            # generator before either ``done`` path ran — persist here so the
            # partial answer is never lost, or the interrupted line when there
            # was none (no-op when done already persisted, and when the
            # question was never written).
            if not persisted:
                try:
                    await _persist_assistant_once(interrupted=True)
                except Exception:
                    # Recorded here, where it is handled: the client is gone,
                    # so nothing else would say it.
                    logger.exception(
                        f"Could not save the answer of conversation {conversation_id} "
                        f"after the client left"
                    )

    # ===================== Approval cards (#902) =====================
    async def answer_approval(
        self,
        conversation_id: int,
        approval_id: str,
        decision: str,
        reason: Optional[str] = None,
    ) -> ApprovalAnswer:
        """Check that the card ``approval_id`` still waits and return its
        answer, which ``resume_turn_stream`` applies: nothing is changed
        here, so a resume whose stream never starts (the client left before
        reading it) leaves the card waiting. A card that no longer waits is
        the 409 ``approval_not_pending``; a conversation that does not exist
        is a 404. A card whose paused step is no longer in the thread
        (nothing left to resume) is closed as interrupted, and a 409 too --
        no rule is written for it."""
        await run_in_threadpool(self.conversation_repo.get_conversation_by_id, conversation_id)
        if not await run_in_threadpool(
            approvals.has_pending, self.db, conversation_id, approval_id
        ):
            raise approvals.not_pending_conflict()
        if self.checkpointer is not None and not await self.runner.ahas_open_step(
            str(conversation_id)
        ):
            logger.warning(
                f"Approval {approval_id} of conversation {conversation_id} answered with no "
                f"paused step in the thread; nothing to resume"
            )
            await run_in_threadpool(approvals.close_lost, self.db, conversation_id, approval_id)
            raise approvals.not_pending_conflict()
        return ApprovalAnswer(approval_id, decision, reason)

    def _resumed_turn(self, conversation_id: int, flipped: list, event: dict) -> ResumedTurn:
        """The paused turn a flipped card resumes, anchored on the card's own
        rows: the answer row its resume continues and the question that turn
        answers (never merely the last user row: a message that slipped into
        the paused turn is a later user row)."""
        answer_id = next((r.assistant_message_id for r in flipped if r.assistant_message_id), None)
        question_id = next((r.user_message_id for r in flipped if r.user_message_id), None)
        answer = self.db.get(Message, answer_id) if answer_id is not None else None
        question = self.db.get(Message, question_id) if question_id is not None else None
        if question is not None and question.conversation_id != conversation_id:
            question = None
        return ResumedTurn(
            approval_id=event["approval_id"],
            user_message_id=question.id if question is not None else None,
            assistant_message_id=answer.id if answer is not None else None,
            question=question.content if question is not None else "",
            stored_content=answer.content if answer is not None else "",
            stored_trace=list(answer.trace or []) if answer is not None else [],
            decision=event,
            flipped_call_ids=frozenset(r.tool_call_id for r in flipped),
        )

    async def resume_turn_stream(
        self, conversation_id: int, answer: ApprovalAnswer
    ) -> AsyncGenerator[str, None]:
        """The paused turn, resumed from its card's answer, streamed like a
        turn (``_stream_turn`` with ``resume``) and registered as work on the
        conversation the same way.

        The card's rows flip here (``approvals.answer``, with the rule the
        answer asks for), once the resume is registered and the paused turn
        has ended (``wait_for_open``): a resume refused before that (the
        backend stopping, the conversation being deleted) changes nothing,
        and the card still waits. A card another gesture answered meanwhile
        ends the stream on an ``error`` with ``refused: approval_not_pending``
        and nothing changed. Once flipped, a resume that ends without
        running the step (stopped while it waited for the engine, the
        backend stopping) closes it in the thread and marks its answer row
        interrupted (``_close_unresumed_step``): the step never stays open
        with the card gone."""
        if conversation_turns.is_stopping():
            yield _ndjson(_stopping_refusal(conversation_id))
            yield _ndjson(_done_event(None, None))
            return
        turn = conversation_turns.begin(conversation_id)
        if turn is None:
            logger.info(f"Resume refused: conversation {conversation_id} is being deleted")
            yield _ndjson({"t": "error", "text": ERROR_MESSAGE, "request_id": get_request_id()})
            yield _ndjson(_done_event(None, None))
            return
        # Set once the rows flipped: what closes the step should the resume
        # end without running it (the card's id, its answer row, the event).
        flipped_card: Optional[tuple] = None
        try:
            await conversation_turns.wait_for_open(conversation_id, exclude=turn)
            try:
                flipped, event = await run_in_threadpool(
                    approvals.answer,
                    self.db,
                    conversation_id,
                    answer.approval_id,
                    answer.decision,
                    answer.reason,
                )
            except StateConflictException:
                logger.info(
                    f"Resume refused: approval {answer.approval_id} of conversation "
                    f"{conversation_id} no longer waits"
                )
                yield _ndjson(
                    {
                        "t": "error",
                        "text": APPROVAL_GONE_MESSAGE,
                        "refused": approvals.APPROVAL_NOT_PENDING,
                        "request_id": get_request_id(),
                    }
                )
                yield _ndjson(_done_event(None, None))
                return
            flipped_card = (
                answer.approval_id,
                next((r.assistant_message_id for r in flipped if r.assistant_message_id), None),
                event,
            )
            resumed = await run_in_threadpool(self._resumed_turn, conversation_id, flipped, event)
            async with contextlib.aclosing(
                self._stream_turn(
                    # No question: the paused turn's is adopted.
                    conversation_id,
                    ConversationQuery.model_construct(),
                    turn,
                    resume=resumed,
                )
            ) as lines:
                async for line in lines:
                    yield line
        finally:
            if flipped_card is not None:
                task = asyncio.get_running_loop().create_task(
                    self._close_unresumed_step(conversation_id, *flipped_card)
                )
                absorbed = await wait_shielded(task)
                failure = None if task.cancelled() else task.exception()
                if failure is not None:
                    logger.error(
                        f"Could not close the step of approval {flipped_card[0]} of "
                        f"conversation {conversation_id} after its resume ended without it; "
                        f"the next message closes it",
                        exc_info=failure,
                    )
                conversation_turns.end(conversation_id, turn)
                if absorbed:
                    raise asyncio.CancelledError()
            else:
                conversation_turns.end(conversation_id, turn)

    async def _close_unresumed_step(
        self,
        conversation_id: int,
        approval_id: str,
        answer_id: Optional[int],
        decision: dict,
    ) -> None:
        """After a resume: when the thread still ends on an open step and no
        new card waits (a re-pause opens a step of its own), the resume
        ended without running it -- close it (one "not run" result per
        unanswered call, then the interrupted answer) and mark the answer
        row, if it still holds the pending line."""
        if self.checkpointer is None:
            return
        if await run_in_threadpool(approvals.has_pending, self.db, conversation_id):
            return
        if not await self.runner.ahas_open_step(str(conversation_id)):
            return
        logger.info(
            f"Resume of approval {approval_id} of conversation {conversation_id} "
            f"ended before its step ran; the step is closed"
        )
        await self.runner.aclose_paused_turn(
            str(conversation_id),
            frozenset(),
            approvals.SETTLE_RESULTS[approvals.CAUSE_STOP],
            INTERRUPTED_ANSWER_MESSAGE,
        )
        if answer_id is not None:
            await run_in_threadpool(approvals.mark_answer_interrupted, self.db, answer_id, decision)

    async def _settle_alone(
        self, conversation_id: int, cause: str, approval_id: Optional[str] = None
    ) -> Optional[str]:
        """``approvals.settle`` in an exclusive section of the conversation,
        after the work registered before it (bounded, ``OPEN_WORK_WAIT_S``):
        the step is closed in the thread under the serialisation the turns
        use. Skipped without a section when no card waits (one query)."""
        if not await run_in_threadpool(
            approvals.has_pending, self.db, conversation_id, approval_id
        ):
            return None
        async with conversation_turns.exclusive(
            conversation_id,
            turns_outcome="the approval card is settled anyway (its flip decides)",
        ) as section:
            if section is None:
                return None
            return await approvals.settle(
                self.db, self.runner, conversation_id, cause, approval_id=approval_id
            )

    async def stop_approval(self, conversation_id: int, approval_id: str) -> dict:
        """Stop while the card ``approval_id`` waits: it is refused, its step
        closed and its answer marked interrupted (``approvals.settle``, in an
        exclusive section); the 409 ``approval_not_pending`` when it no
        longer waits."""
        await run_in_threadpool(self.conversation_repo.get_conversation_by_id, conversation_id)
        settled = await self._settle_alone(conversation_id, approvals.CAUSE_STOP, approval_id)
        if settled is None:
            raise approvals.not_pending_conflict()
        return {"approval_id": settled, "status": "refused"}

    async def settle_approval_for(self, conversation_id: int, cause: str) -> bool:
        """Refuse the card waiting in the conversation for a gesture that
        changed what it was asked under (a model or mode change, called once
        the change is committed); returns whether one waited."""
        return (await self._settle_alone(conversation_id, cause)) is not None

    async def generate_title_stream(
        self,
        conversation_id: int,
        question: str,
    ) -> AsyncGenerator[str, None]:
        """Stream an auto-generated 2-4 word title (stateless one-shot).

        Registered as work on the conversation like a turn: a delete waits
        for its end (the client that deletes stops its request first), and a
        conversation being deleted gets no title. A take-back under way (``retract_turn``) is waited for first.
        An ephemeral conversation (#428) never gets one."""
        turn = conversation_turns.begin(conversation_id, kind="title")
        if turn is None:
            logger.info(
                f"Title generation skipped: conversation {conversation_id} is being deleted"
            )
            return
        try:
            # A retract under way rewrites the conversation alone; the title
            # follows it.
            await conversation_turns.wait_for_sections(conversation_id, exclude=turn)
            async with contextlib.aclosing(
                self._title_stream(conversation_id, question, turn)
            ) as chunks:
                async for chunk in chunks:
                    yield chunk
        finally:
            conversation_turns.end(conversation_id, turn)

    async def _store_title(
        self, conversation_id: int, title: str, work: Optional[asyncio.Event]
    ) -> bool:
        """Save the title, and whether it was. Not when a take-back emptied
        the conversation while it was generated
        (``ConversationTurns.supersede_titles``): it names a message that is
        gone. Nor when the user named the conversation meanwhile."""
        if conversation_turns.is_superseded(work):
            logger.info(
                f"Title of conversation {conversation_id} not saved: its message was taken back"
            )
            return False
        return await run_in_threadpool(self._save_title, conversation_id, title)

    async def _title_stream(
        self,
        conversation_id: int,
        question: str,
        work: Optional[asyncio.Event],
    ) -> AsyncGenerator[str, None]:
        start_s = time.perf_counter()
        logger.info(
            f"Generating title for conversation {conversation_id}: "
            f"{truncate_for_log(question, 2000)}"
        )

        try:
            _conversation, llm = await run_in_threadpool(
                self._load_conversation_and_llm, conversation_id
            )
        except Exception:
            # Recovered with the default title; the traceback says why.
            logger.warning(
                f"Title generation: could not load conversation {conversation_id} or its LLM; "
                f"keeping the default title",
                exc_info=True,
            )
            return

        if _conversation.ephemeral:
            # Never named (#428): an ephemeral conversation is never listed,
            # and a title written as it is deleted would land on no row.
            logger.info(f"Title generation skipped: conversation {conversation_id} is ephemeral")
            return

        if not question or not question.strip():
            return

        if is_greeting(question):
            # Nothing in a greeting to title: the default name stays, without a
            # model call (a small model invents a name out of nothing).
            logger.info(f"Title generation: conversation {conversation_id} opens with a greeting")
            return

        prompt_text = self._build_title_prompt_text(question, llm.type)
        temperature = 0.5 if llm.type == "mistral" else 1.0
        top_p = 0.9 if llm.type == "mistral" else 0.95

        async with contextlib.aclosing(
            self.runner.astream_oneshot(
                llm=llm,
                prompt_text=prompt_text,
                temperature=temperature,
                top_p=top_p,
                max_tokens=12,
                conversation_id=conversation_id,
            )
        ) as chunks:
            generated_title = "".join([chunk async for chunk in chunks])
        title = _checked_title(generated_title, question)
        duration_ms = (time.perf_counter() - start_s) * 1000
        logger.info(
            f"Title generation completed for conversation {conversation_id}: "
            f"duration_ms={duration_ms:.0f}, title={title!r}"
        )
        # Streamed once and only when it was stored: what the sidebar shows is
        # what the conversation is called.
        if title and await self._store_title(conversation_id, title, work):
            yield title

    # ===================== Sync DB helpers (run in threadpool) =====================
    def _load_conversation_and_llm(self, conversation_id: int):
        """Load the conversation + its LLM, auto-repairing a stale ``llm_id``."""
        conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
        try:
            llm = self.conversation_repo.get_llm_by_id(conversation.llm_id)
        except ModelNotFoundException:
            logger.warning(
                f"LLM id={conversation.llm_id} not found for conversation "
                f"{conversation_id}, attempting auto-repair"
            )
            local_llm = self.db.query(Llm).filter(Llm.local == 1).first()
            if local_llm is None:
                raise ModelNotFoundException(
                    f"LLM {conversation.llm_id} not found and no local models available"
                )
            logger.info(
                f"Auto-repairing conversation {conversation_id}: "
                f"llm_id {conversation.llm_id} -> {local_llm.id} ({local_llm.name})"
            )
            conversation.llm_id = local_llm.id
            self.db.commit()
            llm = local_llm
        return conversation, llm

    @staticmethod
    def _encode_marker_path(path: str) -> str:
        """Percent-encode what would break a ``[...]`` marker.

        The frontend parses these markers with a bracket-delimited regex, so a
        path holding ``]`` (perfectly legal on every platform) would end its own
        marker and leak the rest into the readable text. ``%`` is encoded FIRST
        so decoding is unambiguous: a literal ``%5D`` in a path survives the
        round trip as ``%255D``.
        """
        return path.replace("%", "%25").replace("]", "%5D")

    @staticmethod
    def _user_display_content(
        question: str, images, image_paths=None, attachment_paths=None
    ) -> str:
        """Short text persisted in the Message table: the question plus one
        marker per attachment. When a local filesystem path is known an image is
        stored as ``[image_path:/abs/path]`` so the frontend can reload the file
        on revisit. Falls back to ``[image]`` for clipboard/unknown-origin
        images. Documents are stored as ``[file_path:/abs/path]`` (#492): the
        extracted text rides the live turn only, so a reloaded conversation
        shows WHAT was attached without carrying the whole document forever.

        Both marker paths are percent-encoded by ``_encode_marker_path``; the
        frontend decodes them in ``messageContent.js``. The content is for
        display only: what the question carried is recorded apart
        (``question_record``), since a typed text can imitate a marker."""
        markers = []
        encode = ConversationService._encode_marker_path
        paths = list(image_paths or [])
        for i in range(len(images or [])):
            p = paths[i] if i < len(paths) else ""
            markers.append(f"[image_path:{encode(p)}]" if p else "[image]")
        for p in attachment_paths or []:
            markers.append(f"[file_path:{encode(p)}]")
        if not markers:
            return question
        marker_str = " ".join(markers)
        return f"{question} {marker_str}".strip() if question.strip() else marker_str

    def _persist_user_message(
        self,
        conversation_id: int,
        content: str,
        client_turn_id: Optional[str] = None,
        queue_id: Optional[str] = None,
        record: Optional[dict] = None,
    ) -> tuple[int, frozenset]:
        """Write the turn's question, with ``record`` -- what it carried
        (``question_record``) -- in ``messages.attachments``; returns its row
        id and the ids of the messages still queued in the conversation when
        it is committed (sent before this turn: none of them slips into its
        answer, ``src.domains.conversations.mid_turn``).

        With ``queue_id``, the queued message it sends is deleted in the
        same transaction (one commit): the message is never both queued and
        sent, never neither. When it is no longer queued (another writer took
        it), nothing is written and ``_QueueItemGone`` is raised; any failure
        rolls both back. The queue row is deleted first: its row lock is
        taken before anything else, in the settle's order (queue rows, then
        message rows), so the two never wait for each other in a cycle."""
        try:
            if queue_id is not None and not self.queue_repo.consume(conversation_id, queue_id):
                raise _QueueItemGone(queue_id)
            message = self.message_repo.create_message(
                conversation_id=conversation_id,
                sender="user",
                content=content,
                client_turn_id=client_turn_id,
                attachments=record,
            )
            self.conversation_repo.update_last_message_time(conversation_id)
            queued = self.queue_repo.ids_for(conversation_id)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return message.id, queued

    def _persist_assistant_message(
        self,
        conversation_id: int,
        question_id: int,
        content: str,
        trace: Optional[list] = None,
    ) -> Optional[int]:
        """Write the turn's answer to its question ``question_id``; returns
        its row id, or None when the question is gone (the turn was taken
        back while its answer was on its way: nothing is written, in the
        same transaction as the check, ``MessageRepository.create_answer``)."""
        try:
            message = self.message_repo.create_answer(
                conversation_id, question_id, content.strip(), trace
            )
            if message is None:
                self.db.commit()
                logger.info(
                    f"Answer of conversation {conversation_id} not saved: its question "
                    f"was taken back"
                )
                return None
            self.conversation_repo.update_last_message_time(conversation_id)
            self.db.commit()
            return message.id
        except Exception:
            self.db.rollback()
            raise

    def _kb_retrieval_refused(self, conversation_id: int) -> bool:
        repo = PermissionRepository(self.db)
        return kb_retrieval_refused(repo.conversation_rules(conversation_id), repo.global_rules())

    def _shell_refused(self, conversation_id: int) -> bool:
        repo = PermissionRepository(self.db)
        return shell_refused(repo.conversation_rules(conversation_id), repo.global_rules())

    def _continue_assistant_message(
        self, conversation_id: int, answer_id: int, content: str, trace: Optional[list]
    ) -> Optional[int]:
        """Write a resumed turn's answer over its paused row; returns its id,
        or None when the row is gone (taken back meanwhile: nothing is
        written)."""
        try:
            row = (
                self.db.query(Message)
                .filter(Message.id == answer_id, Message.conversation_id == conversation_id)
                .with_for_update()
                .first()
            )
            if row is None:
                self.db.commit()
                return None
            row.content = content.strip() or INTERRUPTED_ANSWER_MESSAGE
            row.trace = trace
            self.conversation_repo.update_last_message_time(conversation_id)
            self.db.commit()
            return row.id
        except Exception:
            self.db.rollback()
            raise

    def _attach_approval_answer(
        self,
        conversation_id: int,
        approval_id: str,
        answer_id: int,
        question_id: Optional[int],
    ) -> None:
        try:
            PermissionRepository(self.db).attach_answer(
                conversation_id, approval_id, answer_id, question_id
            )
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def _save_title(self, conversation_id: int, title: str) -> bool:
        """Name the conversation ``title`` unless it has a name already;
        whether it was."""
        named = (
            self.db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .filter(Conversation.name == DEFAULT_CONVERSATION_NAME)
            .update({"name": title})
        )
        self.db.commit()
        return bool(named)

    def _build_title_prompt_text(self, question: str, model_type: str) -> str:
        """Single merged user-message prompt for title generation (2–4 words)."""
        question = question[:TITLE_QUESTION_MAX_CHARS]
        # The detected language is named outright; when detection is not
        # confident only the generic same-language line stands, never a default.
        code = language_code(question)
        language = LANGUAGE_NAMES[code] if code else None
        if language:
            language_line = (
                "Write the title in the same language as the user's message.\n"
                f"Write the title in {language}.\n"
            )
        else:
            # The "French message" example only rides the generic line: next
            # to a named language it would nudge every title toward French.
            language_line = (
                "Write the title in the same language as the user's message "
                "(a French message gets a French title).\n"
            )
        # An instruction written in the target language closes the prompt,
        # right before the question (#750), and the English examples go: next
        # to another language they pull the title toward English (French keeps
        # its own). A language without such a line keeps the prompt as it was.
        localized = TITLE_LANGUAGE_LINES.get(code)
        if localized and code == "fr":
            examples = _TITLE_EXAMPLE_FR
        elif localized and code != "en":
            examples = ""
        else:
            examples = _TITLE_EXAMPLES_EN + _TITLE_EXAMPLE_FR
        if not localized or code == "en":
            localized = None
        examples_block = f"Examples (user question -> title):\n{examples}" if examples else ""
        if model_type == "mistral":
            head = (
                "You are a TITLE generator. Produce ONLY a very short title "
                "(2–4 words maximum).\n"
                "Rules: only the title text; Title Case; no question mark; "
                "no quotes; no emojis; no hashtags; no code; no trailing "
                "punctuation; never answer the question; if empty/URL/noise => "
                "output nothing.\n"
                f"{language_line}"
            )
            tail = (
                "Do not answer the question, only create a relevant title. "
                "Do NOT add quotes around the title.\n"
                f"{examples_block}"
            )
            if localized:
                return f"{head}{tail}\n{localized}\nUser message: {question}\n"
            return f"{head}User message: {question}\n{tail}"
        system_prompt = (
            "You are a very-short-title generator. Return ONLY a concise "
            "title. No punctuation (except apostrophes in possessives), "
            "no quotes, no hashtags, no emojis, no trailing filler words. "
            "Capitalize important words. The title shouldn't be a question.\n"
            "Do not answer the question, only create a relevant title.\n"
            f"{language_line}"
            "If the message is empty or meaningless, return nothing.\n"
            f"{examples_block}"
            "Format: just the title, nothing else."
        )
        if localized:
            user_prompt = f"Create a 2-to-4-word title.\n{localized}\nMessage:\n{question}"
        else:
            user_prompt = f"Create a 2-to-4-word title for:\n{question}"
        return f"{system_prompt}\n\n{user_prompt}"

    # ===================== Manual compaction and context usage =====================
    async def compact_conversation(self, conversation_id: int) -> dict:
        """Summarize the conversation's history now (``/compact``, #585).

        Returns ``{"summarized", "reason", "summary"}``, or ``{"summarized":
        0}`` when there is nothing to compact (a single exchange, or nothing
        new since the last manual compaction: nothing is loaded or stored).
        Refused with a 409 when the conversation has no model (it is never
        re-assigned one) or, read under the generation guard, ends with a
        question that has no answer: a turn killed before it ended, or the
        queued messages the settle put back (``src.domains.conversations.queue``).
        An answer of any kind, a failed one included, is accepted. The runner
        compacts (``AgentRunner.acompact``:
        busy -> 409, a summary or a thread write that fails ->
        ``CompactionFailedException``, the conversation deleted meanwhile ->
        ``ConversationNotFoundException``); the separator -- the compaction's
        ``done`` event, ``manual: True`` -- is appended to the trace of the
        last answer read under the guard, once the checkpoint is rewritten. A
        separator that cannot be saved then raises
        ``CompactionSeparatorException`` (the history stays summarized).

        Registered as work on the conversation like a turn: a delete waits
        for it, and a conversation being deleted is a 404. A take-back under
        way (``retract_turn``) is waited for first.
        """
        turn = conversation_turns.begin(conversation_id, kind="compact")
        if turn is None:
            raise ConversationNotFoundException(conversation_id)
        try:
            # A retract under way rewrites the thread alone; the compaction
            # follows it.
            await conversation_turns.wait_for_sections(conversation_id, exclude=turn)
            # A card waiting in the conversation is refused before the
            # history is summarized (#902): its step is closed first.
            await approvals.settle(
                self.db, self.runner, conversation_id, approvals.CAUSE_COMPACTION
            )
            return await self._compact(conversation_id)
        finally:
            conversation_turns.end(conversation_id, turn)

    async def _compact(self, conversation_id: int) -> dict:
        conversation, llm = await run_in_threadpool(
            self._load_conversation_and_llm_read_only, conversation_id
        )
        with_shell = calls_tools(llm) and not await run_in_threadpool(
            self._shell_refused, conversation_id
        )
        vision = await run_in_threadpool(sees_images, llm)
        attached = await run_in_threadpool(
            functools.partial(
                self._attachments_listing,
                conversation_id,
                conversation.workdir_id,
                with_shell=with_shell,
                vision=vision is True,
            )
        )
        event = await self.runner.acompact(
            llm=llm,
            thread_id=str(conversation_id),
            params=GenParams(
                temperature=conversation.temperature,
                top_p=conversation.top_p,
                max_tokens=conversation.max_tokens or FALLBACK_MAX_TOKENS,
            ),
            compaction_threshold=conversation.compaction_threshold,
            store=_ConversationCompactionStore(self, conversation_id),
            attachments=attached,
        )
        return {key: event[key] for key in ("summarized", "reason", "summary") if key in event}

    async def context_usage(self, conversation_id: int) -> dict:
        """The conversation's context usage for the panel (``/context``, #608).

        The NEXT request is planned the way a turn plans it -- the system
        prompt with the conversation's own instructions (its column), its
        starred messages and its reasoning-effort section, the tools its
        mode carries -- without retrieving anything (``plan_turn``'s
        ``context_count``): an assistant that searches its knowledge base on
        every question is counted in that mode with no excerpts, which
        ``kb_excerpts_excluded`` says. The runner counts it
        (``AgentRunner.acontext_usage``). Read only: the conversation is
        never re-assigned a model (409 asking to pick one first), nothing is
        committed, the model is never loaded.
        """
        conversation, llm = await run_in_threadpool(
            self._load_conversation_and_llm_read_only, conversation_id
        )
        starred = await run_in_threadpool(self.message_repo.get_starred_messages, conversation_id)
        effort_plan = await run_in_threadpool(
            plan_reasoning_effort, llm, conversation.reasoning_effort
        )
        # Counted as a turn carries it: the tools' schemas and the closing
        # sections. ``resumed``: without a look at the folder the user chose.
        shell = None
        vision = await run_in_threadpool(sees_images, llm)
        if not await run_in_threadpool(self._shell_refused, conversation_id):
            shell = await run_in_threadpool(
                functools.partial(
                    self._shell_turn_of, conversation, llm, resumed=True, vision=vision is True
                )
            )
        plan = await run_in_threadpool(
            plan_turn,
            llm,
            question="",
            # Never called: the count retrieves nothing.
            retrieve=list,
            custom_prompt=conversation.custom_prompt,
            starred_messages=starred,
            web_search_enabled=bool(conversation.web_search_enabled),
            effort_section=effort_plan.prompt_section,
            context_count=True,
            shell=shell,
            skills_section=self._skills_section_of(shell),
            memory_section=self._memory_section_of(conversation_id, shell),
            # #543: the tools of the MCP servers it has on.
            mcp=await run_in_threadpool(self._mcp_offer_of, conversation_id, llm),
            window=_known_window_of(llm),
        )
        usage = await self.runner.acontext_usage(
            llm=llm,
            thread_id=str(conversation_id),
            system_prompt=plan.system_prompt,
            tools=plan.tools,
            compaction_threshold=conversation.compaction_threshold,
        )
        return {
            **usage,
            "kb_excerpts_excluded": plan.systematic_kb,
            "mcp_tools_left_out": list(plan.mcp_left_out),
        }

    def _mcp_offer_of(self, conversation_id: int, llm, *, resumed: bool = False, vision=False):
        """What the conversation may use of the MCP servers
        (``src.mcp_client.turn``), or None. Asks no server anything."""
        servers = McpRepository(self.db).views(conversation_id)
        if not servers:
            return None
        from src.mcp_client.turn import offer

        return offer(
            mcp_hub,
            servers,
            resumed=resumed,
            vision=vision,
            one_image=vision and detect_reads_one_image(llm.link),
        )

    def _shell_turn_of(self, conversation, llm, *, vision: bool, resumed: bool = False):
        """The conversation's shell with the memory it may use and the skills,
        for the model ``llm``, which sees images or not (``vision``). A cloud
        model has the global memory only if the user said so in Settings (#901)."""
        settings = User_Settings_Repository(self.db).get()
        return _shell_turn_for(
            conversation,
            resumed=resumed,
            memory_enabled=settings is None or bool(settings.agent_memory_enabled),
            global_memory=not is_cloud(llm)
            or (settings is not None and bool(settings.cloud_memory_enabled)),
            vision=vision,
            skills=tuple(all_skills(self.db)),
            one_image=vision and detect_reads_one_image(llm.link),
        )

    def _skills_section_of(self, shell):
        """What builds the skills' section of the system prompt for a size of
        model (``plan_turn``, in its thread); None without a shell."""
        if shell is None:
            return None
        return functools.partial(skills_section, shell.skills.skills)

    def _memory_section_of(self, conversation_id: int, shell):
        """The same for the memory's section; None without a memory."""
        if shell is None or shell.memory is None:
            return None

        def build(size_category: str, window: Optional[int]) -> str:
            permissions = PermissionRepository(self.db)
            rules = (permissions.conversation_rules(conversation_id), permissions.global_rules())
            return memory_section(
                shell.memory.access,
                size_category,
                window,
                may_remember=effective_rule(MEMORY_GLOBAL, *rules) != RULE_REFUSE,
                may_note=effective_rule(MEMORY_CONVERSATION, *rules) != RULE_REFUSE,
            )

        return build

    def _load_conversation_and_llm_read_only(self, conversation_id: int):
        """The conversation and its model, read only: never re-assigned, never
        committed (unlike ``_load_conversation_and_llm``). A conversation
        whose model was deleted is a 409 asking to pick a model first."""
        conversation = self.conversation_repo.get_conversation_by_id(conversation_id)
        if conversation.llm_id is not None:
            try:
                return conversation, self.conversation_repo.get_llm_by_id(conversation.llm_id)
            except ModelNotFoundException:
                pass  # the 409 below says what to do about it
        raise StateConflictException(
            "This conversation has no model; pick a model first.",
            status_code=409,
            detail={"reason": "no_model"},
        )

    def _append_to_answer_trace(self, answer_id: Optional[int], event: dict) -> None:
        """Append ``event`` to the trace of the answer ``answer_id`` and
        commit. Not re-capped (``_cap_trace``): the event is small, and a
        compaction event is pinned by the cap anyway; a full trace may exceed
        ``TRACE_MAX_BYTES`` by it."""
        try:
            answer = self.db.get(Message, answer_id) if answer_id is not None else None
            if answer is None:
                raise DatabaseException(f"No answer {answer_id} to hold the separator")
            answer.trace = [*(answer.trace or []), event]
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def _conversation_exists(self, conversation_id: int) -> bool:
        return (
            self.db.query(Conversation.id).filter(Conversation.id == conversation_id).first()
            is not None
        )


class _ConversationCompactionStore:
    """The messages table, as a manual compaction needs it
    (``src.agents.runner.CompactionStore``). The conversation's last row is
    read under the generation guard (``refuse_if_open``); the separator goes
    on the answer read then."""

    def __init__(self, service: ConversationService, conversation_id: int):
        self._service = service
        self._conversation_id = conversation_id
        self._answer_id: Optional[int] = None

    async def refuse_if_open(self) -> None:
        last = await run_in_threadpool(
            self._service.message_repo.get_last_message, self._conversation_id
        )
        if last is not None and last.sender == "user":
            raise StateConflictException(
                "The last question has no answer yet; it must be answered before the "
                "conversation can be summarized.",
                status_code=409,
                detail={"reason": "unanswered_question"},
            )
        self._answer_id = last.id if last is not None else None

    async def still_exists(self) -> bool:
        return await run_in_threadpool(self._service._conversation_exists, self._conversation_id)

    async def save_separator(self, event: dict) -> None:
        try:
            await run_in_threadpool(self._service._append_to_answer_trace, self._answer_id, event)
        except Exception as exc:
            raise CompactionSeparatorException() from exc


def _known_window_of(llm) -> Optional[int]:
    """The window the next request of ``llm`` has at most, as far as it is known
    without loading it: the loaded child's when it serves this model, else the
    one it was trained with. A cloud model's is its provider's."""
    if is_cloud(llm):
        return CloudModel.of(llm).window
    engine = config.LLM_Engine
    trained = trained_context_window(llm)
    handle = getattr(engine, "_model", None)
    if isinstance(handle, dict) and engine.loaded_child_serves(llm.id, llm.link):
        loaded = handle.get("context_tokens")
        if loaded:
            return min(loaded, trained) if trained else loaded
    return trained


def _model_message(db, question: str, attachments, images, with_shell: bool):
    """What the model reads of a question: its text (``_question_text``) and its
    images. Blocking."""
    return build_user_message(_question_text(db, question, attachments, with_shell), images)


def _tokens_beside(plan, message, pricer: ImagePricer) -> int:
    """What a request takes beside the text of its question, counted high (the
    compaction counter's settings): the plan's prompt, tools and excerpts, and
    the images of ``message``."""
    overhead = request_overhead(
        plan.system_prompt, plan.kb_context_block, plan.kb_language_line, plan.tools
    )
    from langchain_core.messages import HumanMessage

    fixed = overhead_tokens(
        overhead, None, dense=COUNTER_DENSE_TOKENS, weight_floor=COUNTER_WEIGHT_FLOOR
    )
    return fixed + pricer.tokens(HumanMessage(message))


def _fitted_message(db, question, attachments, message, with_shell, window, beside) -> tuple:
    """``(message, notices)``: ``message`` as it is when the request leaves the
    answer its room in ``window``, and one part to read on for a file already
    shortened; else with the text of its files shortened to what is left. The
    notice names the files that were whole until then. ``beside``: the tokens of
    the rest of the request. Blocking."""
    if attachments is None or not attachments.block:
        return message, ()
    text = message if isinstance(message, str) else message[0]["text"]
    kept_free = answer_reserve(window)
    if with_shell and attachments.truncated_names:
        kept_free += PART_TOKENS
    if beside + counter_text_tokens(text) + kept_free <= window:
        return message, ()
    bare = _question_text(db, question, attachments.within(0), with_shell)
    room = attachments_room(window, beside + counter_text_tokens(bare), reads_on=with_shell)
    fitted = attachments.within(min(room, ATTACHMENT_TOKEN_BUDGET))
    logger.info(f"Attachments shortened to the window: window={window}, room_tokens={room}")
    text = _question_text(db, question, fitted, with_shell)
    newly = [n for n in fitted.truncated_names if n not in attachments.truncated_names]
    notices = tuple(attachment_notice_answers(ResolvedAttachments(truncated_names=newly)))
    if isinstance(message, str):
        return text, notices
    return [{"type": "text", "text": text}, *message[1:]], notices


def _question_text(db, question: str, attachments, with_shell: bool) -> str:
    """The skill a question names (``/name``), its documents, then its words as
    typed. Blocking."""
    text = prepend_attachment_block(
        attachments.shell_block if with_shell else attachments.block, question
    )
    if question.lstrip().startswith("/"):
        text = with_skill(question, text, all_skills(db), with_shell=with_shell)
    return text


def _keep_attachments(keeper: AttachmentKeeper, payload: ConversationQuery):
    """A question's images and documents copied into the conversation's folder:
    the payload with the images' copies, and the documents read from theirs."""
    attachments = resolve_attachments(
        payload.attachments, keep=keeper.files, readable_in=keeper.folder
    )
    image_paths = keeper.images(payload.images or [], payload.image_paths or [])
    return (
        payload.model_copy(update={"image_paths": image_paths}),
        dataclasses.replace(attachments, not_kept=list(keeper.not_kept)),
    )


def _shell_turn_for(
    conversation,
    *,
    resumed: bool = False,
    memory_enabled: bool = True,
    global_memory: bool = True,
    vision: bool = False,
    skills: tuple = (),
    one_image: bool = False,
):
    """The shell of a conversation's turn, and the permissions it reads: on
    the folder the user chose, or on its own work folder in the agent's home
    (created at the first write).

    None while the chosen folder is not there: the shell is then not offered.
    A turn that resumes keeps it all the same, so that the command its card
    waited on is answered (``session.MISSING_ERROR``) rather than unknown:
    ``resumed`` asks the disk nothing.

    It carries the memory the conversation may use (``memory_access``;
    ``memory_enabled`` is the general switch, ``global_memory`` whether its
    model may use the global one) and the ``skills`` in use, which every
    conversation has, an ephemeral one too; it shows what is attached to it
    read-only (``src.shell.documents``; ``vision``: the model sees images;
    ``one_image``: only one per request), and never shows the notes nor the
    attachments in its own work folder."""
    from functools import partial

    from src.launcher.runtime_paths import home_dir
    from src.shell.documents import Documents
    from src.shell.session import ChosenSpace
    from src.shell.tool import ShellTurn

    access = memory_access(conversation, enabled=memory_enabled, shared=global_memory)
    memory = Shelf(access) if access is not None else None
    shelf = SkillShelf(skills, on_installed=record_installed)
    documents = Documents(
        attachments_folder(conversation.workdir_id), vision=vision, one_image=one_image
    )
    if conversation.folder_path is not None:
        folder, volume = Path(conversation.folder_path), conversation.folder_volume
        if not resumed and not folders.reachable(folder, volume):
            logger.info(f"Shell not offered: the folder {folder.name} is not there")
            return None
        return ShellTurn(
            conversation.id,
            folder,
            # The user's folder is never created: the session checks it.
            ensure_workdir=lambda: folder,
            home=home_dir(),
            store=DbPermissionStore(),
            chosen=ChosenSpace(volume),
            memory=memory,
            skills=shelf,
            documents=documents,
        )
    return ShellTurn(
        conversation.id,
        workdirs.workdir_path(conversation.workdir_id),
        ensure_workdir=partial(
            workdirs.ensure_workdir, conversation.workdir_id, ephemeral=bool(conversation.ephemeral)
        ),
        home=home_dir(),
        store=DbPermissionStore(),
        memory=memory,
        skills=shelf,
        documents=documents,
        hidden=frozenset(
            {ATTACHMENTS_FOLDER} | (set() if conversation.ephemeral else {NOTES_FOLDER})
        ),
    )
