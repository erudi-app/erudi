"""Conversation management API endpoints for chat/streaming functionality.

This module provides REST endpoints for:
- Creating and managing conversations (chat sessions)
- Fetching messages
- Streaming AI responses with token-by-token generation
- Starring/unstarring messages for bookmarking
- Auto-generating conversation titles

Architecture:
    Conversation Flow:
    ┌────────────────────────────────────────────────────────────┐
    │ POST /conversations/                                       │
    │  └─> Create conversation with LLM + generation params     │
    └────────────────────────────────────────────────────────────┘
                            ↓
    ┌────────────────────────────────────────────────────────────┐
    │ POST /{conversation_id}/generate_title                     │
    │  └─> Stream AI-generated title based on first message     │
    └────────────────────────────────────────────────────────────┘
                            ↓
    ┌────────────────────────────────────────────────────────────┐
    │ POST /{conversation_id}/query                              │
    │  └─> Stream AI response token-by-token                    │
    │  └─> Save user message + AI response to database          │
    └────────────────────────────────────────────────────────────┘
                            ↓
    ┌────────────────────────────────────────────────────────────┐
    │ GET /{conversation_id}/fetch_messages                      │
    │  └─> Retrieve all messages in conversation                │
    └────────────────────────────────────────────────────────────┘

Streaming Pattern:
    All generation endpoints return StreamingResponse with:
    - Content-Type: application/x-ndjson
    - Token-by-token yields via async generator
    - Automatic database persistence after stream completes

Endpoints:
    - GET / → List all conversations
    - GET /search?q= → Conversations whose title or message text matches
    - GET /{conversation_id} → Get conversation with messages
    - POST / → Create new conversation
    - PATCH /{conversation_id} → Update conversation (name, LLM, params)
    - DELETE /{conversation_id} → Delete single conversation
    - POST /{conversation_id}/query → Stream AI response
    - POST /{conversation_id}/generate_title → Stream title generation
    - POST /{conversation_id}/compact → Summarize earlier messages now
    - POST /{conversation_id}/turns/{client_turn_id}/retract → Take a turn back
    - GET /{conversation_id}/context → Context usage of the next request
    - GET /{conversation_id}/fetch_messages → List messages
    - PATCH /messages/{message_id}/star → Star/unstar message
    - POST /{conversation_id}/queue → Queue a message behind the answer
    - GET /{conversation_id}/queue → The conversation's queued messages
    - PATCH /queue/{queue_id} → Edit a queued message
    - DELETE /queue/{queue_id} → Delete a queued message (idempotent)
    - POST /queue/settle → Put every queued message back as a sent message

Example:
    Create conversation and generate response::

        # 1. Create conversation
        POST /erudi/conversations/
        {
          "llm_id": 1,
          "temperature": 0.7,
          "top_p": 0.9,
          "max_tokens": 512,
          "custom_prompt": "You are a helpful assistant."
        }
        → {"id": 42, "name": "New Conversation", ...}

        # 2. Send message and stream response
        POST /erudi/conversations/42/query
        {
          "user_message": "Explain quantum computing"
        }
        → StreamingResponse (application/x-ndjson)
        → "Quantum computing..." (token-by-token)

        # 3. Fetch conversation history
        GET /erudi/conversations/42/fetch_messages
        → [
            {"role": "user", "content": "Explain quantum computing"},
            {"role": "assistant", "content": "Quantum computing..."}
          ]

Note:
    - StreamingResponse allows frontend to display tokens in real-time
    - Messages are saved to database only after streaming completes
    - Use run_in_threadpool() for sync repository/service calls

Warning:
    Streaming endpoints hold database sessions during generation.
    Long generations (>60s) may cause connection timeouts.
"""

from typing import Annotated, List, Optional

from fastapi import Depends, APIRouter, Path, Query, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
from fastapi.responses import StreamingResponse

from src.core.exceptions import (
    CompactionFailedException,
    ConversationNotFoundException,
    app_error_response,
)
from src.core.logging import logger
from src.database.core import get_db
from src.agents.checkpoint import get_checkpointer
from src.domains.mcp.store import hub as mcp_hub
from src.domains.conversations.schemas import (
    CLIENT_TURN_ID_PATTERN,
    CompactionResponse,
    ContextUsageResponse,
    ConversationCreate,
    ConversationQuery,
    ConversationResponse,
    ConversationSearchHit,
    ConversationUpdate,
    ConversationWithMessagesResponse,
    FolderCheck,
    FolderInfo,
    MessageResponse,
    MessageStarRequest,
    TurnRetractResponse,
    WorkdirResponse,
    QueueDeleteResponse,
    QueueId,
    QueueItemCreate,
    QueueItemResponse,
    QueueItemUpdate,
    QueueSettleResponse,
)
from src.domains.conversations import approvals
from src.domains.conversations.queue import ConversationQueueService
from src.domains.permissions.schemas import (
    ApprovalDecision,
    ApprovalStopResponse,
    ConversationPermissionsResponse,
    ConversationPermissionsUpdate,
    PendingApproval,
)
from src.domains.permissions.services import (
    conversation_permissions,
    update_conversation_permissions,
)
from src.domains.conversations.repository import (
    SEARCH_LIMIT,
    SEARCH_LIMIT_MAX,
    ConversationRepository,
    MessageRepository,
)
from src.domains.conversations.services import ConversationService
from src.domains.conversations.truncation import summarized_zone_boundary_row_id
from src.domains.conversations.turns import conversation_turns
from src.entities.Llm import Llm
from src.ingestion.embedder_child import prewarm_embedder
from src.shell import folders


router = APIRouter(prefix="/conversations", tags=["conversations"])


def _prewarm_kb_embedder(db: Session, llm_id) -> None:
    """Start the KB embedding child ahead when this conversation's assistant
    has a Knowledge Base (#594).

    Called from the two endpoints the frontend hits when a conversation
    opens (``POST /`` and ``GET /{id}``), so the first KB use of the session
    does not pay the child's spawn. One PK read + a fire-and-forget thread;
    a failure here must never color the request — it is recorded (WARNING)
    and swallowed.
    """
    if not llm_id:
        return
    try:
        llm = db.get(Llm, llm_id)
        if llm is not None and bool(llm.is_attached_to_kb):
            prewarm_embedder()
    except Exception as exc:
        logger.warning(f"KB embedder pre-start skipped on a failed check: {exc}")


# MLX_Engine spawns `mlx_vlm.server` in a child process, so the GPU stream lives
# entirely in the child — the parent FastAPI process never touches MLX. Starlette
# wraps the sync generator returned by ConversationService via
# `iterate_in_threadpool`, any worker thread is fine.


def get_conversation_repository(db: Session = Depends(get_db)) -> ConversationRepository:
    """Provide a conversation repository instance for dependency injection.

    Args:
        db: SQLAlchemy session injected by FastAPI Depends(get_db).

    Returns:
        ConversationRepository: Repository for conversation CRUD operations.

    Example:
        ::

            @router.get("/")
            async def list_conversations(
                repo: ConversationRepository = Depends(get_conversation_repository)
            ):
                return await run_in_threadpool(repo.get_all_conversations)
    """
    """Provide a conversation repository instance."""
    return ConversationRepository(db)


def get_message_repository(db: Session = Depends(get_db)) -> MessageRepository:
    """Provide a message repository instance for dependency injection.

    Args:
        db: SQLAlchemy session injected by FastAPI Depends(get_db).

    Returns:
        MessageRepository: Repository for message CRUD operations.

    Example:
        ::

            @router.get("/{conversation_id}/messages")
            async def get_messages(
                conversation_id: int,
                repo: MessageRepository = Depends(get_message_repository)
            ):
                return await run_in_threadpool(
                    repo.get_messages_by_conversation, conversation_id
                )
    """
    """Provide a message repository instance."""
    return MessageRepository(db)


def get_conversation_service(
    db: Session = Depends(get_db),
    checkpointer=Depends(get_checkpointer),
) -> ConversationService:
    """Provide a conversation service instance for dependency injection.

    Args:
        db: SQLAlchemy session injected by FastAPI Depends(get_db).

    Returns:
        ConversationService: Service layer for complex conversation operations
            (streaming generation, title generation, message persistence).

    Example:
        ::

            @router.post("/{conversation_id}/query")
            async def query(
                conversation_id: int,
                payload: ConversationQuery,
                service: ConversationService = Depends(get_conversation_service)
            ):
                return StreamingResponse(
                    service.query_conversation(...),
                    media_type="text/event-stream"
                )
    """
    """Provide a conversation service instance."""
    return ConversationService(db, checkpointer=checkpointer)


def get_queue_service(
    db: Session = Depends(get_db),
    checkpointer=Depends(get_checkpointer),
) -> ConversationQueueService:
    """The queue mirror's service (``src.domains.conversations.queue``)."""
    return ConversationQueueService(db, checkpointer=checkpointer)


@router.get(
    "/{conversation_id}/fetch_messages",
    response_model=List[MessageResponse],
)
async def get_messages_by_conversation(
    conversation_id: int,
    service: ConversationService = Depends(get_conversation_service),
):
    """Fetch all messages for a specific conversation ordered by creation time.

    Args:
        conversation_id: ID of the conversation to fetch messages from.
        service: Injected conversation service.

    Returns:
        List[MessageResponse]: All messages (user and assistant) in the conversation.

    Example:
        ::

            GET /erudi/conversations/42/fetch_messages
            → [
                {"id": 1, "role": "user", "content": "Hello"},
                {"id": 2, "role": "assistant", "content": "Hi there!"}
              ]

    Each message says whether it sits above the conversation's
    summarized-zone boundary (``summarized``: the gestures are refused
    there), from the same rule the gestures apply (``_message_responses``),
    evaluated once per read.

    Read only: a truncation an edit left half-done is detected (one WARNING
    per key) and never repaired here -- a GET deletes no rows and never races
    a gesture in flight; the next gesture or turn repairs
    (``ConversationService._settle_pending_truncation``).
    """
    logger.debug(f"Fetching messages for conversation {conversation_id}")
    await service.warn_pending_truncation(conversation_id)
    # Read-only operation, no commit needed
    rows = await run_in_threadpool(
        service.message_repo.get_messages_by_conversation,
        conversation_id,
    )
    return _message_responses(rows)


def _message_responses(rows) -> List[MessageResponse]:
    """``rows`` (a conversation's messages, in insertion order) as
    ``MessageResponse``s, each saying whether it sits in the summarized zone
    (``summarized``) -- the boundary
    (``truncation.summarized_zone_boundary_row_id``) evaluated once for the
    whole read. A user row carries its own position against the boundary; an
    answer takes its question's value, since the gesture an answer offers
    (regenerating it) is decided on its question -- the answer carrying an
    unresolved marker (a ``/compact`` separator, a 1.4.x one) sits at the
    boundary itself while its question is frozen. An answer with no question
    before it falls back to its own position."""
    boundary_row_id = summarized_zone_boundary_row_id(rows)
    responses = []
    question_in_zone: Optional[bool] = None
    for row in rows:
        in_zone = boundary_row_id is not None and row.id < boundary_row_id
        if row.sender == "user":
            question_in_zone = in_zone
            summarized = in_zone
        else:
            summarized = in_zone if question_in_zone is None else question_in_zone
        message = MessageResponse.model_validate(row)
        message.summarized = summarized
        responses.append(message)
    return responses


@router.get("/", response_model=List[ConversationResponse])
async def get_all_conversations(
    conversation_repo: ConversationRepository = Depends(get_conversation_repository),
):
    """Fetch all conversations from the database.

    Args:
        conversation_repo: Injected conversation repository.

    Returns:
        List[ConversationResponse]: All conversations with metadata (id, name,
            llm_id, creation date, last update).

    Example:
        ::

            GET /erudi/conversations/
            → [
                {
                  "id": 1,
                  "name": "Quantum Computing Discussion",
                  "llm_id": 5,
                  "created_at": "2025-10-24T10:30:00",
                  "temperature": 0.7,
                  "top_p": 0.9
                },
                ...
              ]

    Note:
        Does not include messages. Use GET /{conversation_id} for full details.
    """
    """
    Fetch all conversations.
    """
    logger.debug("Fetching all conversations")
    # Read-only operation, no commit needed
    return await run_in_threadpool(conversation_repo.get_all_conversations)


# Declared before ``/{conversation_id}``: a later declaration would let the id
# route take "search" as a path parameter and answer 422.
@router.get("/search", response_model=List[ConversationSearchHit])
async def search_conversations(
    q: str = Query(..., max_length=200, description="Text to find (title or message text)"),
    limit: int = Query(
        SEARCH_LIMIT, ge=1, le=SEARCH_LIMIT_MAX, description="How many conversations at most"
    ),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository),
):
    """Search the history by title and message text (#429), for the search palette.

    Case-insensitive substring match; the model's reasoning is not searched,
    nor an ephemeral conversation. Most recently active first, at most
    ``limit`` conversations (``SEARCH_LIMIT`` by default, ``SEARCH_LIMIT_MAX``
    at most); a blank ``q`` matches nothing. Each hit carries the conversation
    row and ``excerpt``: the text around the first match in its oldest
    matching message, or ``null`` when only the title matched.

    Example:
        ::

            GET /erudi/conversations/search?q=zeppelin&limit=8
            → [{"id": 7, "name": "Airships", "excerpt": "…how a zeppelin floats…", ...}]
    """
    logger.debug("Searching conversations")
    hits = await run_in_threadpool(conversation_repo.search_conversations, q, limit)
    return [
        ConversationSearchHit.model_validate(conv).model_copy(update={"excerpt": excerpt})
        for conv, excerpt in hits
    ]


# ===================== The folders a conversation works in =====================


@router.get("/folders/recent", response_model=List[FolderInfo])
async def get_recent_folders(service: ConversationService = Depends(get_conversation_service)):
    """The folders of the latest conversations (#541), the most recently used
    first, for the home page's choice. A folder that is not there now, or does
    not answer in time, is left out."""
    return await run_in_threadpool(service.recent_folders)


@router.post("/folders/check", response_model=FolderInfo)
async def check_folder(
    payload: FolderCheck, service: ConversationService = Depends(get_conversation_service)
):
    """Whether a conversation can work in the folder the user picked: its
    resolved path and how to show it. 422 ``FOLDER_REFUSED`` with
    ``detail.reason`` otherwise. The creation checks it again."""
    folder = await run_in_threadpool(service.check_folder, payload.path)
    return {"path": str(folder.path), **folders.display(folder.path)}


# ===================== The queue mirror =====================
# The routes under ``/queue/...`` are declared before the ``/{conversation_id}``
# ones, so no id route ever reads "queue" as a conversation id.


@router.post("/queue/settle", response_model=QueueSettleResponse)
async def settle_queues(queue: ConversationQueueService = Depends(get_queue_service)):
    """Put every queued message back in its conversation as a plain sent
    message (``ConversationQueueService.settle``).

    The renderer calls it at every boot and window reload, before it sends
    anything: the queue it owned is gone with the page. The backend never
    settles at its own start, so a backend restarted under a living window
    (the Settings inference-engine switch) leaves the window's queue alone.
    Nothing runs: no answer, no title, no compaction.

    Example:
        ::

            POST /erudi/conversations/queue/settle
            → {"dumped": {"42": 2}, "failed": []}

    A conversation whose settle failed is listed in ``failed`` (one ERROR
    each); its messages stay queued for the next settle, and the other
    conversations are settled all the same.
    """
    outcome = await queue.settle()
    return {"dumped": outcome.dumped, "failed": outcome.failed}


@router.patch("/queue/{queue_id}", response_model=QueueItemResponse)
async def update_queued_message(
    queue_id: QueueId,
    payload: QueueItemUpdate,
    queue: ConversationQueueService = Depends(get_queue_service),
):
    """Edit a queued message: each field sent replaces the stored one.

    Errors: 404 (``QUEUE_ITEM_NOT_FOUND``) when it is no longer queued,
    a hand-off or a settle that took it meanwhile included (the row is read
    locked; an edit never writes a taken row back); 422 when the edit leaves
    it with no text, no image and no document.
    """
    changes = payload.model_dump(exclude_unset=True)
    item = await run_in_threadpool(queue.update, queue_id, changes)
    return QueueItemResponse.of(item)


@router.delete("/queue/{queue_id}", response_model=QueueDeleteResponse)
async def delete_queued_message(
    queue_id: QueueId,
    queue: ConversationQueueService = Depends(get_queue_service),
):
    """Delete a queued message; idempotent (``{"deleted": false}`` when it
    was no longer queued)."""
    return {"deleted": await run_in_threadpool(queue.remove, queue_id)}


@router.post("/{conversation_id}/queue", response_model=QueueItemResponse, status_code=201)
async def queue_message(
    conversation_id: int,
    payload: QueueItemCreate,
    response: Response,
    queue: ConversationQueueService = Depends(get_queue_service),
):
    """Queue a message at the end of the conversation's queue.

    Idempotent on ``queue_id``: posting one already queued in this
    conversation returns it unchanged (200 instead of 201). The renderer
    waits for this answer before it sends the message, so a query's
    ``queue_id`` always names a row.

    Errors: 404 when the conversation does not exist or is being deleted;
    409 (``detail.reason: "queue_id_in_use"``) when the ``queue_id`` is
    queued in another conversation or already names a turn of this one; 422
    for a message with no text, no image and no document.
    """
    item, created = await run_in_threadpool(
        queue.add,
        conversation_id,
        payload.queue_id,
        payload.question,
        payload.image_paths,
        payload.attachments,
    )
    if not created:
        response.status_code = 200
    return QueueItemResponse.of(item)


@router.get("/{conversation_id}/queue", response_model=List[QueueItemResponse])
async def list_queued_messages(
    conversation_id: int,
    queue: ConversationQueueService = Depends(get_queue_service),
):
    """The conversation's queued messages, in queue order. 404 when the
    conversation does not exist or is being deleted."""
    items = await run_in_threadpool(queue.list, conversation_id)
    return [QueueItemResponse.of(item) for item in items]


@router.get("/{conversation_id}", response_model=ConversationWithMessagesResponse)
async def get_conversation_by_id(
    conversation_id: int,
    conversation_repo: ConversationRepository = Depends(get_conversation_repository),
    db: Session = Depends(get_db),
):
    """Fetch a single conversation by ID with all associated messages.

    Args:
        conversation_id: ID of the conversation to retrieve.
        conversation_repo: Injected conversation repository.

    Returns:
        ConversationWithMessagesResponse: Conversation metadata and full message
            history (user and assistant messages).

    Example:
        ::

            GET /erudi/conversations/42
            → {
                "id": 42,
                "name": "Python Tutorial",
                "llm_id": 3,
                "messages": [
                  {"role": "user", "content": "Explain decorators"},
                  {"role": "assistant", "content": "Decorators are..."}
                ],
                "temperature": 0.7,
                "custom_prompt": "You are a Python expert."
              }
    """
    """
    Fetch a single conversation by its ID, including messages.
    """
    logger.debug(f"Fetching conversation {conversation_id}")
    if conversation_turns.is_closing(conversation_id):
        # Being deleted (an ephemeral conversation the user just left): it is
        # gone for the reader, whose page must not reload it.
        raise ConversationNotFoundException(conversation_id)
    # Read-only operation, no commit needed
    conversation = await run_in_threadpool(
        conversation_repo.get_conversation_by_id,
        conversation_id,
    )
    # Opening a conversation whose assistant has a Knowledge Base pre-starts
    # the embedding child (#594), so the first KB use does not pay the spawn.
    await run_in_threadpool(_prewarm_kb_embedder, db, getattr(conversation, "llm_id", None))
    # The same per-message ``summarized`` flags as ``fetch_messages``, from
    # one boundary evaluation (the relationship is ordered by id).
    response = await run_in_threadpool(
        lambda: ConversationWithMessagesResponse.model_validate(conversation, from_attributes=True)
    )
    response.messages = await run_in_threadpool(_message_responses, conversation.messages)
    # The card waiting in it (#902), read from its pending rows.
    pending = await run_in_threadpool(approvals.pending_approval_of, db, conversation_id)
    response.pending_approval = PendingApproval.model_validate(pending) if pending else None
    return response


@router.post("/", response_model=ConversationResponse, status_code=201)
async def create_conversation(
    payload: ConversationCreate,
    service: ConversationService = Depends(get_conversation_service),
    db: Session = Depends(get_db),
):
    """Create a new conversation with specified LLM and generation parameters.

    Args:
        payload: ConversationCreate schema with llm_id, temperature, top_p,
            max_tokens, and optional custom_prompt.
        service: Injected conversation service.
        db: Database session for transaction control.

    Returns:
        ConversationResponse: Created conversation with auto-generated name
            (e.g., "New Conversation") and assigned ID.

    Example:
        ::

            POST /erudi/conversations/
            {
              "llm_id": 5,
              "temperature": 0.8,
              "top_p": 0.95,
              "max_tokens": 1024,
              "custom_prompt": "You are a creative writer."
            }
            → {
                "id": 123,
                "name": "New Conversation",
                "llm_id": 5,
                "temperature": 0.8,
                "top_p": 0.95,
                "max_tokens": 1024,
                "custom_prompt": "You are a creative writer."
              }

    Note:
        Use POST /{conversation_id}/generate_title to auto-generate a meaningful
        name after the first message exchange.
    """
    """Create a new conversation for a specific LLM (body JSON)."""
    try:
        conv = await run_in_threadpool(
            service.create_conversation,
            llm_id=payload.llm_id,
            temperature=payload.temperature,
            top_p=payload.top_p,
            max_tokens=payload.max_tokens,
            custom_prompt=payload.custom_prompt,
            web_search_enabled=payload.web_search_enabled,
            reasoning_effort=payload.reasoning_effort,
            compaction_threshold=payload.compaction_threshold,
            ephemeral=payload.ephemeral,
            permission_mode=payload.permission_mode,
            global_memory_enabled=payload.global_memory_enabled,
            folder_path=payload.folder_path,
            mcp_choices=payload.mcp_choices,
        )
        db.commit()
        logger.info(
            f"Conversation created: id={conv.id}, llm_id={payload.llm_id}, "
            f"ephemeral={conv.ephemeral}, "
            f"temperature={conv.temperature}, top_p={conv.top_p}, "
            f"max_tokens={conv.max_tokens}, "
            f"web_search_enabled={conv.web_search_enabled}, "
            f"reasoning_effort={conv.reasoning_effort}, "
            f"compaction_threshold={conv.compaction_threshold}"
        )
        # A new conversation on a KB assistant pre-starts the embedding
        # child (#594) like opening an existing one does.
        await run_in_threadpool(_prewarm_kb_embedder, db, payload.llm_id)
        if payload.mcp_choices:
            # A server it alone turned on starts now (#543).
            mcp_hub.sync_soon()
        return conv
    except Exception:
        db.rollback()
        raise


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: int,
    service: ConversationService = Depends(get_conversation_service),
    db: Session = Depends(get_db),
):
    """Delete a conversation, its messages (cascade), its checkpointer thread
    and its pasted images (``ConversationService.delete_conversation``).

    Waits for a turn, a title or a compaction still writing to the
    conversation before deleting anything; the renderer sends this, without
    confirmation, when the user leaves an ephemeral conversation (#428).

    Args:
        conversation_id: ID of the conversation to delete.
        service: Injected conversation service.
        db: Database session for transaction control.

    Returns:
        dict: Success confirmation message.

    Example:
        ::

            DELETE /erudi/conversations/42
            → {"message": "Conversation deleted successfully"}

    Warning:
        This is a permanent deletion. All messages in the conversation will
        also be deleted due to cascade constraints.
    """
    """
    Delete a conversation by its ID.
    """
    try:
        await service.delete_conversation(conversation_id)
        logger.info(f"Conversation deleted: id={conversation_id}")
        return {"message": "Conversation deleted successfully"}
    except Exception:
        db.rollback()
        raise


@router.patch("/{conversation_id}", response_model=ConversationResponse)
async def update_conversation(
    conversation_id: int,
    payload: ConversationUpdate,
    service: ConversationService = Depends(get_conversation_service),
    db: Session = Depends(get_db),
):
    """Update conversation metadata (name, LLM, generation parameters).

    Args:
        conversation_id: ID of the conversation to update.
        payload: ConversationUpdate schema with optional name, llm_id,
            temperature, top_p, max_tokens, custom_prompt.
        service: Injected conversation service.
        db: Database session for transaction control.

    Returns:
        ConversationResponse: Updated conversation with new metadata.

    Example:
        ::

            PATCH /erudi/conversations/42
            {
              "name": "Python Advanced Topics",
              "llm_id": 7,
              "temperature": 0.5,
              "max_tokens": 2048
            }
            → {
                "id": 42,
                "name": "Python Advanced Topics",
                "llm_id": 7,
                "temperature": 0.5,
                "max_tokens": 2048,
                ...
              }

    Note:
        Only provided fields are updated. Omitted fields remain unchanged.
        An ``llm_id`` different from the stored one switches the model and
        brings its saved values and recommended sampling
        (``ConversationService.update_conversation`` has the rule); the
        response is the updated conversation.
    """
    previous_llm = None
    if payload.llm_id is not None:
        previous_llm = await run_in_threadpool(
            lambda: service.conversation_repo.get_conversation_by_id(conversation_id).llm_id
        )
    try:
        result = await run_in_threadpool(
            service.update_conversation,
            conversation_id=conversation_id,
            name=payload.name,
            llm_id=payload.llm_id,
            temperature=payload.temperature,
            top_p=payload.top_p,
            max_tokens=payload.max_tokens,
            custom_prompt=payload.custom_prompt,
            web_search_enabled=payload.web_search_enabled,
            reasoning_effort=payload.reasoning_effort,
            compaction_threshold=payload.compaction_threshold,
            global_memory_enabled=payload.global_memory_enabled,
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    if previous_llm is not None and previous_llm != payload.llm_id:
        # A card asked under the old model is refused once the switch is
        # committed (#902): the new model never answers a step it did not
        # write, and a refused update refuses nothing.
        await service.settle_approval_for(conversation_id, approvals.CAUSE_MODEL_CHANGE)
    return result


@router.post("/{conversation_id}/generate_title")
async def generate_title(
    conversation_id: int,
    payload: ConversationQuery,
    service: ConversationService = Depends(get_conversation_service),
):
    """Stream AI-generated conversation title based on first message.

    Uses the loaded LLM to generate a concise title (1-5 words) summarizing
    the conversation topic. Streams the checked title once, when generation ends.

    Args:
        conversation_id: ID of the conversation to generate title for.
        payload: ConversationQuery with question (typically first user message).
        service: Injected conversation service.

    Returns:
        StreamingResponse: Text stream with generated title (text/plain).

    Example:
        ::

            POST /erudi/conversations/42/generate_title
            {
              "question": "Explain quantum entanglement in simple terms"
            }
            → StreamingResponse: "Quantum Entanglement Basics"

    Note:
        Title generation uses the same LLM as the conversation but with
        a specialized prompt: "Generate a 1-5 word title for: {question}"
    """
    """Generate a title for the conversation based on the first message."""
    return StreamingResponse(
        service.generate_title_stream(conversation_id, payload.question),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{conversation_id}/query")
async def query_and_respond(
    conversation_id: int,
    payload: ConversationQuery,
    service: ConversationService = Depends(get_conversation_service),
):
    """Stream AI response to user query and persist message history.

    This is the core conversation endpoint. It:
    1. Loads conversation history and LLM configuration
    2. Appends user message to history
    3. Streams AI-generated response token-by-token
    4. Saves both user message and AI response to database after streaming

    Args:
        conversation_id: ID of the conversation to query.
        payload: ConversationQuery with user_message and optional kb_id
            (knowledge base for RAG injection).
        service: Injected conversation service.

    Returns:
        StreamingResponse: NDJSON event stream (application/x-ndjson), one event
            per line as the turn produces it, for real-time display in frontend.

    With ``regenerate: true`` (the row id of the answer's source message in
    ``regenerate_user_message_id``, a new ``client_turn_id``, no question),
    the named message and everything after it -- later messages included --
    are removed from both stores and the message runs again as this turn,
    rebuilt from its stored row
    (``ConversationService._take_back_for_regenerate``). Its star is kept;
    the title is never touched.

    With ``edit_of_message_id`` (the edited row's id, a new
    ``client_turn_id``, and the edited content like a normal send), the named
    message and everything after it -- later questions included -- are
    removed from both stores, the edited message takes its place as this
    turn, and the turn runs on it
    (``ConversationService._truncate_for_edit``). The new row starts
    unstarred; the title is never touched.

    Raises:
        StateConflictException: 409 (``reason: turn_id_reused``) when the
            payload's ``client_turn_id`` already names a turn of this
            conversation, or 409 (``reason: queue_item_gone``) when its
            ``queue_id`` names no message queued in it; for a regenerate, 409
            (``reason: nothing_to_regenerate``) when the named message is no
            user row of the conversation, 409 (``reason: summarized_zone``)
            when its row is above the summarized-zone boundary, 409 (``reason:
            history_unclear``) when it has no turn name and another message
            follows it; for an edit, 409 (``reason:
            nothing_to_edit``) when the named message is no user row of the
            conversation, 409 (``reason: summarized_zone``) when its row is
            above the summarized-zone boundary, 409 (``reason:
            history_unclear``) when it cannot be matched with the thread;
            nothing is written.
        ConversationNotFoundException: 404 for a regenerate or an edit in an
            unknown conversation.

    Example:
        ::

            POST /erudi/conversations/42/query
            {
              "user_message": "What is the capital of France?",
              "kb_id": null
            }
            → StreamingResponse: "The capital of France is Paris..."

    Note:
        - Supports RAG: If kb_id provided, injects relevant KB chunks into prompt
        - Messages are saved AFTER streaming completes (ensures full response captured)
        - Uses the conversation's temperature and top_p; the output budget is
          derived from the model's context window, not from the request
    """
    """Query the conversation and get a streaming response."""
    # NDJSON (#90): one JSON event per line (answer / thinking / tool_call /
    # tool_result / error / done). The renderer splits the body on newlines and
    # parses each line; generate_title keeps the
    # plain-text protocol.
    # A turn name already used in this conversation is a 409 before the
    # stream starts: nothing is written.
    await service.refuse_reused_turn_id(conversation_id, payload.client_turn_id)
    await service.refuse_stale_regenerate(conversation_id, payload)
    await service.refuse_stale_edit(conversation_id, payload)
    # So is a queued message that is no longer queued (sent, put back).
    await service.refuse_gone_queue_item(conversation_id, payload.queue_id)
    return StreamingResponse(
        service.query_and_respond_stream(conversation_id, payload),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/{conversation_id}/compact",
    response_model=CompactionResponse,
    response_model_exclude_none=True,
)
async def compact_conversation(
    conversation_id: int,
    service: ConversationService = Depends(get_conversation_service),
):
    """Summarize the conversation's earlier messages now (``/compact``, #585).

    The same summary as the automatic compaction, keeping the answer before
    the last question onward. Returns ``{"summarized": N, "reason",
    "summary"}``, or ``{"summarized": 0}`` when there is nothing to compact
    (a single exchange, or nothing new since the last ``/compact``; decided
    without loading the model). The separator is saved below the last answer
    (a ``compaction`` event with ``manual: true`` in its trace).

    Errors: 404 unknown conversation, or deleted while its summary ran (its
    thread is then deleted again); 409 ``STATE_CONFLICT`` when the
    conversation has no model (``detail.reason: "no_model"``, never
    re-assigned) or ends with an unanswered question (``"unanswered_question"``,
    read under the generation guard); 409 ``ENGINE_BUSY`` when an answer, a
    reload or a memory check holds the model past 2 s; 503
    ``COMPACTION_FAILED`` when the summary, or the summarized thread, could
    not be written (nothing changed; this WARNING, carrying the causes, is
    the failure's one record); 500 ``COMPACTION_SEPARATOR_NOT_SAVED`` when the
    history was summarized but the separator could not be saved.
    """
    try:
        return await service.compact_conversation(conversation_id)
    except CompactionFailedException as exc:
        # The app degraded on its own: the model could not write the
        # summary, and nothing was changed.
        logger.warning(
            f"Manual compaction of conversation {conversation_id} failed; "
            f"nothing was changed: {exc.trace}"
        )
        return app_error_response(exc)


@router.post(
    "/{conversation_id}/turns/{client_turn_id}/retract",
    response_model=TurnRetractResponse,
)
async def retract_turn(
    conversation_id: int,
    client_turn_id: Annotated[str, Path(pattern=CLIENT_TURN_ID_PATTERN)],
    service: ConversationService = Depends(get_conversation_service),
):
    """Take back the turn the client named ``client_turn_id`` ("Take back my
    message"; ``ConversationService.retract_turn``).

    The client stops the turn's stream (and its title request) first. The
    retract waits for the conversation's open work to end (the stopped turn
    persisting its answer), then removes the turn's question and everything after it from
    the checkpointer thread and from the messages table -- the messages that
    slipped into its answer at its tool boundaries included (#798), and any
    user rows with no answer between them and the turn (through the API
    alone, the messages a settle put back after a turn a killed process left
    unanswered); a query sent meanwhile waits for it. A conversation left empty takes the default name
    back; the pasted images of the removed question are deleted.

    Returns ``{"removed": bool, "title_reset": bool}`` (``removed`` False:
    neither store held the turn, nothing removed; ``title_reset``: no message
    is left, the name is the default one). Errors: 404 unknown conversation,
    or one being deleted; 409 ``STATE_CONFLICT`` (``detail.reason:
    "not_last_turn"``) when another question follows the turn's answer, or
    (``detail.reason: "summarized_zone"``) when the turn sits above the
    summarized-zone boundary -- a summary holds its question -- either way
    nothing written; 422 when ``client_turn_id`` is not a UUID in its
    canonical 8-4-4-4-12 form (either case: one UUID is one name); 500
    ``DATABASE_ERROR`` when the thread write runs past its bound (the table
    is untouched).
    """
    return await service.retract_turn(conversation_id, client_turn_id.lower())


# ===================== Permissions and approval cards (#902) =====================


@router.get("/{conversation_id}/permissions", response_model=ConversationPermissionsResponse)
async def get_conversation_permissions(conversation_id: int, db: Session = Depends(get_db)):
    """The conversation's own permission mode (null: it follows the global
    one), the mode in effect, its own rules, and the id of the approval card
    waiting in it, if any. 404 for an unknown conversation."""
    return await run_in_threadpool(conversation_permissions, db, conversation_id)


@router.put("/{conversation_id}/permissions", response_model=ConversationPermissionsResponse)
async def put_conversation_permissions(
    conversation_id: int,
    payload: ConversationPermissionsUpdate,
    service: ConversationService = Depends(get_conversation_service),
    db: Session = Depends(get_db),
):
    """Set the conversation's own mode (``mode``: one of the three, or null
    to follow the global one) and rules (``rules``: a null decision removes
    the conversation's rule for that key); omitted fields are kept. A mode
    change of the mode in effect refuses the approval card waiting in it
    (``settled`` true), once the update is committed: it was asked under the
    old mode. 400 for an invalid key, 404 for an unknown conversation."""
    before = await run_in_threadpool(conversation_permissions, db, conversation_id)
    result = await run_in_threadpool(update_conversation_permissions, db, conversation_id, payload)
    settled = False
    if result.effective_mode != before.effective_mode:
        # Compared in effect (null -> the global mode it already follows
        # changes nothing), and once the update is committed (a refused
        # update refuses nothing).
        settled = await service.settle_approval_for(conversation_id, approvals.CAUSE_MODE_CHANGE)
    if settled:
        result = await run_in_threadpool(conversation_permissions, db, conversation_id)
    return result.model_copy(update={"settled": settled})


@router.post("/{conversation_id}/approvals/{approval_id}")
async def answer_approval(
    conversation_id: int,
    approval_id: Annotated[str, Path(max_length=36)],
    payload: ApprovalDecision,
    service: ConversationService = Depends(get_conversation_service),
):
    """Answer the approval card ``approval_id`` and resume its turn.

    ``decision``: ``allow_once``, ``allow_conversation`` (also writes an
    Allow rule for the card's tools in this conversation), ``allow_always``
    (a global Allow rule) or ``refuse`` (``reason``, optional, is what the
    model reads). The card's rows flip before the stream starts; the stream
    is the turn's NDJSON (the events of ``/query``): ``turn`` with
    ``resumed: true`` and the paused turn's question id, the
    ``approval_decision`` event, the resumed answer, and ``done`` with the
    paused turn's answer row, which the resumed answer continues.

    Errors: 404 unknown conversation; 409 ``STATE_CONFLICT`` (``detail.reason:
    "approval_not_pending"``) when the card no longer waits (answered,
    stopped, settled by another gesture), nothing changed; a card answered
    by another gesture between the check and the stream ends the stream on
    an ``error`` with ``refused: "approval_not_pending"``.
    """
    answer = await service.answer_approval(
        conversation_id, approval_id, payload.decision, payload.reason
    )
    return StreamingResponse(
        service.resume_turn_stream(conversation_id, answer),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{conversation_id}/approvals/{approval_id}/stop", response_model=ApprovalStopResponse)
async def stop_approval(
    conversation_id: int,
    approval_id: Annotated[str, Path(max_length=36)],
    service: ConversationService = Depends(get_conversation_service),
):
    """Stop while the card ``approval_id`` waits: Stop is a refusal. The
    card's calls are refused, its step is closed in the thread and its
    answer becomes the interrupted line; no model runs. 404 unknown
    conversation; 409 ``approval_not_pending`` when it no longer waits."""
    return await service.stop_approval(conversation_id, approval_id)


@router.get("/{conversation_id}/workdir", response_model=WorkdirResponse)
async def get_workdir(
    conversation_id: int,
    service: ConversationService = Depends(get_conversation_service),
):
    """Where the conversation's shell works (``/workspace``, #541). The folder
    the user chose (``chosen``): ``exists`` says whether it is there now, and
    turns true again by itself when it comes back. Else its own work folder in
    the agent's home, created at the agent's first write. For "Open the
    folder", which the Electron side asks for itself, and for the "Folder not
    found" state. 404 unknown conversation."""
    return await run_in_threadpool(service.workdir_of, conversation_id)


@router.get("/{conversation_id}/context", response_model=ContextUsageResponse)
async def get_context_usage(
    conversation_id: int,
    service: ConversationService = Depends(get_conversation_service),
):
    """The conversation's context usage (``/context``, #608): a snapshot.

    What the next request would carry -- system prompt, tool schemas,
    messages (past search results as their short placeholder) and the
    previous summary -- in estimated tokens, counted as the compaction counts
    them, plus the free space below the compaction threshold and the
    auto-compaction reserve above it, against the window the conversation
    works with (allocated when its model is loaded, trained otherwise).
    Never loads the model, never waits for it, never writes anything.

    Errors: 404 unknown conversation; 409 ``STATE_CONFLICT`` when the
    conversation has no model (``detail.reason: "no_model"``, never
    re-assigned).
    """
    return await service.context_usage(conversation_id)


@router.post("/star_message")
async def star_message(
    payload: MessageStarRequest,
    message_repo: MessageRepository = Depends(get_message_repository),
    db: Session = Depends(get_db),
):
    """Mark a message as starred (bookmarked for later reference).

    Args:
        payload: MessageStarRequest with message_id to star.
        message_repo: Injected message repository.
        db: Database session for transaction control.

    Returns:
        dict: Success confirmation with state="success".

    Example:
        ::

            POST /erudi/conversations/star_message
            {
              "message_id": 345
            }
            → {"state": "success", "message": "Message starred successfully"}

    Note:
        Starred messages can be filtered/highlighted in frontend for quick access
        to important responses or bookmarked content.
    """
    """Star a message in the conversation."""
    try:
        await run_in_threadpool(message_repo.star_message, payload.message_id)
        db.commit()
        logger.info(f"Message starred: message_id={payload.message_id}")
        return {"state": "success", "message": "Message starred successfully"}
    except Exception:
        db.rollback()
        raise


@router.post("/unstar_message")
async def unstar_message(
    payload: MessageStarRequest,
    message_repo: MessageRepository = Depends(get_message_repository),
    db: Session = Depends(get_db),
):
    """Remove star/bookmark from a previously starred message.

    Args:
        payload: MessageStarRequest with message_id to unstar.
        message_repo: Injected message repository.
        db: Database session for transaction control.

    Returns:
        dict: Success confirmation with state="success".

    Example:
        ::

            POST /erudi/conversations/unstar_message
            {
              "message_id": 345
            }
            → {"state": "success", "message": "Message unstarred successfully"}
    """
    """Unstar a message in the conversation."""
    try:
        await run_in_threadpool(message_repo.unstar_message, payload.message_id)
        db.commit()
        logger.info(f"Message unstarred: message_id={payload.message_id}")
        return {"state": "success", "message": "Message unstarred successfully"}
    except Exception:
        db.rollback()
        raise
