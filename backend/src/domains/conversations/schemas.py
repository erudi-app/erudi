"""Pydantic schemas for conversation and message data validation.

This module defines request/response schemas for:
- Message creation and responses (user/assistant messages)
- Conversation CRUD operations (create, update, read)
- Query parameters for streaming generation
- Bulk operations (delete multiple conversations)
- Message starring (bookmarking)

Schema Hierarchy:
    ::

        MessageBase → MessageResponse
        ConversationBase → ConversationCreate, ConversationUpdate, ConversationResponse
        ConversationResponse → ConversationWithMessagesResponse

Validation Rules:
    - Message content: non-empty, no length cap
    - Message sender: Must be "user" or "assistant"
    - Temperature: 0.0-2.0
    - Top-p: 0.0-1.0
    - Max tokens: 1-32768
    - Custom prompt: no character cap (the model's context window bounds it)
    - A field left out of a creation is resolved per model
      (``src.domains.llms.conversation_defaults``)

Example:
    Create conversation request::

        payload = ConversationCreate(
            llm_id=5,
            temperature=0.7,
            top_p=0.9,
            max_tokens=2048,
            custom_prompt="You are a helpful coding assistant."
        )

    Query conversation with message::

        query = ConversationQuery(
            question="Explain asyncio in Python",
            temperature=0.5,
        )

Note:
    All schemas use Pydantic v2 field validation with clear error messages.
    from_attributes=True allows ORM model conversion to schema.
"""

"""
Pydantic schemas for conversation-related data validation.
"""
from pydantic import AfterValidator, BaseModel, Field, model_validator, validator
from datetime import datetime
from typing import Annotated, Dict, List, Literal, Optional

from src.domains.mcp.schemas import ConversationMcpUpdate
from src.domains.permissions.schemas import PendingApproval, PermissionMode
from src.domains.user_settings.schemas import CompactionThreshold, ReasoningEffort
from src.entities.Conversation import TEMPERATURE_MAX, TEMPERATURE_MIN, TOP_P_MAX, TOP_P_MIN

# The conversation values a request may carry, with the bounds the entity
# enforces (``src.entities.Conversation``), one bound per value on every path:
# conversation creation, update and turn query, and the
# per-model defaults (``src.domains.llms.schemas.ConversationDefaultsUpdate``).
Temperature = Annotated[float, Field(ge=TEMPERATURE_MIN, le=TEMPERATURE_MAX)]
TopP = Annotated[float, Field(ge=TOP_P_MIN, le=TOP_P_MAX)]
# Custom instructions have no character cap: the model's context window is
# their bound (an oversized prompt gets the honest overflow answer, #599), and
# instructions stored before the per-model defaults may be of any length.
CustomPrompt = str
# The client's name for a turn: a UUID it generates, in its canonical
# 8-4-4-4-12 hexadecimal form (either case, kept in lowercase so one UUID is
# one name). Nothing else is accepted, the app's own message ids included
# (``erudi-next-request``): the name becomes the question's id in the thread.
CLIENT_TURN_ID_PATTERN = (
    r"^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$"
)
ClientTurnId = Annotated[
    str,
    Field(pattern=CLIENT_TURN_ID_PATTERN),
    AfterValidator(str.lower),
]
# The client's name for a queued message: the same form as a turn's name. A
# queued message put back in its conversation by the settle keeps it as its
# turn name (``client_turn_id``).
QueueId = ClientTurnId


class MessageBase(BaseModel):
    """Base schema for messages with sender and content validation.

    Attributes:
        sender: Message sender, must be "user" or "assistant".
        content: Message content, non-empty, no length cap.
    """

    """Base schema for messages."""
    sender: str = Field(..., description="Message sender (user or assistant)")
    content: str = Field(..., min_length=1, description="Message content")

    @validator("sender")
    def validate_sender(cls, v):
        """Ensure sender is either 'user', 'assistant', or 'llm'.

        Args:
            v: Sender value to validate.

        Returns:
            str: Validated sender value.

        Raises:
            ValueError: If sender is not "user", "assistant", or "llm".
        """
        if v not in ["user", "assistant", "llm"]:
            raise ValueError('Sender must be either "user", "assistant", or "llm"')
        return v


class MessageResponse(MessageBase):
    """Schema for message responses with database fields.

    Extends MessageBase with id, conversation_id, timestamp, starred.

    Attributes:
        id: Database message ID.
        conversation_id: Parent conversation ID.
        timestamp: Message creation timestamp.
        starred: Whether message is bookmarked (default False).
        trace: Optional list of the assistant turn's non-answer stream events
            (thinking / tool_call / tool_result, and the compaction ``done``
            events, #614) for replay on reload (#90).
        client_turn_id: The client's name for the turn, on its user row
            (``ConversationQuery.client_turn_id``); None otherwise.
        attachments: What a user row's question carried, as sent
            (``messages.attachments``: ``{"question", "image_paths",
            "attachments"}``):
            what the edit composer prefills from and what a take-back puts
            back in the input. None on an assistant row and on rows stored
            before 1.4.0.
        summarized: Whether the row is in the conversation's summarized
            zone (``truncation.in_summarized_zone``, the rule the edit, the
            regenerate and the take-back refusals apply): what an interface
            hides those gestures by. An answer takes its question's value.
            Computed once per conversation read (``fetch_messages``, the
            conversation with its messages); False elsewhere.
    """

    """Schema for message responses."""
    id: int = Field(..., description="Message ID")
    conversation_id: int = Field(..., description="Parent conversation ID")
    timestamp: datetime = Field(..., description="Message creation timestamp")
    starred: bool = Field(default=False, description="Whether message is starred")
    trace: Optional[List[dict]] = Field(
        default=None,
        description=(
            "Assistant turn's non-answer stream events (thinking/tool activity, "
            "compaction markers), for replay (#90, #614)"
        ),
    )
    client_turn_id: Optional[str] = Field(
        default=None,
        description="The client's name for the turn, on its user row (None otherwise)",
    )
    attachments: Optional[dict] = Field(
        default=None,
        description=(
            "What the question carried, as sent (the words as typed, the images' "
            "paths, the documents' paths); None on an assistant row and on rows "
            "stored before 1.4.0"
        ),
    )
    summarized: bool = Field(
        default=False,
        description=(
            "Whether the row is in the conversation's summarized zone: only "
            "a summary of that part remains in the model's memory, so it "
            "cannot be edited, regenerated or taken back (the gestures "
            "answer 409 summarized_zone there) -- what an interface hides "
            "those gestures by. An answer takes its question's value: the "
            "gesture an answer offers (regenerating it) is decided on its "
            "question. Computed on the conversation reads (fetch_messages "
            "and the conversation with its messages), from the same rule "
            "the gestures apply"
        ),
    )

    class Config:
        from_attributes = True


class ConversationBase(BaseModel):
    """Base schema for conversations with required LLM ID.

    Attributes:
        llm_id: ID of the LLM model to use for this conversation.
    """

    """Base schema for conversations."""
    llm_id: int = Field(..., description="ID of the LLM to use")


class ConversationCreate(ConversationBase):
    """Schema for creating new conversations with generation parameters.

    Attributes:
        llm_id: Inherited from ConversationBase.
        temperature: Sampling temperature (0.0-2.0).
        top_p: Nucleus sampling threshold (0.0-1.0).
        max_tokens: Legacy fallback ceiling, used ONLY when the engine
            cannot report a context window; with a window, the output
            budget is automatic and this value is ignored.
        custom_prompt: Custom system prompt (no character cap).
        web_search_enabled, reasoning_effort, compaction_threshold: The
            conversation's own settings.
        ephemeral: Whether the conversation is deleted when the user leaves
            it (#428); False when omitted.

        Every field but ``llm_id`` is optional; one left out (None) is
        resolved per model, see the field comments below.

    Example:
        ::

            conv = ConversationCreate(
                llm_id=3,
                temperature=0.8,
                top_p=0.95,
                max_tokens=2048,
                custom_prompt="You are a creative storyteller."
            )
    """

    """Schema for creating new conversations."""
    # None = "resolve it" (#388, #609): every field the client leaves out is
    # resolved by ``src.domains.llms.conversation_defaults`` -- the value saved
    # for the model with ``/config global``, else the user settings (effort,
    # web search, threshold) or the model's recommendation (temperature,
    # top_p), else a constant. An explicit value always wins.
    temperature: Optional[Temperature] = Field(
        default=None,
        description="Sampling temperature; None resolves the model's saved or recommended value",
    )
    top_p: Optional[TopP] = Field(
        default=None,
        description="Nucleus sampling threshold; None resolves the model's saved or recommended value",
    )
    max_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=32768,
        description="Maximum number of tokens to generate; None resolves the model's default (#388)",
    )
    custom_prompt: Optional[CustomPrompt] = Field(
        default=None,
        description=(
            "Custom system prompt. None resolves the instructions saved for the "
            "model (#609), else empty; an explicit value, empty included, wins."
        ),
    )
    web_search_enabled: Optional[bool] = Field(
        default=None,
        description=(
            "Per-conversation web-search toggle (#310). None resolves the value "
            "saved for the model, else the global user-settings default; an "
            "explicit value wins."
        ),
    )
    reasoning_effort: Optional[ReasoningEffort] = Field(
        default=None,
        description=(
            "How much the model may deliberate before answering. None resolves "
            "the level saved for the model, else the global user-settings "
            "default; an explicit value wins."
        ),
    )
    compaction_threshold: Optional[CompactionThreshold] = Field(
        default=None,
        description=(
            "Share of the working window, in percent (50-90, step 5), at which "
            "the conversation compacts (#607). None resolves the threshold saved "
            "for the model, else the global user-settings default; an explicit "
            "value wins."
        ),
    )
    # Set here only (#428): no update changes it, so a conversation is
    # ephemeral from its first message or never.
    ephemeral: bool = Field(
        default=False,
        description=(
            "Ephemeral conversation (#428): never listed or searched, no generated "
            "title, deleted when the user leaves it or the app stops."
        ),
    )
    # The permission mode the draft's settings window set (#902); None: the
    # conversation follows the global mode.
    permission_mode: Optional[PermissionMode] = None
    # The MCP switches the same window changed (#543).
    mcp_choices: List[ConversationMcpUpdate] = Field(default_factory=list, max_length=512)
    global_memory_enabled: bool = Field(
        default=True,
        description="Whether the agent reads and writes the global memory here (#578).",
    )
    # The folder of the computer the conversation works in (#541), set here
    # only. The backend resolves and checks it (``src.shell.folders``).
    folder_path: Optional[str] = Field(
        default=None,
        description=(
            "Absolute path of the folder the conversation works in; None: a free "
            "conversation. A folder that cannot be worked in is refused (422 "
            "FOLDER_REFUSED, ``detail.reason``); it never changes afterwards."
        ),
    )


class FolderInfo(BaseModel):
    """A folder of the computer a conversation works in: its path, its name
    and where it is (the user's home written ``~``)."""

    path: str
    name: str
    parent: str


class FolderCheck(BaseModel):
    """A folder the user picked, to check before a conversation starts in it."""

    path: str


class ConversationUpdate(ConversationBase):
    """Schema for partial conversation updates (PATCH operations).

    All fields are optional to support partial updates. Only provided
    fields will be updated in the database. A different ``llm_id`` switches
    the model and applies its saved values and recommended sampling
    (``ConversationService.update_conversation``).

    Attributes:
        llm_id: Optional LLM ID override.
        name: Optional conversation name.
        temperature: Optional temperature override.
        top_p: Optional top_p override.
        max_tokens: Legacy fallback ceiling (window-less engines only);
            persisted but ignored whenever the engine reports a window.
        custom_prompt: Optional system prompt override.

    Example:
        ::

            update = ConversationUpdate(
                name="Python Best Practices",
                temperature=0.3  # Only update name and temperature
            )
    """

    """Schéma utilisé pour les mises à jour partielles (PATCH)."""

    llm_id: Optional[int] = None
    name: Optional[str] = None
    temperature: Optional[Temperature] = None
    top_p: Optional[TopP] = None
    max_tokens: Optional[int] = None
    custom_prompt: Optional[CustomPrompt] = None
    web_search_enabled: Optional[bool] = None
    reasoning_effort: Optional[ReasoningEffort] = None
    compaction_threshold: Optional[CompactionThreshold] = None
    global_memory_enabled: Optional[bool] = None


class ProviderInfo(BaseModel):
    """The cloud provider a conversation goes to (#901): its name, and what its
    address reaches (this computer, its network, or the internet)."""

    name: str
    reach: Literal["computer", "network", "internet"]


class ConversationResponse(ConversationBase):
    """Schema for conversation responses with full metadata.

    Attributes:
        id: Conversation database ID.
        created_at: Conversation creation timestamp.
        last_message_time: Timestamp of most recent message.
        name: Conversation display name.
        temperature: Current temperature setting.
        top_p: Current top_p setting.
        max_tokens: Current max_tokens setting.
        custom_prompt: Current system prompt.
        ephemeral: Whether the conversation is deleted when the user leaves it.
        permission_mode: The conversation's own permission mode, or None when
            it follows the global one (#902).
        global_memory_enabled: Whether the agent uses the global memory in it.
        approval_pending: Whether an approval card waits in it (the history's
            indicator).
        folder: The folder it works in, or None for a free conversation.
        provider: The provider its messages go to, None for a model of this
            computer.
    """

    id: int
    # Overrides the required llm_id from ConversationBase: NULL once the bound
    # model is deleted (#225). The conversation survives, unbound, awaiting a
    # switch to another model -- so reads must not 500 on a null FK.
    llm_id: Optional[int] = None
    created_at: datetime
    last_message_time: datetime
    name: str
    temperature: float
    top_p: float
    max_tokens: int
    custom_prompt: str
    web_search_enabled: bool
    reasoning_effort: ReasoningEffort
    compaction_threshold: CompactionThreshold
    ephemeral: bool
    permission_mode: Optional[PermissionMode] = None
    global_memory_enabled: bool = True
    approval_pending: bool = False
    folder: Optional[FolderInfo] = None
    provider: Optional[ProviderInfo] = None

    class Config:
        from_attributes = True


class ConversationSearchHit(ConversationResponse):
    """A conversation the history search found (#429).

    Attributes:
        excerpt: The text around the first match in its oldest matching
            message, whitespace collapsed, with an ellipsis on each side that
            was cut; ``None`` when only the title matched.
    """

    excerpt: Optional[str] = None


class ConversationWithMessagesResponse(ConversationResponse):
    """Extended conversation response including full message history.

    Attributes:
        messages: List of all MessageResponse objects in conversation.

    Example:
        ::

            GET /conversations/42
            → ConversationWithMessagesResponse {
                id: 42,
                name: "Python Tutorial",
                messages: [
                  MessageResponse(...),
                  MessageResponse(...)
                ]
              }
    """

    messages: List[MessageResponse]
    # The approval card waiting in the conversation (#902), else None.
    pending_approval: Optional[PendingApproval] = None


class ConversationQuery(BaseModel):
    """Schema for querying conversations with streaming generation parameters.

    Attributes:
        question: User message/query to send to LLM.
        images: Optional base64 data-URL images attached to the question (vision models).
        image_paths: Local filesystem path of each image, parallel to ``images``.
        attachments: Local filesystem paths of documents/folders attached to the question.
        temperature: Optional temperature override for this query only (0.0-2.0).
        top_p: Optional top_p override for this query only (0.0-1.0).
        max_new_tokens: Accepted and ignored -- the output budget is computed per
            model call from the context window the model runs in
            (``src.agents.output_budget``), so nothing on the client sets it.
            The field stays on the schema so an older client is answered, not
            rejected with a 422.
        custom_prompt: Optional system prompt override for this query only;
            left out (None), the conversation's stored instructions apply, and
            an explicit "" runs the turn without any.
        client_turn_id: Optional name the client gives the turn: a UUID it
            generates, in the canonical 8-4-4-4-12 hexadecimal form (either
            case; kept in lowercase). One turn of its conversation: a name
            already used there is refused (409). Kept on the user row and used
            as the id of the question's ``HumanMessage`` in the checkpointer
            thread; the ``turn`` event echoes it. Left out, the row has none
            and the thread's question gets a generated id.
        regenerate: Answer a message again, as a new turn named
            ``client_turn_id`` (required, a new name): the message is the
            user row ``regenerate_user_message_id`` (required), the source
            of any answer below the summarized-zone boundary. The server
            removes it and everything after it -- later messages included --
            from both stores and rebuilds it from its stored row (text,
            images, documents). The request carries no message of its own:
            ``question`` is left out or empty, and ``images``,
            ``image_paths`` and ``attachments`` are left out (anything else
            is a 422).
        regenerate_user_message_id: With ``regenerate``, the row id of the
            message whose answer the user asked to regenerate. Refused (409
            from the endpoint, or ``refused`` on the stream's ``error``
            event): ``nothing_to_regenerate`` (the row is gone or is no user
            row of the conversation), ``summarized_zone`` (the row is above
            the summarized-zone boundary), ``history_unclear`` (a row without
            a turn name that another message follows, or one the thread
            cannot be aligned with), ``turn_in_progress`` (earlier work could
            still write).
        edit_of_message_id: Edit the user row of this id (any of the user's
            messages after the summarized-zone boundary, a slipped-in one
            included): the row and everything after it leave both stores, and
            this request's content -- question, images, documents, like a
            normal send -- takes its place as the new turn named by
            ``client_turn_id`` (required, a new name). Refused (409 from the
            endpoint, or ``refused`` on the stream's ``error`` event):
            ``nothing_to_edit`` (the row is gone or is no user row of the
            conversation), ``summarized_zone`` (the row is above the
            summarized-zone boundary), ``history_unclear`` (a row the thread cannot
            be aligned with), ``turn_in_progress`` (earlier work could still
            write). Exclusive with ``regenerate`` and ``queue_id``.
        queue_id: Optional name of the queued message this query sends
            (``QueueItemCreate.queue_id``). The queued row is deleted in the
            transaction that writes the question, so the message is never
            both queued and sent; an unknown or already sent one is refused
            (409) before anything is written. The question keeps
            ``client_turn_id`` as its name.

    Example:
        ::

            query = ConversationQuery(
                question="Explain list comprehensions",
                temperature=0.3,
            )
    """

    # Required on a normal turn (``_check_regenerate``); a regenerate
    # carries none.
    question: str = ""
    images: Optional[List[str]] = Field(
        default=None,
        description="Optional base64 data-URL images attached to the question (vision models)",
    )
    image_paths: Optional[List[str]] = Field(
        default=None,
        description="Local filesystem paths for each image (parallel to images, empty string when unavailable)",
    )
    attachments: Optional[List[str]] = Field(
        default=None,
        description=(
            "Local filesystem paths of documents (or folders of documents) attached "
            "to the question; read on this machine, never uploaded (#492)"
        ),
    )
    temperature: Optional[Temperature] = None
    top_p: Optional[TopP] = None
    max_new_tokens: Optional[int] = None
    custom_prompt: Optional[CustomPrompt] = None
    client_turn_id: Optional[ClientTurnId] = Field(
        default=None,
        description=(
            "The client's name for this turn (a UUID it generates), kept on the "
            "user row and as the question's id in the checkpointer thread"
        ),
    )
    regenerate: bool = Field(
        default=False,
        description=(
            "Answer a message again as a new turn: the message and everything "
            "after it leave both stores, and the server rebuilds the message "
            "from its stored row"
        ),
    )

    regenerate_user_message_id: Optional[int] = Field(
        default=None,
        description=("With regenerate: the row id of the question whose answer is regenerated"),
    )

    edit_of_message_id: Optional[int] = Field(
        default=None,
        description=(
            "Edit the user row of this id: it and everything after it leave both "
            "stores, and this request's content takes its place as the new turn "
            "named by client_turn_id (then required, and new). Exclusive with "
            "regenerate and queue_id"
        ),
    )

    @model_validator(mode="after")
    def _check_regenerate(self):
        if not self.regenerate:
            if "question" not in self.model_fields_set:
                raise ValueError("question is required")
            if self.regenerate_user_message_id is not None:
                raise ValueError("regenerate_user_message_id goes with regenerate")
            return self._check_edit()
        if self.edit_of_message_id is not None:
            raise ValueError("a regenerate edits no message: the two are exclusive")
        if self.client_turn_id is None or self.regenerate_user_message_id is None:
            raise ValueError(
                "a regenerate needs a new client_turn_id and the regenerate_user_message_id "
                "of its question"
            )
        if self.question or self.images or self.image_paths or self.attachments:
            raise ValueError(
                "a regenerate carries no question, images or attachments: "
                "the server rebuilds them from the stored message"
            )
        if self.queue_id is not None:
            raise ValueError("a regenerate sends no queued message")
        return self

    def _check_edit(self):
        if self.edit_of_message_id is None:
            return self
        if self.client_turn_id is None:
            raise ValueError("an edit needs a new client_turn_id for the turn it starts")
        if self.queue_id is not None:
            raise ValueError("an edit sends no queued message")
        return self

    queue_id: Optional[QueueId] = Field(
        default=None,
        description=(
            "The queued message this query sends (POST /conversations/{id}/queue): "
            "deleted from the queue in the transaction that writes the question; "
            "an unknown or already sent one is refused (409) before anything is written"
        ),
    )


def has_queued_content(question: Optional[str], image_paths, attachments) -> bool:
    """Whether a queued message carries something to send: text, or the path
    of an image, a document or a folder (a blank path does not count)."""
    paths = [*(image_paths or []), *(attachments or [])]
    return bool((question or "").strip() or any(p and p.strip() for p in paths))


class QueueItemCreate(BaseModel):
    """A message to queue behind the answer being written
    (``POST /conversations/{id}/queue``).

    Attributes:
        queue_id: The client's name for the queued message, a UUID it
            generates (``ClientTurnId``'s form, kept in lowercase). Posting
            the same one again returns the queued message unchanged.
        question: The typed text; ``''`` when the attachments carry the
            message.
        image_paths: Local paths of the attached images (saved files: a
            pasted image is saved before it is queued).
        attachments: Local paths of the attached documents or folders.

    A message with no text, no image and no document is refused (422).
    """

    queue_id: QueueId
    question: str = ""
    image_paths: Optional[List[str]] = None
    attachments: Optional[List[str]] = None

    @model_validator(mode="after")
    def _not_empty(self):
        if not has_queued_content(self.question, self.image_paths, self.attachments):
            raise ValueError("A queued message needs text, an image or a document")
        return self


class QueueItemUpdate(BaseModel):
    """An edit of a queued message (``PATCH /conversations/queue/{queue_id}``):
    each field sent replaces the stored one (``null`` clears a list), each
    field left out is kept. An edit that leaves the message empty is refused
    (422)."""

    question: Optional[str] = None
    image_paths: Optional[List[str]] = None
    attachments: Optional[List[str]] = None


class QueueItemResponse(BaseModel):
    """A queued message as stored: its name, its conversation, its place in
    the conversation's queue and what it carries."""

    queue_id: str
    conversation_id: int
    position: int
    question: str
    image_paths: Optional[List[str]] = None
    attachments: Optional[List[str]] = None
    created_at: datetime

    @classmethod
    def of(cls, item) -> "QueueItemResponse":
        return cls(
            queue_id=item.id,
            conversation_id=item.conversation_id,
            position=item.position,
            question=item.question,
            image_paths=item.image_paths,
            attachments=item.attachments,
            created_at=item.created_at,
        )


class QueueDeleteResponse(BaseModel):
    """``DELETE /conversations/queue/{queue_id}``: whether the message was
    still queued (the delete is idempotent)."""

    deleted: bool


class QueueSettleResponse(BaseModel):
    """``POST /conversations/queue/settle``: how many queued messages were put
    back in each conversation, by conversation id (conversations with none
    left out), and the conversations whose settle failed (their messages stay
    queued for the next settle)."""

    dumped: Dict[int, int]
    failed: List[int]


class MessageStarRequest(BaseModel):
    """Schema for starring/unstarring messages.

    Attributes:
        message_id: ID of the message to toggle star state.

    Example:
        ::

            POST /conversations/star_message
            {
              "message_id": 345
            }
    """

    message_id: int = Field(..., description="ID of the message to toggle star state")


class CompactionResponse(BaseModel):
    """What a manual compaction did (``POST /conversations/{id}/compact``).

    ``summarized`` counts the questions and answers the summary replaced
    (0: nothing to compact, and then nothing else is said); ``reason`` is
    ``length`` or ``memory``, as on the automatic compaction's separator;
    ``summary`` is the summary's text. The separator itself is saved in the
    last answer's trace.
    """

    summarized: int
    reason: Optional[str] = None
    summary: Optional[str] = None


class TurnRetractResponse(BaseModel):
    """What taking back a turn did
    (``POST /conversations/{id}/turns/{client_turn_id}/retract``).

    ``removed``: the turn was found and removed (its rows, its messages in
    the checkpointer thread, or both); False when neither store held it, and
    then nothing was removed. ``title_reset``: no message is left in the
    conversation, and its name is the default one again.
    """

    removed: bool
    title_reset: bool


class ContextCategories(BaseModel):
    """The context panel's blocks, in estimated tokens.

    ``system_prompt + tools + messages + summary`` is what the next request
    would carry (``used``); ``free`` is what is left below the compaction
    threshold and ``autocompaction_buffer`` the reserve above it, so the six
    add up to the working window while ``used`` fits in it.
    """

    system_prompt: int
    tools: int
    messages: int
    summary: int
    free: int
    autocompaction_buffer: int


class ContextWindow(BaseModel):
    """The window the counts are a share of.

    ``working`` is the denominator: the allocated window folded with the
    memory ceiling when this conversation's model is loaded
    (``model_loaded``), the trained window otherwise; ``None`` when neither is
    known. ``allocated`` exists only while the model is loaded;
    ``reduced_by_memory`` says this computer's memory bounds it;
    ``cut_by_estimate`` says the window is below the trained one because of
    the engine's conservative estimate of the model's memory needs (a
    sliding-window model on the CUDA or CPU engine), not this computer's
    memory; ``reduced_by_brake`` says the memory brake's cap put the
    allocated window under the one sized at spawn. At most one of the three
    is true.
    """

    working: Optional[int] = None
    allocated: Optional[int] = None
    trained: Optional[int] = None
    reduced_by_memory: bool
    cut_by_estimate: bool = False
    reduced_by_brake: bool = False
    model_loaded: bool


class ContextUsageResponse(BaseModel):
    """``GET /conversations/{id}/context``: a snapshot, never stored.

    ``kb_excerpts_excluded``: an assistant that searches its knowledge base on
    every question is counted without the excerpts a question retrieves.
    ``over_window``: the next request would not fit the window (it will be
    summarized first). ``mcp_tools_left_out``: the MCP tools it has on that the
    requests have no room for, by the name the model would call.
    """

    categories: ContextCategories
    window: ContextWindow
    kb_excerpts_excluded: bool
    mcp_tools_left_out: List[str]
    over_window: bool


class WorkdirResponse(BaseModel):
    """Where a conversation's shell works (#541): the folder the user chose
    (``chosen``), or its own work folder in the agent's home."""

    path: str
    exists: bool
    chosen: bool = False
