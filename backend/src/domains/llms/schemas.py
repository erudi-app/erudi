"""Pydantic validation schemas for LLM management and download jobs.

This module defines data transfer objects (DTOs) for the LLMs domain, separating:
- **LLM metadata**: Model catalog entries (name, link, quantization status).
- **Download jobs**: Background tasks for downloading and quantizing models from HuggingFace.

Schema Hierarchy:
- LLMBase → LLMCreate, LLMResponse (inheritance pattern).
- DownloadJobResponse (standalone, aliased fields for API compatibility).

Model State Encoding (local field):
- 0: Remote only (browsable but not downloaded).
- 1: Local (downloaded and ready for inference).
- 2: Downloading (temporary placeholder during download).
- 3: Cloud (a provider's model, #901; here, the assistants made from one).

Quantization Status (quantized field):
- False: Not quantized (full precision or unknown).
- True: Pre-quantized (model already in 4-bit/8-bit format).

Example:
    from src.domains.llms.schemas import LLMCreate, DownloadJobResponse
    from fastapi import FastAPI

    app = FastAPI()

    @app.post("/llms", response_model=LLMResponse)
    def create_llm(llm: LLMCreate):
        return db.create(llm)
"""

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator
from typing import Any, Dict, Generic, List, Literal, Optional, TypeVar
from datetime import datetime

from src.domains.conversations.schemas import CustomPrompt, Temperature, TopP
from src.domains.user_settings.schemas import CompactionThreshold, ReasoningEffort


class SamplingDefaultsResponse(BaseModel):
    """Resolved per-model sampling defaults (#388), the shape
    ``src.database.generation_hints.SamplingDefaults.to_dict`` produces.

    ``source`` says which capture stage the values came from
    (``base_generation_config`` / ``quant_generation_config`` / ``model_card``)
    or ``none`` when the publisher gives no usable recommendation and the
    neutral defaults apply -- the UI tells the user in that case. ``evidence``
    is the model-card sentence the values were read from (``model_card`` only;
    debugging aid, not displayed). ``top_k`` / ``min_p`` / ``presence_penalty``
    are None unless the captured block defines them (and are then the only case
    the backend puts them on the wire). ``max_tokens_cap`` is no longer a UI
    field ceiling -- there is no max-tokens field: it is the model-and-engine
    cap that ``max_tokens`` (the FALLBACK output budget, used only when the
    engine cannot report the window it loaded with) is clamped to,
    min(model context window, engine context window).
    """

    temperature: float
    top_p: float
    max_tokens: int
    repetition_penalty: float
    repetition_context_size: int
    max_tokens_cap: int
    source: str
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    presence_penalty: Optional[float] = None
    base_repo: Optional[str] = None
    evidence: Optional[str] = None


class ModelProvider(BaseModel):
    """The cloud provider an assistant's model runs at (#901)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    protocol: Literal["openai", "anthropic"]
    reach: Literal["computer", "network", "internet"] = Field(
        ..., description="What its address reaches"
    )


class LLMBase(BaseModel):
    """Base schema for LLM metadata with minimal required fields.

    Attributes:
        name: Human-readable model name (e.g., "llama-3-8b-instruct").
        local: Download state - 0=remote, 1=local/ready, 2=downloading.
        link: HuggingFace model ID or local filesystem path.
    """

    name: str = Field(..., min_length=1, description="Model name must not be empty")
    local: int = Field(
        ..., ge=0, le=2, description="Must be 0 (remote), 1 (ready), or 2 (downloading)"
    )
    link: str


class LLMCreate(LLMBase):
    """Request schema for creating a new LLM catalog entry.

    Inherits all fields from LLMBase. Used when seeding database from HuggingFace
    or manually registering a model.

    Example:
        >>> llm_data = LLMCreate(name="Qwen2.5-7B", local=0, link="Qwen/Qwen2.5-7B-Instruct")
        >>> response = requests.post("/llms", json=llm_data.model_dump())
    """

    pass


class LLMResponse(LLMBase):
    """Response schema with full LLM metadata including database ID.

    Extends LLMBase with optional fields for detailed model information. Used by
    all read endpoints (list, get, search).

    Attributes:
        id: Database primary key.
        type: Model family (e.g., "llama", "qwen", "mistral").
        description: Model description from HuggingFace or user annotation.
        model_metadata: JSON string with additional metadata (vocab size, context length).
        quantized: Boolean - False=not quantized, True=pre-quantized (already in 4-bit/8-bit format).
        param_size: Model size in billions of parameters (positive), or None if unmeasured (#201).
    """

    id: int
    local: int = Field(..., ge=0, le=3, description="LLMBase's states, or 3 (cloud)")
    link: Optional[str] = Field(
        default=None, description="None for a cloud model, and an assistant that lost its own"
    )
    type: Optional[str] = None
    description: Optional[str] = None
    model_metadata: Optional[str] = None
    quantized: Optional[bool] = False
    supports_tools: Optional[bool] = None
    supports_tools_wire: Optional[bool] = Field(
        default=None,
        description="True=tool calls verified to parse into structured calls on the active engine's wire (#298); False=verified unreliable; None=unverified (routes systematic)",
    )
    param_size: Optional[float] = Field(
        default=None, gt=0, description="Parameter size in billions; None when unmeasured (#201)"
    )
    conversational: Optional[bool] = Field(
        default=None,
        description="True=instruction-tuned/chat model; drives IT-first recommendations and list order (#182). None=unknown",
    )
    category: Optional[str] = Field(
        default="general",
        description="Capability category: general/code/reasoning/math/vision/medical/function/safety (#122)",
    )
    # KB-assistant identity (#225/#208): the cards need to tell assistants apart
    # from regular models to show the weights-of-<base> wording, the orphan badge
    # and the rebind affordance. Plain column pass-throughs from the entity.
    is_attached_to_kb: Optional[bool] = Field(
        default=None,
        description="True when this row is a KB assistant (specialized copy bound to a Knowledge Base)",
    )
    kb_id: Optional[int] = Field(
        default=None, description="The assistant's KnowledgeBase id (None for regular models)"
    )
    # Only an assistant made from a cloud model has one: the models of the
    # providers themselves are listed by ``/erudi/providers``.
    provider: Optional[ModelProvider] = Field(
        default=None, description="Where the assistant's model runs; None on this computer"
    )
    provider_model: Optional[str] = Field(
        default=None, description="The provider's id for the assistant's model"
    )
    # Captured sampling facts (#388): raw column pass-through, mostly for
    # debugging; the UI reads the resolved ``sampling_defaults`` below.
    generation_hints: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Captured base-repo generation facts (generation_config subset, context_length, supports_thinking); None = no hints",
    )
    # Structured catalog facts (src.database.catalog_facts): raw column
    # pass-through, read by the Models page (family, generation, release date,
    # downloads, likes, benchmark values and ranking...). See docs/guides/llms.md,
    # "Catalog facts" and "Benchmark ranking".
    catalog_facts: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Family, line, kind, generation, name size, total parameters, mixture of experts, lineup, release date, downloads and likes of the base repository, and the benchmark values its official card publishes with its place in the catalog's ranking; None = no facts",
    )
    # Real artifact size: the bytes the downloader fetches (catalog rows, from
    # the snapshot) or the measured on-disk footprint (installed rows). The UI
    # reads it before its per-parameter estimate, which misses e.g. a VLM's
    # vision tower by 25-35 %. None = unknown -> the estimate stands.
    artifact_size_bytes: Optional[int] = Field(
        default=None,
        gt=0,
        description="Real download / on-disk size in bytes; None when unknown (the UI falls back to its estimate)",
    )

    @computed_field
    @property
    def published_at(self) -> Optional[str]:
        """ISO-8601 publication date shown on the cards, or None when unknown.

        Read from the ``Created:`` line of ``model_metadata`` (the base repo's
        creation date for a curated row), so there is no column and no network
        call; a row whose metadata lacks the line yields None (#561).
        """
        from src.utils.hf_model_metadata import published_at_from_metadata

        return published_at_from_metadata(self.model_metadata)

    @computed_field
    @property
    def sampling_defaults(self) -> SamplingDefaultsResponse:
        """Per-model sampling defaults resolved at read time (#388): the values a
        new conversation seeds its sliders from. Pure function over
        this row (captured generation_config, else the neutral constants), no DB
        column."""
        from src.database.generation_hints import resolve_sampling_defaults

        return SamplingDefaultsResponse(**resolve_sampling_defaults(self).to_dict())

    @computed_field
    @property
    def context_window(self) -> Optional[int]:
        """The model's TRAINED context window in tokens, or None when unknown.

        A fact of the artifact (``generation_hints.context_length``: the GGUF
        metadata for llama.cpp entries, ``config.json`` elsewhere) -- it
        survives restarts and machines, unlike ``allocated_context_window``
        below. First-class here so the UI does not dig through the hints blob.
        """
        from src.cloud.model import DEFAULT_WINDOW
        from src.database.generation_hints import trained_context_window

        return trained_context_window(self) or (DEFAULT_WINDOW if self.provider else None)

    @computed_field
    @property
    def allocated_context_window(self) -> Optional[int]:
        """The window the engine's loaded child actually runs with, or None.

        Non-None ONLY when this row is the CURRENTLY LOADED model: the value
        (``BaseEngine.effective_context_tokens``) belongs to a running child,
        depends on the machine and its memory state (llama-server's fit can
        shrink it below ``context_window``), and is never persisted. Computed
        on the fly like ``runnable``: cheap attribute reads, no I/O, and any
        failure degrades to None (window unknown).
        """
        if self.local != 1:
            return None
        from src.core import config

        engine = getattr(config, "LLM_Engine", None)
        if engine is None:
            return None
        try:
            loaded_id = getattr(engine, "_model_id", None)
            # get_model_and_tokenizer's llm_id is typed str while rows carry
            # int ids; compare their string forms so neither shape lies.
            if loaded_id is None or str(loaded_id) != str(self.id):
                return None
            moved = getattr(engine, "serves_other_weights", None)
            if callable(moved) and moved(self.link):
                return None
            probe = getattr(engine, "effective_context_tokens", None)
            window = probe() if callable(probe) else None
        except Exception:
            return None
        if isinstance(window, int) and not isinstance(window, bool) and window > 0:
            return window
        return None

    @computed_field
    @property
    def runnable(self) -> bool:
        """Whether this model can run on the active engine's hardware.

        Computed on the fly (no DB column). The catalog is built only from repos in
        the engine's format (filter=FORMAT_TAG), so every entry is runnable by
        construction; the lone exception is a KNOWN_BROKEN quant that load-crashes
        on this engine (see BaseEngine.is_runnable). Defaults to True when the engine
        is unknown, so nothing is hidden by accident.
        """
        if self.local != 0:
            return True
        from src.core import config

        engine = getattr(config, "LLM_Engine", None)
        if engine is None:
            return True
        try:
            return bool(engine.is_runnable(self.link or ""))
        except Exception:
            return True

    @computed_field
    @property
    def supports_vision(self) -> Optional[bool]:
        """Image-input capability, derived for downloaded models (#133).

        Computed on the fly (no DB column), like ``runnable``: the engine reads
        the artifact (mmproj projector for llama.cpp, ``config.json`` for MLX).
        Only meaningful once downloaded, so remote rows stay None. None = unknown
        and the UI treats it as permissive — it disables the image attach button
        only on an explicit False, never blocking a real VLM by accident.

        Short-circuits to None when the weights are known to be gone
        (``weights_available`` False, #376): probing a path that cannot exist
        would make the engine raise a 500-class exception whose constructor
        logs an ERROR on every listing poll, for a request that returns 200.
        """
        if self.provider:
            return (self.generation_hints or {}).get("images") is not False
        if self.local != 1 or not self.link:
            return None
        if self.weights_available is False:
            return None
        from src.domains.llms.repository import detect_supports_vision

        return detect_supports_vision(self.link)

    @computed_field
    @property
    def weights_available(self) -> Optional[bool]:
        """Whether the model's weights still exist on disk (#208).

        Computed on the fly (no DB column), like ``supports_vision``: it is
        self-healing, so a base model whose files were removed to orphan its KB
        assistants reports False here without any migration. Only meaningful for
        a downloaded model, so remote/downloading rows stay None. A local model
        with a missing/empty link, or a link that no longer exists on disk,
        reports False -- the UI reads this to prompt a rebind onto a new base.
        """
        if self.local != 1:
            return None
        if not self.link:
            return False
        from pathlib import Path

        try:
            return Path(self.link).exists()
        except Exception:
            return False

    class Config:
        """Pydantic configuration for LLMResponse model.

        Enables ORM mode to directly convert SQLAlchemy Llm entities to Pydantic models.
        """

        from_attributes = True


class UpdateTargetResponse(BaseModel):
    """The catalog row an installed model updates to."""

    llm_id: int = Field(description="Catalog row id (the by-id download route takes it)")
    name: str
    base_repo: str = Field(description="The base repository the catalog row stands for")
    release_date: Optional[str] = Field(
        default=None, description="ISO-8601 creation date of the base repository; None = unknown"
    )
    artifact_size_bytes: Optional[int] = Field(
        default=None, description="Download size in bytes; None = unknown"
    )
    params_b: Optional[float] = Field(
        default=None, description="The size the Update compared, in billions of parameters"
    )


class UpdateStatusResponse(BaseModel):
    """Whether a newer version of an installed model fits this computer.

    ``available``: ``target`` names it. ``up_to_date``: no newer release of the
    model's line and kind. ``no_fit``: newer releases exist, none of the same
    architecture and a close size that fits this computer. ``none``: the newer
    release is already installed, the model is outside the retained families,
    its generation or architecture cannot be read, or this computer's memory
    is not known yet.
    """

    state: Literal["available", "up_to_date", "no_fit", "none"]
    target: Optional[UpdateTargetResponse] = None


class LocalLLMResponse(LLMResponse):
    """An installed model, with its Update state (``GET /llms/local``)."""

    update: UpdateStatusResponse = Field(
        default_factory=lambda: UpdateStatusResponse(state="none"),
        description="Update state computed by the backend from the catalog facts and this computer's memory",
    )


class HFSearchResult(BaseModel):
    """A live HuggingFace search hit (not a persisted catalog row).

    Returned by GET /search/huggingface. The frontend renders these and POSTs the
    chosen one to POST /download/huggingface (by link), so results never pollute the
    curated catalog.
    """

    link: str = Field(..., description="HuggingFace repo id, e.g. mlx-community/Foo-4bit")
    name: str
    param_size: Optional[float] = Field(
        default=None, gt=0, description="Billions of params; None when unmeasured (#201)"
    )
    category: str = "general"
    downloads: int = 0
    likes: int = 0
    gated: bool = False
    pipeline_tag: Optional[str] = None
    quantized: bool = True
    published_at: Optional[str] = Field(
        default=None, description="ISO-8601 creation date of the repo; None when unknown (#561)"
    )
    artifact_size_bytes: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Bytes of the files a download of this repo fetches, read from Hugging Face; "
            "None when it could not be read in time (the card shows the estimate) (#761)"
        ),
    )


class HFDownloadRequest(BaseModel):
    """Body for POST /download/huggingface — download a model picked from HF search
    by its repo id, without it having to exist in the catalog first."""

    # An ``owner/name`` Hub repo id: each part starts and ends with a letter,
    # digit or underscore. The link is written into the row's metadata lines
    # (``Model ID:``, ``Source Repo:``), so nothing else (a newline, a URL, a
    # path) gets through.
    link: str = Field(
        ...,
        pattern=r"^[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?/[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?$",
        description="HuggingFace repo id to download, owner/name",
    )
    name: Optional[str] = None
    type: Optional[str] = None
    param_size: Optional[float] = Field(
        default=None, gt=0, description="Billions of params; None when unmeasured (#201)"
    )
    quantized: bool = True
    category: str = "general"
    published_at: Optional[str] = Field(
        default=None,
        description="ISO-8601 date the search hit carried; stored as the row's Created line (#561)",
    )


class DependentAssistant(BaseModel):
    """One KB assistant that shares a base model's weights (COPIED link, #209).

    Deleting the base would leave this assistant's link dangling (orphaned),
    hence it is surfaced before the delete so the user can decide.
    """

    id: int
    name: str
    kb_id: int
    conversation_count: int = Field(..., ge=0)


class DependentsResponse(BaseModel):
    """What a base-model deletion would affect (GET /llms/{id}/dependents, and
    the payload of the 409 raised by DELETE without ``orphan_dependents``).

    Attributes:
        assistants: KB assistants sharing the model's weights (empty when none).
        own_conversation_count: Conversations bound to the model itself.
        total_conversation_count: own + every dependent assistant's count.
    """

    assistants: List[DependentAssistant]
    own_conversation_count: int = Field(..., ge=0)
    total_conversation_count: int = Field(..., ge=0)


class LoadedModelResponse(BaseModel):
    """The model whose inference child is up (GET /llms/loaded, #619).

    Attributes:
        llm_id: Id of the loaded model.
        name: Its name, as the conversation header shows it.
    """

    llm_id: int
    name: str


class GenerationHolderResponse(BaseModel):
    """Who holds the generation lock: ``kind`` is conversation, title,
    compact, unload or maintenance; ``conversation_id`` only when it belongs
    to a conversation. ``load`` is no holder: a model load a stopped request
    left running in the background while nobody holds the lock, with the
    ``conversation_id`` of that request."""

    kind: Literal["conversation", "title", "compact", "unload", "maintenance", "load"]
    conversation_id: Optional[int] = None


class GenerationStatusResponse(BaseModel):
    """GET /llms/generation/status: whether the engine is busy, who holds it,
    and how many acquisitions queue behind the holder."""

    busy: bool
    holder: Optional[GenerationHolderResponse] = None
    waiting: int


class UnloadRequest(BaseModel):
    """Body for POST /llms/loaded/unload (#619): the model the Unload button
    names. Strict: a string, a bool or a float is refused."""

    llm_id: int = Field(..., strict=True, description="Id of the model to unload")


class RebindRequest(BaseModel):
    """Body for POST /llms/{assistant_id}/rebind -- re-point an orphaned KB
    assistant at a new base model whose weights exist."""

    new_base_llm_id: int = Field(..., description="Id of the local base model to rebind onto")


class ModelUpdateTarget(BaseModel):
    """The release an update downloads: its catalog row, with what the
    confirmation says of it."""

    llm_id: int = Field(
        description="The catalog row the update downloads, or the installed model when there is nothing to download"
    )
    name: str
    base_repo: str = Field(description="What the start request names the release by")
    release_date: Optional[str] = Field(default=None, description="ISO-8601; None = unknown")
    artifact_size_bytes: Optional[int] = Field(
        default=None, description="Download size in bytes; None = unknown"
    )


class ModelUpdatePreview(BaseModel):
    """What updating an installed model does (``GET /llms/{llm_id}/update``).

    Attributes:
        llm_id: The installed model.
        name: Its name.
        target: The release that replaces it.
        to_download: False when that release is already installed and only the
            move is left to do (an update whose move failed, ``move_failed``).
        size_difference_bytes: The new model's size less the old one's
            (negative: the new one is lighter); None when either is unknown.
        conversation_count: Conversations of the model that move.
        assistant_count: Knowledge-base assistants that follow.
        assistant_conversation_count: Conversations of those assistants.
        disk_free_bytes: Free space where the models are stored; None when it
            could not be read.
        disk_required_bytes: What the download needs free, both models
            staying on the disk until it ends; None when its size is unknown
            or there is nothing to download.
        enough_disk: False when the update would be refused for want of
            space; True when there is room or nothing could be measured.
    """

    llm_id: int
    name: str
    target: ModelUpdateTarget
    to_download: bool
    size_difference_bytes: Optional[int] = None
    conversation_count: int = Field(..., ge=0)
    assistant_count: int = Field(..., ge=0)
    assistant_conversation_count: int = Field(..., ge=0)
    disk_free_bytes: Optional[int] = None
    disk_required_bytes: Optional[int] = None
    enough_disk: bool


class ModelUpdateRequest(BaseModel):
    """Body of ``POST /llms/{llm_id}/update``: the release the user confirmed
    (``target.base_repo`` of the preview; a catalog refresh can change the
    row ids in between, never this name) and whether to keep the old model."""

    model_config = ConfigDict(extra="forbid")

    target_base_repo: str = Field(..., min_length=1)
    keep_old: bool = Field(default=False, strict=True)


class DownloadUpdateResponse(BaseModel):
    """The update a download carries.

    ``state``: ``pending`` (downloading, or about to move: nothing of the old
    model changed), ``moved`` (conversations and assistants are on the new
    model; the old one is deleted once nothing uses it), ``done``,
    ``not_applied`` (nothing was moved: the download failed or was cancelled,
    or ``error_code`` says why). The update is over in the last two states,
    and as soon as there is an ``error_code``: ``delete_failed`` comes with
    ``moved``. ``old_llm_id`` is None once the old model is deleted."""

    old_llm_id: Optional[int] = None
    keep_old: bool
    state: Literal["pending", "moved", "done", "not_applied"]
    error_code: Optional[
        Literal[
            "loses_images",
            "loses_tools",
            "new_model_unusable",
            "new_model_missing",
            "move_failed",
            "delete_failed",
        ]
    ] = None


class DownloadJobResponse(BaseModel):
    """Response schema for download job status with progress tracking.

    Encodes the state of a background download task, including progress metrics,
    file paths, and error information. The job_id field is aliased from 'id' to
    avoid conflicts with LLM IDs in API responses.

    Attributes:
        job_id: Database primary key (aliased from 'id').
        remote_model_id: HuggingFace model ID (e.g., "meta-llama/Llama-3-8B").
        local_model_id: ID of temp LLM entry created during download, None once
            that entry is deleted (cleanup nulls the FK server-side).
        remote_model_link: HuggingFace URL or API endpoint.
        local_model_link: Filesystem path to final model after quantization.
        status: Job state - "pending", "running", "completed", "failed", "cancelled".
        total_bytes: Total download size in bytes.
        progress: Download progress percentage (0.0-100.0).
        total_time_elapsed: Seconds elapsed since job start.
        time_left: Estimated seconds remaining (updated each poll).
        error_message: Exception message if status="failed", None otherwise.
            English, for the log and Diagnostics.
        error_code: Stable code of the failure if status="failed" (see
            ``DOWNLOAD_ERROR_CODES``), which the interface translates; None
            otherwise, and on a job that failed before codes were stored.
        created_at: Job creation timestamp.
        updated_at: Last status update timestamp (used for stale job detection).
        update: The installed model this download updates and how far that
            is; None for an ordinary download.

    Example:
        >>> job = DownloadJobResponse(
        ...     id=42, remote_model_id="Qwen/Qwen2.5-7B-Instruct", status="running",
        ...     progress=65.0, time_left=120.5, ...
        ... )
        >>> print(job.job_id)  # 42 (aliased from 'id')
    """

    job_id: int = Field(..., alias="id")
    remote_model_id: str = Field(..., min_length=1)
    local_model_id: Optional[int] = None
    remote_model_link: str = Field(..., min_length=1)
    local_model_link: Optional[str] = None
    status: str = Field(..., pattern="^(pending|running|completed|failed|cancelled)$")
    total_bytes: float = Field(default=0.0, ge=0)
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    total_time_elapsed: float = Field(default=0.0, ge=0)
    time_left: float = Field(default=0.0, ge=0)
    error_message: Optional[str] = None
    error_code: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None
    update: Optional[DownloadUpdateResponse] = None

    class Config:
        """Pydantic configuration for DownloadJobResponse model.

        Enables ORM mode and validates field names by alias (job_id aliased from id).
        """

        from_attributes = True
        validate_by_name = True


# ---------------------------------------------------------------------------
# Per-model conversation defaults (#609)
# ---------------------------------------------------------------------------

DefaultSource = Literal["saved", "settings", "model", "fallback"]
_T = TypeVar("_T")


class ResolvedDefault(BaseModel, Generic[_T]):
    """One resolved conversation value and where it came from: ``saved`` (with
    ``/config global``), ``settings`` (the user settings), ``model`` (the
    publisher's recommendation) or ``fallback`` (a constant)."""

    value: _T
    source: DefaultSource


class ConversationDefaultsResponse(BaseModel):
    """The values a new conversation on ``llm_id`` starts from, per field
    (``src.domains.llms.conversation_defaults``)."""

    llm_id: int
    reasoning_effort: ResolvedDefault[ReasoningEffort]
    temperature: ResolvedDefault[float]
    top_p: ResolvedDefault[float]
    compaction_threshold: ResolvedDefault[int]
    web_search_enabled: ResolvedDefault[bool]
    custom_prompt: ResolvedDefault[str]


class ConversationDefaultsUpdate(BaseModel):
    """Body of ``PUT /llms/{llm_id}/conversation_defaults``: a partial update.

    A field left out is unchanged; an explicit ``null`` clears the saved
    value (the field then resolves from the settings or the model). Empty or
    whitespace-only ``custom_prompt`` clears the saved instructions: empty
    instructions are never saved. The bounds are the conversation's own; an
    unknown field is refused (422) rather than silently dropped.
    """

    model_config = ConfigDict(extra="forbid")

    reasoning_effort: Optional[ReasoningEffort] = None
    temperature: Optional[Temperature] = None
    top_p: Optional[TopP] = None
    compaction_threshold: Optional[CompactionThreshold] = None
    web_search_enabled: Optional[bool] = None
    custom_prompt: Optional[CustomPrompt] = None

    @field_validator("custom_prompt")
    @classmethod
    def _empty_instructions_clear(cls, value: Optional[str]) -> Optional[str]:
        return value if value is not None and value.strip() else None

    def changes(self) -> Dict[str, Any]:
        """The fields the request carried (``model_fields_set``), None = clear."""
        return {field: getattr(self, field) for field in self.model_fields_set}
