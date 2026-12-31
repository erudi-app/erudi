"""Core exception handling for Erudi.

This module defines the exception hierarchy used throughout the application.
All business exceptions inherit from AppBaseException and provide structured
error reporting with HTTP status codes and custom error codes.

Exception Hierarchy:
    AppBaseException (base class)
    ├── ModelNotFoundException (404, MODEL_NOT_FOUND)
    ├── InvalidInputException (422, INVALID_INPUT)
    ├── StateConflictException (400, STATE_CONFLICT)
    ├── DatabaseException (500, DATABASE_ERROR)
    ├── FileSystemException (500, FILESYSTEM_ERROR)
    ├── HuggingFaceAPIException (503, HUGGINGFACE_API_ERROR)
    ├── ModelLoadingException (500, MODEL_LOADING_ERROR)
    ├── GenerationException (500, GENERATION_ERROR)
    ├── GenerationTimeoutException (504, GENERATION_TIMEOUT)
    ├── KnowledgeBaseNotFoundException (404, KB_NOT_FOUND)
    ├── EmbeddingModelMissingException (409, EMBEDDING_MODEL_MISSING)
    ├── NothingIndexedException (422, NOTHING_INDEXED)
    ├── UnreadableDocumentException (422, DOCUMENT_UNREADABLE)
    ├── ConversationNotFoundException (404, CONVERSATION_NOT_FOUND)
    ├── FolderRefusedException (422, FOLDER_REFUSED)
    ├── MessageNotFoundException (404, MESSAGE_NOT_FOUND)
    ├── SkillNotFoundException (404, SKILL_NOT_FOUND)
    ├── SkillRefusedException (422, SKILL_REFUSED)
    ├── InsufficientMemoryException (507, INSUFFICIENT_MEMORY)
    ├── UnsupportedPlatformException (501, UNSUPPORTED_PLATFORM)
    ├── DownloadJobNotFoundException (404, DOWNLOAD_JOB_NOT_FOUND)
    ├── TokenizationException (500, TOKENIZATION_ERROR)
    ├── ConfigurationException (500, CONFIGURATION_ERROR)
    ├── EngineException (500, LLM_ENGINE_FAILURE)
    │   └── ModelLoadCancelledException (500, LLM_ENGINE_FAILURE)
    ├── HardwareException (500, HARDWARE_ERROR)
    ├── EngineBusyException (409, ENGINE_BUSY)
    ├── LoadedModelChangedException (409, LOADED_MODEL_CHANGED)
    ├── CompactionFailedException (503, COMPACTION_FAILED)
    ├── CompactionSeparatorException (500, COMPACTION_SEPARATOR_NOT_SAVED)
    ├── ProviderNotFoundException (404, PROVIDER_NOT_FOUND)
    ├── ProviderRefusedException (422 | 409, PROVIDER_REFUSED)
    ├── CloudCallException (502, PROVIDER_ERROR)
    ├── McpServerNotFoundException (404, MCP_SERVER_NOT_FOUND)
    ├── McpAddressRefusedException (422, MCP_ADDRESS_REFUSED)
    ├── McpCommandRefusedException (422, MCP_COMMAND_REFUSED)
    ├── SecretStoreUnavailableException (409, SECRET_STORE_UNAVAILABLE)
    ├── SecretStoreException (409, SECRET_STORE_LOCKED | 500, SECRET_STORE_ERROR)
    └── SessionTokenRefusedException (401, SESSION_TOKEN_REQUIRED |
        SESSION_TOKEN_INVALID | SESSION_TOKEN_NOT_CONFIGURED)

Fonctionnalités:
- Structured exception hierarchy with status codes
- One log record per failed request, written by the handler (INFO below 500,
  ERROR with traceback at 500 and above -- see docs/logging.md)
- FastAPI integration with JSON response handlers
- Custom Erudi error codes for client diagnostics
- Consistent error messages with remediation hints

Usage Patterns:
    **Creating New Exceptions:**
    All exceptions inherit from AppBaseException and provide:
    1. Appropriate HTTP status code (use fastapi.status constants)
    2. Custom Erudi error code (e.g., "KB_NOT_FOUND", "GENERATION_ERROR")
    3. Clear error messages with remediation hints
    4. Optional trace parameter for debugging context

    **Raising Exceptions:**
        from src.core.exceptions import ModelNotFoundException

        llm = db.query(Llm).filter(Llm.id == llm_id).first()
        if not llm:
            raise ModelNotFoundException(f"LLM {llm_id}")

    **Catching Specific Exceptions:**
        from src.core.exceptions import DatabaseException

        try:
            db.commit()
        except Exception as e:
            raise DatabaseException(f"Failed to persist changes: {e}", trace=str(e))

    **FastAPI Integration:**
        from fastapi import FastAPI
        from src.core.exceptions import app_base_exception_handler, AppBaseException

        app = FastAPI()
        app.add_exception_handler(AppBaseException, app_base_exception_handler)

Best Practices:
    - Never use bare `except:` - always catch specific exception types
    - All custom exceptions must be defined in this module
    - Include clear error messages with remediation hints
    - Use trace parameter to include original error context
    - Let exceptions bubble up to FastAPI exception handler
    - Do not log at the raise site: the handler writes the request's record;
      an ``except`` that catches and recovers logs its own outcome

Exception Categories:
    **Resource Not Found (404):**
    - ModelNotFoundException
    - KnowledgeBaseNotFoundException
    - ConversationNotFoundException
    - MessageNotFoundException
    - DownloadJobNotFoundException

    **Client Errors (400, 409, 422):**
    - InvalidInputException (422)
    - StateConflictException (400)
    - EngineBusyException (409)
    - LoadedModelChangedException (409)

    **Server Errors (500):**
    - DatabaseException
    - FileSystemException
    - ModelLoadingException
    - GenerationException
    - TokenizationException
    - ConfigurationException
    - EngineException
    - CompactionSeparatorException

    **Service Unavailable (503):**
    - HuggingFaceAPIException
    - CompactionFailedException

    **Not Implemented (501):**
    - UnsupportedPlatformException

    **Insufficient Storage (507):**
    - InsufficientMemoryException

See Also:
    - src.core.logging: Structured logging for error tracking
    - src.core.api: FastAPI application with exception handlers

"""

import logging

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi import status
from typing import Any, Optional
from src.core.logging import loggable_path, logger
from src.core.request_context import get_request_id


class AppBaseException(Exception):
    """Base class for all Erudi business exceptions.

    Provides structured error handling with HTTP status codes, custom error codes,
    and automatic logging. All application-specific exceptions should inherit from
    this class to ensure consistent error reporting.

    Attributes:
        message: Human-readable error description, verbatim as raised.
        status_code: HTTP status code for the error response.
        erudi_code: Custom error code for client-side diagnostics.
        detail: Optional structured payload surfaced verbatim in the JSON
            response so a client can render a decision UI (e.g. the dependent
            KB assistants of a base model targeted for deletion). None omits it.
        trace: Optional context the raiser attached (the wrapped error's text,
            a child's captured output). Logged with the record, never sent to
            the client.

    """

    def __init__(
        self,
        message: str = "An unexpected error occured.",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        erudi_code: Optional[str] = None,
        trace: Optional[str] = None,
        detail: Optional[Any] = None,
    ):
        """Initialize the exception with error details.

        Args:
            message: Human-readable error description.
            status_code: HTTP status code (default: 500).
            erudi_code: Custom error code for diagnostics (default: "INTERNAL_SERVER_ERROR").
            trace: Optional stack trace or additional context.
            detail: Optional JSON-serializable payload returned in the response
                body (under error.detail) for the client to act on.

        Note:
            The message is exactly what the raiser wrote. Telling the user
            where to report a bug is the interface's job -- the Diagnostics
            panel in Settings owns that path -- so no support address or
            reporting instruction is appended to a payload that domain code
            also logs, matches on and shows in three other languages.

            Constructing an exception logs nothing. The record is written
            where the exception is handled: by
            :func:`app_base_exception_handler` when it ends a request (one
            record with the method, path, status, code, message and trace),
            or by the ``except`` block that catches and recovers from it
            elsewhere. See docs/logging.md.

        """
        self.message = message
        self.status_code = status_code
        self.erudi_code = erudi_code or "INTERNAL_SERVER_ERROR"
        self.detail = detail
        self.trace = trace
        super().__init__(message)

    def __repr__(self):
        return super().__repr__()


class ModelNotFoundException(AppBaseException):
    """Exception raised when a requested model cannot be found.

    Raised when attempting to load, access, or operate on a model that
    doesn't exist in the models directory or database.

    Examples:
        from src.core.exceptions import ModelNotFoundException
        raise ModelNotFoundException("llama-2-7b")

    """

    def __init__(self, model_name: str, trace: Optional[str] = None):
        """Initialize exception for missing model.

        Args:
            model_name: Name or ID of the model that was not found.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=f"Model '{model_name}' not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="MODEL_NOT_FOUND",
            trace=trace,
        )


class InvalidInputException(AppBaseException):
    """Exception raised for invalid user input or request parameters.

    Used when request validation fails beyond Pydantic schema validation,
    such as business logic constraints or cross-field validation.

    Examples:
        from src.core.exceptions import InvalidInputException
        if temperature < 0 or temperature > 2:
            raise InvalidInputException("temperature")

    """

    def __init__(self, field_name: str, trace: Optional[str] = None):
        """Initialize exception for invalid input field.

        Args:
            field_name: Name of the field that contains invalid data.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            f"Invalid input for '{field_name}'",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            erudi_code="INVALID_INPUT",
            trace=trace,
        )


class StateConflictException(AppBaseException):
    """Exception raised when operation conflicts with current entity state.

    Used for operations that cannot proceed due to the current state of a resource,
    such as attempting to delete a model that is currently downloading, or starting
    a download when one is already in progress.

    Examples:
        from src.core.exceptions import StateConflictException
        if llm.local == 2:  # Downloading
            raise StateConflictException("Cannot delete LLM while downloading")

    """

    def __init__(
        self,
        message: str,
        trace: Optional[str] = None,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        detail: Optional[Any] = None,
    ):
        """Initialize state conflict exception.

        Args:
            message: Description of the state conflict.
            trace: Optional stack trace or additional context.
            status_code: HTTP status (default 400). Pass 409 for a resource
                conflict the client can resolve by opting in (e.g. deleting a
                base model that has dependent KB assistants).
            detail: Optional structured payload for the client (e.g. the
                dependents to render in a confirmation dialog).

        """
        super().__init__(
            message=message,
            status_code=status_code,
            erudi_code="STATE_CONFLICT",
            trace=trace,
            detail=detail,
        )


class DatabaseException(AppBaseException):
    """Exception raised for database operation failures.

    Raised when SQLAlchemy operations fail, including connection errors,
    transaction conflicts, constraint violations, or query execution failures.

    Examples:
        from src.core.exceptions import DatabaseException
        try:
            db.add(entity)
            db.commit()
        except SQLAlchemyError as e:
            raise DatabaseException(f"Failed to save entity: {e}", trace=str(e))

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize database exception with error details.

        Args:
            message: Description of the database failure.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="DATABASE_ERROR",
            trace=trace,
        )


class FileSystemException(AppBaseException):
    """Exception raised for file system operation failures.

    Covers file not found, permission denied, disk full, I/O errors, and
    other filesystem-related failures during model loading, KB creation,
    or index persistence.

    Examples:
        from src.core.exceptions import FileSystemException
        import os
        if not os.path.exists(model_path):
            raise FileSystemException(f"Model directory not found: {model_path}")

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize filesystem exception with error details.

        Args:
            message: Description of the filesystem failure.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="FILESYSTEM_ERROR",
            trace=trace,
        )


class HuggingFaceAPIException(AppBaseException):
    """Exception raised for HuggingFace Hub API operation failures.

    Covers network errors, authentication failures, rate limiting, model
    not found on Hub, and other API-related issues during model downloads
    or metadata fetching.

    Examples:
        from src.core.exceptions import HuggingFaceAPIException
        try:
            model_info = HF_API.model_info(model_id)
        except Exception as e:
            raise HuggingFaceAPIException(f"Failed to fetch model info: {e}")

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize HuggingFace API exception with error details.

        Args:
            message: Description of the API failure.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            erudi_code="HUGGINGFACE_API_ERROR",
            trace=trace,
        )


class ModelLoadingException(AppBaseException):
    """Exception raised for model loading failures.

    Raised when model cannot be loaded into memory due to corrupted weights,
    incompatible format, insufficient memory, or missing configuration files.
    Covers failures across all engine backends (MLX, CUDA, CPU).

    Examples:
        from src.core.exceptions import ModelLoadingException
        try:
            model, tokenizer = mlx_vlm.load(model_path)
        except Exception as e:
            raise ModelLoadingException(f"Failed to load model: {e}", trace=str(e))

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize model loading exception with error details.

        Args:
            message: Description of the model loading failure.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="MODEL_LOADING_ERROR",
            trace=trace,
        )


class GenerationException(AppBaseException):
    """Exception raised for text generation failures.

    Covers failures during LLM inference including tokenization errors,
    generation timeouts, context window overflow, and model execution errors.

    Examples:
        from src.core.exceptions import GenerationException
        try:
            async for chunk in chat_model.astream(messages):
                yield chunk.content
        except Exception as e:
            raise GenerationException(f"Generation failed: {e}", trace=str(e))

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize generation exception with error details.

        Args:
            message: Description of the generation failure.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="GENERATION_ERROR",
            trace=trace,
        )


class RunawayToolCallException(AppBaseException):
    """Exception raised when a model call left no whole tool call to run: cut
    by the bound, the token cap or the window, or not readable
    (``src.agents.tool_call_bound``).

    The model is told and asked again once (``_AskAgainMiddleware``); a second
    one ends the turn on the curated ``tool_call_cut`` line. Whichever handles
    it writes the record, from ``reason`` and ``dropped`` (the calls the bound
    dropped).
    """

    def __init__(self, message: str, reason: str, dropped: int):
        super().__init__(message)
        self.reason = reason
        self.dropped = dropped


class ProviderNotFoundException(AppBaseException):
    """No such cloud provider, or no such model of it (404, #901)."""

    def __init__(self, provider_id: int):
        super().__init__(
            message=f"Provider {provider_id} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="PROVIDER_NOT_FOUND",
        )


class ProviderRefusedException(AppBaseException):
    """What the user typed for a cloud provider cannot be kept (#901).
    ``detail.reason`` says which rule: those of ``src.cloud.address`` and
    ``src.domains.providers.services``. The value itself is never quoted."""

    def __init__(self, reason: str, status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT):
        super().__init__(
            message=f"This provider cannot be saved ({reason}).",
            status_code=status_code,
            erudi_code="PROVIDER_REFUSED",
            detail={"reason": reason},
        )


class CloudCallException(AppBaseException):
    """A request to a provider of cloud models failed (#901).

    Built by ``src.cloud.failures`` from whatever the provider's client raised,
    and raised ``from None``: the client's own exceptions hold the request, and
    its headers the key. ``message`` is the provider's sentence, bounded and
    without the key.

    Attributes:
        kind: What it means for the user (``src.cloud.failures``).
        said: Whether ``message`` is a sentence of the provider or of the
            network, not the one that stands for none.
        http_status: The provider's HTTP status, None when it gave none.
        refused_field: The optional field of the request it refused, if any.
        prompt_tokens, context_tokens: The figures of a context overflow, each
            None when the provider did not give it.
    """

    def __init__(
        self,
        kind: str,
        message: str = "",
        *,
        http_status: Optional[int] = None,
        refused_field: Optional[str] = None,
        prompt_tokens: Optional[int] = None,
        context_tokens: Optional[int] = None,
    ):
        super().__init__(
            message=message or "The provider could not answer.",
            status_code=status.HTTP_502_BAD_GATEWAY,
            erudi_code="PROVIDER_ERROR",
            detail={"reason": kind},
        )
        self.kind = kind
        self.said = bool(message)
        self.http_status = http_status
        self.refused_field = refused_field
        self.prompt_tokens = prompt_tokens
        self.context_tokens = context_tokens


class GenerationTimeoutException(AppBaseException):
    """Exception raised when a local model's stream stays silent past its budget.

    Raised by the streaming watchdog in ``src.agents.chat_model`` (#573), which
    gives a model call two wall-clock budgets: a prompt-sized one before the
    FIRST chunk (prefill, which grows with the history) and a fixed one between
    chunks once tokens flow. The two are not interchangeable, so the phase
    travels with the exception: the runner turns it into an honest error turn
    that says WHICH silence was too long.

    Examples:
        from src.core.exceptions import GenerationTimeoutException
        raise GenerationTimeoutException(
            "no first chunk", phase="first-chunk", budget_s=305.0,
            estimated_prompt_tokens=6878,
        )

    """

    def __init__(
        self,
        message: str,
        *,
        phase: str,
        budget_s: float,
        estimated_prompt_tokens: int = 0,
        trace: Optional[str] = None,
    ):
        """Initialize the timeout with the budget that expired.

        Args:
            message: Description of the silence that ended the stream.
            phase: Which budget expired -- ``src.agents.chat_model``'s
                ``PHASE_FIRST_CHUNK`` (nothing arrived, the model was still
                reading the prompt) or ``PHASE_INTER_CHUNK`` (tokens flowed,
                then stopped).
            budget_s: The budget that expired, in seconds.
            estimated_prompt_tokens: The prompt size the first-chunk budget was
                computed from. 0 when it is not known.

        Attributes:
            phase, budget_s, estimated_prompt_tokens: As above, kept on the
                instance so the handler can log and phrase the turn without
                parsing the message.
        """
        super().__init__(
            message=message,
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            erudi_code="GENERATION_TIMEOUT",
            trace=trace,
        )
        self.phase = phase
        self.budget_s = budget_s
        self.estimated_prompt_tokens = estimated_prompt_tokens


class KnowledgeBaseNotFoundException(AppBaseException):
    """Exception raised when a Knowledge Base cannot be found.

    Raised when attempting to access a KB that doesn't exist in the database
    or when associated resources (index, vector store) are missing.

    Examples:
        from src.core.exceptions import KnowledgeBaseNotFoundException
        kb = db.query(KnowledgeBase).filter(KnowledgeBase.id == kb_id).first()
        if not kb:
            raise KnowledgeBaseNotFoundException(kb_id)

    """

    def __init__(self, kb_id: int, trace: Optional[str] = None):
        """Initialize exception for missing KB.

        Args:
            kb_id: ID of the KB that was not found.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=f"Knowledge Base with ID {kb_id} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="KB_NOT_FOUND",
            trace=trace,
        )


class EmbeddingModelMissingException(AppBaseException):
    """Exception raised when a KB operation needs the embedding model and its
    on-disk artifact is absent.

    The Knowledge Base embeds with ``intfloat/multilingual-e5-small``,
    downloaded on demand behind the #146 gate. A KB that exists while the
    artifact does not (a cleared ``models_cache``) is a STATE the interface
    surfaces (the gate on the Knowledge Base page, the banner in a
    conversation or the Arena), never a turn error — this type is what lets
    the callers tell that state apart from a real failure.

    Examples:
        from src.core.exceptions import EmbeddingModelMissingException
        raise EmbeddingModelMissingException()

    """

    def __init__(self, trace: Optional[str] = None):
        """Initialize exception for the absent embedding artifact.

        Args:
            trace: Optional additional context.

        """
        super().__init__(
            message=(
                "The Knowledge Base embedding model is not downloaded — "
                "open the Knowledge Base page to download it"
            ),
            status_code=status.HTTP_409_CONFLICT,
            erudi_code="EMBEDDING_MODEL_MISSING",
            trace=trace,
        )


class EmbeddingModelConflictException(AppBaseException):
    """The embedding model cannot be deleted now (409).

    The code says why: ``EMBEDDING_MODEL_INDEXING`` (documents are being
    indexed), ``EMBEDDING_MODEL_DOWNLOADING`` (the model is being
    downloaded) or ``EMBEDDING_MODEL_BUNDLED`` (it ships with the app).
    """

    MESSAGES = {
        "EMBEDDING_MODEL_INDEXING": (
            "The embedding model cannot be deleted while documents are being indexed."
        ),
        "EMBEDDING_MODEL_DOWNLOADING": (
            "The embedding model cannot be deleted while it is being downloaded."
        ),
        "EMBEDDING_MODEL_BUNDLED": (
            "The embedding model ships with Erudi on this platform and cannot be deleted."
        ),
    }

    def __init__(self, code: str):
        super().__init__(
            message=self.MESSAGES[code],
            status_code=status.HTTP_409_CONFLICT,
            erudi_code=code,
        )


class EmbeddingModelDeleteFailedException(AppBaseException):
    """Some files of the embedding model could not be deleted."""

    def __init__(self, trace: Optional[str] = None):
        super().__init__(
            message="Not every file of the embedding model could be deleted.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="EMBEDDING_MODEL_DELETE_FAILED",
            trace=trace,
        )


# The per-file outcomes that are the user's files, not the app: a scan or an
# image without a text layer, a file with no text, a file that is not what its
# extension says. Shared with the job status route, which names each file
# under its reason.
USER_FILE_REASONS = ("pending_vision", "empty", "unreadable")


class FolderRefusedException(AppBaseException):
    """The folder chosen for a conversation cannot be worked in (#541).

    ``detail.reason`` says why (``src.shell.folders.REFUSALS``); the
    interface has one sentence per reason.
    """

    def __init__(self, reason: str):
        super().__init__(
            message=f"This folder cannot be used ({reason})",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            erudi_code="FOLDER_REFUSED",
            detail={"reason": reason},
        )


class NothingIndexedException(AppBaseException):
    """Exception raised when a Knowledge Base job added nothing searchable.

    Every file of the job was skipped or failed, and none was a duplicate of
    content already in the KB. The job fails, so the user sees it; whether
    it is a defect depends on why. ``counts`` holds the per-outcome counts
    (``failed`` plus every key of ``USER_FILE_REASONS``): when no file
    ``failed`` the user's files are the whole cause, and the task boundary
    records the outcome at INFO instead of ERROR. It never ends a request
    (see ``UnreadableDocumentException`` for its status).

    Examples:
        from src.core.exceptions import NothingIndexedException
        raise NothingIndexedException({"failed": 0, "empty": 1, "pending_vision": 0,
                                       "unreadable": 0})

    """

    def __init__(self, counts: dict[str, int]):
        """Initialize exception for a job that indexed nothing.

        Args:
            counts: Files per outcome (``failed``, ``empty``,
                ``pending_vision``, ``unreadable``); a missing key is 0.

        """
        self.counts = {key: counts.get(key, 0) for key in ("failed", *USER_FILE_REASONS)}
        super().__init__(
            message=(
                f"No searchable content could be indexed "
                f"({self.counts['failed']} failed, {self.counts['empty']} empty, "
                f"{self.counts['pending_vision']} pending vision, "
                f"{self.counts['unreadable']} unreadable)."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            erudi_code="NOTHING_INDEXED",
        )

    @property
    def has_internal_failures(self) -> bool:
        """True when a file failed for a cause that is not the user's file."""
        return self.counts["failed"] > 0


class UnreadableDocumentException(AppBaseException):
    """Exception raised when a file is not a valid document of its type.

    Raised by an extractor in place of the parser's own exception when that
    exception means the user's file is the cause (a text renamed ``.docx``, a
    workbook renamed ``.docx``, a damaged archive, a PDF locked by a
    password), never for a failure of the app's own code. The Knowledge Base
    job and the attachment reader catch it and record a skipped file, at
    WARNING and without a traceback (docs/logging.md, "Logging rules").

    Like ``NothingIndexedException``, it never ends a request: both are
    caught inside the backend. The base class always carries a status and a
    code (its defaults, 500 / INTERNAL_SERVER_ERROR, would misname a user's
    file), so both declare the 422 of what they are, should one ever escape.

    Attributes:
        reason: What is wrong with the file, ASCII, for the log line, e.g.
            ``not a valid Word file (PackageNotFoundError)``.

    Examples:
        from src.core.exceptions import UnreadableDocumentException
        raise UnreadableDocumentException("not a valid PDF (PdfStreamError)")

    """

    def __init__(self, reason: str):
        """Initialize exception for an invalid document.

        Args:
            reason: What is wrong with the file, for the log line.

        """
        self.reason = reason
        super().__init__(
            message=reason,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            erudi_code="DOCUMENT_UNREADABLE",
        )


class DocumentTooLargeException(UnreadableDocumentException):
    """A document whose reading would take too much memory
    (``src.ingestion.bounds``); ``reason`` says which bound it passes."""


class ConversationNotFoundException(AppBaseException):
    """Exception raised when a conversation cannot be found.

    Raised when attempting to access, update, or delete a conversation that
    doesn't exist in the database.

    Examples:
        from src.core.exceptions import ConversationNotFoundException
        conv = db.query(Conversation).filter(Conversation.id == conv_id).first()
        if not conv:
            raise ConversationNotFoundException(conv_id)

    """

    def __init__(self, conversation_id: int, trace: Optional[str] = None):
        """Initialize exception for missing conversation.

        Args:
            conversation_id: ID of the conversation that was not found.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=f"Conversation with ID {conversation_id} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="CONVERSATION_NOT_FOUND",
            trace=trace,
        )


class MemoryNotFoundException(AppBaseException):
    """No memory of that id in the folder (``/erudi/memory``): it was
    forgotten, renamed or deleted, or never existed. The message, which is
    logged, leaves the id out: it may be the name the user gave a file."""

    def __init__(self, trace: Optional[str] = None):
        super().__init__(
            message="Memory not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="MEMORY_NOT_FOUND",
            trace=trace,
        )


class SkillNotFoundException(AppBaseException):
    """No skill of that name in the skills folder (``/erudi/skills``)."""

    def __init__(self, trace: Optional[str] = None):
        super().__init__(
            message="Skill not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="SKILL_NOT_FOUND",
            trace=trace,
        )


class SkillRefusedException(AppBaseException):
    """What the user asked to import is no skill Erudi installs.
    ``detail.reason``: a code (``src.skills.package.InvalidPackage``); the
    message, which is logged, leaves the path out."""

    def __init__(self, reason: str, trace: Optional[str] = None):
        super().__init__(
            message=f"Skill refused: {reason}",
            status_code=422,
            erudi_code="SKILL_REFUSED",
            trace=trace,
            detail={"reason": reason},
        )


class QueueItemNotFoundException(AppBaseException):
    """Exception raised when a queued message cannot be found by its
    ``queue_id`` (``PATCH /conversations/queue/{queue_id}``): it was sent,
    put back in its conversation, deleted, or never queued."""

    def __init__(self, queue_id: str, trace: Optional[str] = None):
        super().__init__(
            message=f"Queued message {queue_id} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="QUEUE_ITEM_NOT_FOUND",
            trace=trace,
        )


class MessageNotFoundException(AppBaseException):
    """Exception raised when a message cannot be found by ID.

    Raised by MessageRepository when attempting to retrieve, update, or delete
    a message that doesn't exist in the database.

    Examples:
        from src.core.exceptions import MessageNotFoundException
        message = db.query(Message).filter(Message.id == msg_id).first()
        if not message:
            raise MessageNotFoundException(msg_id)

    """

    def __init__(self, message_id: int, trace: Optional[str] = None):
        """Initialize exception for missing message.

        Args:
            message_id: ID of the message that was not found.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=f"Message with ID {message_id} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="MESSAGE_NOT_FOUND",
            trace=trace,
        )


class InsufficientMemoryException(AppBaseException):
    """Exception raised when system runs out of memory.

    Raised when model loading, inference, or KB creation fails due to
    insufficient RAM/VRAM. Provides remediation hints for reducing memory usage.

    Examples:
        from src.core.exceptions import InsufficientMemoryException
        try:
            model = load_large_model()
        except MemoryError as e:
            raise InsufficientMemoryException("Model loading", trace=str(e))

    """

    def __init__(self, operation: str, trace: Optional[str] = None):
        """Initialize exception for memory exhaustion.

        Args:
            operation: Description of operation that failed (e.g., "model loading").
            trace: Optional stack trace or additional context.

        """
        message = (
            f"Insufficient memory for {operation}. "
            f"Try: 1) Close other applications, 2) Use smaller model, "
            f"3) Increase system RAM/VRAM."
        )
        super().__init__(
            message=message,
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            erudi_code="INSUFFICIENT_MEMORY",
            trace=trace,
        )


class UnsupportedPlatformException(AppBaseException):
    """Exception raised when operation is not supported on current platform.

    Raised when attempting to use engine-specific features on incompatible
    hardware (e.g., MLX on non-Mac, CUDA without NVIDIA GPU).

    Examples:
        from src.core.exceptions import UnsupportedPlatformException
        if not CUDA_Engine._cuda_available():
            raise UnsupportedPlatformException("CUDA", "No NVIDIA GPU detected")

    """

    def __init__(self, feature: str, reason: str, trace: Optional[str] = None):
        """Initialize exception for unsupported platform.

        Args:
            feature: Feature that is not supported (e.g., "MLX", "CUDA").
            reason: Explanation of why it's not supported.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=f"{feature} not supported on this platform: {reason}",
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            erudi_code="UNSUPPORTED_PLATFORM",
            trace=trace,
        )


class DownloadJobNotFoundException(AppBaseException):
    """Exception raised when a download job cannot be found.

    Raised when attempting to access or update a download job that doesn't
    exist in the database.

    Examples:
        from src.core.exceptions import DownloadJobNotFoundException
        job = db.query(DownloadJobModel).filter(DownloadJobModel.id == job_id).first()
        if not job:
            raise DownloadJobNotFoundException(job_id)

    """

    def __init__(self, job_id: int, trace: Optional[str] = None):
        """Initialize exception for missing download job.

        Args:
            job_id: ID of the download job that was not found.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=f"Download job with ID {job_id} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="DOWNLOAD_JOB_NOT_FOUND",
            trace=trace,
        )


class TokenizationException(AppBaseException):
    """Exception raised for tokenization failures.

    Raised when tokenizer fails to encode text, apply chat template, or
    decode tokens. Covers tokenizer loading failures and encoding errors.

    Examples:
        from src.core.exceptions import TokenizationException
        try:
            tokens = tokenizer.encode(text)
        except Exception as e:
            raise TokenizationException(f"Failed to tokenize: {e}", trace=str(e))

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize tokenization exception with error details.

        Args:
            message: Description of the tokenization failure.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="TOKENIZATION_ERROR",
            trace=trace,
        )


class ConfigurationException(AppBaseException):
    """Exception raised for configuration errors.

    Raised when environment variables are missing, configuration files are
    invalid, or system is misconfigured in a way that prevents operation.

    Examples:
        from src.core.exceptions import ConfigurationException
        if not os.getenv("DATABASE_URL"):
            raise ConfigurationException("DATABASE_URL environment variable not set")

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize configuration exception with error details.

        Args:
            message: Description of the configuration issue.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="CONFIGURATION_ERROR",
            trace=trace,
        )


class EngineException(AppBaseException):
    """Exception raised for LLM engine failures during inference.

    Covers model loading errors, inference failures, out-of-memory conditions,
    and other runtime issues during model execution. A failure whose cause is
    identifiable carries an ``engine_code`` the UI acts on (a GPU the bundled
    CUDA build cannot drive, a driver too old to JIT its PTX, VRAM exhaustion);
    everything else leaves it unset and keeps the generic error turn.

    Examples:
        from src.core.exceptions import EngineException
        try:
            model.generate(prompt)
        except RuntimeError as e:
            raise EngineException(f"Inference failed: {e}")

    """

    def __init__(
        self,
        message: str,
        trace: Optional[str] = None,
        engine_code: Optional[str] = None,
    ):
        """Initialize engine exception with error details.

        Args:
            message: Description of the engine failure.
            trace: Optional stack trace or additional context.
            engine_code: Optional machine-readable cause, from
                ``src.engines.cuda_compatibility.CUDA_FAILURE_CODES``. It is a
                SECOND axis, orthogonal to ``erudi_code`` (which stays
                ``LLM_ENGINE_FAILURE`` for the HTTP layer): it says WHY the
                engine failed, so the renderer can offer the matching remedy
                instead of a generic apology. ``None`` -- the default -- is the
                generic path every other engine failure keeps taking.

        Attributes:
            engine_code: As above.
            engine_trace: The ``trace`` argument, kept on the instance so the
                caller can surface it verbatim (the child's captured output).
                ``AppBaseException`` only logs it.
        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="LLM_ENGINE_FAILURE",
            trace=trace,
        )
        self.engine_code = engine_code
        self.engine_trace = trace


class ModelLoadCancelledException(EngineException):
    """Raised inside a model load that was stopped on purpose.

    A load a stopped request left running in the background
    (``src.engines.base_engine.run_load_detached``) is stopped when the next
    holder of the generation lock wants another model, on Unload, and at
    shutdown. The load's thread raises this at its next check
    (``BaseChatServerEngine._probe_ready`` and the steps around the spawn),
    and the child it spawned is terminated. It is not a failure: it carries
    no ``engine_code``, is never classified as a CUDA failure, and is never
    logged as an error.
    """

    def __init__(self, message: str = "The model load was stopped."):
        super().__init__(message=message)


class HardwareException(AppBaseException):
    """Exception raised for hardware detection and profiling failures.

    Covers GPU detection errors, hardware capability assessment failures,
    and issues during hardware profile creation or updates.

    Examples:
        from src.core.exceptions import HardwareException
        try:
            profile = detect_hardware()
        except RuntimeError as e:
            raise HardwareException(f"Hardware detection failed: {e}")

    """

    def __init__(self, message: str, trace: Optional[str] = None):
        """Initialize hardware exception with error details.

        Args:
            message: Description of the hardware failure.
            trace: Optional stack trace or additional context.

        """
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="HARDWARE_ERROR",
            trace=trace,
        )


class EngineBusyException(AppBaseException):
    """Exception raised when an action that must not queue finds the engine busy.

    ``BaseEngine.try_generation_guard`` raises it after waiting at most
    ``GENERATION_BUSY_WAIT_S`` for the generation lock: an answer, a model
    reload, a memory-brake sample or the idle check holds it, or a turn is
    queued for it. The wording is neutral because the holder can be any of
    them.
    """

    def __init__(self, trace: Optional[str] = None):
        super().__init__(
            message="The model is busy; try again in a moment.",
            status_code=status.HTTP_409_CONFLICT,
            erudi_code="ENGINE_BUSY",
            trace=trace,
        )


class LoadedModelChangedException(AppBaseException):
    """Exception raised when a manual unload names a model that is no longer
    the loaded one.

    ``BaseEngine.unload`` raises it: the header's Unload button read the
    loaded model, and another one was loaded since (a model switch and a
    turn). Unloading that other model is never what the user pressed, so
    nothing is unloaded and the button reads the loaded model again.
    """

    def __init__(self, trace: Optional[str] = None):
        super().__init__(
            message="Another model is loaded now.",
            status_code=status.HTTP_409_CONFLICT,
            erudi_code="LOADED_MODEL_CHANGED",
            trace=trace,
        )


class CompactionFailedException(AppBaseException):
    """Exception raised when a manual compaction could not write its summary.

    The summary call failed or ran past its bound, or the summarized history
    could not be written to the thread: nothing was changed, the model still
    sees the whole history. The conversation endpoint handles it (one
    WARNING, the app degraded on its own) and answers 503. ``trace`` names
    the causes.
    """

    def __init__(
        self,
        message: str = "The summary could not be written; nothing was changed.",
        trace: Optional[str] = None,
    ):
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            erudi_code="COMPACTION_FAILED",
            trace=trace,
        )


class CompactionSeparatorException(AppBaseException):
    """Exception raised when a manual compaction rewrote the history but its
    separator could not be saved in the messages table.

    The model works on the summarized history from the next turn; only the
    marker below the last answer is missing.
    """

    def __init__(self, trace: Optional[str] = None):
        super().__init__(
            message="The history was summarized, but the separator could not be saved.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            erudi_code="COMPACTION_SEPARATOR_NOT_SAVED",
            trace=trace,
        )


class McpServerNotFoundException(AppBaseException):
    """No MCP server, or none of its tools, has this id (404)."""

    def __init__(self, server_id: int, trace: Optional[str] = None):
        super().__init__(
            message=f"MCP server {server_id} not found",
            status_code=status.HTTP_404_NOT_FOUND,
            erudi_code="MCP_SERVER_NOT_FOUND",
            trace=trace,
        )


class McpAddressRefusedException(AppBaseException):
    """The address of an MCP server cannot be used (422); ``detail.reason``:
    ``invalid``, ``insecure`` (``http`` outside the local network) or
    ``credentials`` (a name and a password in it)."""

    def __init__(self, reason: str):
        super().__init__(
            message=f"This address cannot be used ({reason})",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            erudi_code="MCP_ADDRESS_REFUSED",
            detail={"reason": reason},
        )


class McpCommandRefusedException(AppBaseException):
    """The command line of an MCP server starts nothing (422): it is empty, or
    a quote in it is never closed."""

    def __init__(self):
        super().__init__(
            message="This command cannot be used",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            erudi_code="MCP_COMMAND_REFUSED",
            detail={"reason": "command"},
        )


class SecretStoreUnavailableException(AppBaseException):
    """The credential store that holds the secrets is not there (409).

    On Linux, secrets were kept in a Secret Service (GNOME Keyring, KWallet,
    KeePassXC) that is no longer on the session bus. Nothing is written
    elsewhere instead.
    """

    def __init__(self, trace: Optional[str] = None):
        super().__init__(
            message=(
                "The credential store that holds Erudi's keys is not running on this computer. "
                "On Linux, start the one you use, such as GNOME Keyring or KWallet."
            ),
            status_code=status.HTTP_409_CONFLICT,
            erudi_code="SECRET_STORE_UNAVAILABLE",
            trace=trace,
        )


class SecretStoreException(AppBaseException):
    """The system's credential store refused a call.

    ``locked``: the store is locked, or the user refused the access (409);
    otherwise the store failed (500). ``trace`` never carries the store's own
    text, which could name what it holds.
    """

    def __init__(self, *, locked: bool = False, trace: Optional[str] = None):
        super().__init__(
            message=(
                "The credential store of this computer is locked, or it refused the access."
                if locked
                else "The credential store of this computer could not be read or written."
            ),
            status_code=(
                status.HTTP_409_CONFLICT if locked else status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            erudi_code="SECRET_STORE_LOCKED" if locked else "SECRET_STORE_ERROR",
            trace=trace,
        )


class SessionTokenRefusedException(AppBaseException):
    """A request that does not carry the launch's session token (401, #89).

    Raised (as a response, never thrown) by
    ``src.core.session_token.SessionTokenMiddleware``. Codes:
    ``SESSION_TOKEN_REQUIRED`` (no ``X-Erudi-Session`` header, or an empty
    one), ``SESSION_TOKEN_INVALID`` (a header that is not the token),
    ``SESSION_TOKEN_NOT_CONFIGURED`` (the backend was started without a valid
    ``ERUDI_SESSION_TOKEN``, so no request can carry it).
    """

    MESSAGES = {
        "SESSION_TOKEN_REQUIRED": (
            "This request carries no X-Erudi-Session header. The local API serves the "
            "Erudi window and the tools given the session token of the running app only."
        ),
        "SESSION_TOKEN_INVALID": (
            "The X-Erudi-Session header of this request is not the running app's " "session token."
        ),
        "SESSION_TOKEN_NOT_CONFIGURED": (
            "This backend was started without a valid ERUDI_SESSION_TOKEN, so it "
            "refuses every request (see backend/.env.example)."
        ),
    }

    def __init__(self, code: str):
        super().__init__(
            message=self.MESSAGES[code],
            status_code=status.HTTP_401_UNAUTHORIZED,
            erudi_code=code,
        )


def log_level_for_status(status_code: int) -> int:
    """The log level of a request that ends with ``status_code``.

    ``ERROR`` at 500 and above: the operation the user asked for did not
    happen and a maintainer needs the record. ``INFO`` below 500: a 404 for a
    model deleted a moment ago, a 409 on a guarded delete or a 422 on a
    rejected input is the expected outcome of asking for something that
    legitimately is not there or not allowed, not a defect. The Diagnostics
    panel shows WARNING and above, so a client error logged any higher would
    fill a page meant for bug reports with normal traffic.
    """
    return logging.ERROR if status_code >= 500 else logging.INFO


class DatabaseBusyException(AppBaseException):
    """Every pooled database connection stayed in use for the pool timeout.

    Raised for SQLAlchemy's pool ``TimeoutError`` by
    :func:`database_pool_timeout_handler`: the request was not served, the
    database itself is fine (a streamed answer holds its connection for its
    whole generation, so many at once can fill the pool).
    """

    def __init__(self, timeout_seconds: int, trace: Optional[str] = None):
        super().__init__(
            message=(
                f"Every database connection was in use for {timeout_seconds} s, so this "
                "request was not served. Try again once the answers in progress have finished."
            ),
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            erudi_code="DATABASE_BUSY",
            trace=trace,
        )


async def database_pool_timeout_handler(request: Request, exc: Exception):
    """SQLAlchemy's pool ``TimeoutError`` as a ``DATABASE_BUSY`` 503.

    Written through :func:`app_base_exception_handler`, so the request gets
    one ERROR record carrying the pool's own message (its size, overflow and
    timeout) as the trace.
    """
    from src.launcher.postgres_settings import POOL_TIMEOUT_SECONDS

    busy = DatabaseBusyException(POOL_TIMEOUT_SECONDS, trace=str(exc))
    busy.__cause__ = exc
    return await app_base_exception_handler(request, busy)


async def app_base_exception_handler(request: Request, exc: AppBaseException):
    """Global exception handler for AppBaseException and subclasses.

    Converts application exceptions into structured JSON responses with
    appropriate HTTP status codes, and writes the request's single log
    record -- method, path, status, Erudi code, message, and the trace the
    raiser attached -- at the level :func:`log_level_for_status` gives. A
    5xx record also carries the traceback (``exc_info``), which includes the
    wrapped exception when the raiser chained one. The query string is left
    out: it can carry a search term, and the path is what identifies the
    route.

    Args:
        request: Incoming FastAPI request object.
        exc: The raised AppBaseException or subclass instance.

    Returns:
        JSONResponse with structured error information.

    Examples:
        Register in FastAPI application:
            from fastapi import FastAPI
            from src.core.exceptions import app_base_exception_handler, AppBaseException

            app = FastAPI()
            app.add_exception_handler(AppBaseException, app_base_exception_handler)

    """
    level = log_level_for_status(exc.status_code)
    record = (
        f"{request.method} {loggable_path(request.url.path)} -> {exc.status_code} "
        f"{exc.erudi_code}: {exc.message}"
    )
    if exc.trace:
        record = f"{record}\n- Trace: {exc.trace}"
    logger.log(level, record, exc_info=exc if level >= logging.ERROR else None)
    return app_error_response(exc)


def app_error_response(exc: AppBaseException) -> JSONResponse:
    """The JSON response of an ``AppBaseException``, without any log record.

    The global handler returns it after writing the request's record; an
    endpoint that handles a failure itself (and logs it at the level of what
    happened) returns the same shape through it.
    """
    error: dict = {
        "type": exc.erudi_code,
        "message": exc.message,
    }
    # Structured payload for clients to act on (e.g. the choice dialog on a
    # guarded base-model delete). Omitted entirely when unset.
    if getattr(exc, "detail", None) is not None:
        error["detail"] = exc.detail
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": error,
        },
    )


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """A request its schema refuses: FastAPI's 422 body, without the value that was refused.

    FastAPI repeats that value (``input``, ``ctx``, and in ``loc`` when it is the name of an
    entry), and it may be a key. The access line is the request's record.
    """
    refused = [
        {
            "type": error["type"],
            "loc": [
                step
                for step, after in zip(error["loc"], (*error["loc"][1:], None))
                if after != "[key]"
            ],
            "msg": error["msg"],
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": refused})


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Fallback handler for exceptions that escaped every domain handler.

    Logs the full traceback tagged with the current request id and returns a
    500 JSON body shaped exactly like app_base_exception_handler responses.
    Registered for plain ``Exception``: Starlette wires it into
    ServerErrorMiddleware, which sits OUTSIDE the request-logging middleware,
    so this response must carry the X-Request-ID header itself.

    Args:
        request: Incoming FastAPI request object.
        exc: The unhandled exception instance.

    Returns:
        JSONResponse with structured error information (HTTP 500).
    """
    request_id = get_request_id()
    logger.error(
        f"Unhandled exception on {request.method} {loggable_path(request.url.path)}: {exc}",
        exc_info=exc,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": {
                "type": "INTERNAL_SERVER_ERROR",
                "message": f"Unexpected server error: {exc}",
            },
        },
        headers={"X-Request-ID": request_id},
    )
