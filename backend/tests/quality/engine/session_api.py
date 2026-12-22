"""The interface the engine drives: a session on a running Erudi backend.

The engine never talks HTTP itself. A session owns the backend (started from
sources, extracted from a draft, or attached), its model and its data root;
the engine asks it for conversations and turns. The unit tests drive a fake
one; the real one starts a backend and provisions its model.
"""

from __future__ import annotations

import abc
from collections.abc import Iterable
from typing import Any


class SessionError(Exception):
    """The session could not do what the engine asked (the backend is gone, a
    request failed at the transport level). The step that raised it fails."""


class SessionInfra(SessionError):
    """What the step needs was kept out of the session by the infrastructure
    (another model whose provisioning the network failed): the step is not
    measured, and its verdict names the cause."""


class SessionAborted(SessionError):
    """The backend can no longer be trusted (a turn's stream fell silent past
    its read timeout): the run stops at once, every scenario still to play
    fails with this diagnostic, and no later run starts on this session."""


class Session(abc.ABC):
    @abc.abstractmethod
    def cold_start(self) -> None:
        """Bring the backend to a scenario's starting state: no model child
        running, so the scenario's first turn loads the model."""

    @abc.abstractmethod
    def open_conversation(self, setup: dict[str, Any]) -> Any:
        """Create a conversation from the scenario's `setup` and return its id."""

    @abc.abstractmethod
    def query(self, conversation: Any, payload: dict[str, Any]) -> Iterable[str]:
        """Send one turn and yield the raw NDJSON lines as they arrive."""

    @abc.abstractmethod
    def fetch_messages(self, conversation: Any) -> list[dict[str, Any]]:
        """The conversation's stored rows, as `fetch_messages` returns them."""

    @abc.abstractmethod
    def generation_busy(self) -> bool:
        """Whether the backend's generation lock is still held."""

    # ---- the gestures ----------------------------------------------------------
    # A session provides the ones its scenarios use; a step whose gesture the
    # session does not provide fails with a SessionError naming it. The log is
    # the exception: a session without one returns None, and the checks that
    # read it (M5, K2) are then `not_measured`, which a Σ verdict counts red.

    def _absent(self, gesture: str):
        raise SessionError(f"this session does not provide {gesture}")

    def log_mark(self) -> Any:
        """Where the backend's log ends now (None: no log to read)."""
        return None

    def log_since(self, mark: Any) -> str | None:
        """What the backend logged since `mark` (None: no log to read)."""
        return None

    def retract(self, conversation: Any, client_turn_id: str) -> dict[str, Any]:
        """Take back the turn named `client_turn_id` ("take back my message")."""
        self._absent("retract")

    def enqueue(self, conversation: Any, queue_id: str, question: str) -> None:
        """Put a message in the conversation's queue."""
        self._absent("enqueue")

    def queued(self, conversation: Any) -> list[dict[str, Any]]:
        """The conversation's queued messages."""
        self._absent("queued")

    def generate_title(self, conversation: Any, question: str) -> str:
        """The title the backend streams for the conversation's first question."""
        self._absent("generate_title")

    def conversation_title(self, conversation: Any) -> str:
        """The conversation's stored name."""
        self._absent("conversation_title")

    def loaded_model(self) -> dict[str, Any] | None:
        """The model whose child is up (`{"llm_id", ...}`), or None."""
        self._absent("loaded_model")

    def engine_name(self) -> str | None:
        """The engine class the backend selected ("CPU_Engine", "MLX_Engine", ...)."""
        self._absent("engine_name")

    def ingest(self, documents: list[str]) -> dict[str, Any]:
        """Build a knowledge base from the named corpus documents on the
        session's model and return its job's final status."""
        self._absent("ingest")

    def open_assistant_conversation(self, setup: dict[str, Any]) -> Any:
        """A conversation on the knowledge-base assistant the last `ingest` built."""
        self._absent("open_assistant_conversation")

    def sentinel(self, prompt: str, runs: int, max_tokens: int) -> list[str]:
        """Ask the model's inference server directly, `runs` times, at
        temperature 0 without the prompt cache; return every answer."""
        self._absent("sentinel")

    def corpus_text(self, name: str) -> str:
        """The text of a corpus document (`tests/quality/corpus/<name>`)."""
        self._absent("corpus_text")

    def compact(self, conversation: Any) -> dict[str, Any]:
        """Compact the conversation now (`POST .../compact`); its answer."""
        self._absent("compact")

    def context(self, conversation: Any) -> dict[str, Any]:
        """The conversation's context usage and window (`GET .../context`)."""
        self._absent("context")

    def model_row(self) -> dict[str, Any]:
        """The model's row, with the capabilities the app computed."""
        self._absent("model_row")

    def open_other_conversation(self, models: list[str], setup: dict[str, Any]) -> tuple[Any, Any]:
        """A conversation on the first of `models` the session provisioned
        besides its own: `(conversation, its model's row id)`."""
        self._absent("open_other_conversation")

    def port_answers(self, port: int) -> bool:
        """Whether something still accepts a connection on a local port."""
        self._absent("port_answers")
