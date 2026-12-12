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
