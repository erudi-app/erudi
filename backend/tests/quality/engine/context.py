"""What a run knows about its model, its leg and its app, and what a check sees."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping

from .turn import STREAM_EVENTS


@dataclass(frozen=True)
class ModelInfo:
    """The model under test, as the session provisioned it.

    `capabilities` are the model's own (`tools`, `vision`, `thinking`);
    `special_tokens` are its control tokens, read from the weights by
    `special_tokens.py` (R2 adds them to the fixed list).
    """

    id: str
    params_b: float
    capabilities: frozenset[str] = frozenset()
    special_tokens: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RunContext:
    """One run: a leg, a model, a profile.

    `app_capabilities` select the scenarios the app can play;
    `known_events` is the set of `t` values the backend may stream (an unknown
    one is named as an alert by S1; `None` disables the alert);
    `duration_medians` are the calibrated durations of a warm turn, per
    (scenario id, step label) (S5).
    """

    leg: str
    model: ModelInfo
    profile: str = "default"
    app_capabilities: frozenset[str] = frozenset()
    known_events: frozenset[str] | None = STREAM_EVENTS
    duration_medians: Mapping[tuple[str, str], float] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckContext:
    """What a check may read besides the turn and its own parameters."""

    model: ModelInfo
    step_lang: str | None = None
    known_events: frozenset[str] | None = None
    duration_median_s: float | None = None
    leg: str | None = None
