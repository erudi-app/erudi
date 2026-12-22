"""What a run knows about its model, its leg and its app, and what a check sees."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping

from .turn import STREAM_EVENTS


@dataclass(frozen=True)
class ModelInfo:
    """The model under test, as the session provisioned it.

    `capabilities` are the model's own (`tools`, `vision`, `thinking`), as
    the run may use them (the session withholds `tools` and `vision` when the
    app did not grant them to the row); `declared_capabilities` are the ones
    the matrix declares, which V1 holds the app's verdict to (None: the same
    as `capabilities`); `special_tokens` are its control tokens, read from
    the weights by `special_tokens.py` (R2 adds them to the fixed list).
    """

    id: str
    params_b: float
    capabilities: frozenset[str] = frozenset()
    special_tokens: frozenset[str] = frozenset()
    declared_capabilities: frozenset[str] | None = None

    @property
    def declared(self) -> frozenset[str]:
        if self.declared_capabilities is None:
            return self.capabilities
        return self.declared_capabilities


@dataclass(frozen=True)
class RunContext:
    """One run: a leg, a model, a profile.

    `app_capabilities` select the scenarios the app can play;
    `known_events` is the set of `t` values the backend may stream (an unknown
    one is named as an alert by S1; `None` disables the alert);
    `duration_medians` are the calibrated durations of a warm turn, per
    (scenario id, step label) (S5); `goldens` are the sentinel outputs'
    sha256 recorded for this leg and model, per (scenario id, step label)
    (G1, an alert).
    """

    leg: str
    model: ModelInfo
    profile: str = "default"
    app_capabilities: frozenset[str] = frozenset()
    known_events: frozenset[str] | None = STREAM_EVENTS
    duration_medians: Mapping[tuple[str, str], float] = field(default_factory=dict)
    goldens: Mapping[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class CheckContext:
    """What a check may read besides the turn and its own parameters."""

    model: ModelInfo
    step_lang: str | None = None
    known_events: frozenset[str] | None = None
    duration_median_s: float | None = None
    leg: str | None = None
    golden: tuple[str, ...] | None = None
