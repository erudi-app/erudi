"""One recorded turn: what was sent, every NDJSON line received, what was read back.

The backend streams a turn as newline-delimited JSON objects keyed by `t`
(`STREAM_EVENTS`: `turn`, `thinking`, `tool_call`, `tool_result`, `answer`,
`answer_retracted`, `compaction`, `memory_warning`, `memory_reload`, `error`, `done`). A `Turn` keeps the raw lines with their arrival time, so S1 can
judge the stream itself, and derives what the other checks read: the answer
text, the reasoning text, the tool calls, the `done` events, the rows
`fetch_messages` returned after the turn. The answer and the reasoning are
read as a client shows them: an `answer_retracted` event (narration before a
tool call, #297) takes its text off the end of the answer and puts it in the
reasoning.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# The event types the backend streams (`src/domains/conversations/services.py`).
# `error_detail`, `curated_error`, `notice` and `truncated` live in a stored
# row's trace only: a failed turn reaches the stream as one `error` event (a
# curated failure carries `curated_error` as a key of it), a notice as an
# `answer` event carrying `notice`.
STREAM_EVENTS = frozenset(
    {
        "turn",
        "thinking",
        "tool_call",
        "tool_result",
        "answer",
        # Narration before a tool call leaving the answer for the reasoning (#297).
        "answer_retracted",
        "compaction",
        # Messages slipped into the answer at a tool boundary (#798).
        "user_injected",
        "memory_warning",
        "memory_reload",
        "error",
        "done",
    }
)
ERROR_EVENTS = frozenset({"error"})


def _paragraphs(text: str) -> set[str]:
    return {part.strip() for part in text.split("\n\n") if part.strip()}


@dataclass
class Turn:
    """A recorded turn. `lines` are `(seconds since the request, raw line)`."""

    request: dict[str, Any]
    lines: list[tuple[float, str]]
    events: list[tuple[float, dict[str, Any]]] = field(default_factory=list)
    malformed: list[str] = field(default_factory=list)
    persisted: list[dict[str, Any]] | None = None
    measures: dict[str, Any] = field(default_factory=dict)
    # What a gesture gathered besides the stream (a title, a job's status, the
    # log written meanwhile). A key starting with "_" stays out of the result.
    facts: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_lines(
        cls,
        request: dict[str, Any],
        lines: list[tuple[float, str]],
        *,
        persisted: list[dict[str, Any]] | None = None,
        measures: dict[str, Any] | None = None,
        facts: dict[str, Any] | None = None,
    ) -> Turn:
        """Parse the raw lines; blank ones are keep-alives and are skipped."""
        events: list[tuple[float, dict[str, Any]]] = []
        malformed: list[str] = []
        kept: list[tuple[float, str]] = []
        for t_rel, raw in lines:
            line = raw.strip()
            if not line:
                continue
            kept.append((t_rel, line))
            try:
                parsed = json.loads(line)
            except ValueError:
                malformed.append(line[:200])
                continue
            if not isinstance(parsed, dict) or not isinstance(parsed.get("t"), str):
                malformed.append(line[:200])
                continue
            events.append((t_rel, parsed))
        return cls(
            request=dict(request),
            lines=kept,
            events=events,
            malformed=malformed,
            persisted=persisted,
            measures=dict(measures or {}),
            facts=dict(facts or {}),
        )

    # -- what the checks read -------------------------------------------------

    @property
    def received(self) -> bool:
        """Whether anything at all came back: when not, every check is `not_measured`."""
        return bool(self.lines)

    @property
    def question(self) -> str:
        return str(self.request.get("question", ""))

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [event for _, event in self.events if event["t"] == kind]

    @property
    def kinds(self) -> list[str]:
        return [event["t"] for _, event in self.events]

    @property
    def shown_events(self) -> list[dict[str, Any]]:
        """The events as a client shows them: each `answer_retracted` removes
        the `answer` events whose text it carries (the end of the answer so
        far) and stands as a `thinking` event at its place."""
        shown: list[dict[str, Any]] = []
        for _, event in self.events:
            if event["t"] != "answer_retracted":
                shown.append(event)
                continue
            text = str(event.get("text", ""))
            left = text
            index = len(shown) - 1
            while left and index >= 0:
                piece = shown[index]
                if piece["t"] == "answer":
                    piece_text = str(piece.get("text", ""))
                    if not left.endswith(piece_text):
                        break
                    left = left[: len(left) - len(piece_text)]
                    del shown[index]
                index -= 1
            shown.append({"t": "thinking", "text": text})
        return shown

    def _shown_of(self, kind: str) -> list[dict[str, Any]]:
        return [event for event in self.shown_events if event["t"] == kind]

    @property
    def answer(self) -> str:
        """Every shown `answer` event's text: what the user sees and the row stores."""
        return "".join(str(e.get("text", "")) for e in self._shown_of("answer"))

    def _answer_origins(self) -> list[tuple[dict[str, Any], str | None]]:
        """Each `answer` event with who wrote it: None for the model, else the origin.

        The app writes three kinds of `answer` event itself: a curated line
        (`curated_error` on the event), a notice (`notice` on the event), and
        the #90 fallback: a model that ends its turn without text after a tool
        ran gets the last tool result streamed as its answer, whole or, for a
        guarded knowledge-base-then-web result, as some of its paragraphs. The
        fallback is the one non-blank answer event after the last non-blank
        tool result whose paragraphs all come from that result.
        """
        origins: list[tuple[dict[str, Any], str | None]] = []
        last_result: set[str] | None = None
        after_result: list[int] = []
        for event in self.shown_events:
            kind = event["t"]
            if kind == "tool_result" and str(event.get("text", "")).strip():
                last_result = _paragraphs(str(event["text"]))
                after_result = []
            elif kind == "answer":
                if isinstance(event.get("curated_error"), dict):
                    origin = f"curated {event['curated_error'].get('kind')}"
                elif isinstance(event.get("notice"), dict):
                    origin = f"notice {event['notice'].get('kind')}"
                else:
                    origin = None
                    if str(event.get("text", "")).strip():
                        after_result.append(len(origins))
                origins.append((event, origin))
        if last_result is not None and len(after_result) == 1:
            index = after_result[0]
            event = origins[index][0]
            paragraphs = _paragraphs(str(event.get("text", "")))
            if paragraphs and paragraphs <= last_result:
                origins[index] = (event, "tool result fallback")
        return origins

    @property
    def model_answer(self) -> str:
        """The text the model wrote: the answer without curated lines, notices
        and the tool-result fallback."""
        return "".join(
            str(event.get("text", "")) for event, origin in self._answer_origins() if origin is None
        )

    @property
    def app_answer_origins(self) -> list[str]:
        """The origins of the answer events the app wrote, in stream order."""
        return [origin for _, origin in self._answer_origins() if origin is not None]

    @property
    def thinking(self) -> str:
        return "".join(str(e.get("text", "")) for e in self._shown_of("thinking"))

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return self.of("tool_call")

    @property
    def tool_names(self) -> list[str]:
        return [str(call.get("name", "")) for call in self.tool_calls]

    @property
    def duration_s(self) -> float | None:
        return self.lines[-1][0] if self.lines else None

    def row(self, message_id: Any) -> dict[str, Any] | None:
        """The read-back row with this id, if the rows were read and hold it."""
        if self.persisted is None or message_id is None:
            return None
        for row in self.persisted:
            if row.get("id") == message_id:
                return row
        return None

    @property
    def user_message_id(self) -> Any:
        turns = self.of("turn")
        return turns[0].get("user_message_id") if turns else None

    @property
    def assistant_message_id(self) -> Any:
        dones = self.of("done")
        return dones[-1].get("assistant_message_id") if dones else None

    def summary(self) -> dict[str, Any]:
        """What the result keeps of the turn: enough to read a failure verbatim."""
        return {
            "question": self.question,
            "answer": self.answer,
            "model_answer_chars": len(self.model_answer),
            "app_answer_origins": self.app_answer_origins,
            "thinking_chars": len(self.thinking),
            "tools": self.tool_names,
            "events": self.kinds,
            "malformed": list(self.malformed),
            "duration_s": self.duration_s,
            "facts": {k: v for k, v in self.facts.items() if not k.startswith("_")},
        }
