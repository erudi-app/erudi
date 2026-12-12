"""One recorded turn: what was sent, every NDJSON line received, what was read back.

The backend streams a turn as newline-delimited JSON objects keyed by `t`
(`turn`, `thinking`, `tool_call`, `tool_result`, `answer`, `notice`, `error`,
`done`, ...). A `Turn` keeps the raw lines with their arrival time, so S1 can
judge the stream itself, and derives what the other checks read: the answer
text, the reasoning text, the tool calls, the `done` events, the rows
`fetch_messages` returned after the turn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

ERROR_EVENTS = frozenset({"error", "error_detail", "curated_error"})


@dataclass
class Turn:
    """A recorded turn. `lines` are `(seconds since the request, raw line)`."""

    request: dict[str, Any]
    lines: list[tuple[float, str]]
    events: list[tuple[float, dict[str, Any]]] = field(default_factory=list)
    malformed: list[str] = field(default_factory=list)
    persisted: list[dict[str, Any]] | None = None
    measures: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_lines(
        cls,
        request: dict[str, Any],
        lines: list[tuple[float, str]],
        *,
        persisted: list[dict[str, Any]] | None = None,
        measures: dict[str, Any] | None = None,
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
    def answer(self) -> str:
        return "".join(str(e.get("text", "")) for e in self.of("answer"))

    @property
    def thinking(self) -> str:
        return "".join(str(e.get("text", "")) for e in self.of("thinking"))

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
            "thinking_chars": len(self.thinking),
            "tools": self.tool_names,
            "events": self.kinds,
            "malformed": list(self.malformed),
            "duration_s": self.duration_s,
        }
