"""Builders for the engine's unit tests: a recorded turn without a backend.

A turn is what the engine records while a session streams one answer: the
request it sent, the raw NDJSON lines with their arrival time, the messages
read back after the turn and the measures taken around it. These helpers write
the lines the backend would have sent, so each check test states only what
differs from a clean turn.
"""

import json

from tests.quality.engine import Turn

CLIENT_TURN_ID = "6f1c1d2e-8a49-4c51-9d0e-3b8f4c2a7e10"
USER_MESSAGE_ID = 41
ASSISTANT_MESSAGE_ID = 42


def events(
    answer="Paris is the capital of France.",
    *,
    thinking=None,
    tool_calls=(),
    extra=(),
    client_turn_id=CLIENT_TURN_ID,
    done=True,
    assistant_message_id=ASSISTANT_MESSAGE_ID,
):
    """The events of a clean turn: `turn`, thinking, tools, answer, `done`."""
    out = [{"t": "turn", "user_message_id": USER_MESSAGE_ID, "client_turn_id": client_turn_id}]
    if thinking is not None:
        out.append({"t": "thinking", "text": thinking})
    for name, args in tool_calls:
        out.append({"t": "tool_call", "name": name, "args": args})
        out.append({"t": "tool_result", "name": name, "text": "result"})
    out.extend(extra)
    if answer:
        out.append({"t": "answer", "text": answer})
    if done:
        out.append(
            {
                "t": "done",
                "user_message_id": USER_MESSAGE_ID,
                "assistant_message_id": assistant_message_id,
            }
        )
    return out


def persisted(question="What is the capital of France?", answer=None, trace=None):
    """The two rows `fetch_messages` returns for the turn."""
    return [
        {
            "id": USER_MESSAGE_ID,
            "sender": "user",
            "content": question,
            "client_turn_id": CLIENT_TURN_ID,
            "trace": None,
        },
        {
            "id": ASSISTANT_MESSAGE_ID,
            "sender": "llm",
            "content": answer if answer is not None else "Paris is the capital of France.",
            "client_turn_id": None,
            "trace": trace,
        },
    ]


def make_turn(
    evs=None,
    *,
    question="What is the capital of France?",
    client_turn_id=CLIENT_TURN_ID,
    persisted_rows=None,
    measures=None,
    raw_lines=None,
    step=0.5,
    facts=None,
):
    """A recorded turn: one line every `step` seconds, then the read-back rows;
    `facts` are what a gesture gathered besides the stream."""
    if raw_lines is None:
        raw_lines = [json.dumps(e) for e in (events() if evs is None else evs)]
    request = {"question": question}
    if client_turn_id is not None:
        request["client_turn_id"] = client_turn_id
    lines = [((i + 1) * step, line) for i, line in enumerate(raw_lines)]
    return Turn.from_lines(
        request, lines, persisted=persisted_rows, measures=dict(measures or {}), facts=facts
    )


def empty_turn():
    """A turn that received nothing: every check's input is absent."""
    return make_turn(raw_lines=[])
