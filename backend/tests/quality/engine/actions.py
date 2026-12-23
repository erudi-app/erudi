"""What a scenario step does, by name (`"do"`). The registry is extensible: a
gesture is one function with the signature of `ask`, registered in `ACTIONS`
with its `ActionSpec` (whether it takes a question, and its `args`).

An action drives the session and returns the recorded `Turn` its checks
read: the stream when the gesture streams one, the rows read back, and its
`facts` (what it gathered besides the stream). Every action also records the
backend log written while it ran (`facts["_log"]`, when the session has a log),
which M5 and K2 read.
"""

from __future__ import annotations

import base64
import json
import re
import struct
import uuid
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from .checks import CHILD_STOPPING
from .session_api import Session, SessionError
from .turn import Turn

LOCK_POLL_INTERVAL_S = 0.1
LOCK_POLL_LIMIT_S = 10.0  # S6 fails beyond 5 s; polling stops here and records "still busy"
# A turn stopped while its model loads holds the lock until the load ends
# (#812): the stop waits for it as long as a first load may take.
STOP_LOCK_LIMIT_S = 600.0
# ... and the interrupted answer is written once the turn has ended.
STOP_ROW_LIMIT_S = 30.0
STOP_ROW_POLL_S = 0.5
STOP_AFTER = ("turn", "thinking", "answer")


def _is_text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _corpus_name(v: Any) -> bool:
    if not _is_text(v):
        return False
    path = PurePosixPath(v)
    return not path.is_absolute() and ".." not in path.parts and "\\" not in v


def _int_at_least(n: int) -> Callable[[Any], bool]:
    return lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= n


_MODEL_KEY = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")


def _model_keys(v: Any) -> bool:
    return isinstance(v, list) and bool(v) and all(_is_text(k) and _MODEL_KEY.match(k) for k in v)


@dataclass(frozen=True)
class ActionSpec:
    """`question`: "required" (a question or paraphrases) or "none".
    `args`: name -> (validator, what it must be); `required_args` among them."""

    question: str = "required"
    args: dict[str, tuple[Callable[[Any], bool], str]] = field(default_factory=dict)
    required_args: frozenset[str] = frozenset()


def _wait_for_lock(
    session: Session, clock: Callable[[], float], sleep, limit: float = LOCK_POLL_LIMIT_S
) -> dict[str, Any]:
    start = clock()
    while True:
        if not session.generation_busy():
            return {"lock_release_s": clock() - start, "lock_released": True}
        if clock() - start >= limit:
            return {"lock_release_s": clock() - start, "lock_released": False}
        sleep(LOCK_POLL_INTERVAL_S)


def _rows(session: Session, conversation: Any) -> list[dict[str, Any]]:
    rows = session.fetch_messages(conversation)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise SessionError("fetch_messages did not return a list of rows")
    return rows


def _logged(session: Session, mark: Any, facts: dict[str, Any]) -> dict[str, Any]:
    log = session.log_since(mark)
    if log is not None:
        facts["_log"] = log
    return facts


def _streamed(
    session: Session,
    conversation: Any,
    payload: dict[str, Any],
    *,
    clock,
    sleep,
    first_load: bool,
    record: dict[str, Any] | None = None,
    facts: dict[str, Any] | None = None,
) -> Turn:
    """Send one turn, record every line, wait for the lock, read the rows back.
    `record` is the request as the checks read it (a regenerate sends no
    question, but its checks compare the rows with the question it answers)."""
    mark = session.log_mark()
    start = clock()
    lines = [(clock() - start, line) for line in session.query(conversation, payload)]
    measures = {"first_load": first_load, **_wait_for_lock(session, clock, sleep)}
    rows = _rows(session, conversation)
    return Turn.from_lines(
        record or payload,
        lines,
        persisted=rows,
        measures=measures,
        facts=_logged(session, mark, dict(facts or {})),
    )


def _event_type(line: str) -> str | None:
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event.get("t") if isinstance(event, dict) else None


def _new_turn_id() -> str:
    return str(uuid.uuid4())


def _question(session, step, question: str) -> str:
    """The question as sent: the corpus documents the step names first
    (`args.prefix`, in order, a name repeated as often as listed), to fill the
    window (compaction)."""
    prefix = step.args.get("prefix")
    if not prefix:
        return question
    return "\n\n".join([*(session.corpus_text(name) for name in prefix), question])


def ask(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Send the question as a new turn, record every line, wait for the
    generation lock to be released, then read the conversation's rows back."""
    payload = {
        **step.payload,
        "question": _question(session, step, question),
        "client_turn_id": _new_turn_id(),
    }
    return _streamed(
        session, conversation, payload, clock=clock, sleep=sleep, first_load=first_load
    )


# The colours `ask_image` paints its square in (V2, V3, V4).
IMAGE_COLORS = {"red": (220, 20, 20), "green": (20, 160, 40), "blue": (20, 60, 220)}
IMAGE_SIDE = 64


def png_data_url(rgb: tuple[int, int, int], side: int = IMAGE_SIDE) -> str:
    """A square PNG of one colour, as the data URL the app sends (`images`)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes(rgb) * side  # filter type 0, then the pixels
    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)  # 8-bit RGB
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * side))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def ask_image(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Ask the question with a square of one colour attached (V2, V3, V4)."""
    payload = {
        **step.payload,
        "question": question,
        "client_turn_id": _new_turn_id(),
        "images": [png_data_url(IMAGE_COLORS[step.args.get("color", "red")])],
    }
    return _streamed(
        session, conversation, payload, clock=clock, sleep=sleep, first_load=first_load
    )


def edit(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Edit a question of the conversation (`args.user_message`, counted from
    0, the first by default) into the step's question: that question and
    everything after it leave, and the edited one is answered (H6, B4; #846)."""
    rows = _rows(session, conversation)
    users = [row for row in rows if row.get("sender") == "user"]
    index = step.args.get("user_message", 0)
    if index >= len(users):
        raise SessionError(f"the conversation holds {len(users)} question(s), no {index}")
    target = users[index]
    at = rows.index(target)
    payload = {
        **step.payload,
        "question": question,
        "client_turn_id": _new_turn_id(),
        "edit_of_message_id": target["id"],
    }
    facts = {"edited_id": target["id"], "removed_ids": [row["id"] for row in rows[at:]]}
    return _streamed(
        session,
        conversation,
        payload,
        clock=clock,
        sleep=sleep,
        first_load=first_load,
        facts=facts,
    )


def switch_ask(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Ask the question in a new conversation on another provisioned model
    (the first of `args.to` the session holds): its child replaces the loaded
    one. Then probe every port the log says a child was stopped on (M2)."""
    other_conversation, other_id = session.open_other_conversation(list(step.args["to"]), {})
    payload = {**step.payload, "question": question, "client_turn_id": _new_turn_id()}
    turn = _streamed(
        session, other_conversation, payload, clock=clock, sleep=sleep, first_load=True
    )
    log = turn.facts.get("_log") or ""
    turn.facts.update(
        switched_to=other_id,
        loaded_after_turn=session.loaded_model(),
        stopped_ports_answer={
            port: session.port_answers(int(port)) for port in CHILD_STOPPING.findall(log)
        },
    )
    return turn


def compact(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Compact the conversation now (`/compact`), reading its context before
    and after (C4)."""
    mark = session.log_mark()
    facts = {"context_before": session.context(conversation)}
    facts["compact"] = session.compact(conversation)
    _wait_for_lock(session, clock, sleep)
    facts["context_after"] = session.context(conversation)
    return Turn.from_lines({}, [], facts=_logged(session, mark, facts))


def context(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Read the conversation's context usage and window (C5)."""
    mark = session.log_mark()
    facts = {"context": session.context(conversation)}
    return Turn.from_lines({}, [], facts=_logged(session, mark, facts))


def model_row(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Read the model's row, with the capabilities the app computed (V1)."""
    mark = session.log_mark()
    facts = {"row": session.model_row()}
    return Turn.from_lines({}, [], facts=_logged(session, mark, facts))


def _last_exchange(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The last user row and the assistant row after it (None when there is none)."""
    users = [i for i, row in enumerate(rows) if row.get("sender") == "user"]
    if not users:
        raise SessionError("the conversation holds no question to act on")
    index = users[-1]
    after = [row for row in rows[index + 1 :] if row.get("sender") != "user"]
    return rows[index], (after[0] if after else None)


def regenerate(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Answer the last question again (H1): `regenerate` with its row id, a
    new turn name, no question."""
    asked, answer = _last_exchange(_rows(session, conversation))
    payload = {
        **step.payload,
        "regenerate": True,
        "regenerate_user_message_id": asked["id"],
        "client_turn_id": _new_turn_id(),
    }
    record = {**payload, "question": str(asked.get("content", ""))}
    facts = {"previous_assistant_id": answer["id"] if answer else None}
    return _streamed(
        session,
        conversation,
        payload,
        clock=clock,
        sleep=sleep,
        first_load=first_load,
        record=record,
        facts=facts,
    )


def retract(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Take back the last turn ("take back my message", H2): its question and
    its answer leave the conversation."""
    mark = session.log_mark()
    asked, answer = _last_exchange(_rows(session, conversation))
    turn_id = asked.get("client_turn_id")
    if not turn_id:
        raise SessionError("the last question carries no turn name to take back")
    response = session.retract(conversation, str(turn_id))
    ids = [asked["id"]] + ([answer["id"]] if answer else [])
    facts = {
        "retract": response,
        "retracted_ids": ids,
        "rows_after": _rows(session, conversation),
    }
    return Turn.from_lines({}, [], facts=_logged(session, mark, facts))


def stop(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Send the question, then leave the stream as soon as the event named by
    `after` arrives (`turn`: before any word, while a cold model loads, #812;
    `answer` or `thinking`: mid-answer), as the Stop button does. Then wait for
    the turn to end (the lock released) and for its answer row (H3)."""
    after = step.args.get("after", "answer")
    payload = {**step.payload, "question": question, "client_turn_id": _new_turn_id()}
    mark = session.log_mark()
    start = clock()
    lines: list[tuple[float, str]] = []
    stopped_after = None
    stream = session.query(conversation, payload)
    try:
        for line in stream:
            lines.append((clock() - start, line))
            if _event_type(line) == after:
                stopped_after = after
                break
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    measures = {
        "first_load": first_load,
        **_wait_for_lock(session, clock, sleep, STOP_LOCK_LIMIT_S),
    }
    waited = clock()
    while True:
        rows = _rows(session, conversation)
        users = [i for i, row in enumerate(rows) if row.get("sender") == "user"]
        if users and users[-1] < len(rows) - 1:
            break
        if clock() - waited >= STOP_ROW_LIMIT_S:
            break
        sleep(STOP_ROW_POLL_S)
    facts = _logged(session, mark, {"stopped_after": stopped_after})
    return Turn.from_lines(payload, lines, persisted=rows, measures=measures, facts=facts)


def queue(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Queue the question, then send it the way the app sends a queued
    message, by its `queue_id` (H4)."""
    queue_id = _new_turn_id()
    session.enqueue(conversation, queue_id, question)
    before = any(item.get("queue_id") == queue_id for item in session.queued(conversation))
    payload = {
        **step.payload,
        "question": question,
        "client_turn_id": _new_turn_id(),
        "queue_id": queue_id,
    }
    turn = _streamed(
        session, conversation, payload, clock=clock, sleep=sleep, first_load=first_load
    )
    turn.facts["queued_before"] = before
    turn.facts["queued_after"] = any(
        item.get("queue_id") == queue_id for item in session.queued(conversation)
    )
    return turn


def title(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Ask for the conversation's title from its first question, as the app
    does after the first turn, then read the stored name back (L1, L3)."""
    mark = session.log_mark()
    before = session.conversation_title(conversation)
    streamed = session.generate_title(conversation, question)
    _wait_for_lock(session, clock, sleep)
    facts = {
        "title": streamed,
        "stored_title": session.conversation_title(conversation),
        "default_title": before,
    }
    return Turn.from_lines({"question": question}, [], facts=_logged(session, mark, facts))


def unload_ask(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Unload the model, read what is loaded, then ask: the turn loads the
    model again (M1)."""
    session.cold_start()
    facts = {
        "llm_id": getattr(session, "llm_id", None),
        "loaded_after_unload": session.loaded_model(),
    }
    turn = ask(session, conversation, step, question, clock=clock, sleep=sleep, first_load=True)
    turn.facts.update(facts, loaded_after_turn=session.loaded_model())
    return turn


def assistant_ask(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Ask the knowledge-base assistant an earlier `ingest` step of the sample
    built, in a conversation of its own, then read what is loaded: the
    assistant shares its base's weights, so the base's child is kept (M3)."""
    assistant_conversation = session.open_assistant_conversation({})
    base = {
        "base_id": getattr(session, "llm_id", None),
        "loaded_before_turn": session.loaded_model(),
    }
    turn = ask(
        session, assistant_conversation, step, question, clock=clock, sleep=sleep, first_load=False
    )
    turn.facts.update(
        base,
        assistant_id=getattr(session, "assistant_id", None),
        loaded_after_turn=session.loaded_model(),
    )
    return turn


def diagnose(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Read the engine the backend selected (M7)."""
    mark = session.log_mark()
    facts = {"engine": session.engine_name()}
    return Turn.from_lines({}, [], facts=_logged(session, mark, facts))


def ingest(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Build a knowledge base on the model from corpus documents and wait for
    its job (K1, K2)."""
    mark = session.log_mark()
    documents = list(step.args["documents"])
    status = session.ingest(documents)
    facts = {"kb_status": status, "documents": len(documents)}
    return Turn.from_lines({}, [], facts=_logged(session, mark, facts))


def sentinel(session, conversation, step, question, *, clock, sleep, first_load) -> Turn:
    """Ask the inference server directly, several times, at temperature 0
    without the prompt cache (G2)."""
    mark = session.log_mark()
    outputs = session.sentinel(question, step.args.get("runs", 3), step.args.get("max_tokens", 64))
    facts = {"sentinel_outputs": list(outputs)}
    return Turn.from_lines({"question": question}, [], facts=_logged(session, mark, facts))


ACTIONS: dict[str, Callable[..., Turn]] = {
    "ask": ask,
    "regenerate": regenerate,
    "retract": retract,
    "stop": stop,
    "queue": queue,
    "title": title,
    "unload_ask": unload_ask,
    "assistant_ask": assistant_ask,
    "diagnose": diagnose,
    "ingest": ingest,
    "sentinel": sentinel,
    "ask_image": ask_image,
    "edit": edit,
    "switch_ask": switch_ask,
    "compact": compact,
    "context": context,
    "model_row": model_row,
}

ACTION_SPECS: dict[str, ActionSpec] = {
    "ask": ActionSpec(
        args={
            "prefix": (
                lambda v: isinstance(v, list) and bool(v) and all(_corpus_name(d) for d in v),
                "a non-empty list of corpus file names",
            )
        }
    ),
    "regenerate": ActionSpec(question="none"),
    "retract": ActionSpec(question="none"),
    "stop": ActionSpec(
        args={"after": (lambda v: v in STOP_AFTER, f"one of {list(STOP_AFTER)}")},
    ),
    "queue": ActionSpec(),
    "title": ActionSpec(),
    "unload_ask": ActionSpec(),
    "assistant_ask": ActionSpec(),
    "diagnose": ActionSpec(question="none"),
    "ingest": ActionSpec(
        question="none",
        args={
            "documents": (
                lambda v: isinstance(v, list) and bool(v) and all(_corpus_name(d) for d in v),
                "a non-empty list of corpus file names",
            )
        },
        required_args=frozenset({"documents"}),
    ),
    "sentinel": ActionSpec(
        args={
            "runs": (_int_at_least(2), "an integer of at least 2"),
            "max_tokens": (_int_at_least(1), "a positive integer"),
        },
    ),
    "ask_image": ActionSpec(
        args={"color": (lambda v: v in IMAGE_COLORS, f"one of {sorted(IMAGE_COLORS)}")},
    ),
    "edit": ActionSpec(
        args={"user_message": (_int_at_least(0), "the index of a question, from 0")},
    ),
    "switch_ask": ActionSpec(
        args={"to": (_model_keys, "a non-empty list of model keys")},
        required_args=frozenset({"to"}),
    ),
    "compact": ActionSpec(question="none"),
    "context": ActionSpec(question="none"),
    "model_row": ActionSpec(question="none"),
}
