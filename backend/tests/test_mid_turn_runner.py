"""Messages slipped into the answer at its tool boundaries: the runner (#798).

The compaction middleware's ``abefore_model`` runs before every model call of
a turn. When the state ends with a tool result, it reads the messages sent
while this answer is written (``MidTurnSource.read``) and takes the ones that
fit (``take``): each becomes a ``HumanMessage`` of its own, id = its
``queue_id``, the next model call reads them after the tool results, and
``user_injected`` names them on the turn's stream. The hook then goes on
with the completed state: a window that overflows because of them is
absorbed by this very hop's compaction, with no notice, and a message larger
than the whole window on its own is not taken (it stays queued, and its own
turn gets the standard refusal). Whatever the hook ends with, and whatever
ends the turn afterwards, each slipped message is in the thread exactly
once.

The source is a scripted stand-in here: the queue's own transaction is the
conversation service's (``tests/test_mid_turn_drain.py``).
"""

from __future__ import annotations

import asyncio
import contextvars
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from src.agents import runner as runner_module
from src.agents.mid_turn import (
    PENDING_NOTE_OPENING,
    PENDING_REMINDER_OPENING,
    SlippedCandidate,
    SlippedMessage,
    TurnSlipped,
    enter_turn,
    pending_notes,
)
from src.agents.reasoning_effort import NO_REASONING_PLAN
from src.agents.runner import COMPACTION_PAUSE_KEY, ERROR_MESSAGE, AgentRunner
from src.agents.tools import calculator
from src.core import config
from src.engines.working_window import trigger_tokens
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_keep import (
    _PARAMS,
    SUMMARY,
    _alternating,
    _Llm,
    _ScriptedSummaryModel,
    _seed,
    _state,
    _text,
    _WindowEngine,
)

pytestmark = pytest.mark.unit

CALL_ID = "abcdefghi"
CALL = {"name": "calculator", "args": {"expression": "6*7"}, "id": CALL_ID}
G1 = "11111111-1111-4111-8111-111111111111"
G2 = "22222222-2222-4222-8222-222222222222"


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    _WindowEngine.window = None
    _WindowEngine.claims = []
    _WindowEngine.rewrites = []
    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    yield
    _WindowEngine._last_used = None


class _Recording(ToolableFakeChatModel):
    """The turn's model: answers from ``messages``, records every request."""

    requests: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class _Source:
    """A scripted ``MidTurnSource``: each ``read`` returns the next batch of
    ``(queue_id, content)``; ``take`` takes the first ``takes`` of what it
    is handed (all by default)."""

    def __init__(self, *batches, takes=None):
        self.batches = list(batches)
        self.reads = 0
        self.taken: list = []
        self.takes = takes

    async def read(self):
        self.reads += 1
        batch = self.batches.pop(0) if self.batches else []
        return [SlippedCandidate(queue_id, content) for queue_id, content in batch]

    async def take(self, candidates):
        kept = candidates if self.takes is None else candidates[: self.takes]
        self.taken.append([c.queue_id for c in kept])
        return [
            SlippedMessage(c.queue_id, 100 + i, f"row: {c.content}", []) for i, c in enumerate(kept)
        ]


def _models(monkeypatch, replies, summary=None):
    main = _Recording(messages=iter(replies))
    summary = summary or _ScriptedSummaryModel(messages=iter([]))

    def build(llm, **kw):
        return summary if kw.get("effort_plan") is NO_REASONING_PLAN else main

    monkeypatch.setattr(runner_module, "build_chat_model", build)
    return main, summary


def _tool_then(answer="Done."):
    return [AIMessage("", tool_calls=[CALL]), AIMessage(answer)]


async def _turn(cp, thread_id, source, question="q", tools=(calculator,)):
    return [
        e
        async for e in AgentRunner(checkpointer=cp).astream_text(
            llm=_Llm(),
            user_message=question,
            system_prompt="s",
            params=_PARAMS,
            thread_id=thread_id,
            compaction_threshold=80,
            tools=list(tools),
            turn_id="turn-q",
            mid_turn=source,
        )
    ]


def _shape(messages) -> list:
    return [(m.type, getattr(m, "id", None)) for m in messages if m.type != "system"]


def _ids(thread) -> list:
    return [m.id for m in thread]


# =====================================================================
# The drain at a tool boundary
# =====================================================================


async def test_a_message_sent_meanwhile_slips_in_after_the_tool_result(monkeypatch):
    main, _ = _models(monkeypatch, _tool_then())
    source = _Source([(G1, "and also 2+2?")])
    cp = InMemorySaver()

    events = await _turn(cp, "t1", source)

    # The first call (no tool result yet) reads nothing; the second reads it.
    assert source.reads == 1
    second = main.requests[1]
    assert [m.type for m in second if m.type != "system"] == ["human", "ai", "tool", "human"]
    assert second[-1].id == G1 and second[-1].content.startswith("and also 2+2?\n\n")
    (injected,) = [e for e in events if e["t"] == "user_injected"]
    assert injected == {
        "t": "user_injected",
        "items": [
            {
                "queue_id": G1,
                "user_message_id": 100,
                "content": "row: and also 2+2?",
                "notices": [],
            }
        ],
    }
    # Announced after the tool result, before the answer.
    types = [e["t"] for e in events]
    assert types.index("tool_result") < types.index("user_injected") < types.index("answer")
    thread = await _state(cp, "t1")
    assert [m.type for m in thread] == ["human", "ai", "tool", "human", "ai"]
    assert thread[3].id == G1 and thread[-1].content == "Done."


async def test_two_messages_are_two_user_messages_in_the_order_sent(monkeypatch):
    main, _ = _models(monkeypatch, _tool_then())
    source = _Source([(G1, "first"), (G2, "second")])
    cp = InMemorySaver()

    events = await _turn(cp, "t2", source)

    second = main.requests[1]
    assert [m.type for m in second[-2:]] == ["human", "human"]
    assert second[-2].content == "first" and second[-1].content.startswith("second\n\n")
    (injected,) = [e for e in events if e["t"] == "user_injected"]
    assert [i["queue_id"] for i in injected["items"]] == [G1, G2]
    thread = await _state(cp, "t2")
    assert _ids(thread)[3:5] == [G1, G2]


async def test_a_turn_without_a_tool_boundary_reads_nothing(monkeypatch):
    _models(monkeypatch, [AIMessage("Answer.")])
    source = _Source([(G1, "never")])

    events = await _turn(InMemorySaver(), "t3", source)

    assert source.reads == 0
    assert not any(e["t"] == "user_injected" for e in events)


async def test_only_the_messages_taken_slip_in(monkeypatch):
    """A message edited or taken out meanwhile stops the take there: what
    the source did not take never reaches the model."""
    main, _ = _models(monkeypatch, _tool_then())
    source = _Source([(G1, "first"), (G2, "second")], takes=1)
    cp = InMemorySaver()

    await _turn(cp, "t4", source)

    humans = [m.content for m in main.requests[1] if m.type == "human"]
    assert humans[0] == "q" and humans[1].startswith("first\n\n") and len(humans) == 2
    assert G2 not in _ids(await _state(cp, "t4"))


async def test_the_turns_own_tool_result_stays_whole_after_a_slip(monkeypatch):
    """The slipped message is not a turn boundary: the question's tool
    result is still the current turn's on the hop after it."""
    from src.agents.middleware import past_tool_result_ids

    seen: list = []

    class _Watching(_Recording):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen.append(past_tool_result_ids(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    main = _Watching(messages=iter(_tool_then()))
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: main)

    await _turn(InMemorySaver(), "t5", _Source([(G1, "slipped")]))

    assert seen == [frozenset(), frozenset()]


# =====================================================================
# The request names every message still to answer (the pending note)
# =====================================================================

QUESTION = "What does error E47 mean?"


def _noted(request) -> list:
    """The user messages of ``request`` that carry the pending note."""
    return [m for m in request if m.type == "human" and PENDING_NOTE_OPENING in str(m.content)]


async def test_the_request_after_a_slip_names_the_question_still_to_answer(monkeypatch):
    main, _ = _models(monkeypatch, [*_tool_then(), AIMessage("Next.")])
    cp = InMemorySaver()

    events = await _turn(cp, "p1", _Source([(G1, "How long is the warranty?")]), QUESTION)
    await _turn(cp, "p1", None, "And now?")

    first, second, later = main.requests
    assert _noted(first) == [] and _noted(second) == [second[-1]]
    assert second[-1].id == G1
    assert QUESTION in second[-1].content
    # In that turn's requests only: not the thread, the stream or a later turn.
    assert _noted(later) == [] and _noted(await _state(cp, "p1")) == []
    assert PENDING_NOTE_OPENING not in str(events)


async def test_every_message_still_to_answer_is_named_once_after_the_last(monkeypatch):
    main, _ = _models(monkeypatch, _tool_then())

    await _turn(InMemorySaver(), "p2", _Source([(G1, "How long?"), (G2, "How heavy?")]), QUESTION)

    (noted,) = _noted(main.requests[1])
    assert noted.id == G2
    note = noted.content.removeprefix("How heavy?")
    assert note.index(QUESTION) < note.index("How long?")


async def test_the_note_stays_in_place_while_the_turn_calls_more_tools(monkeypatch):
    """The request's prefix is unchanged on the next hop (the prefix cache),
    and a message that slips in later takes the note over."""
    again = {**CALL, "id": "jklmnopqr"}
    third = {**CALL, "id": "stuvwxyza"}
    main, _ = _models(
        monkeypatch,
        [
            AIMessage("", tool_calls=[CALL]),
            AIMessage("", tool_calls=[again]),
            AIMessage("", tool_calls=[third]),
            AIMessage("Done."),
        ],
    )

    await _turn(InMemorySaver(), "p3", _Source([(G1, "How long?")], [], [(G2, "And?")]), QUESTION)

    _, second, third_request, fourth = main.requests
    assert [m.content for m in third_request[: len(second)]] == [m.content for m in second]
    assert [m.id for m in _noted(third_request)] == [G1]
    assert [m.id for m in _noted(fourth)] == [G2]
    assert "How long?" in _noted(fourth)[0].content


async def test_the_last_result_of_a_later_tool_recalls_every_message(monkeypatch):
    """The model reads the result of its later search last: without the
    messages after it, it answers what it searched for alone."""
    calls = [{**CALL, "id": i} for i in (CALL_ID, "jklmnopqr", "stuvwxyza")]
    main, _ = _models(
        monkeypatch, [*(AIMessage("", tool_calls=[c]) for c in calls), AIMessage("Done.")]
    )
    cp = InMemorySaver()

    await _turn(cp, "p8", _Source([(G1, "How long?")]), QUESTION)

    def results(request):
        return [m.content for m in request if m.type == "tool"]

    first, second, third, fourth = map(results, main.requests)
    assert first == [] and PENDING_REMINDER_OPENING not in str(second)
    # After the last result only, whole, and last in the request.
    for sent in (third, fourth):
        assert [PENDING_REMINDER_OPENING in c for c in sent] == [False] * (len(sent) - 1) + [True]
        assert sent[-1].startswith(f"{second[0]}\n\n{PENDING_REMINDER_OPENING}")
        assert sent[-1].index(QUESTION) < sent[-1].index("How long?")
    assert main.requests[-1][-1].type == "tool"
    assert PENDING_REMINDER_OPENING not in str(await _state(cp, "p8"))


@pytest.mark.parametrize(
    "line", ["Réponds en français.", "Answer in the same language as the user's question."]
)
async def test_the_reminder_leaves_the_answer_language_line_last(line):
    """A search result ends with the answer-language line, the spot small
    models honour: the reminder goes before it, never after."""
    from src.agents.middleware import _PendingMessagesNoteMiddleware

    slipped = HumanMessage("Et la garantie ?", id=G1)
    result = f"Extraits de vos documents\n\n[Document: a.md]\nE47 : gel.\n\n{line}"
    history = [
        HumanMessage(QUESTION, id="turn-q"),
        AIMessage("", tool_calls=[CALL]),
        ToolMessage("42", tool_call_id=CALL_ID),
        slipped,
        AIMessage("", tool_calls=[{**CALL, "id": "jklmnopqr"}]),
        ToolMessage(result, tool_call_id="jklmnopqr"),
    ]
    registry = TurnSlipped()
    registry.add([slipped])

    def sent():
        enter_turn(registry)
        request = SimpleNamespace(
            messages=history, override=lambda messages: SimpleNamespace(messages=messages)
        )
        return _PendingMessagesNoteMiddleware().wrap_model_call(request, lambda r: r.messages)

    content = contextvars.copy_context().run(sent)[-1].content

    head, _, reminder = content.removesuffix(f"\n\n{line}").rpartition(
        "\n\n" + PENDING_REMINDER_OPENING
    )
    assert head == result.removesuffix(f"\n\n{line}")
    assert content.endswith(f"\n\n{line}") and content.count(line) == 1
    assert "Et la garantie ?" in reminder and history[-1].content == result


async def test_text_beside_a_later_tool_call_is_not_sent_back_as_an_answer(monkeypatch):
    """The text of a tool-calling hop is shown as thinking: a model that
    reads its own answer to the question there does not give it again."""
    cp = InMemorySaver()
    main, _ = _models(
        monkeypatch,
        [
            AIMessage("Let me look.", tool_calls=[CALL]),
            AIMessage("E47 is ice. Now the rest.", tool_calls=[{**CALL, "id": "jklmnopqr"}]),
            AIMessage("Done."),
        ],
    )

    await _turn(cp, "p7", _Source([(G1, "How long?")], [(G2, "And?")]), QUESTION)

    _, second, third = main.requests
    assert [m.content for m in third if m.type == "ai"] == ["Let me look.", ""]
    assert [m.content for m in second if m.type == "ai"] == ["Let me look."]
    assert [len(m.tool_calls) for m in third if m.type == "ai"] == [1, 1]
    # The thread keeps it.
    assert "E47 is ice. Now the rest." in [m.content for m in await _state(cp, "p7")]


async def test_a_message_with_an_image_carries_the_note_as_a_part_of_its_own(monkeypatch):
    from src.agents.middleware import _PendingMessagesNoteMiddleware

    content = [
        {"type": "text", "text": "And this?"},
        {"type": "image_url", "image_url": {"url": _PIXEL}},
    ]
    human = HumanMessage(content, id=G1)
    history = [HumanMessage(QUESTION, id="turn-q"), human]
    registry = TurnSlipped()
    registry.add([human])

    def sent():
        enter_turn(registry)
        request = SimpleNamespace(
            messages=history, override=lambda messages: SimpleNamespace(messages=messages)
        )
        return _PendingMessagesNoteMiddleware().wrap_model_call(request, lambda r: r.messages)

    parts = contextvars.copy_context().run(sent)[-1].content

    assert parts[:2] == content and len(parts) == 3
    assert parts[2]["type"] == "text" and QUESTION in parts[2]["text"]
    assert human.content == content


async def test_the_note_quotes_the_users_words_not_their_documents(monkeypatch):
    main, _ = _models(monkeypatch, _tool_then())
    document = "[Attached file: a.txt]\nSECRET " + "x " * 2000 + "\n[End of attached file]"

    await _turn(InMemorySaver(), "p4", _Source([(G1, "How long?")]), f"{document}\n\n{QUESTION}")

    (noted,) = _noted(main.requests[1])
    assert QUESTION in noted.content and "SECRET" not in noted.content


@pytest.mark.parametrize(
    "question",
    [
        "Question: what does error code E47 mean on the Voltane 7 heat pump?",
        "Hi!\nWhat does error code `E47` mean on the Voltane 7 heat pump?",
        "Read https://example.com/voltane: what does E47 mean?",
    ],
)
async def test_the_note_quotes_what_follows_a_greeting_or_a_colon(monkeypatch, question):
    main, _ = _models(monkeypatch, _tool_then())

    await _turn(InMemorySaver(), "p9", _Source([(G1, "How long?")]), question)

    (noted,) = _noted(main.requests[1])
    assert f"1. {' '.join(question.split())}\n2. How long?" in noted.content


async def test_a_long_question_is_quoted_in_part(monkeypatch):
    main, _ = _models(monkeypatch, _tool_then())

    await _turn(
        InMemorySaver(), "p5", _Source([(G1, "How long?")]), f"{QUESTION} " + "word " * 2000
    )

    (noted,) = _noted(main.requests[1])
    assert QUESTION in noted.content and len(noted.content) < 2000


async def test_the_compaction_counts_the_note_with_the_overhead():
    from tests.test_compaction_keep import _middleware

    middleware = _middleware(_ScriptedSummaryModel(messages=iter([])))
    human = HumanMessage("How long?", id=G1)
    history = [
        HumanMessage(QUESTION, id="turn-q"),
        human,
        AIMessage("", id="call", tool_calls=[CALL]),
        ToolMessage("42", tool_call_id=CALL_ID, id="result"),
    ]
    middleware._freeze(history)
    counter, budget = middleware._overhead, middleware._budget_overhead
    registry = TurnSlipped()
    registry.add([human])

    def frozen():
        enter_turn(registry)
        middleware._freeze(history)
        notes = pending_notes(history)
        assert [index for index, _note in notes] == [1, 3]
        return sum(len(note) for _index, note in notes)

    note_chars = contextvars.copy_context().run(frozen)

    assert middleware._overhead - counter >= note_chars // 4
    assert middleware._budget_overhead - budget >= note_chars // 5


async def test_a_strict_template_gets_its_separators_around_the_noted_message(monkeypatch):
    from src.engines import alternation_capability

    monkeypatch.setattr(
        alternation_capability,
        "model_alternation_rules",
        lambda _link: (alternation_capability.USER_USER, alternation_capability.TOOL_USER),
    )
    main, _ = _models(monkeypatch, _tool_then())

    await _turn(InMemorySaver(), "p6", _Source([(G1, "first"), (G2, "second")]), QUESTION)

    second = [m for m in main.requests[1] if m.type != "system"]
    assert [m.type for m in second] == ["human", "ai", "tool", "ai", "human", "ai", "human"]
    assert [m.id for m in _noted(second)] == [G2]


# =====================================================================
# The window: absorbed by the hop's compaction, one refusal only
# =====================================================================


async def test_a_message_larger_than_the_whole_window_is_not_taken(monkeypatch):
    _WindowEngine.window = 4000
    main, _ = _models(monkeypatch, _tool_then())
    source = _Source([(G1, _text(5000)), (G2, "short")])

    events = await _turn(InMemorySaver(), "w1", source)

    # Never taken, and the message after it waits behind it.
    assert source.taken == []
    assert [m.type for m in main.requests[1] if m.type != "system"] == ["human", "ai", "tool"]
    assert not any(e["t"] == "user_injected" for e in events)
    assert not any(e.get("curated_error") for e in events)


@pytest.mark.parametrize("tokens, taken", [(3800, False), (2500, True)])
async def test_the_message_left_queued_is_the_one_its_own_turn_refuses(monkeypatch, tokens, taken):
    """One rule decides both: a message too large to slip in is refused
    with ``message_too_long`` when it runs as its own turn, and one that
    slips in would not be."""
    _WindowEngine.window = 4000
    text = _text(tokens)
    _models(monkeypatch, _tool_then() + [AIMessage("Fits.")])
    source = _Source([(G1, text)])
    cp = InMemorySaver()

    await _turn(cp, "w0", source)
    own = await _turn(cp, "w0-own", None, question=text)

    assert bool(source.taken) is taken
    refused = [e["curated_error"]["kind"] for e in own if e.get("curated_error")]
    assert refused == ([] if taken else ["message_too_long"])


async def test_an_overflow_from_a_slipped_message_is_compacted_on_the_same_hop(monkeypatch):
    window = 4000
    _WindowEngine.window = window
    history = _alternating(12, 200)
    assert sum(len(m.content) // 4 for m in history) < trigger_tokens(window, 80)
    main, summary = _models(
        monkeypatch,
        _tool_then(),
        _ScriptedSummaryModel(messages=iter([]), script=[SUMMARY]),
    )
    cp = InMemorySaver()
    await _seed(cp, "w2", history)

    events = await _turn(cp, "w2", _Source([(G1, _text(1500, "g"))]))

    # The first call ran on the history as it was; the second compacted.
    assert len(summary.prompts) == 1
    thread = await _state(cp, "w2")
    ids = _ids(thread)
    assert ids.count(G1) == 1
    assert ids[-5:-1] == ["turn-q", thread[-4].id, thread[-3].id, G1]
    assert [m.type for m in thread[-5:]] == ["human", "ai", "tool", "human", "ai"]
    assert main.requests[1][-1].id == G1
    # The compaction's own events, and nothing else said about it.
    assert [e["phase"] for e in events if e["t"] == "compaction"] == ["start", "done"]
    assert not any(e.get("curated_error") or e.get("notice") for e in events)
    assert thread[-1].content == "Done."


# =====================================================================
# Every exit of the hook writes each slipped message once
# =====================================================================


async def test_a_failed_summary_pauses_and_keeps_the_slipped_message(monkeypatch):
    _WindowEngine.window = 4000
    history = _alternating(12, 200)
    _models(
        monkeypatch,
        _tool_then(),
        _ScriptedSummaryModel(messages=iter([]), script=["x", "x"]),
    )
    cp = InMemorySaver()
    await _seed(cp, "x1", history)

    await _turn(cp, "x1", _Source([(G1, _text(550, "g"))]))

    thread = await _state(cp, "x1")
    assert _ids(thread).count(G1) == 1
    assert thread[-1].content == "Done."
    tup = cp.get_tuple({"configurable": {"thread_id": "x1"}})
    # The pause anchors on the turn's question, never on the slipped message.
    assert tup.checkpoint["channel_values"].get(COMPACTION_PAUSE_KEY) == "turn-q"


async def test_a_refusal_after_the_slip_still_writes_the_slipped_message_once(monkeypatch):
    _WindowEngine.window = 4000
    history = _alternating(12, 200)
    _models(
        monkeypatch,
        _tool_then(),
        _ScriptedSummaryModel(messages=iter([]), script=["x", "x"]),
    )
    cp = InMemorySaver()
    await _seed(cp, "x2", history)

    # The history plus this message does not fit the window, and no summary
    # makes room. A tool already ran: what the steps did is kept.
    events = await _turn(cp, "x2", _Source([(G1, _text(1900, "g"))]))

    (curated,) = [e["curated_error"] for e in events if e.get("curated_error")]
    assert curated["kind"] == "summary_failed_after_steps"
    thread = await _state(cp, "x2")
    assert _ids(thread).count(G1) == 1
    assert thread[-2].id == G1 and thread[-1].content == curated["text"]


async def test_a_transient_summary_failure_still_writes_the_slipped_message_once(monkeypatch):
    _WindowEngine.window = 4000
    history = _alternating(12, 200)
    _models(
        monkeypatch,
        _tool_then(),
        _ScriptedSummaryModel(messages=iter([]), script=[httpx.ConnectError("down")]),
    )
    cp = InMemorySaver()
    await _seed(cp, "x3", history)

    events = await _turn(cp, "x3", _Source([(G1, _text(1500, "g"))]))

    assert any(e["t"] == "answer" and e["text"] == ERROR_MESSAGE for e in events)
    thread = await _state(cp, "x3")
    assert _ids(thread).count(G1) == 1
    assert thread[-2].id == G1 and thread[-1].content == ERROR_MESSAGE


async def test_a_stop_after_the_slip_closes_the_turn_with_the_message_once(monkeypatch):
    """The answer after the slip is cut short: the closure writes what the
    committed thread lacks, and a second closure writes nothing more."""
    called = asyncio.Event()

    class _Hanging(_Recording):
        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            if any(getattr(m, "id", None) == G1 for m in messages):
                called.set()
                await asyncio.sleep(30)
            async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
                yield chunk

    main = _Hanging(messages=iter(_tool_then()))
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: main)
    cp = InMemorySaver()
    task = asyncio.create_task(_turn(cp, "s1", _Source([(G1, "slipped")])))
    await asyncio.wait_for(called.wait(), 10)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    thread = await _state(cp, "s1")
    assert [m.type for m in thread] == ["human", "ai", "tool", "human", "ai"]
    assert _ids(thread).count(G1) == 1


async def test_a_cancellation_during_the_take_keeps_what_it_committed(monkeypatch):
    """The take runs to its end whatever cancellation arrives: rows it
    committed are in the registry, and the closure writes them."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class _SlowTake(_Source):
        async def take(self, candidates):
            entered.set()
            await release.wait()
            return await super().take(candidates)

    _models(monkeypatch, _tool_then())
    cp = InMemorySaver()
    task = asyncio.create_task(_turn(cp, "s2", _SlowTake([(G1, "slipped")])))
    await asyncio.wait_for(entered.wait(), 10)

    task.cancel()
    await asyncio.sleep(0.05)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    thread = await _state(cp, "s2")
    assert _ids(thread).count(G1) == 1
    assert [m.type for m in thread] == ["human", "ai", "tool", "human", "ai"]


async def test_no_source_is_no_drain(monkeypatch):
    main, _ = _models(monkeypatch, _tool_then())

    events = await _turn(InMemorySaver(), "n1", None)

    assert [m.type for m in main.requests[1] if m.type != "system"] == ["human", "ai", "tool"]
    assert not any(e["t"] == "user_injected" for e in events)


def test_the_slipped_message_carries_the_image_costs_a_question_does():
    """An image a slipped message carries is costed like the question's."""
    from src.agents.image_costs import IMAGE_COSTS_KWARG

    content = [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": _PIXEL}},
    ]
    human = runner_module._slipped_human(SlippedCandidate(G1, content), _RULE)

    assert human.id == G1 and human.content == content
    assert human.additional_kwargs[IMAGE_COSTS_KWARG][0]["measured"] is False


# A 1x1 PNG.
_PIXEL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8"
    "z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _rule():
    from src.engines.image_tokens import UNKNOWN_RULE

    return UNKNOWN_RULE


_RULE = _rule()


def test_a_human_message_without_images_has_no_costs():
    human = runner_module._slipped_human(SlippedCandidate(G1, "text"), _RULE)
    assert human == HumanMessage("text", id=G1)


async def test_a_paused_compaction_that_fits_keeps_the_slipped_message(monkeypatch):
    from langchain.agents import create_agent

    from src.agents.middleware import CompactionState

    _WindowEngine.window = 4000
    _, summary = _models(monkeypatch, _tool_then())
    cp = InMemorySaver()
    history = _alternating(12, 200)
    seeder = create_agent(
        ToolableFakeChatModel(messages=iter([])),
        tools=[],
        checkpointer=cp,
        state_schema=CompactionState,
    )
    await seeder.aupdate_state(
        {"configurable": {"thread_id": "p1"}},
        {"messages": history, COMPACTION_PAUSE_KEY: history[-2].id},
        as_node="model",
    )

    await _turn(cp, "p1", _Source([(G1, _text(550, "g"))]))

    assert summary.prompts == []
    thread = await _state(cp, "p1")
    assert _ids(thread).count(G1) == 1 and thread[-1].content == "Done."
    tup = cp.get_tuple({"configurable": {"thread_id": "p1"}})
    assert tup.checkpoint["channel_values"].get(COMPACTION_PAUSE_KEY) == history[-2].id


async def test_nothing_to_summarize_still_keeps_the_slipped_message(monkeypatch):
    """Over the trigger, but nothing lies before the question: no summary,
    and the slipped message is written."""
    _WindowEngine.window = 4000
    _, summary = _models(monkeypatch, _tool_then())
    cp = InMemorySaver()

    await _turn(cp, "c1", _Source([(G1, _text(3000, "g"))]))

    assert summary.prompts == []
    thread = await _state(cp, "c1")
    assert [m.type for m in thread] == ["human", "ai", "tool", "human", "ai"]
    assert _ids(thread).count(G1) == 1


async def test_a_failing_channel_says_the_slipped_messages_were_not_announced(caplog):
    """Its own record, once per turn, apart from the compaction's: the
    messages are in the conversation all the same."""
    import logging

    from tests.test_compaction_keep import _middleware

    def broken(_event):
        raise RuntimeError("channel closed")

    middleware = _middleware(_ScriptedSummaryModel(messages=iter([])))
    middleware.mid_turn = _Source([(G1, "first")], [(G2, "second")])
    state = {
        "messages": [
            HumanMessage("q", id="turn-q"),
            AIMessage("", id="call", tool_calls=[CALL]),
            ToolMessage("42", tool_call_id=CALL_ID, id="result"),
        ]
    }
    runtime = SimpleNamespace(stream_writer=broken)

    with caplog.at_level(logging.WARNING):
        first = await middleware.abefore_model(state, runtime)
        second = await middleware.abefore_model(state, runtime)

    assert [m.id for m in first["messages"]] == [G1]
    assert [m.id for m in second["messages"]] == [G2]
    records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert [r.getMessage() for r in records] == [
        "Announcing the messages that slipped into the answer failed; "
        "they are in the conversation, and its next read shows them"
    ]
    # The compaction's own failure is still said, once, on its own.
    middleware._last_compaction = {"summarized": 1, "summary": "s"}
    middleware._announce_done()
    middleware._announce_done()
    compaction = [r for r in caplog.records if "compaction" in r.getMessage()]
    assert len(compaction) == 1 and compaction[0].levelno == logging.WARNING


def test_both_notes_have_the_model_decide_what_a_later_message_drops():
    """A message often drops an earlier one in passing ("laisse tomber le
    bitcoin, dis-moi plutot..."): the note and the reminder both have the
    model decide, for each message, whether a later one drops it, with the
    ways people say so, before it answers what is still wanted. Prompt
    text: ASCII."""
    from src.agents.mid_turn import DROP_CUES

    slipped = HumanMessage("En fait laisse tomber, et Marseille ?", id=G1)
    history = [
        HumanMessage(QUESTION, id="turn-q"),
        AIMessage("", tool_calls=[CALL]),
        ToolMessage("42", tool_call_id=CALL_ID),
        slipped,
        AIMessage("", tool_calls=[{**CALL, "id": "jklmnopqr"}]),
        ToolMessage("43", tool_call_id="jklmnopqr"),
    ]
    registry = TurnSlipped()
    registry.add([slipped])

    def notes():
        enter_turn(registry)
        return pending_notes(history)

    (_, note), (_, reminder) = contextvars.copy_context().run(notes)

    for text in (note, reminder):
        assert DROP_CUES in text and "decide" in text
        assert text.index(DROP_CUES) < text.index("I still want")
    assert note.startswith(PENDING_NOTE_OPENING)
    assert reminder.startswith(PENDING_REMINDER_OPENING)


def test_the_notes_own_words_are_ascii():
    from src.agents.mid_turn import PENDING_NOTE, PENDING_REMINDER

    for text in (PENDING_NOTE, PENDING_REMINDER):
        assert text.isascii() and text.count("{messages}") == 1


def test_a_quote_stays_within_its_bound_and_ends_between_two_words():
    from src.agents.mid_turn import PENDING_QUOTE_CHARS, _quoted

    text = "garantie " * 100
    quoted = _quoted(HumanMessage(text))

    assert len(quoted) <= PENDING_QUOTE_CHARS and quoted.endswith("...")
    assert quoted[: -len("...")].split(" ")[-1] == "garantie"
    assert _quoted(HumanMessage("x" * PENDING_QUOTE_CHARS)) == "x" * PENDING_QUOTE_CHARS
    assert len(_quoted(HumanMessage("x" * (PENDING_QUOTE_CHARS + 100)))) == PENDING_QUOTE_CHARS


def test_message_words_keeps_what_follows_a_greeting_or_a_colon():
    from src.agents.language import message_words

    assert message_words("Bonjour,\nque veut dire E47 ?") == "Bonjour, que veut dire E47 ?"
    assert message_words("Question: what is `E47`?") == "Question: what is `E47`?"
    assert message_words("Why?\n```\ntraceback\n```\n> quoted") == "Why?"


@pytest.mark.parametrize(
    "content, quoted",
    [
        ("```python\nprint(1)\n```", "```python print(1) ```"),
        (
            "[Attached file: a.txt]\nSECRET\n[End of attached file]\n\n```\nls -l\n```",
            "``` ls -l ```",
        ),
        ("[Attached file: a.txt]\nSECRET\n[End of attached file]", ""),
        ([{"type": "image_url", "image_url": {"url": "data:"}}], ""),
    ],
)
def test_a_message_without_words_is_quoted_by_what_the_user_typed(content, quoted):
    from src.agents.mid_turn import _quoted

    assert _quoted(HumanMessage(content=content)) == quoted


def test_a_long_code_block_is_quoted_in_part():
    from src.agents.mid_turn import PENDING_QUOTE_CHARS, _quoted

    quoted = _quoted(HumanMessage("```\n" + "x = 1\n" * 200 + "```"))

    assert quoted.startswith("``` x = 1") and quoted.endswith("...")
    assert len(quoted) <= PENDING_QUOTE_CHARS


def test_the_words_of_each_text_part_stay_apart():
    from src.agents.mid_turn import _quoted

    message = HumanMessage(
        content=[{"type": "text", "text": "And"}, {"type": "text", "text": "this"}]
    )

    assert _quoted(message) == "And this"


@pytest.mark.parametrize("count, bound", [(1, 300), (5, 300), (6, 250), (20, 80)])
def test_the_quotes_of_one_note_share_a_budget(count, bound):
    history = [HumanMessage("word " * 200, id=f"m{n}") for n in range(count)]
    registry = TurnSlipped()
    # The first message is the turn's question, unless it is the only one.
    registry.add(history[1:] or history)

    def notes():
        enter_turn(registry)
        return pending_notes(history)

    ((_index, note),) = contextvars.copy_context().run(notes)

    quotes = [line for line in note.splitlines() if line[:1].isdigit()]
    assert len(quotes) == count
    for quote in quotes:
        words = quote.removesuffix("]").split(". ", 1)[1]
        assert bound - len("word ") < len(words) <= bound
