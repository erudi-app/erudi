"""A turn the client interrupts still leaves an alternating history.

A disconnect (Stop, a closed tab, the app's client timeout) cancels the model
node before it writes the turn's answer, so the checkpoint would hold the
turn's question with no answer after it -- and the next question would make
two user messages in a row, which strict chat templates (Gemma, Mistral)
reject on every later turn. The runner therefore closes an interrupted
stateful turn itself, inside the generation guard and shielded from the
cancellation that triggered it: one AIMessage carrying the answer text already
streamed (what the conversation service persists), or a short curated line
when nothing was streamed -- preceded by a closing tool result for every tool
call left unanswered. The decision reads the COMMITTED checkpoint: a node
that finished after the consumer stopped reading leaves its answer as a
pending write, which the next turn's input discards.
"""

from __future__ import annotations

import asyncio
import logging

import anyio
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from src.agents import runner as runner_module
from src.agents.runner import AgentRunner
from tests._helpers import ToolableFakeChatModel
from tests.test_prefix_cache_turns import (  # noqa: F401  (``_engine`` is an autouse fixture)
    _PARAMS,
    _Llm,
    _RecEngine,
    _SlowModel,
    _engine,
    _index,
    _patch_model,
    _stream,
)

pytestmark = pytest.mark.unit


class _SilentModel(ToolableFakeChatModel):
    """Called, then silent: the client goes away before any token."""

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        _RecEngine.events.append(("model-called", None))
        await asyncio.sleep(30)
        yield ChatGenerationChunk(message=AIMessageChunk(content="never"))


async def _state(checkpointer, thread_id="1"):
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
    return tup.checkpoint["channel_values"]["messages"]


def _alternates(messages):
    return not any(a.type == "human" and b.type == "human" for a, b in zip(messages, messages[1:]))


async def _cancel_after(runner, ready_event, *, thread_id="1"):
    """Consume a turn inside an anyio cancel scope (Starlette's disconnect
    path) and cancel it once ``ready_event`` fires."""
    holder: dict = {}

    async def _consume():
        with anyio.CancelScope() as scope:
            holder["scope"] = scope
            async for event in _stream(runner, thread_id=thread_id, summarize=False):
                if event.get("t") == "answer":
                    ready_event.set()

    task = asyncio.create_task(_consume())
    return task, holder


async def test_a_disconnect_mid_answer_closes_the_turn_with_the_streamed_text(monkeypatch):
    _patch_model(monkeypatch, _SlowModel(messages=iter([]), first="The partial answer "))
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    got_first = asyncio.Event()
    task, holder = await _cancel_after(runner, got_first)

    await asyncio.wait_for(got_first.wait(), timeout=5)
    holder["scope"].cancel()
    await asyncio.wait_for(task, timeout=5)

    messages = await _state(checkpointer)
    assert [m.type for m in messages] == ["human", "ai"]
    # The text the conversation stores, exactly, marked as cut.
    assert messages[-1].content == "The partial answer"
    assert messages[-1].additional_kwargs.get(runner_module.CUT_ANSWER_KWARG) is True


class _FinishedThenSilentModel(ToolableFakeChatModel):
    """Streams a whole answer, its last chunk reporting ``finish_reason``
    ``stop``, then does not return: the node never commits it."""

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="The whole "))
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="answer.", response_metadata={"finish_reason": "stop"})
        )
        await asyncio.sleep(30)


async def test_an_answer_streamed_to_its_end_is_not_marked_as_cut(monkeypatch):
    """The model reported the end of its answer before the client left: what
    the screen shows is the whole answer, not an unfinished one."""
    _patch_model(monkeypatch, _FinishedThenSilentModel(messages=iter([])))
    checkpointer = InMemorySaver()
    gen = _stream(AgentRunner(checkpointer=checkpointer), summarize=False)
    text = ""
    while "answer." not in text:
        event = await gen.__anext__()
        if event.get("t") == "answer":
            text += event.get("text") or ""
    await asyncio.wait_for(gen.aclose(), timeout=5)

    messages = await _state(checkpointer)
    assert [m.type for m in messages] == ["human", "ai"]
    assert messages[-1].content == "The whole answer."
    assert runner_module.CUT_ANSWER_KWARG not in messages[-1].additional_kwargs


class _NarratesThenCallsThenStalls(ToolableFakeChatModel):
    """Streams narration, then the first chunk of a tool call, then does not
    return: the hop is stopped after its narration was retracted (#297)."""

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="Guessing first."))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": "calculator",
                        "args": "",
                        "id": "c1",
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        )
        await asyncio.sleep(30)


async def test_a_stop_after_a_retraction_closes_the_turn_without_the_narration(monkeypatch):
    """The narration streamed live, then its hop's tool call retracted it: a
    Stop that follows closes the turn as one that had not answered yet -- the
    thread never holds the narration as the answer."""
    from src.agents.tools import calculator

    _patch_model(monkeypatch, _NarratesThenCallsThenStalls(messages=iter([])))
    checkpointer = InMemorySaver()
    gen = AgentRunner(checkpointer=checkpointer).astream_text(
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="1",
        summarize=False,
        tools=[calculator],
    )
    seen = []
    while not any(e.get("t") == "answer_retracted" for e in seen):
        seen.append(await asyncio.wait_for(gen.__anext__(), timeout=5))
    await asyncio.wait_for(gen.aclose(), timeout=5)

    assert {"t": "answer", "text": "Guessing first."} in seen
    messages = await _state(checkpointer)
    assert [m.type for m in messages] == ["human", "ai"]
    assert "Guessing" not in messages[-1].content
    assert messages[-1].content == runner_module.INTERRUPTED_ANSWER_MESSAGE


async def test_the_message_after_a_stop_mid_answer_reads_that_answer_as_cut(monkeypatch):
    """The model reads the stopped answer as cut where it stops: without the
    note it reads a complete answer that ends mid-sentence, and a summary or
    a later answer completes it as if it had been written."""
    checkpointer = InMemorySaver()
    _patch_model(monkeypatch, _SlowModel(messages=iter([]), first="Rivers begin in the "))
    got_first = asyncio.Event()
    task, holder = await _cancel_after(AgentRunner(checkpointer=checkpointer), got_first)
    await asyncio.wait_for(got_first.wait(), timeout=5)
    holder["scope"].cancel()
    await asyncio.wait_for(task, timeout=5)
    model = _RecordingModel(messages=iter([AIMessage(content="END")]))
    _patch_model(monkeypatch, model)

    _ = [
        e
        async for e in _stream(
            AgentRunner(checkpointer=checkpointer), summarize=False, question="Reply only: END"
        )
    ]

    (request,) = model.received
    note = runner_module.CUT_ANSWER_USER_NOTE
    # The answer as it was shown, and the stop said on the user's side, in
    # the message that follows it; its question was answered with words, so
    # it carries no stopped-question note.
    assert [(m.type, m.content) for m in request if m.type != "system"] == [
        ("human", "hi"),
        ("ai", "Rivers begin in the"),
        ("human", f"{note}\n\nReply only: END"),
    ]
    assert note.isascii()
    # The note is in the request only: the thread keeps the message as sent.
    messages = await _state(checkpointer)
    assert [m.content for m in messages][:3] == ["hi", "Rivers begin in the", "Reply only: END"]


async def test_a_disconnect_before_any_token_closes_the_turn_with_the_curated_line(monkeypatch):
    _patch_model(monkeypatch, _SilentModel(messages=iter([])))
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    holder: dict = {}

    async def _consume():
        with anyio.CancelScope() as scope:
            holder["scope"] = scope
            async for _ in _stream(runner, summarize=False):
                pass

    task = asyncio.create_task(_consume())
    for _ in range(250):
        if ("model-called", None) in _RecEngine.events:
            break
        await asyncio.sleep(0.02)
    holder["scope"].cancel()
    await asyncio.wait_for(task, timeout=5)

    messages = await _state(checkpointer)
    assert [m.type for m in messages] == ["human", "ai"]
    assert messages[-1].content == runner_module.INTERRUPTED_ANSWER_MESSAGE
    assert runner_module.INTERRUPTED_ANSWER_MESSAGE.isascii()


class _RecordingModel(ToolableFakeChatModel):
    """Answers from its script and records the messages of every call."""

    received: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def _stop_before_any_token(runner, question, *, thread_id="1"):
    """A turn on ``question`` stopped while the model reads it, before its
    first token (the Stop of a reasoning model before its answer starts)."""
    holder: dict = {}

    async def _consume():
        with anyio.CancelScope() as scope:
            holder["scope"] = scope
            async for _ in _stream(runner, thread_id=thread_id, summarize=False, question=question):
                pass

    _RecEngine.events.clear()
    task = asyncio.create_task(_consume())
    for _ in range(250):
        if ("model-called", None) in _RecEngine.events:
            break
        await asyncio.sleep(0.02)
    holder["scope"].cancel()
    await asyncio.wait_for(task, timeout=5)


async def test_the_message_after_a_stop_before_any_token_is_read_as_the_question(monkeypatch):
    """The model reads the stopped question as stopped, so the next message is
    the one it answers: without it a small model reads the question as still
    open and answers it instead of the new message."""
    checkpointer = InMemorySaver()
    _patch_model(monkeypatch, _SilentModel(messages=iter([])))
    await _stop_before_any_token(AgentRunner(checkpointer=checkpointer), "Explain glaciers.")
    model = _RecordingModel(messages=iter([AIMessage(content="END")]))
    _patch_model(monkeypatch, model)

    _ = [
        e
        async for e in _stream(
            AgentRunner(checkpointer=checkpointer), summarize=False, question="Reply only: END"
        )
    ]

    (request,) = model.received
    assert [(m.type, m.content) for m in request if m.type != "system"] == [
        ("human", f"Explain glaciers.\n\n{runner_module.STOPPED_QUESTION_NOTE}"),
        ("ai", runner_module.INTERRUPTED_ANSWER_MESSAGE),
        ("human", "Reply only: END"),
    ]
    # The thread keeps the question as it was asked: the note is in the request.
    messages = await _state(checkpointer)
    assert messages[0].content == "Explain glaciers."
    assert runner_module.STOPPED_QUESTION_NOTE.isascii()


async def test_the_write_happens_before_the_guard_is_released(monkeypatch):
    _patch_model(monkeypatch, _SlowModel(messages=iter([])))
    real = AgentRunner._append_closure

    async def _spy(self, agent, run_config, text, slipped=None, *, cut=False):
        await real(self, agent, run_config, text, slipped, cut=cut)
        _RecEngine.events.append(("interrupted-written", None))

    monkeypatch.setattr(AgentRunner, "_append_closure", _spy)
    gen = _stream(AgentRunner(checkpointer=InMemorySaver()), summarize=False)
    while (await gen.__anext__()).get("t") != "answer":
        pass

    await asyncio.wait_for(gen.aclose(), timeout=5)

    assert _index(("interrupted-written", None)) < _index(("guard-released", None))


async def test_the_next_turn_alternates(monkeypatch):
    """The GeneratorExit path (the service's stream closed with ``aclose``)
    closes the turn with the streamed text, read as cut; the next turn
    follows it."""
    checkpointer = InMemorySaver()
    _patch_model(monkeypatch, _SlowModel(messages=iter([]), first="cut "))
    gen = _stream(AgentRunner(checkpointer=checkpointer), summarize=False)
    while (await gen.__anext__()).get("t") != "answer":
        pass
    await asyncio.wait_for(gen.aclose(), timeout=5)

    _patch_model(
        monkeypatch, ToolableFakeChatModel(messages=iter([AIMessage(content="next answer")]))
    )
    _ = [e async for e in _stream(AgentRunner(checkpointer=checkpointer), question="again")]

    messages = await _state(checkpointer)
    assert [m.type for m in messages] == ["human", "ai", "human", "ai"]
    assert messages[1].content == "cut"
    assert _alternates(messages)


async def test_a_failing_write_logs_one_warning_and_the_cancellation_still_propagates(
    monkeypatch, caplog
):
    _patch_model(monkeypatch, _SlowModel(messages=iter([])))

    def _boom(text):
        raise RuntimeError("checkpoint write failed")

    monkeypatch.setattr(runner_module, "_interrupted_answer", _boom)
    runner = AgentRunner(checkpointer=InMemorySaver())
    got_first = asyncio.Event()

    async def _consume():
        async for event in _stream(runner, summarize=False):
            if event.get("t") == "answer":
                got_first.set()

    with caplog.at_level(logging.WARNING):
        task = asyncio.create_task(_consume())
        await asyncio.wait_for(got_first.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

    warnings = [r for r in caplog.records if "interrupted turn" in r.getMessage().lower()]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    assert ("guard-released", None) in _RecEngine.events


async def test_the_arena_writes_nothing(monkeypatch):
    _patch_model(monkeypatch, _SlowModel(messages=iter([])))
    calls = []

    async def _spy(self, *args, **kwargs):
        calls.append(args)

    monkeypatch.setattr(AgentRunner, "_write_interrupted_turn", _spy)
    from tests.test_prefix_cache_turns import _PARAMS, _Llm

    gen = AgentRunner().astream_text(
        llm=_Llm(), user_message="hi", system_prompt="s", params=_PARAMS
    )
    while (await gen.__anext__()).get("t") != "answer":
        pass
    await asyncio.wait_for(gen.aclose(), timeout=5)

    assert calls == []


def test_an_interrupted_answer_is_costed_by_its_text():
    """No usage on the closing message: rule 2, its own script weight."""
    from src.agents.token_accounting import (
        BUDGET_DENSE_TOKENS,
        estimate,
        exact_tokens,
        real_tokens_est,
        script_weight,
    )

    closing = runner_module._interrupted_answer("partial answer text " * 20)
    assert exact_tokens(closing) is None
    cost = real_tokens_est([closing], dense=BUDGET_DENSE_TOKENS).total
    assert cost == -(
        -script_weight(closing.content, dense=BUDGET_DENSE_TOKENS) * estimate(closing) // 1
    )


# ===================== the decision reads the COMMITTED checkpoint =====================

_CFG = {"configurable": {"thread_id": "c"}}


class _QuickModel(ToolableFakeChatModel):
    """Streams many chunks without pausing, then finishes."""

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for i in range(40):
            yield ChatGenerationChunk(message=AIMessageChunk(content=f"w{i} "))
        _RecEngine.events.append(("model-done", None))


async def _pending_messages(checkpointer, config):
    tup = await checkpointer.aget_tuple(config)
    return [w for w in (tup.pending_writes or []) if w[1] == "messages"] if tup else []


async def _committed(checkpointer, config=_CFG):
    return (await checkpointer.aget_tuple(config)).checkpoint["channel_values"]["messages"]


async def test_a_node_that_finished_after_the_consumer_stopped_reading_is_still_closed(
    monkeypatch,
):
    """The model node finished and saved its answer as a PENDING write while
    the consumer no longer read; the stream is then closed. ``aget_state``
    would show that answer, but the next turn's input discards it: the
    committed state is what decides."""
    _patch_model(monkeypatch, _QuickModel(messages=iter([])))
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "1"}}
    gen = _stream(AgentRunner(checkpointer=checkpointer), summarize=False)
    while (await gen.__anext__()).get("t") != "answer":
        pass
    for _ in range(250):
        if ("model-done", None) in _RecEngine.events and await _pending_messages(
            checkpointer, config
        ):
            break
        await asyncio.sleep(0.02)
    assert await _pending_messages(checkpointer, config), "the answer is a pending write"

    await asyncio.wait_for(gen.aclose(), timeout=5)

    assert [m.type for m in await _committed(checkpointer, config)] == ["human", "ai"]
    _patch_model(
        monkeypatch, ToolableFakeChatModel(messages=iter([AIMessage(content="next answer")]))
    )
    _ = [e async for e in _stream(AgentRunner(checkpointer=checkpointer), question="again")]
    assert _alternates(await _state(checkpointer))


async def _seeded(checkpointer, messages):
    from langchain.agents import create_agent

    probe = create_agent(
        ToolableFakeChatModel(messages=iter([])), tools=[], checkpointer=checkpointer
    )
    await probe.aupdate_state(_CFG, {"messages": messages}, as_node="model")
    return probe


def _calls(*ids):
    return [{"name": "search_knowledge_base", "args": {}, "id": i} for i in ids]


@pytest.mark.parametrize("answered", [0, 1], ids=["no-result", "partial-results"])
async def test_unanswered_tool_calls_get_closing_results_then_the_answer(answered):
    from langchain_core.messages import HumanMessage, ToolMessage

    checkpointer = InMemorySaver()
    seed = [HumanMessage("q", id="h"), AIMessage("", tool_calls=_calls("c1", "c2"), id="a")]
    seed += [ToolMessage("result", tool_call_id="c1", name="search_knowledge_base", id="t1")][
        :answered
    ]
    agent = await _seeded(checkpointer, seed)

    await AgentRunner(checkpointer=checkpointer)._write_interrupted_turn(agent, _CFG, "")

    messages = await _committed(checkpointer)
    tail = messages[len(seed) :]
    unanswered = ["c1", "c2"][answered:]
    assert [m.type for m in tail] == ["tool"] * len(unanswered) + ["ai"]
    assert [m.tool_call_id for m in tail[:-1]] == unanswered
    assert all(m.content == runner_module.INTERRUPTED_TOOL_RESULT for m in tail[:-1])
    assert runner_module.INTERRUPTED_TOOL_RESULT.isascii()
    assert tail[-1].content == runner_module.INTERRUPTED_ANSWER_MESSAGE
    assert not any(a.type == "ai" and b.type == "ai" for a, b in zip(messages, messages[1:]))


async def test_a_tool_round_with_every_call_answered_gets_the_answer():
    from langchain_core.messages import HumanMessage, ToolMessage

    checkpointer = InMemorySaver()
    agent = await _seeded(
        checkpointer,
        [
            HumanMessage("q", id="h"),
            AIMessage("", tool_calls=_calls("c1"), id="a"),
            ToolMessage("result", tool_call_id="c1", name="search_knowledge_base", id="t1"),
        ],
    )

    await AgentRunner(checkpointer=checkpointer)._write_interrupted_turn(
        agent, _CFG, "partial ", cut=True
    )

    messages = await _committed(checkpointer)
    assert [m.type for m in messages] == ["human", "ai", "tool", "ai"]
    assert messages[-1].content == "partial"
    assert messages[-1].additional_kwargs == {runner_module.CUT_ANSWER_KWARG: True}


async def test_a_committed_answer_is_left_alone():
    from langchain_core.messages import HumanMessage

    checkpointer = InMemorySaver()
    agent = await _seeded(checkpointer, [HumanMessage("q", id="h"), AIMessage("a", id="a")])

    await AgentRunner(checkpointer=checkpointer)._write_interrupted_turn(agent, _CFG, "late")

    assert [m.content for m in await _committed(checkpointer)] == ["q", "a"]


class _PendingViewAgent:
    """The compiled graph, but ``aget_state`` shows an answer the committed
    checkpoint does not hold (a pending write) -- the view to ignore."""

    def __init__(self, agent):
        self._agent = agent

    async def aget_state(self, config):
        from types import SimpleNamespace

        messages = list(await _committed(self._agent.checkpointer, config))
        return SimpleNamespace(values={"messages": messages + [AIMessage("pending")]})

    async def aupdate_state(self, *args, **kwargs):
        return await self._agent.aupdate_state(*args, **kwargs)


async def test_the_closure_decides_on_the_committed_state_not_the_pending_view():
    from langchain_core.messages import HumanMessage

    checkpointer = InMemorySaver()
    agent = _PendingViewAgent(await _seeded(checkpointer, [HumanMessage("q", id="h")]))

    await AgentRunner(checkpointer=checkpointer)._write_interrupted_turn(agent, _CFG, "cut")

    assert [m.type for m in await _committed(checkpointer)] == ["human", "ai"]


async def test_the_alternation_repair_decides_on_the_committed_state_too():
    from langchain_core.messages import HumanMessage

    checkpointer = InMemorySaver()
    agent = _PendingViewAgent(await _seeded(checkpointer, [HumanMessage("q", id="h")]))

    await AgentRunner(checkpointer=checkpointer)._repair_alternation(agent, _CFG)

    messages = await _committed(checkpointer)
    assert [m.type for m in messages] == ["human", "ai"]
    assert messages[-1].content == runner_module.ERROR_MESSAGE


async def test_the_alternation_repair_closes_unanswered_tool_calls():
    from langchain_core.messages import HumanMessage

    checkpointer = InMemorySaver()
    agent = await _seeded(
        checkpointer, [HumanMessage("q", id="h"), AIMessage("", tool_calls=_calls("c1"), id="a")]
    )

    await AgentRunner(checkpointer=checkpointer)._repair_alternation(agent, _CFG)

    assert [m.type for m in await _committed(checkpointer)] == ["human", "ai", "tool", "ai"]


# ===================== the write is bounded and never loses a cancellation =====================


async def test_a_native_cancellation_during_the_write_is_re_raised(monkeypatch):
    """The exit in flight is a GeneratorExit (``aclose``); a cancellation
    absorbed while the shielded write ran must not be lost."""
    _patch_model(monkeypatch, _SlowModel(messages=iter([])))
    entered, release = asyncio.Event(), asyncio.Event()

    async def _slow_closure(self, agent, run_config, text, slipped=None, *, cut=False):
        entered.set()
        await release.wait()

    monkeypatch.setattr(AgentRunner, "_append_closure", _slow_closure)
    gen = _stream(AgentRunner(checkpointer=InMemorySaver()), summarize=False)
    while (await gen.__anext__()).get("t") != "answer":
        pass

    closing = asyncio.create_task(gen.aclose())
    await asyncio.wait_for(entered.wait(), timeout=5)
    closing.cancel()
    await asyncio.sleep(0.05)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(closing, timeout=5)
    assert ("guard-released", None) in _RecEngine.events


async def test_a_write_that_hangs_is_cut_with_one_warning_and_the_guard_released(
    monkeypatch, caplog
):
    _patch_model(monkeypatch, _SlowModel(messages=iter([])))
    monkeypatch.setattr(runner_module, "INTERRUPTED_WRITE_TIMEOUT_S", 0.05)

    async def _hung_closure(self, agent, run_config, text, slipped=None, *, cut=False):
        await asyncio.sleep(30)

    monkeypatch.setattr(AgentRunner, "_append_closure", _hung_closure)
    gen = _stream(AgentRunner(checkpointer=InMemorySaver()), summarize=False)
    while (await gen.__anext__()).get("t") != "answer":
        pass

    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(gen.aclose(), timeout=5)

    warnings = [r for r in caplog.records if "interrupted turn" in r.getMessage().lower()]
    assert len(warnings) == 1
    assert warnings[0].getMessage().isascii()
    assert ("guard-released", None) in _RecEngine.events


async def test_the_write_happens_before_the_guard_on_the_anyio_cancel_path(monkeypatch):
    _patch_model(monkeypatch, _SlowModel(messages=iter([])))
    real = AgentRunner._append_closure

    async def _spy(self, agent, run_config, text, slipped=None, *, cut=False):
        await real(self, agent, run_config, text, slipped, cut=cut)
        _RecEngine.events.append(("interrupted-written", None))

    monkeypatch.setattr(AgentRunner, "_append_closure", _spy)
    got_first = asyncio.Event()
    task, holder = await _cancel_after(AgentRunner(checkpointer=InMemorySaver()), got_first)
    await asyncio.wait_for(got_first.wait(), timeout=5)
    holder["scope"].cancel()
    await asyncio.wait_for(task, timeout=5)

    assert _index(("interrupted-written", None)) < _index(("guard-released", None))


# ===================== against the app's checkpointer =====================


async def test_the_closure_against_the_postgres_checkpointer(monkeypatch, pg_test_cluster):
    from src.agents.checkpoint import open_checkpointer

    _patch_model(monkeypatch, _SlowModel(messages=iter([]), first="Postgres partial "))
    config = {"configurable": {"thread_id": "pg-interrupt"}}
    async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
        gen = _stream(AgentRunner(checkpointer=saver), thread_id="pg-interrupt", summarize=False)
        while (await gen.__anext__()).get("t") != "answer":
            pass
        await asyncio.wait_for(gen.aclose(), timeout=10)
        messages = await _committed(saver, config)

    assert [m.type for m in messages] == ["human", "ai"]
    assert messages[-1].content == "Postgres partial"
    # The mark survives the app's serializer.
    assert messages[-1].additional_kwargs.get(runner_module.CUT_ANSWER_KWARG) is True


# ===================== what the model reads of a stopped question =====================


def _stopped_thread():
    from langchain_core.messages import HumanMessage, ToolMessage

    stopped = runner_module.INTERRUPTED_ANSWER_MESSAGE
    return [
        HumanMessage("q1", id="h1"),
        AIMessage("a1", id="a1"),
        HumanMessage("q2", id="h2"),
        AIMessage("", id="c2", tool_calls=[{"name": "calculator", "args": {}, "id": "t2"}]),
        ToolMessage("42", tool_call_id="t2", id="r2"),
        HumanMessage("slipped in", id="s2"),
        AIMessage(stopped, id="a2"),
        HumanMessage("q3", id="h3"),
    ]


def test_only_the_questions_a_stopped_turn_closes_are_noted():
    from src.agents.middleware import note_stopped_questions, stopped_question_ids

    messages = _stopped_thread()
    note = runner_module.STOPPED_QUESTION_NOTE

    assert stopped_question_ids(messages) == {"h2", "s2"}
    noted = note_stopped_questions(messages)
    assert [m.content for m in noted if m.type == "human"] == [
        "q1",
        f"q2\n\n{note}",
        f"slipped in\n\n{note}",
        "q3",
    ]
    assert [m.id for m in noted] == [m.id for m in messages]


def test_an_answer_with_words_or_a_removed_line_notes_nothing():
    from src.agents.middleware import note_stopped_questions

    answered = [m if m.id != "a2" else AIMessage("cut sho", id="a2") for m in _stopped_thread()]
    cut = runner_module._interrupted_answer("cut sho", cut=True)
    stopped_mid_answer = [m if m.id != "a2" else cut for m in _stopped_thread()]
    regenerated = [m for m in _stopped_thread() if m.id != "a2"]

    assert note_stopped_questions(answered) is answered
    assert note_stopped_questions(stopped_mid_answer) is stopped_mid_answer
    assert note_stopped_questions(regenerated) is regenerated


def test_a_previous_summary_before_a_kept_line_is_not_noted():
    from langchain_core.messages import HumanMessage

    from src.agents.middleware import stopped_question_ids
    from src.agents.token_accounting import SUMMARY_SOURCE_MARKER

    summary = HumanMessage(
        "Here is a summary", id="sum", additional_kwargs={"lc_source": SUMMARY_SOURCE_MARKER}
    )
    stopped = AIMessage(runner_module.INTERRUPTED_ANSWER_MESSAGE, id="a2")

    assert stopped_question_ids([summary, stopped]) == frozenset()


def test_a_question_with_images_gets_the_note_as_a_text_part():
    from langchain_core.messages import HumanMessage

    from src.agents.middleware import note_stopped_questions

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    question = HumanMessage([{"type": "text", "text": "what is it?"}, image], id="h1")
    stopped = AIMessage(runner_module.INTERRUPTED_ANSWER_MESSAGE, id="a1")

    (noted, _) = note_stopped_questions([question, stopped])

    assert noted.content == [
        {"type": "text", "text": "what is it?"},
        image,
        {"type": "text", "text": runner_module.STOPPED_QUESTION_NOTE},
    ]


def test_the_note_never_decides_the_summary_language():
    """English whatever the user writes: a French question of a few words
    with it reads as English."""
    from langchain_core.messages import HumanMessage

    from src.agents.middleware import note_stopped_questions

    stopped = runner_module.INTERRUPTED_ANSWER_MESSAGE
    pool = note_stopped_questions(
        [
            HumanMessage("Quelle est la capitale du Japon ?", id="h1"),
            AIMessage(stopped, id="a1"),
            HumanMessage("Parle-moi des glaciers du monde entier.", id="h2"),
            AIMessage(stopped, id="a2"),
        ]
    )

    assert "Write the whole summary in French" in runner_module.build_summary_prompt(pool)


# ===================== what the model reads of an answer stopped mid-way =====================


def _cut_thread():
    from langchain_core.messages import HumanMessage

    from src.agents.token_accounting import SUMMARY_SOURCE_MARKER

    return [
        HumanMessage(
            "Here is a summary", id="sum", additional_kwargs={"lc_source": SUMMARY_SOURCE_MARKER}
        ),
        HumanMessage("q1", id="h1"),
        runner_module._interrupted_answer("Rivers begin", cut=True).model_copy(update={"id": "a1"}),
        HumanMessage("q2", id="h2"),
        AIMessage("a2", id="a2"),
        HumanMessage("q3", id="h3"),
    ]


def test_the_message_after_a_cut_answer_carries_the_note_first():
    from src.agents.middleware import cut_answer_followers, note_cut_answers

    messages = _cut_thread()
    note = runner_module.CUT_ANSWER_USER_NOTE

    assert cut_answer_followers(messages) == {"h2"}
    noted = note_cut_answers(messages)
    assert [m.content for m in noted] == [
        "Here is a summary",
        "q1",
        "Rivers begin",
        f"{note}\n\nq2",
        "a2",
        "q3",
    ]
    assert [m.id for m in noted] == [m.id for m in messages]
    # Nothing cut: the list itself.
    plain = [m for m in messages if m.id != "a1"]
    assert note_cut_answers(plain) is plain


def test_the_cut_notes_never_say_who_cut_the_answer():
    """A Stop, a closed window, a quit and the client timeout all cut an
    answer: the notes say it was cut, never that the user stopped it."""
    for note in (runner_module.CUT_ANSWER_USER_NOTE, runner_module.CUT_ANSWER_NOTE):
        assert "user" not in note.lower()
        assert "cut off" in note


def test_a_message_already_noted_is_not_noted_twice():
    from langchain_core.messages import HumanMessage

    from src.agents.middleware import note_cut_answers

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    cut = runner_module._interrupted_answer("Rivers begin", cut=True)
    once = note_cut_answers(
        [
            cut,
            HumanMessage([image, {"type": "text", "text": "what is it?"}], id="h2"),
            AIMessage("a lake", id="a2"),
            cut.model_copy(update={"id": "a3"}),
            HumanMessage("and this?", id="h4"),
        ]
    )

    twice = note_cut_answers(once)

    assert [m.content for m in twice] == [m.content for m in once]


def test_the_next_question_with_images_gets_the_note_in_its_first_text():
    from langchain_core.messages import HumanMessage

    from src.agents.middleware import note_cut_answers

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    cut = runner_module._interrupted_answer("Rivers begin", cut=True)
    question = HumanMessage([image, {"type": "text", "text": "what is it?"}], id="h2")

    (_, noted) = note_cut_answers([cut, question])

    assert noted.content == [
        image,
        {"type": "text", "text": f"{runner_module.CUT_ANSWER_USER_NOTE}\n\nwhat is it?"},
    ]


def test_the_transcript_reads_the_cut_answer_as_cut_after_its_line():
    from src.agents.middleware import note_cut_answers_in_transcript

    messages = _cut_thread()

    noted = note_cut_answers_in_transcript(messages)

    assert noted[2].content == f"Rivers begin\n\n{runner_module.CUT_ANSWER_NOTE}"
    assert [m.content for m in noted if m.id != "a1"] == [
        m.content for m in messages if m.id != "a1"
    ]
    assert runner_module.CUT_ANSWER_NOTE.isascii()


def test_the_cut_note_never_decides_the_summary_language():
    from langchain_core.messages import HumanMessage

    from src.agents.middleware import note_cut_answers

    pool = note_cut_answers(
        [
            HumanMessage("Parle-moi des glaciers du monde entier.", id="h1"),
            runner_module._interrupted_answer("Les glaciers", cut=True),
            HumanMessage("Et les rivières ?", id="h2"),
        ]
    )

    assert "Write the whole summary in French" in runner_module.build_summary_prompt(pool)
