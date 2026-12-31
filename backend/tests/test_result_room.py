"""A tool's result is bounded by what the window has left (#541).

The case seen with a real model: "copy the attached report back", three ``doc``
calls, and the turn ended on "this message alone is too large" for a message of
one sentence.
"""

import json

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.reasoning_effort import NO_REASONING_PLAN
from src.agents.result_room import KEPT_TAIL_CHARS, answer_reserve, cut_to_room
from src.agents.runner import AgentRunner
from src.agents.tools import _INSTRUCTION_TAILS
from tests import test_compaction_keep as keep
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_keep import (
    _PARAMS,
    _alternating,
    _Llm,
    _ScriptedSummaryModel,
    _seed,
    _state,
    _WindowEngine,
)

pytestmark = pytest.mark.unit

_engine = keep._engine  # autouse fixture
END = "\n[pages 1-4 of 10. Go on with: doc r.pdf 5-]\n[exit code 0]"
PART = "word " * 1500 + END  # about 1,900 tokens, 2,300 as the counter counts


@tool
def read(part: str) -> str:
    """Read a part."""
    return PART


def _read(*ids, used=None):
    usage = {"input_tokens": used, "output_tokens": 0, "total_tokens": used} if used else None
    return AIMessage(
        content="",
        tool_calls=[{"name": "read", "args": {"part": i}, "id": i} for i in ids],
        usage_metadata=usage,
    )


class _Model(ToolableFakeChatModel):
    """The scripted model, its calls carrying the usage the engine reports."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        (step,) = [g.message for g in self._generate(messages, stop=stop).generations]
        if not step.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(step.content, chunk_position="last"))
            return
        calls = [
            tool_call_chunk(name=c["name"], args=json.dumps(c["args"]), id=c["id"], index=i)
            for i, c in enumerate(step.tool_calls)
        ]
        yield ChatGenerationChunk(
            message=AIMessageChunk("", tool_call_chunks=calls, usage_metadata=step.usage_metadata)
        )


async def _results(monkeypatch, *steps, window, seed=()):
    _WindowEngine.window = window
    main = _Model(messages=iter([*steps, AIMessage(content="Here.")]))
    summary = _ScriptedSummaryModel(messages=iter([]))
    monkeypatch.setattr(
        keep.runner_module,
        "build_chat_model",
        lambda llm, **kw: summary if kw.get("effort_plan") is NO_REASONING_PLAN else main,
    )
    saver = InMemorySaver()
    if seed:
        await _seed(saver, "room", list(seed))
    events = [
        e
        async for e in AgentRunner(checkpointer=saver).astream_text(
            llm=_Llm(),
            user_message="copy it all",
            system_prompt="s",
            params=_PARAMS,
            thread_id="room",
            tools=[read],
            compaction_threshold=80,
        )
    ]
    assert "".join(e["text"] for e in events if e["t"] == "answer") == "Here."
    return [m.content for m in await _state(saver, "room") if m.type == "tool"]


async def test_a_turn_that_reads_on_keeps_room_for_its_answer(monkeypatch):
    results = await _results(monkeypatch, *(_read(c) for c in "abcd"), window=9_886)
    assert results[:3] == [PART] * 3
    assert len(results[3]) < len(PART)
    assert "characters left out here" in results[3] and results[3].endswith(END)


async def test_the_engines_own_count_is_what_was_used(monkeypatch):
    (result,) = await _results(monkeypatch, _read("a", used=8_000), window=9_886)
    # 9886 - 1235 - 8000: about 650 tokens left, at 1.2 the four characters.
    assert 1_500 < len(result) < 2_300


async def test_the_calls_of_one_step_share_the_room(monkeypatch):
    one, two = await _results(monkeypatch, _read("a", "b", used=6_000), window=9_886)
    assert len(one) == len(two) < len(PART)


async def test_a_history_that_can_be_summarized_leaves_its_room(monkeypatch):
    """Six thousand tokens of an older exchange are no reason to cut."""
    seed = _alternating(20, 300)
    (result,) = await _results(monkeypatch, _read("a"), window=9_886, seed=seed)
    assert result == PART


async def test_without_a_known_window_nothing_is_cut(monkeypatch):
    assert await _results(monkeypatch, *(_read(c) for c in "abcd"), window=None) == [PART] * 4


def test_a_cut_text_keeps_its_end_whatever_the_room():
    cut = cut_to_room(PART, -500, 1.2)
    assert cut.endswith(PART[-KEPT_TAIL_CHARS:]) and len(cut) < 1_100
    assert cut_to_room("short", -500, 1.2) == "short"
    # A search's instruction lines, cut off a later turn, are never split.
    assert max(map(len, _INSTRUCTION_TAILS)) <= KEPT_TAIL_CHARS


@pytest.mark.parametrize("window, reserve", [(4096, 1024), (9886, 1235), (32768, 4096)])
def test_what_is_kept_for_the_answer(window, reserve):
    assert answer_reserve(window) == reserve
