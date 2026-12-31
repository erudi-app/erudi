"""A tool's result is bounded by what the window has left (#541).

The case seen with a real model: "copy the attached report back", three ``doc``
calls, and the turn ended on "this message alone is too large" for a message of
one sentence.
"""

import json

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.reasoning_effort import NO_REASONING_PLAN
from src.agents.result_room import (
    history_kept,
    KEPT_TAIL_CHARS,
    PART_TOKENS,
    answer_reserve,
    attachments_room,
    cut_to_room,
    within_room,
)
from src.agents.runner import AgentRunner, FittedTurn
from src.agents.token_accounting import counter_text_tokens
from src.agents.tools import _INSTRUCTION_TAILS
from src.shell.cow import Effects
from src.shell.documents import PART_CHARS
from src.shell.effects import IN_THE_TRASH, changed_line
from tests import test_compaction_keep as keep
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_refusals import _budget_request_tokens, _pause_of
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


async def _run(monkeypatch, *steps, window, seed=(), saver=None, question="copy it all", fit=None):
    _WindowEngine.window = window
    main = _Model(messages=iter([*steps, AIMessage(content="Here.")]))
    summary = _ScriptedSummaryModel(messages=iter([]))
    monkeypatch.setattr(
        keep.runner_module,
        "build_chat_model",
        lambda llm, **kw: summary if kw.get("effort_plan") is NO_REASONING_PLAN else main,
    )
    saver = saver or InMemorySaver()
    if seed:
        await _seed(saver, "room", list(seed))
    events = [
        e
        async for e in AgentRunner(checkpointer=saver).astream_text(
            llm=_Llm(),
            user_message=question,
            system_prompt="s",
            params=_PARAMS,
            thread_id="room",
            tools=[read],
            compaction_threshold=80,
            fit=fit,
        )
    ]
    return events, await _state(saver, "room")


async def _results(monkeypatch, *steps, **kwargs):
    events, thread = await _run(monkeypatch, *steps, **kwargs)
    assert "".join(e["text"] for e in events if e["t"] == "answer") == "Here."
    return [m.content for m in thread if m.type == "tool"]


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


def _history_kept(monkeypatch):
    """Six thousand tokens of history that no summary can replace."""
    monkeypatch.setattr(keep, "SUMMARY", "Bonjour.")  # rejected: far too short
    return _alternating(20, 300)


@pytest.mark.parametrize("paused_before", [False, True])
async def test_a_history_no_summary_could_replace_leaves_no_room(monkeypatch, paused_before):
    """The compaction failed, in this turn or in the one before: what it would
    have freed is not there, and the results are cut to what is."""
    saver = InMemorySaver()
    seed = _history_kept(monkeypatch)
    if paused_before:
        long = "word " * 1_300
        await _results(monkeypatch, window=9_886, seed=seed, saver=saver, question=long)
        assert _pause_of(saver, "room") is not None
        seed = ()
    results = await _results(
        monkeypatch, *(_read(c) for c in "abc"), window=9_886, seed=seed, saver=saver
    )
    assert len(results) == 3
    assert all("characters left out here" in r for r in results[1:])


async def test_a_refusal_after_a_step_keeps_what_the_steps_did(monkeypatch):
    """No summary, and even a cut result does not fit: the turn that began by
    reading ends on a line of its own, no red failure that loses its trace."""
    monkeypatch.setattr(keep, "SUMMARY", "Bonjour.")
    seeds = [_alternating(30, size) for size in range(280, 330)]
    seed = [s for s in seeds if _budget_request_tokens(s) < 9_886 - 512 - 60][-1]
    events, thread = await _run(monkeypatch, _read("a"), window=9_886, seed=seed)

    (line,) = [e for e in events if "curated_error" in e]
    assert line["curated_error"]["kind"] == "summary_failed_after_steps"
    assert "curated" not in line and "kept" in line["text"]
    assert any(e["t"] == "tool_result" for e in events)
    assert thread[-1].text == line["text"]


def test_several_texts_share_the_room():
    parts = [{"type": "text", "text": "word " * 1_000} for _ in range(5)]
    image = {"type": "image_url", "image_url": {"url": "data:"}}
    cut = within_room([*parts, image], 5_000, 0.0)
    assert cut[-1] is image
    assert sum(len(p["text"]) for p in cut[:-1]) * 1.2 / 4 <= 5_000


def test_what_a_command_changed_is_read_whole_after_a_cut():
    """The longest list of changes, the note on the Trash and the exit code."""
    created = [f"{i:02d}-" + "n" * 95 for i in range(12)]
    line = changed_line(Effects(created=created), {}, {})
    assert len(line) > 1_000
    text = "\n".join(["word " * 3_000, line, IN_THE_TRASH, "[exit code 0]"])
    assert line in cut_to_room(text, 0, 1.2)


def test_a_cut_text_keeps_its_end_whatever_the_room():
    cut = cut_to_room(PART, -500, 1.2)
    assert cut.endswith(PART[-KEPT_TAIL_CHARS:]) and len(cut) < KEPT_TAIL_CHARS + 300
    assert cut_to_room("short", -500, 1.2) == "short"
    # A search's instruction lines, cut off a later turn, are never split.
    assert max(map(len, _INSTRUCTION_TAILS)) <= KEPT_TAIL_CHARS


@pytest.mark.parametrize("window, reserve", [(4096, 1024), (9886, 1235), (32768, 4096)])
def test_what_is_kept_for_the_answer(window, reserve):
    assert answer_reserve(window) == reserve


@pytest.mark.parametrize(
    "window, used, reads_on, room",
    [
        (11_080, 1_000, False, 8_695),
        (11_080, 1_000, True, 6_495),
        (6_730, 1_000, True, 2_506),
        # Half of what is left when a part would take more.
        (4_096, 1_000, True, 1_036),
        (4_096, 4_000, True, 0),
    ],
)
def test_the_files_of_a_question_leave_the_answer_and_one_part_their_room(
    window, used, reads_on, room
):
    assert attachments_room(window, used, reads_on=reads_on) == room


def test_the_history_that_stays_counts_files_and_results_up_to_a_summary():
    before = [HumanMessage("a file " * 3_000), AIMessage("Short answer.")]
    answer = counter_text_tokens("Short answer.")
    assert history_kept(before, 512) == 512 + answer
    worked = [HumanMessage("Read it"), ToolMessage(PART, tool_call_id="1"), AIMessage("Done.")]
    assert history_kept(worked, 512) == 512 + counter_text_tokens("Done.")
    assert history_kept([HumanMessage("Hi"), AIMessage("Hello")], 512) < 10
    assert history_kept([], 512) == 0


def test_the_part_it_leaves_room_for_is_the_one_doc_prints():
    assert PART_TOKENS >= counter_text_tokens("a" * PART_CHARS) - 50


async def test_what_a_turn_sends_is_fitted_once_the_window_is_known(monkeypatch):
    asked = []

    async def fit(window, pricer, thread):
        asked.append(window)
        assert await thread() == []
        notice = {"t": "answer", "text": "Shortened.", "notice": {"kind": "k", "params": {}}}
        return FittedTurn("fitted prompt", [], "fitted question", (notice,))

    events, thread = await _run(monkeypatch, window=6_730, fit=fit)
    assert asked == [6_730]
    assert events[0]["text"] == "Shortened." and events[-1]["text"] == "Here."
    assert thread[0].content == "fitted question"
    # An engine that reports no window: the turn goes as it was made.
    _events, thread = await _run(monkeypatch, window=None, fit=fit)
    assert asked == [6_730] and thread[0].content == "copy it all"
