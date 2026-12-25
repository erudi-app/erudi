"""The projection of the next request, one pure function (#608).

The amber memory warning and the ``/context`` panel count the same thing:
what the NEXT request of a conversation carries, in real tokens -- the
system prompt and tool schemas (O), the previous summary and the messages,
with past knowledge-base and web results sent as their light copies. The
projection is ``project_next_request``; ``AgentRunner._project_next_request``
only reads the thread state and calls it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.runner import (
    AgentRunner,
    frozen_weights,
    project_next_request,
    real_token_count,
)
from src.agents.token_accounting import request_overhead
from src.agents.prompts import KB_REMINDERS
from tests.test_compaction_keep import _alternating, _previous_summary_message, _text

pytestmark = pytest.mark.unit

_OVERHEAD = request_overhead("You are a helpful assistant. " * 20)
# The instruction lines a Knowledge Base result ends with on its own turn.
_KB_REMINDER = sorted(KB_REMINDERS)[0]
_LANGUAGE = "Answer in English."


def _agent_with_state(messages):
    async def aget_state(config):
        return SimpleNamespace(values={"messages": messages})

    return SimpleNamespace(aget_state=aget_state)


def _states():
    kb_round = [
        HumanMessage("what does the doc say?"),
        AIMessage(
            content="",
            tool_calls=[{"name": "search_knowledge_base", "args": {}, "id": "k1"}],
        ),
        ToolMessage(_text(2000), tool_call_id="k1", name="search_knowledge_base"),
        AIMessage("It says so."),
    ]
    return {
        "one-exchange": [HumanMessage("hi"), AIMessage("hello")],
        "long": _alternating(30, 300),
        "summary": [_previous_summary_message(), AIMessage(_text(300))]
        + [HumanMessage("q"), AIMessage(_text(400))],
        "kb-round": kb_round,
        "summary-long": [_previous_summary_message()] + _alternating(30, 400)[1:],
    }


# ``(projected_tokens, conversation_tokens)`` as the warning's projection
# computed them BEFORE it was extracted into ``project_next_request``
# (runner.py at d4c3e61), on these states, with this overhead, at 80 %.
# Literal on purpose: the extraction must not move a single token. The
# kb-round rows count the past result as its light copy, which is the whole
# 2000-token result here (it carries no instruction lines): a past search
# stays in the request, and at 4096 the projection compacts it away.
_GOLDEN = {
    ("one-exchange", 10_000): (200, 200),
    ("one-exchange", 4096): (200, 200),
    ("long", 10_000): (4509, 11180),
    ("long", 4096): (1798, 11180),
    ("summary", 10_000): (1080, 1080),
    ("summary", 4096): (1080, 1080),
    ("kb-round", 10_000): (2651, 2651),
    ("kb-round", 4096): (707, 2651),
    ("summary-long", 10_000): (4616, 14328),
    ("summary-long", 4096): (1185, 14328),
}


@pytest.mark.parametrize("name, window", list(_GOLDEN))
async def test_the_projection_keeps_the_pre_extraction_numbers(name, window):
    state = _states()[name]
    via_method = await AgentRunner()._project_next_request(
        _agent_with_state(state), {}, window, overhead=_OVERHEAD, compaction_threshold=80
    )
    pure = project_next_request(state, window, overhead=_OVERHEAD, compaction_threshold=80)
    assert via_method == _GOLDEN[(name, window)]
    assert (pure.projected_tokens, pure.conversation_tokens) == _GOLDEN[(name, window)]


async def test_the_method_still_says_nothing_on_an_empty_thread():
    assert (
        await AgentRunner()._project_next_request(
            _agent_with_state([]), {}, 10_000, compaction_threshold=80
        )
        is None
    )


def test_the_summary_is_never_inside_the_messages():
    state = _states()["summary"]
    pure = project_next_request(state, 10_000, overhead=_OVERHEAD, compaction_threshold=80)
    projected = list(state) + [HumanMessage("", id="erudi-next-request")]
    weights, _ = frozen_weights(projected)
    assert pure.summary_tokens == real_token_count([state[0]], weights)
    assert pure.summary_tokens > 0
    assert pure.message_tokens == real_token_count(projected[1:], weights)


def test_without_a_summary_the_summary_counts_zero():
    pure = project_next_request(_states()["long"], 10_000, compaction_threshold=80)
    assert pure.summary_tokens == 0


def test_a_past_tool_result_counts_as_its_light_copy():
    state = _states()["kb-round"]
    full = state[2].content
    state[2] = state[2].model_copy(update={"content": f"{full}\n\n{_KB_REMINDER}\n\n{_LANGUAGE}"})
    pure = project_next_request(state, 10_000, compaction_threshold=80)
    as_sent = [*state[:2], state[2].model_copy(update={"content": full}), state[3]]
    as_sent.append(HumanMessage("", id="erudi-next-request"))
    weights, _ = frozen_weights(as_sent)
    assert pure.message_tokens == real_token_count(as_sent, weights)
    # The 2000-token result is counted, its instruction lines are not.
    assert pure.message_tokens > 2000


def test_an_unknown_window_projects_the_whole_request():
    pure = project_next_request(_states()["long"], None, compaction_threshold=80)
    assert pure.projected_tokens == pure.conversation_tokens


def test_the_next_request_after_a_cut_answer_counts_the_note_it_carries():
    """The /context gauge counts the note the next message carries after an
    answer stopped mid-way (``CUT_ANSWER_USER_NOTE``)."""
    from src.agents import runner as runner_module

    question = HumanMessage("Tell me about rivers.", id="h1")
    words = "Rivers begin in the mountains, where"
    cut = runner_module._interrupted_answer(words, cut=True).model_copy(update={"id": "a1"})
    whole = AIMessage(words, id="a1")

    with_note = project_next_request([question, cut], 10_000, compaction_threshold=80)
    without = project_next_request([question, whole], 10_000, compaction_threshold=80)

    assert with_note.message_tokens > without.message_tokens
