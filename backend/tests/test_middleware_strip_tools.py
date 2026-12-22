"""Past turns' search results as their light copy (#84 KB, #310 web).

The checkpointer persists every ToolMessage; a past turn's Knowledge Base or
web result is sent without the instruction lines it carried for the turn that
searched, its content and sources kept, while the CURRENT turn's results stay
whole. Content is rewritten, never dropped, so the chat template's
``AIMessage(tool_calls) -> ToolMessage`` pairing invariant holds. The format
of each light copy is in ``test_tool_result_memory.py``.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import pytest

from src.agents.middleware import _StripStaleToolResults
from src.agents.tools import format_kb_tool_result
from src.utils.kb_utils import KbExcerpt

pytestmark = pytest.mark.unit

KB_RESULT = format_kb_tool_result(
    [KbExcerpt(source_file="d1.pdf", text="The notice is 90 days.")], "What is the notice?"
)


class _FakeRequest:
    def __init__(self, messages):
        self.messages = messages

    def override(self, messages):
        return _FakeRequest(messages)


def _turn(question, tool_name, tool_text, answer, call_id):
    return [
        HumanMessage(content=question),
        AIMessage(
            content="",
            tool_calls=[{"name": tool_name, "args": {"query": "q"}, "id": call_id}],
        ),
        ToolMessage(content=tool_text, name=tool_name, tool_call_id=call_id),
        AIMessage(content=answer),
    ]


class TestStripStaleToolResults:
    def test_a_past_result_with_nothing_to_cut_is_left_as_it_is(self):
        messages = [
            *_turn("q1", "web_search", "No results found for this query.", "a1", "c1"),
            HumanMessage(content="q2"),
        ]
        req = _FakeRequest(messages)
        assert _StripStaleToolResults()._strip(req) is req

    def test_without_a_user_message_no_result_is_past(self):
        """Nothing before a user message is a past turn: a search result with no
        user message before it is sent whole and counted as current."""
        call_id = "functions.search_knowledge_base:0"
        messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "search_knowledge_base", "args": {}, "id": call_id}],
                id="a1",
            ),
            ToolMessage(
                content=KB_RESULT, name="search_knowledge_base", tool_call_id=call_id, id="t1"
            ),
        ]
        req = _FakeRequest(messages)
        from src.agents.middleware import past_tool_result_ids

        assert _StripStaleToolResults()._strip(req) is req
        assert past_tool_result_ids(messages) == frozenset()


# ===================== the pure function shared with the counters =====================


def _kb_history(call_id="functions.search_knowledge_base:0"):
    """Two KB turns whose parser reuses the SAME call id every turn (mlx_vlm's
    kimi_k2 parser emits ``functions.<name>:0``), then the current question."""
    past = [
        HumanMessage(content="q1", id="h1"),
        AIMessage(
            content="",
            tool_calls=[{"name": "search_knowledge_base", "args": {}, "id": call_id}],
            id="a1",
        ),
        ToolMessage(
            content="PAST " + KB_RESULT,
            name="search_knowledge_base",
            tool_call_id=call_id,
            id="t1",
        ),
        AIMessage(content="answer one", id="a2"),
    ]
    current = [
        HumanMessage(content="q2", id="h2"),
        AIMessage(
            content="",
            tool_calls=[{"name": "search_knowledge_base", "args": {}, "id": call_id}],
            id="a3",
        ),
        ToolMessage(
            content="CURRENT " + KB_RESULT,
            name="search_knowledge_base",
            tool_call_id=call_id,
            id="t2",
        ),
    ]
    return past + current


def test_the_pure_function_is_what_the_middleware_applies():
    from src.agents.middleware import strip_stale_tool_results

    messages = _kb_history()
    via_middleware = _StripStaleToolResults()._strip(_FakeRequest(messages)).messages
    assert [m.content for m in strip_stale_tool_results(messages)] == [
        m.content for m in via_middleware
    ]
    assert via_middleware[2].content.startswith("PAST")
    assert "Answer in English." not in via_middleware[2].content
    assert via_middleware[6].content == "CURRENT " + KB_RESULT


def test_all_past_lightens_every_result_including_the_last_turns():
    from src.agents.middleware import strip_stale_tool_results

    out = strip_stale_tool_results(_kb_history(), all_past=True)
    assert "Answer in English." not in out[2].content
    assert out[6].content.startswith("CURRENT")
    assert "Answer in English." not in out[6].content


def test_past_results_are_designated_by_message_id_not_call_id():
    """A parser with deterministic call ids reuses them every turn: the past
    set holds ToolMessage ids, so the current result is never lightened."""
    from src.agents.middleware import past_tool_result_ids

    assert past_tool_result_ids(_kb_history()) == frozenset({"t1"})
