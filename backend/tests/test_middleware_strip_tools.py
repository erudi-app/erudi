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
from src.agents.tools import format_kb_tool_result, format_web_tool_result
from src.utils.kb_utils import KbExcerpt

pytestmark = pytest.mark.unit

KB_RESULT = format_kb_tool_result(
    [KbExcerpt(source_file="d1.pdf", text="The notice is 90 days.")], "What is the notice?"
)
WEB_RESULT = format_web_tool_result(
    [{"title": "Notice", "href": "https://example.org/n", "body": "Ninety days."}],
    "What is the notice?",
    1000,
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
    def test_past_kb_results_keep_their_excerpts_without_the_instruction_lines(self):
        messages = [
            *_turn("q1", "search_knowledge_base", KB_RESULT, "a1", "c1"),
            HumanMessage(content="q2"),
        ]
        out = _StripStaleToolResults()._strip(_FakeRequest(messages))
        past = out.messages[2]
        assert past.type == "tool"
        assert "[Document: d1.pdf]\nThe notice is 90 days." in past.content
        assert "Answer in English." not in past.content
        assert len(past.content) < len(KB_RESULT)

    def test_past_web_results_keep_their_snippets_without_the_instruction_lines(self):
        messages = [
            *_turn("q1", "web_search", WEB_RESULT, "a1", "c1"),
            HumanMessage(content="q2"),
        ]
        out = _StripStaleToolResults()._strip(_FakeRequest(messages))
        past = out.messages[2]
        assert "[Notice - https://example.org/n]\nNinety days." in past.content
        assert "cite the source URLs" not in past.content
        assert "Answer in English." not in past.content

    def test_current_turn_results_stay_whole(self):
        messages = [
            *_turn("q1", "web_search", WEB_RESULT, "a1", "c1"),
            *_turn("q2", "web_search", WEB_RESULT, "a2", "c2"),
        ]
        out = _StripStaleToolResults()._strip(_FakeRequest(messages))
        assert out.messages[6].content == WEB_RESULT
        assert out.messages[2].content != WEB_RESULT

    def test_unknown_tools_untouched(self):
        messages = [
            *_turn("q1", "calculator", "4074", "a1", "c1"),
            HumanMessage(content="q2"),
        ]
        req = _FakeRequest(messages)
        out = _StripStaleToolResults()._strip(req)
        assert out is req
        assert out.messages[2].content == "4074"

    def test_a_past_result_with_nothing_to_cut_is_left_as_it_is(self):
        messages = [
            *_turn("q1", "web_search", "No results found for this query.", "a1", "c1"),
            HumanMessage(content="q2"),
        ]
        req = _FakeRequest(messages)
        assert _StripStaleToolResults()._strip(req) is req

    def test_pairing_invariant_no_message_dropped(self):
        messages = [
            *_turn("q1", "web_search", WEB_RESULT, "a1", "c1"),
            HumanMessage(content="q2"),
        ]
        out = _StripStaleToolResults()._strip(_FakeRequest(messages))
        assert len(out.messages) == len(messages)
        assert [m.type for m in out.messages] == [m.type for m in messages]
        # The AIMessage carrying the tool_calls is untouched.
        assert out.messages[1].tool_calls[0]["id"] == "c1"

    def test_no_human_messages_is_a_noop(self):
        req = _FakeRequest([AIMessage(content="hello")])
        out = _StripStaleToolResults()._strip(req)
        assert out is req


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


def test_the_pure_function_never_mutates_its_input():
    from src.agents.middleware import strip_stale_tool_results

    messages = _kb_history()
    strip_stale_tool_results(messages, all_past=True)
    assert messages[2].content == "PAST " + KB_RESULT
    assert messages[6].content == "CURRENT " + KB_RESULT


def test_past_results_are_designated_by_message_id_not_call_id():
    """A parser with deterministic call ids reuses them every turn: the past
    set holds ToolMessage ids, so the current result is never lightened."""
    from src.agents.middleware import past_tool_result_ids

    assert past_tool_result_ids(_kb_history()) == frozenset({"t1"})


def test_no_user_message_means_no_past_results():
    from src.agents.middleware import past_tool_result_ids

    assert past_tool_result_ids([AIMessage(content="a")]) == frozenset()
