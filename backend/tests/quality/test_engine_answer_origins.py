"""Model-written text versus the answer events the app writes itself.

Three kinds of `answer` event carry words the model did not write:
- a curated line (`curated_error` on the event: `src/agents/curated_turns.py`,
  `curated_answer`; the empty-answer kinds reach the stream as `answer`);
- a notice (`notice` on the event: `src/agents/answer_notices.py`);
- the #90 fallback: when the model ends a turn without text after a tool ran,
  the runner streams the last tool result as the answer (`runner.py`), or for
  a guarded KB-then-web result its content without the frame
  (`tools.kb_then_web_answer`).

The checks that judge the model's answer (R1, R3-R7, O2) read only the model's
text. These tests build the events with the app's own functions, so they follow
any change of shape. The engine itself imports none of them.
"""

import pytest

from src.agents.answer_notices import images_ignored_answer
from src.agents.curated_turns import curated_answer
from src.agents.answer_notices import notice_trace_event
from src.agents.curated_turns import curated_trace_event
from src.agents.tools import format_kb_tool_result, kb_then_web_answer, kb_then_web_result
from src.domains.conversations.services import _error_detail_event, build_stream_error_event
from src.utils.kb_utils import KbExcerpt
from tests.quality._turns import events, make_turn
from tests.quality.engine import (
    ERROR_EVENTS,
    FAIL,
    NOT_MEASURED,
    PASS,
    STREAM_EVENTS,
    CheckContext,
    ModelInfo,
    run_check,
)

QUESTION = "Quel est le préavis de résiliation du contrat Nimbus ?"
EXCERPTS = [KbExcerpt("nimbus.pdf", "Le préavis de résiliation du contrat Nimbus est de 90 jours.")]
WEB = [{"title": "Nimbus", "href": "https://example.com/nimbus", "body": "Notice is 90 days."}]
CTX = CheckContext(
    model=ModelInfo(id="m", params_b=1.7, capabilities=frozenset({"tools"})), step_lang="fr"
)


def turn_of(*middle):
    """`turn`, the given events, `done`."""
    return make_turn(events(None, extra=list(middle)), question=QUESTION)


def kb_fallback():
    result = format_kb_tool_result(EXCERPTS, QUESTION)
    return turn_of(
        {"t": "tool_call", "name": "search_knowledge_base", "args": {"query": "préavis Nimbus"}},
        {"t": "tool_result", "name": "search_knowledge_base", "text": result},
        {"t": "answer", "text": result},
    )


def guarded_fallback():
    result = kb_then_web_result(QUESTION, EXCERPTS, WEB, 500)
    return turn_of(
        {"t": "tool_call", "name": "web_search", "args": {"query": "préavis Nimbus"}},
        {"t": "tool_result", "name": "web_search", "text": result},
        {"t": "answer", "text": kb_then_web_answer(result)},
    )


def curated_empty():
    return turn_of(curated_answer("empty_answer_stop"))


NO_MODEL_TEXT = {
    "curated": curated_empty,
    "notice-only": lambda: turn_of(images_ignored_answer()),
    "kb-fallback": kb_fallback,
    "guarded-fallback": guarded_fallback,
}


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(NO_MODEL_TEXT))
def test_no_model_text_fails_r1(name):
    turn = NO_MODEL_TEXT[name]()
    assert turn.answer.strip(), "the user does see a line"
    assert turn.model_answer == ""
    outcome = run_check("R1", turn, {}, CTX)
    assert outcome.status == FAIL
    assert "model" in outcome.detail


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(NO_MODEL_TEXT))
@pytest.mark.parametrize(
    "check_id,params",
    [
        ("O2", {"facts_any": ["90 jours", "90 days"]}),
        ("R7", {}),
        ("R3", {}),
        ("R4", {}),
        ("R5", {"max_words": 1000}),
        ("R6", {}),
    ],
)
def test_no_model_text_leaves_the_answer_checks_not_measured(name, check_id, params):
    outcome = run_check(check_id, NO_MODEL_TEXT[name](), params, CTX)
    assert outcome.status == NOT_MEASURED, outcome.detail


@pytest.mark.unit
def test_the_origin_is_named():
    assert "empty_answer_stop" in run_check("R1", curated_empty(), {}, CTX).detail
    assert "fallback" in run_check("R1", kb_fallback(), {}, CTX).detail


@pytest.mark.unit
def test_a_notice_before_the_model_answer_is_not_model_text():
    turn = turn_of(
        images_ignored_answer(),
        {"t": "answer", "text": "Le préavis est de quatre-vingt-dix jours, d'après nimbus.pdf."},
    )
    assert turn.model_answer.startswith("Le préavis")
    assert run_check("R1", turn, {}, CTX).status == PASS
    assert run_check("R7", turn, {}, CTX).status == PASS
    # the notice's words do not count as the model's
    assert run_check("O2", turn, {"facts_any": ["image was ignored"]}, CTX).status == FAIL


@pytest.mark.unit
def test_a_model_answer_after_a_tool_result_is_model_text():
    result = format_kb_tool_result(EXCERPTS, QUESTION)
    turn = turn_of(
        {"t": "tool_call", "name": "search_knowledge_base", "args": {"query": "préavis"}},
        {"t": "tool_result", "name": "search_knowledge_base", "text": result},
        {"t": "answer", "text": "Le préavis est de 90 jours, "},
        {"t": "answer", "text": "selon le document nimbus.pdf."},
    )
    assert turn.model_answer == "Le préavis est de 90 jours, selon le document nimbus.pdf."
    assert run_check("O2", turn, {"facts_any": ["90 jours"]}, CTX).status == PASS
    assert run_check("R1", turn, {}, CTX).status == PASS


@pytest.mark.unit
def test_the_error_events_are_stream_events():
    assert ERROR_EVENTS == frozenset({"error"})
    assert ERROR_EVENTS <= STREAM_EVENTS


@pytest.mark.unit
def test_trace_only_events_never_count_as_stream_events():
    trace_only = [
        _error_detail_event("detail", "req-1"),
        curated_trace_event(curated_answer("loop_limit")["curated_error"]),
        notice_trace_event(images_ignored_answer()["notice"]),
        {"t": "truncated"},
    ]
    for event in trace_only:
        assert event["t"] not in STREAM_EVENTS, event["t"]


@pytest.mark.unit
def test_a_curated_failure_reaches_the_stream_as_an_error():
    wire = build_stream_error_event(curated_answer("loop_limit"))
    turn = turn_of(wire)
    outcome = run_check("S4", turn, {}, CTX)
    assert outcome.status == FAIL
    assert outcome.detail.startswith("error")


@pytest.mark.unit
def test_retracted_narration_is_reasoning_not_answer():
    """A hop's narration streams as answer, then `answer_retracted` (#297)
    moves it to the reasoning: neither the answer nor the model's text holds
    it, and an empty final answer still reads as the #90 fallback."""
    result = format_kb_tool_result(EXCERPTS, QUESTION)
    turn = turn_of(
        {"t": "thinking", "text": "Je cherche. "},
        {"t": "answer", "text": "Environ "},
        {"t": "answer", "text": "30 jours."},
        {"t": "answer_retracted", "text": "Environ 30 jours."},
        {"t": "tool_call", "name": "search_knowledge_base", "args": {"query": "préavis"}},
        {"t": "tool_result", "name": "search_knowledge_base", "text": result},
        {"t": "answer", "text": result},
    )
    assert "answer_retracted" in STREAM_EVENTS
    assert turn.answer == result
    assert turn.thinking == "Je cherche. Environ 30 jours."
    assert turn.model_answer == ""
    assert "fallback" in run_check("R1", turn, {}, CTX).detail
