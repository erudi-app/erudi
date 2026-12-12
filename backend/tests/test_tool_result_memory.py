"""Search results stay in the model's context until a compaction absorbs them.

A past turn's knowledge-base or web result is sent as its light copy: the
excerpts or snippets and their sources, without the instruction lines the
result carried for the turn that fetched it (the grounding reminder, the
citation line, the arbitration line, the answer-language line, the order of
an empty search). The current turn's results are sent whole. Everything that
counts the request -- the compaction counter, the refusals, the amber-warning
projection, the summarizer's pool -- weighs the light copy, which is what is
sent. Once a compaction absorbs a turn, its results leave the request and
reach the summarizer, told to keep their key facts and sources.

The end-to-end tests run the real ``search_knowledge_base`` tool (never a
real web search); the web formats are covered at the copy.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from src.agents import runner as runner_module
from src.agents.middleware import (
    _KbContextMiddleware,
    _StripStaleToolResults,
    past_tool_result_ids,
    strip_stale_tool_results,
)
from src.agents.prompts import ANSWER_LANGUAGE_LINES, _SCAFFOLDS, build_kb_context_block
from src.agents.runner import (
    SUMMARY_PROMPT,
    AgentRunner,
    project_next_request,
    real_token_count,
)
from src.agents.token_accounting import estimate, request_overhead
from src.agents.tools import (
    KB_NO_EXCERPTS_FACT,
    KB_NO_EXCERPTS_TEXT,
    KB_SEARCH_FAILED_TEXT,
    KB_THEN_WEB_ARBITRATION,
    KB_THEN_WEB_DOCUMENTS_HEADER,
    KB_THEN_WEB_WEB_HEADER,
    WEB_SEARCH_ERROR_PREFIX,
    TurnToolContext,
    format_kb_tool_result,
    format_web_blocks,
    format_web_tool_result,
    kb_then_web_result,
    map_web_search_error,
    search_knowledge_base,
)
from src.utils.kb_utils import KbExcerpt
from ddgs.exceptions import RatelimitException
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_keep import (  # noqa: F401  (``_engine`` is an autouse fixture)
    SUMMARY,
    _PARAMS,
    _Llm,
    _ScriptedSummaryModel,
    _WindowEngine,
    _engine,
)

pytestmark = pytest.mark.unit

KB = "search_knowledge_base"
WEB = "web_search"

QUERY_FR = "Quel est le préavis de résiliation du contrat ?"
QUERY_EN = "What is the notice period of the contract?"
EXCERPTS = [
    KbExcerpt(source_file="contrat.pdf", text="Le préavis de résiliation est de 90 jours."),
    KbExcerpt(source_file="annexe.pdf", text="Le préavis court à compter de la notification."),
]
WEB_RESULTS = [
    {"title": "Notice periods", "href": "https://example.org/notice", "body": "Ninety days."},
    {"title": "Contracts 101", "href": "https://example.org/101", "body": "Notice runs on."},
]
WEB_CITATION = "Ground your answer on these results"
REMINDERS = [scaffold["reminder"] for scaffold in _SCAFFOLDS.values()]


def _instruction_free(text: str) -> bool:
    return (
        not any(line in text for line in ANSWER_LANGUAGE_LINES)
        and not any(reminder in text for reminder in REMINDERS)
        and WEB_CITATION not in text
        and KB_THEN_WEB_ARBITRATION not in text
        and "Tell the user" not in text
    )


def _round(name: str, content: str, n: int = 1) -> list:
    return [
        HumanMessage(f"question {n}", id=f"q{n}"),
        AIMessage(
            content="",
            tool_calls=[{"name": name, "args": {"query": f"query {n}"}, "id": f"c{n}"}],
            id=f"call{n}",
        ),
        ToolMessage(content=content, name=name, tool_call_id=f"c{n}", id=f"res{n}"),
        AIMessage(f"answer {n}", id=f"ans{n}"),
    ]


def _past(name: str, content: str) -> str:
    """``content`` as the next request sends it, a turn later."""
    sent = strip_stale_tool_results(_round(name, content) + [HumanMessage("next", id="q2")])
    return sent[2].content


# ===================== the light copy, per result format =====================


@pytest.mark.parametrize("query", [QUERY_FR, QUERY_EN])
def test_a_past_kb_result_keeps_its_excerpts_and_sources_without_its_instruction_lines(query):
    full = format_kb_tool_result(EXCERPTS, query)
    assert not _instruction_free(full)

    past = _past(KB, full)

    assert past == build_kb_context_block(excerpts=EXCERPTS, question=query, reminder=False)
    assert "[Document: contrat.pdf]" in past and "[Document: annexe.pdf]" in past
    assert "90 jours" in past
    assert _instruction_free(past)


def test_a_past_web_result_keeps_its_snippets_and_urls_without_its_instruction_lines():
    full = format_web_tool_result(WEB_RESULTS, QUERY_EN, 1000)
    assert WEB_CITATION in full

    past = _past(WEB, full)

    assert past == f"Web search results:\n\n{format_web_blocks(WEB_RESULTS, 1000)}"
    assert "https://example.org/notice" in past and "Ninety days." in past
    assert _instruction_free(past)


def test_a_past_kb_then_web_result_keeps_both_parts_without_the_arbitration_line():
    full = kb_then_web_result(QUERY_FR, EXCERPTS, WEB_RESULTS, 1000)

    past = _past(WEB, full)

    assert past == "\n\n".join(
        [
            KB_THEN_WEB_DOCUMENTS_HEADER,
            build_kb_context_block(excerpts=EXCERPTS, question=QUERY_FR, reminder=False),
            KB_THEN_WEB_WEB_HEADER,
            format_web_blocks(WEB_RESULTS, 1000),
        ]
    )
    assert _instruction_free(past)


def test_a_past_kb_then_web_result_with_no_excerpts_keeps_the_fact():
    full = kb_then_web_result(QUERY_EN, [], f"{WEB_SEARCH_ERROR_PREFIX}no internet connection", 1)

    past = _past(WEB, full)

    assert KB_NO_EXCERPTS_FACT in past
    assert f"{WEB_SEARCH_ERROR_PREFIX}no internet connection" in past
    assert _instruction_free(past)


def test_an_empty_kb_search_keeps_the_fact_and_drops_the_order_to_the_user():
    assert _past(KB, KB_NO_EXCERPTS_TEXT) == KB_NO_EXCERPTS_FACT


@pytest.mark.parametrize("name", [KB, WEB])
def test_a_failed_search_call_is_a_plain_fact_on_a_later_turn(name):
    """A call the tool node rejected (bad arguments, a raised tool) carries
    LangGraph's "Please fix the error and try again.": on a later turn that
    order would be about a call already answered."""
    error = "Error: 1 validation error for query\n Please fix the error and try again."
    state = [
        HumanMessage("question 1", id="q1"),
        AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "c1"}], id="call1"),
        ToolMessage(error, name=name, tool_call_id="c1", id="res1", status="error"),
        AIMessage("answer 1", id="ans1"),
        HumanMessage("question 2", id="q2"),
        AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "c2"}], id="call2"),
        ToolMessage(error, name=name, tool_call_id="c2", id="res2", status="error"),
    ]

    sent = strip_stale_tool_results(state)

    assert sent[2].content == "[the search call failed]"
    assert "try again" not in sent[2].content
    # The current turn's error is sent whole: the model may fix its call.
    assert sent[6].content == error


def test_a_rate_limited_web_search_keeps_its_cause_without_the_advice():
    full = map_web_search_error(RatelimitException("429"))
    assert full.endswith("try again later")

    past = _past(WEB, full)

    assert past == f"{WEB_SEARCH_ERROR_PREFIX}search engines are rate-limiting requests"
    guarded = kb_then_web_result(QUERY_EN, EXCERPTS, full, 1000)
    assert "try again" not in _past(WEB, guarded)


@pytest.mark.parametrize(
    "name, content",
    [
        (KB, KB_SEARCH_FAILED_TEXT),
        (WEB, format_web_tool_result([], QUERY_EN, 1000)),
        (WEB, f"{WEB_SEARCH_ERROR_PREFIX}the request timed out"),
        ("calculator", "4074"),
    ],
)
def test_a_past_result_without_instruction_lines_is_sent_as_it_is(name, content):
    assert _past(name, content) == content


def test_the_current_turns_result_is_sent_whole():
    full = format_kb_tool_result(EXCERPTS, QUERY_FR)
    state = _round(KB, full) + _round(KB, full, n=2)

    sent = strip_stale_tool_results(state)

    assert sent[6].content == full
    assert sent[2].content != full


def test_the_light_copy_keeps_the_pairing():
    state = _round(KB, format_kb_tool_result(EXCERPTS, QUERY_FR)) + [HumanMessage("next")]

    once = strip_stale_tool_results(state)

    assert (once[2].id, once[2].name, once[2].tool_call_id) == ("res1", KB, "c1")
    assert once[1].tool_calls[0]["args"] == {"query": "query 1"}
    assert len(once) == len(state)
    # The state itself is never touched.
    assert state[2].content == format_kb_tool_result(EXCERPTS, QUERY_FR)


# A document whose excerpt itself ends exactly like a result's closing lines.
_TAIL_LIKE_EXCERPT = [
    KbExcerpt(
        source_file="guide.md",
        text=f"How to write a prompt.\n\n{REMINDERS[0]}\n\nAnswer in English.",
    )
]


def test_a_document_ending_like_the_closing_lines_is_never_cut():
    full = format_kb_tool_result(_TAIL_LIKE_EXCERPT, QUERY_EN)

    past = _past(KB, full)

    assert past == build_kb_context_block(
        excerpts=_TAIL_LIKE_EXCERPT, question=QUERY_EN, reminder=False
    )
    assert past.endswith("Answer in English.")


async def test_the_summarizer_counts_its_light_pool_as_it_is(monkeypatch):
    """The pool is made of light copies already: its bound counts them as
    they are, never cutting a document's own closing lines a second time."""
    from tests.test_real_token_compaction import _mw

    state = _round(KB, format_kb_tool_result(_TAIL_LIKE_EXCERPT * 40, QUERY_EN))
    mw = _mw(100_000)
    await mw.abefore_model({"messages": state + [HumanMessage("next", id="q2")]}, None)
    seen = {}
    real_bound = runner_module._bound_for_summary

    def _spy(pool, budget, counter, weight_of):
        seen["pool"], seen["counter"] = pool, counter
        return real_bound(pool, budget, counter, weight_of)

    monkeypatch.setattr(runner_module, "_bound_for_summary", _spy)

    await mw._acreate_summary(state)

    light = seen["pool"][2]
    assert light.content.endswith("Answer in English.")
    assert seen["counter"]([light]) == real_token_count([light], mw._weights)


def test_the_middleware_sends_what_the_pure_function_returns():
    class _Request:
        def __init__(self, messages):
            self.messages = messages

        def override(self, messages):
            return _Request(messages)

    state = _round(KB, format_kb_tool_result(EXCERPTS, QUERY_FR)) + [HumanMessage("next")]

    sent = _StripStaleToolResults()._strip(_Request(state)).messages

    assert [m.content for m in sent] == [m.content for m in strip_stale_tool_results(state)]


# ===================== the requests of a real conversation =====================


class _RecordingModel(ToolableFakeChatModel):
    """Records the exact message list of every call (``_stream`` goes
    through ``_generate``: one record per call)."""

    received: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _kb_call(query: str, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": KB, "args": {"query": query}, "id": call_id}])


async def _kb_turn(runner, question, thread_id="memory"):
    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message=question,
        system_prompt="s",
        params=_PARAMS,
        thread_id=thread_id,
        summarize=True,
        tools=[search_knowledge_base],
        context=TurnToolContext(kb_id=7, kb_token_budget=1000),
        compaction_threshold=80,
    ):
        pass


def _patch_models(monkeypatch, main, summary):
    def _build(llm, **kw):
        if kw.get("effort_plan") is runner_module.NO_REASONING_PLAN:
            return summary
        return main

    monkeypatch.setattr(runner_module, "build_chat_model", _build)


async def test_a_follow_up_request_carries_the_past_search_results(monkeypatch):
    """CH-W1, at the backend: the turn after a Knowledge Base search sends that
    search's excerpts and sources, without its instruction lines; the current
    search is sent whole."""
    _WindowEngine.window = 100_000
    first = [KbExcerpt(source_file="d1.pdf", text="Le préavis est de 90 jours.")]
    second = [KbExcerpt(source_file="d2.pdf", text="Le SLA est de 99,7 pourcent.")]
    monkeypatch.setattr(
        "src.agents.tools.retrieve_kb_excerpts", MagicMock(side_effect=[first, second])
    )
    main = _RecordingModel(
        messages=iter(
            [
                _kb_call("préavis de résiliation du contrat", "a"),
                AIMessage("Le préavis est de 90 jours."),
                AIMessage("Comme indiqué, 90 jours."),
                _kb_call("niveau de service du contrat", "b"),
                AIMessage("Le SLA est de 99,7 %."),
            ]
        )
    )
    _patch_models(monkeypatch, main, _ScriptedSummaryModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    await _kb_turn(runner, "Quel est le préavis de résiliation du contrat ?")
    await _kb_turn(runner, "Peux-tu me rappeler ce préavis, en citant le document ?")
    await _kb_turn(runner, "Et quel est le niveau de service garanti par le contrat ?")

    # Turn 2 answered without a tool: its one request holds turn 1's result.
    follow_up = main.received[2]
    (past,) = [m for m in follow_up if m.type == "tool"]
    assert "[Document: d1.pdf]" in past.content and "90 jours" in past.content
    assert _instruction_free(past.content)
    calls = [m for m in follow_up if m.type == "ai" and m.tool_calls]
    assert calls[0].tool_calls[0]["args"] == {"query": "préavis de résiliation du contrat"}

    # Turn 3's last request: turn 1's result light, turn 3's own result whole.
    last = main.received[-1]
    past, current = [m for m in last if m.type == "tool"]
    assert "90 jours" in past.content and _instruction_free(past.content)
    assert "99,7" in current.content and not _instruction_free(current.content)


async def test_after_a_compaction_the_results_leave_the_request_for_the_summary(monkeypatch):
    """CH-W2, at the backend: once a compaction absorbs the searching turns,
    their results are gone from the request and the summarizer read their
    excerpts and sources, under a prompt that tells it to keep them."""
    _WindowEngine.window = 100_000
    long_text = "Le préavis de résiliation est de 90 jours ouvrés. " * 80
    first = [KbExcerpt(source_file="d1.pdf", text=long_text)]
    second = [KbExcerpt(source_file="d2.pdf", text=long_text.replace("90", "120"))]
    monkeypatch.setattr(
        "src.agents.tools.retrieve_kb_excerpts", MagicMock(side_effect=[first, second])
    )
    main = _RecordingModel(
        messages=iter(
            [
                _kb_call("préavis", "a"),
                AIMessage("90 jours."),
                _kb_call("préavis annexe", "b"),
                AIMessage("120 jours."),
                AIMessage("Le préavis est de 90 jours selon d1.pdf."),
            ]
        )
    )
    summary = _ScriptedSummaryModel(messages=iter([]), script=[SUMMARY + " d1.pdf: 90 jours."])
    _patch_models(monkeypatch, main, summary)
    runner = AgentRunner(checkpointer=InMemorySaver())
    await _kb_turn(runner, "Quel est le préavis du contrat ?")
    await _kb_turn(runner, "Et celui de l'annexe ?")

    _WindowEngine.window = 2_500
    await _kb_turn(runner, "Rappelle-moi le préavis du contrat.")

    (prompt,) = summary.prompts
    assert "d1.pdf" in prompt and "90 jours ouvrés" in prompt
    assert _instruction_free(prompt.split("Conversation:", 1)[1])
    request = main.received[-1]
    assert not [m for m in request if m.type == "tool"]
    assert "90 jours ouvrés" not in "".join(m.text for m in request)
    assert any(m.additional_kwargs.get("lc_source") == "summarization" for m in request)


def test_the_summary_prompt_keeps_the_facts_and_sources_of_search_results_when_there_are_some():
    prompt = SUMMARY_PROMPT.lower()
    # Conditional: a conversation without searches gets no invented sources.
    assert "if the conversation contains search results" in prompt
    assert "source" in prompt and "url" in prompt


# What the summary template may cost in the compaction counter's tokens,
# filled with its longest language line and no transcript: the memory term of
# the summarizer's trim budget (``W - 2 cap - SUMMARY_TRIM_MEMORY_MARGIN_TOKENS``)
# keeps the margin for it, and at least 32 tokens of that margin stay free for
# the chat template's own wrapping of the prompt.
SUMMARY_TEMPLATE_MAX_TOKENS = runner_module.SUMMARY_TRIM_MEMORY_MARGIN_TOKENS - 32


def test_the_summary_template_fits_the_margin_the_trim_budget_keeps_for_it():
    from src.agents.language import LANGUAGE_NAMES
    from src.agents.token_accounting import counter_text_tokens

    lines = [runner_module.SUMMARY_LANGUAGE_LINE_GENERIC] + [
        runner_module.SUMMARY_LANGUAGE_LINE.format(language=name)
        for name in LANGUAGE_NAMES.values()
    ]
    longest = max(
        counter_text_tokens(
            SUMMARY_PROMPT.replace("{language_line}", line).replace("{messages}", "")
        )
        for line in lines
    )
    assert longest <= SUMMARY_TEMPLATE_MAX_TOKENS


# ===================== counting what is sent =====================


async def test_the_counter_weighs_a_past_result_as_its_light_copy():
    from tests.test_real_token_compaction import _mw

    full = format_kb_tool_result(EXCERPTS * 20, QUERY_FR)
    state = _round(KB, full) + [HumanMessage("next question", id="q2")]
    mw = _mw(100_000)
    await mw.abefore_model({"messages": state}, None)

    light = strip_stale_tool_results(state)[2]
    weight = mw._weight_of(state[2])
    assert mw.token_counter([state[2]]) == math.ceil(weight * estimate(light))
    # The excerpts are counted, the instruction lines are not.
    assert estimate(light) > 500
    assert mw.token_counter([state[2]]) < math.ceil(weight * estimate(state[2]))
    assert mw._budget_count([state[2]]) == mw._budget_overhead + math.ceil(
        mw._budget_weights["res1"] * estimate(light)
    )


async def test_kept_results_that_overflow_the_window_refuse_the_turn_when_no_summary_holds(
    monkeypatch,
):
    """A turn never overflows silently: past results that no longer fit the
    window take the compaction path, and when no summary can be written the
    turn is refused with its figures instead of being sent."""
    from tests.test_compaction_keep import _models, _seed, _turn

    _WindowEngine.window = 10_000
    summary = _ScriptedSummaryModel(messages=iter([]), script=["Bonjour.", "Bonjour."])
    _models(monkeypatch, ["never sent"], summary)
    checkpointer = InMemorySaver()
    big = [KbExcerpt(source_file="big.pdf", text="x" * 24_000)]
    result = format_kb_tool_result(big, QUERY_EN)
    await _seed(checkpointer, "overflow", _round(KB, result) + _round(KB, result, n=2))

    events = await _turn(AgentRunner(checkpointer=checkpointer), "overflow")

    (curated,) = [e["curated_error"] for e in events if "curated_error" in e]
    assert curated["kind"] == "summary_failed"
    assert curated["params"]["context_tokens"] == 10_000
    assert curated["params"]["prompt_tokens"] > 10_000
    assert "never sent" not in "".join(e.get("text", "") for e in events)


def test_past_result_ids_name_what_is_sent_as_a_light_copy():
    state = _round(KB, "excerpts") + _round(WEB, "snippets", n=2)
    state += _round("calculator", "4", n=3) + _round(KB, "current", n=4)[:3]

    assert past_tool_result_ids(state) == frozenset({"res1", "res2"})


def test_the_projection_counts_the_excerpts_of_the_turn_just_answered():
    """The amber warning projects the next request: the turn just answered is
    past, and its results are sent as their light copy, excerpts included."""
    overhead = request_overhead("You are a helpful assistant.")

    def project(excerpts):
        state = _round(KB, format_kb_tool_result(excerpts, QUERY_FR))
        return project_next_request(
            state, 100_000, overhead=overhead, compaction_threshold=80
        ).message_tokens

    small, large = project(EXCERPTS), project(EXCERPTS * 20)
    light = strip_stale_tool_results(
        _round(KB, format_kb_tool_result(EXCERPTS * 20, QUERY_FR)), all_past=True
    )
    assert large - small > 300
    assert large <= real_token_count(light + [HumanMessage("", id="erudi-next-request")])


# ===================== the KB block mode =====================


def test_the_kb_block_merge_keeps_the_message_id_and_kwargs():
    class _Request:
        def __init__(self, messages):
            self.messages = messages

        def override(self, messages):
            return _Request(messages)

    question = HumanMessage("q", id="turn-7", additional_kwargs={"erudi": "kept"})

    merged = _KbContextMiddleware("EXCERPTS", "Answer in English.")._merge(_Request([question]))

    (last,) = merged.messages
    assert last.id == "turn-7"
    assert last.additional_kwargs == {"erudi": "kept"}
    assert last.content == "EXCERPTS\n\nq\n\nAnswer in English."
