"""The answer-language line of a search result follows the user's words.

The search query is the model's: a few keywords, in whatever language, whose
detected language is often wrong ("Voltane 7 error E47 troubleshooting" is
detected as Italian). It never decides the language the answer is asked in.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as runner_module
import src.agents.tools as tools_module
from src.agents.language import detect_language, names_an_answer_language, question_language
from src.agents.middleware import IMAGE_MARKER, _KbBeforeWebMiddleware
from src.agents.mid_turn import TurnSlipped, enter_turn
from src.agents.prompts import ANSWER_LANGUAGE_LINES, answer_language_line
from src.agents.runner import AgentRunner, GenParams
from src.agents.tools import (
    TurnToolContext,
    kb_then_web_result,
    past_result_text,
    search_knowledge_base,
    turn_question,
    web_search,
)
from src.core import config
from src.engines.base_engine import BaseEngine
from src.utils.kb_utils import KbExcerpt
from tests._helpers import ToolableFakeChatModel

pytestmark = pytest.mark.unit

# Detected as Italian, whatever the user wrote.
QUERY = "Voltane 7 error E47 troubleshooting"
ENGLISH = "My Voltane 7 shows E47, what should I do?"
FRENCH = "Ma Voltane 7 affiche E47, que dois-je faire ?"
GENERIC = "Answer in the same language as the user's question."
FRENCH_LINE = "Réponds en français."
REQUESTED = "Answer in the language the user asked for, or else in the language of their question."
_CTX = TurnToolContext(kb_id=1, kb_token_budget=500, web_token_budget=1000)


@pytest.fixture(autouse=True)
def _sources(monkeypatch):
    monkeypatch.setattr(
        tools_module,
        "retrieve_kb_excerpts",
        lambda query, kb_id, budget: [KbExcerpt(source_file="voltane7.txt", text="E47: low flow")],
    )
    monkeypatch.setattr(
        tools_module,
        "_run_ddgs_text",
        lambda query, max_results: [{"title": "t", "href": "https://example.org", "body": "b"}],
    )


def _state(*texts) -> dict:
    return {"messages": [HumanMessage(t) for t in texts]}


async def _kb(state):
    return await search_knowledge_base.coroutine(QUERY, SimpleNamespace(context=_CTX, state=state))


async def _web(state):
    return await web_search.coroutine(QUERY, SimpleNamespace(context=_CTX, state=state))


async def _guarded(state):
    request = SimpleNamespace(
        tool_call={"name": "web_search", "args": {"query": QUERY}, "id": "w"},
        state=state,
        runtime=SimpleNamespace(context=_CTX),
    )
    return (await _KbBeforeWebMiddleware().awrap_tool_call(request, None)).text


SEARCHES = pytest.mark.parametrize("search", [_kb, _web, _guarded])


def test_the_query_of_these_tests_is_misdetected():
    assert detect_language(QUERY) == "it"


@SEARCHES
@pytest.mark.parametrize(
    "question, line",
    [
        (ENGLISH, "Answer in English."),
        (FRENCH, "Réponds en français."),
        ("Mi bomba no funciona, ¿qué debo hacer?", "Responde en español."),
        # Too short to tell: the generic line, never the query's language.
        ("E47 Voltane 7?", GENERIC),
        # Keywords the classifier is confidently wrong about.
        (QUERY, GENERIC),
        ("docker compose volume", GENERIC),
    ],
)
async def test_the_line_follows_the_users_question(search, question, line):
    assert (await search(_state(question))).endswith(f"\n\n{line}")


@SEARCHES
async def test_without_a_user_message_the_line_is_generic(search):
    assert (await search(_state())).endswith(f"\n\n{GENERIC}")


async def test_the_excerpts_frame_follows_the_question_too():
    assert (await _kb(_state(ENGLISH))).startswith("Document excerpts:")
    assert (await _kb(_state(FRENCH))).startswith("Extraits de documents :")


async def test_what_the_user_brought_along_does_not_decide():
    attached = (
        "[Attached file: contratto.txt]\nIl presente contratto di locazione è stipulato tra le "
        "parti e ha una durata di dodici mesi.\n[End of attached file]\n\n"
    )
    assert (await _web(_state(attached + ENGLISH))).endswith("Answer in English.")
    pasted = "Look this up for me: " + "Il compressore non parte e la pompa fa molto rumore. " * 4
    assert (await _web(_state(pasted))).endswith("Answer in English.")


async def test_a_message_with_images_is_read_by_its_text_parts():
    content = [
        {"type": "text", "text": FRENCH},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": IMAGE_MARKER},
    ]
    assert (await _web({"messages": [HumanMessage(content)]})).endswith("Réponds en français.")


@pytest.mark.parametrize(
    "slipped, line",
    [
        ("Et combien coûte la réparation, à peu près ?", "Réponds en français."),
        ("E12?", "Answer in English."),
    ],
)
async def test_the_latest_confident_message_of_the_turn_decides(slipped, line):
    question, late = HumanMessage(ENGLISH, id="q"), HumanMessage(slipped, id="s")
    registry = TurnSlipped()
    registry.add([late])
    enter_turn(registry)
    assert (await _web({"messages": [question, AIMessage("…"), late]})).endswith(line)


async def test_a_question_too_short_to_tell_follows_the_earlier_ones():
    summary = HumanMessage(
        "Here is a summary of the conversation to date:\n\nThe user has a heat pump.",
        additional_kwargs={"lc_source": "summarization"},
    )
    earlier = [summary, HumanMessage(FRENCH), AIMessage("Débit trop faible.")]
    assert (await _web({"messages": [*earlier, HumanMessage("E12?")]})).endswith(
        "Réponds en français."
    )
    # A question that tells is not overruled, and a summary tells nothing.
    assert (await _web({"messages": [*earlier, HumanMessage(ENGLISH)]})).endswith(
        "Answer in English."
    )
    assert (await _web({"messages": [summary, HumanMessage("E12?")]})).endswith(GENERIC)


async def test_an_old_language_request_does_not_outlast_a_later_message():
    earlier = [
        HumanMessage("Translate into French: good morning"),
        AIMessage("Bonjour"),
        HumanMessage("Thanks! Now what is the tallest building in the world?"),
        AIMessage("The Burj Khalifa."),
    ]
    assert (await _web({"messages": [*earlier, HumanMessage("bitcoin price today")]})).endswith(
        "Answer in English."
    )
    # The latest message that tells may be the request itself.
    asked = [*earlier, HumanMessage("Now answer in Spanish, please."), AIMessage("Vale.")]
    assert (await _web({"messages": [*asked, HumanMessage("bitcoin price today")]})).endswith(
        REQUESTED
    )


@pytest.mark.parametrize(
    "request_, later, line",
    [
        (
            "À partir de maintenant, réponds-moi toujours en anglais stp",
            "Quel temps fera-t-il à Lyon demain ?",
            REQUESTED,
        ),
        ("Désormais réponds en anglais", "Et les horaires du Louvre ?", REQUESTED),
        (
            "From now on answer in French please",
            "What is the weather in Paris tomorrow?",
            REQUESTED,
        ),
        # A request with something to translate or write is done with its turn.
        ("Écris la lettre en anglais", "Quel temps fera-t-il à Lyon demain ?", FRENCH_LINE),
    ],
)
async def test_a_request_for_the_answers_outlasts_later_messages(request_, later, line):
    messages = [HumanMessage(request_), AIMessage("OK."), HumanMessage(later)]
    assert (await _web({"messages": messages})).endswith(f"\n\n{line}")


@pytest.mark.parametrize(
    "text, code",
    [
        # Keywords detect_language is confidently wrong about.
        ("server installation guide", None),
        ("flight cancellation refund", None),
        ("rental agreement deposit", None),
        # Questions it is wrong or unsure about.
        ("Can I freeze mozzarella?", "en"),
        ("Comment cuire un risotto ?", "fr"),
        ("Mi bomba Voltane 7 muestra E47, ¿qué debo hacer?", "es"),
        ("¿Qué significa E47?", "es"),
        # Keywords it is right about: English, or with an accented letter.
        ("remboursement vol annulé", "fr"),
        ("Voltane 7 maintenance interval", "en"),
        # Unaccented keywords in another language tell nothing: the classifier
        # is as sure of them as of English names ("Bosch dishwasher error" is
        # German at 0.99998).
        ("rimborso volo cancellato", None),
        ("Erstattung stornierter Flug", None),
        ("Bosch dishwasher error", None),
        # French and Spanish share "tu", "me", "la", "un", "a": the classifier
        # settles it.
        ("Tu peux me donner un exemple ?", "fr"),
        ("Necesito ir a la farmacia", "es"),
        ("como puedo ir a madrid", "es"),
        # A sentence in a language that shares function words with Dutch.
        ("Hvad er den bedste måde at rense en varmepumpe på?", "da"),
        # One function word a language outside the table shares does not
        # decide: Polish "to" is not English, Danish "er" not Dutch.
        ("Co to jest E47?", None),
        ("Jak działa ta funkcja?", "pl"),
        ("Hvad er E47?", "da"),
        ("E47", None),
        ("", None),
    ],
)
def test_the_language_of_a_short_question(text, code):
    assert question_language(text) == code


_CORPUS = json.loads(
    (Path(__file__).parent / "fixtures" / "answer_language_corpus.json").read_text("utf-8")
)


@pytest.mark.parametrize("code", sorted(_CORPUS["sentences"]))
def test_a_sentence_is_never_worse_than_the_classifier_alone(code):
    sentences = _CORPUS["sentences"][code]
    wrong = [s for s in sentences if question_language(s) != code]
    classifier_right = sum(detect_language(s) == code for s in sentences)
    assert len(sentences) - len(wrong) >= classifier_right, wrong
    if code in ("fr", "en"):
        assert wrong == []


@pytest.mark.parametrize("code", sorted(_CORPUS["probes"]))
def test_a_probe_is_never_given_a_language_the_classifier_alone_gets_right(code):
    """Questions written to break the rules: English words, product names and
    URLs in French, foreign titles in English, unaccented Spanish. A probe may
    get no language (the generic line), never a wrong one where the classifier
    alone is right, and the probes of a language are right at least as often."""
    probes = _CORPUS["probes"][code]
    worse = {
        p: question_language(p)
        for p in probes
        if detect_language(p) == code and question_language(p) not in (code, None)
    }
    assert worse == {}
    right = sum(question_language(p) == code for p in probes)
    assert right >= sum(detect_language(p) == code for p in probes)


@pytest.mark.parametrize("code", ["fr", "en"])
def test_a_french_or_english_probe_is_never_given_another_language(code):
    wrong = {
        p: question_language(p)
        for p in _CORPUS["probes"][code]
        if question_language(p) not in (code, None) and p not in _CORPUS["known_misses"]
    }
    assert wrong == {}
    # A known miss the classifier alone gets wrong too: none is a regression.
    misses = [p for p in _CORPUS["probes"][code] if p in _CORPUS["known_misses"]]
    assert not any(detect_language(p) == code for p in misses)


@pytest.mark.parametrize("question", _CORPUS["requests"]["asks"])
def test_a_request_of_the_corpus_asks(question):
    assert names_an_answer_language(question)


@pytest.mark.parametrize("question", _CORPUS["requests"]["does_not_ask"])
def test_a_question_about_a_language_does_not_ask(question):
    assert not names_an_answer_language(question)


@pytest.mark.parametrize("code", sorted(_CORPUS["keywords"]))
def test_keywords_are_never_given_a_wrong_language(code):
    """No language at all is allowed: the generic line is better than a wrong one."""
    wrong = {
        k: question_language(k)
        for k in _CORPUS["keywords"][code]
        if question_language(k) not in (code, None)
    }
    assert wrong == {}


@SEARCHES
@pytest.mark.parametrize(
    "question",
    [
        "What does E47 mean on my heat pump? Answer in Spanish.",
        "Que signifie le code E47 sur ma pompe ? Réponds en anglais.",
        "Was bedeutet der Fehlercode E47? Antworte bitte auf Französisch.",
        # The request sits past the first line of a longer message.
        "What does E47 mean?\nIt has shown on the panel since the power cut. Reply in French.",
    ],
)
async def test_a_language_the_user_asks_for_is_not_contradicted(search, question):
    assert (await search(_state(question))).endswith(f"\n\n{REQUESTED}")


@pytest.mark.parametrize(
    "question",
    [
        "Answer in Spanish",
        "Réponds en anglais",
        "translate this in German",
        "Réponds-moi en anglais stp",
        "Translate 'bonjour tout le monde' into English",
        "Quick question. In French, please.",
        "Antwoord in het Engels",
        "Translate this into German",
        "Reply in Italian please",
        # An explaining verb asks when its object is the matter at hand.
        "Explique-moi ça en anglais",
        "Can you explain it in French?",
        # A writing verb that opens the request asks for what it writes.
        "Write a cover letter in German for this job",
        "Écris un poème en anglais",
        "Summarize this article in Spanish",
        # The request opens a message whose pasted text follows a colon.
        "Translate into French: good morning",
        "请用英语回答",
        "用中文回答",
        "用英文回答：法国的首都是什么？",
        "把这段话翻译成法语",
    ],
)
def test_asking_for_a_language_is_recognized(question):
    assert names_an_answer_language(question)
    assert answer_language_line(question) == REQUESTED


@pytest.mark.parametrize(
    "question, line",
    [
        ("Who won the French election?", "Answer in English."),
        ("Is the English version up to date?", "Answer in English."),
        ("What are the best restaurants in French Polynesia?", "Answer in English."),
        ("How do you say thank you in Japanese?", "Answer in English."),
        ("Is this word used in German?", "Answer in English."),
        ("Il est nul en anglais, que faire ?", "Réponds en français."),
        # Learning a language: what is explained or written is in it, not the answer.
        ("How do I write hello in Japanese?", "Answer in English."),
        ("Can you explain the subjunctive in Spanish?", "Answer in English."),
        ("Explain what 'saudade' means in Portuguese culture", "Answer in English."),
        ("I'm learning to write in Spanish, any tips?", "Answer in English."),
        ("Comment écrire bonjour en japonais ?", "Réponds en français."),
        ("用英语怎么说谢谢？", GENERIC),
    ],
)
def test_a_language_named_without_asking_for_it_changes_nothing(question, line):
    assert not names_an_answer_language(question)
    assert answer_language_line(question) == line


@SEARCHES
async def test_a_request_in_a_pasted_text_is_not_the_users(search):
    question = (
        "Résume ce mail : Hi team, please reply in English by Friday. We will move the "
        "project to phase two next month and need every report before then, thanks a lot."
    )
    assert not names_an_answer_language(question)
    assert (await search(_state(question))).endswith("\n\nRéponds en français.")


@pytest.mark.parametrize("question", ["Co to jest E47?", "Hvad er E47?"])
def test_a_language_without_a_line_gets_the_generic_one(question):
    assert answer_language_line(question) == GENERIC


def test_every_line_leaves_a_past_result():
    for line in ANSWER_LANGUAGE_LINES:
        result = kb_then_web_result("", [], [], 100).removesuffix(GENERIC) + line
        assert line not in past_result_text("web_search", result)


@pytest.mark.parametrize("thread_id", ["c-1", None], ids=["conversation", "arena"])
async def test_the_line_the_model_reads_in_a_turn(monkeypatch, thread_id):
    class _Engine(BaseEngine):
        """Supplies the generation guard without a real engine."""

    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    received: list = []

    class _Model(ToolableFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            received.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    call = {"name": "web_search", "args": {"query": QUERY}, "id": "w"}
    model = _Model(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Low flow.")]))
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: model)
    runner = AgentRunner(checkpointer=InMemorySaver() if thread_id else None)
    async for _ in runner.astream_text(
        llm=SimpleNamespace(id=1, name="m", type="qwen", link="x", local=1, param_size=4.0),
        user_message=ENGLISH,
        system_prompt="s",
        params=GenParams(temperature=0.0, top_p=1.0, max_tokens=64),
        thread_id=thread_id,
        tools=[web_search],
        context=_CTX,
    ):
        pass
    results = [m for m in received[-1] if m.type == "tool"]
    assert len(results) == 1
    assert results[0].text.endswith("\n\nAnswer in English.")
    assert turn_question({"messages": received[-1]}) == ENGLISH
