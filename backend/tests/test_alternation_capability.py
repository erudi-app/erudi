"""Strict user/assistant alternation: detection and the request-time separators.

A conversation can hold several user messages in a row (the queued messages
the settle put back, then the next question). Some chat templates raise on
that (Gemma, Mistral: "Conversation roles must alternate"). The model's own
template is probed, differentially -- ``[user]`` renders, ``[user, user]``
raises, ``[user, assistant "", user]`` renders -> strict; any other outcome ->
not strict -- and for a strict model only, an empty assistant message is put
between two user messages in the REQUEST; the thread never stores it, and
every other model receives its messages exactly as before.

Fixture templates only (``tests/fixtures/chat_templates``), rendered through
the GGUF template renderer: no weights, no network.
"""

from __future__ import annotations

from pathlib import Path

import jinja2
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
from src.agents.middleware import _AlternationSeparatorMiddleware
from src.core import config
from src.domains.conversations.queue import ConversationQueueService
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.engines import alternation_capability
from src.engines.alternation_capability import (
    model_requires_alternation,
    reset_alternation_cache,
    tokenizer_requires_alternation,
)
from src.engines.base_engine import BaseEngine
from src.engines.gguf_chat_template import GgufChatTemplate
from tests._helpers import ToolableFakeChatModel
from tests.test_conversations import _parse_ndjson

FIXTURES = Path(__file__).parent / "fixtures" / "chat_templates"


def _template(name: str) -> GgufChatTemplate:
    return GgufChatTemplate((FIXTURES / name).read_text(), bos_token="<s>", eos_token="</s>")


@pytest.fixture(autouse=True)
def _fresh_cache():
    reset_alternation_cache()
    yield
    reset_alternation_cache()


class _Stub:
    """``apply_chat_template`` stand-in: ``fails`` lists the role sequences
    (tuples) that raise; ``always`` raises on everything."""

    def __init__(self, fails=(), always=False):
        self.fails = {tuple(f) for f in fails}
        self.always = always

    def apply_chat_template(self, conversation, **kwargs):
        if self.always:
            raise ValueError("unrenderable")
        if tuple(m["role"] for m in conversation) in self.fails:
            raise ValueError("roles must alternate")
        return "RENDER"


# =====================================================================
# The probe
# =====================================================================


@pytest.mark.unit
class TestProbe:
    @pytest.mark.parametrize("name", ["gemma-3.jinja", "mistral-instruct.jinja"])
    def test_a_template_that_rejects_two_user_messages_is_strict(self, name):
        assert tokenizer_requires_alternation(_template(name)) is True

    @pytest.mark.parametrize("name", ["qwen2.5-instruct.jinja", "llama-3-instruct.jinja"])
    def test_a_template_that_renders_them_is_not(self, name):
        assert tokenizer_requires_alternation(_template(name)) is False

    def test_an_unrenderable_template_is_not_strict(self):
        assert tokenizer_requires_alternation(_Stub(always=True)) is False

    def test_a_template_the_separator_does_not_fix_is_not_strict(self):
        """Inserting an empty answer would change the prompt for nothing."""
        stub = _Stub(fails=[("user", "user"), ("user", "assistant", "user")])
        assert tokenizer_requires_alternation(stub) is False

    def test_the_differential_rule(self):
        assert tokenizer_requires_alternation(_Stub(fails=[("user", "user")])) is True
        assert tokenizer_requires_alternation(_Stub()) is False

    def test_no_model_path_is_not_strict(self):
        assert model_requires_alternation(None) is False

    def test_a_model_it_cannot_probe_is_not_strict(self, monkeypatch, caplog):
        class _Unreadable(BaseEngine):
            @classmethod
            def _load_capability_tokenizer(cls, local_path):
                raise OSError("no such artifact")

        monkeypatch.setattr(config, "LLM_Engine", _Unreadable)

        assert model_requires_alternation("org/model") is False
        assert any("alternation" in r.getMessage() for r in caplog.records)
        assert all(r.getMessage().isascii() for r in caplog.records)

    def test_a_model_without_a_template_is_not_strict(self, monkeypatch):
        class _NoTemplate(BaseEngine):
            @classmethod
            def _load_capability_tokenizer(cls, local_path):
                return None

        monkeypatch.setattr(config, "LLM_Engine", _NoTemplate)

        assert model_requires_alternation("org/model") is False

    def test_the_verdict_is_cached_per_artifact(self, monkeypatch):
        loads: list = []

        class _Counting(BaseEngine):
            @classmethod
            def _load_capability_tokenizer(cls, local_path):
                loads.append(local_path)
                return _template("gemma-3.jinja")

        monkeypatch.setattr(config, "LLM_Engine", _Counting)

        assert model_requires_alternation("org/a") is True
        assert model_requires_alternation("org/a") is True
        assert model_requires_alternation("org/b") is True
        assert loads == ["org/a", "org/b"]

    def test_a_failed_load_is_not_cached(self, monkeypatch):
        """An artifact being written, a header read that failed: the next
        turn probes again."""
        outcomes = [OSError("busy"), None, _template("gemma-3.jinja")]
        loads: list = []

        class _Flaky(BaseEngine):
            @classmethod
            def _load_capability_tokenizer(cls, local_path):
                loads.append(local_path)
                outcome = outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        monkeypatch.setattr(config, "LLM_Engine", _Flaky)

        assert model_requires_alternation("org/a") is False
        assert model_requires_alternation("org/a") is False
        assert model_requires_alternation("org/a") is True
        assert model_requires_alternation("org/a") is True
        assert len(loads) == 3

    def test_the_probe_never_downloads(self):
        """It reads the template through the engine's capability seam only
        (local files, no network): nothing else is imported for it."""
        source = Path(alternation_capability.__file__).read_text()
        assert "huggingface_hub" not in source
        assert "from_pretrained" not in source


# =====================================================================
# The middleware
# =====================================================================


class _Request:
    """The slice of ``ModelRequest`` the middleware reads."""

    def __init__(self, messages):
        self.messages = messages

    def override(self, **kwargs):
        return _Request(kwargs["messages"])


@pytest.mark.unit
class TestSeparators:
    def test_an_empty_answer_goes_between_two_user_messages(self):
        request = _Request([HumanMessage("q1"), HumanMessage("q2"), HumanMessage("q3")])

        sent = _AlternationSeparatorMiddleware()._separate(request)

        assert [(m.type, m.content) for m in sent.messages] == [
            ("human", "q1"),
            ("ai", ""),
            ("human", "q2"),
            ("ai", ""),
            ("human", "q3"),
        ]
        # The request's own list is never mutated.
        assert len(request.messages) == 3

    def test_an_alternating_request_is_left_as_it_is(self):
        request = _Request(
            [HumanMessage("q1"), AIMessage("a1"), HumanMessage("q2")],
        )

        assert _AlternationSeparatorMiddleware()._separate(request) is request

    def test_only_consecutive_user_messages_are_separated(self):
        request = _Request(
            [
                HumanMessage("q0"),
                AIMessage("a0"),
                HumanMessage("q1"),
                HumanMessage("q2"),
            ]
        )

        sent = _AlternationSeparatorMiddleware()._separate(request)

        assert [m.type for m in sent.messages] == ["human", "ai", "human", "ai", "human"]


# =====================================================================
# The next turn after a settle, end to end through the runner
# =====================================================================


def _roles(messages) -> list:
    role = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role[m.type], "content": m.content} for m in messages]


def _engine_with(name: str):
    template = _template(name)

    class _TemplateEngine(BaseEngine):
        """Engine stub whose capability seam returns a fixture template."""

        @classmethod
        def _load_capability_tokenizer(cls, local_path):
            return template

    # One class per template: the probes cache their verdicts per engine name.
    _TemplateEngine.__name__ = f"_TemplateEngine_{name.split('.')[0]}"
    return _TemplateEngine, template


class _RenderingModel(ToolableFakeChatModel):
    """Renders each request through the model's chat template, as the local
    server does: a template error fails the call."""

    template: object = None
    seen: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        rendered = _roles(messages)
        self.seen.append([(m["role"], m["content"]) for m in rendered])
        self.template.apply_chat_template(rendered, add_generation_prompt=True)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def _turn_after_a_settle(test_db_session, mock_llm, monkeypatch, template_name):
    engine, template = _engine_with(template_name)
    monkeypatch.setattr(config, "LLM_Engine", engine)
    seen: list = []
    model = _RenderingModel(messages=iter([AIMessage(content="Done.")]), template=template)
    model.seen = seen
    monkeypatch.setattr(agent_runner, "build_chat_model", lambda llm, **kw: model)
    checkpointer = InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    test_db_session.commit()
    queue = ConversationQueueService(test_db_session, checkpointer)
    queue.add(conversation.id, "11111111-1111-4111-8111-111111111111", "first")
    queue.add(conversation.id, "22222222-2222-4222-8222-222222222222", "second")
    await queue.settle()

    events = _parse_ndjson(
        [
            chunk
            async for chunk in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="third")
            )
        ]
    )
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": str(conversation.id)}})
    thread = tup.checkpoint["channel_values"]["messages"]
    return events, seen, thread


@pytest.mark.integration
async def test_a_strict_model_answers_after_a_settle_without_a_template_error(
    test_db_session, mock_llm, monkeypatch
):
    events, seen, thread = await _turn_after_a_settle(
        test_db_session, mock_llm, monkeypatch, "gemma-3.jinja"
    )

    assert [e["t"] for e in events if e["t"] in ("answer", "error")] == ["answer"]
    assert [(role, content) for role, content in seen[-1] if role != "system"] == [
        ("user", "first"),
        ("assistant", ""),
        ("user", "second"),
        ("assistant", ""),
        ("user", "third"),
    ]
    # The separators were the request's only: the thread keeps what was sent.
    assert [(m.type, m.content) for m in thread] == [
        ("human", "first"),
        ("human", "second"),
        ("human", "third"),
        ("ai", "Done."),
    ]


@pytest.mark.integration
@pytest.mark.parametrize("name", ["qwen2.5-instruct.jinja", "llama-3-instruct.jinja"])
async def test_a_permissive_model_receives_the_messages_exactly_as_sent(
    test_db_session, mock_llm, monkeypatch, name
):
    events, seen, _thread = await _turn_after_a_settle(test_db_session, mock_llm, monkeypatch, name)

    assert [e["t"] for e in events if e["t"] in ("answer", "error")] == ["answer"]
    assert [(role, content) for role, content in seen[-1] if role != "system"] == [
        ("user", "first"),
        ("user", "second"),
        ("user", "third"),
    ]


@pytest.mark.unit
def test_the_rendering_check_is_real():
    """Without the separators the strict fixture refuses the request: the
    end-to-end test above would fail if the middleware were not wired."""
    with pytest.raises(jinja2.exceptions.TemplateError):
        _template("gemma-3.jinja").apply_chat_template(
            _roles([SystemMessage("s"), HumanMessage("a"), HumanMessage("b")]),
            add_generation_prompt=True,
        )
