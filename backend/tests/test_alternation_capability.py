"""Strict user/assistant alternation: detection and the request-time separators.

A conversation can hold several user messages in a row (the queued messages
the settle put back, then the next question), and a user message right after
a tool result (a message slipped into an answer at a tool boundary, #798).
Some chat templates raise on either (Gemma, Mistral: "Conversation roles must
alternate"). The model's own template is probed, differentially and rule by
rule -- ``user_user``: ``[user]`` renders, ``[user, user]`` raises,
``[user, assistant "", user]`` renders; ``tool_user``: ``[user, call, tool]``
renders, ``[user, call, tool, user]`` raises, ``[user, call, tool, assistant
"", user]`` renders; any other outcome -> that rule is not needed -- and for
each rule a model needs, an empty assistant message is put in the REQUEST
where the rule says; the thread never stores it, and every other model
receives its messages exactly as before.

Fixture templates only (``tests/fixtures/chat_templates``), rendered through
the GGUF template renderer: no weights, no network.
"""

from __future__ import annotations

from pathlib import Path

import jinja2
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
from src.agents.middleware import _AlternationSeparatorMiddleware
from src.core import config
from src.domains.conversations.queue import ConversationQueueService
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.engines import alternation_capability
from src.engines.alternation_capability import (
    TOOL_USER,
    USER_USER,
    model_alternation_rules,
    reset_alternation_cache,
    tokenizer_alternation_rules,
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
    (tuples; an assistant message with tool calls is ``call``) that raise;
    ``always`` raises on everything."""

    def __init__(self, fails=(), always=False):
        self.fails = {tuple(f) for f in fails}
        self.always = always

    def apply_chat_template(self, conversation, **kwargs):
        if self.always:
            raise ValueError("unrenderable")
        roles = tuple("call" if m.get("tool_calls") else m["role"] for m in conversation)
        if roles in self.fails:
            raise ValueError("roles must alternate")
        return "RENDER"


# =====================================================================
# The probe
# =====================================================================


@pytest.mark.unit
class TestProbe:
    def test_a_template_that_rejects_two_user_messages_needs_user_user(self):
        # Gemma's verdict is the end-to-end test's below. This Mistral
        # template has no tool role at all: no tool boundary to separate.
        assert tokenizer_alternation_rules(_template("mistral-instruct.jinja")) == {USER_USER}

    def test_the_mistral_template_with_tools_needs_both_rules(self):
        assert tokenizer_alternation_rules(_template("mistral-v0.3-tools.jinja")) == {
            USER_USER,
            TOOL_USER,
        }

    @pytest.mark.parametrize("name", ["qwen2.5-instruct.jinja", "llama-3-instruct.jinja"])
    def test_a_template_that_renders_them_needs_none(self, name):
        assert tokenizer_alternation_rules(_template(name)) == frozenset()

    def test_an_unrenderable_template_needs_none(self):
        assert tokenizer_alternation_rules(_Stub(always=True)) == frozenset()

    def test_a_template_the_separator_does_not_fix_needs_none(self):
        """Inserting an empty answer would change the prompt for nothing."""
        stub = _Stub(
            fails=[
                ("user", "user"),
                ("user", "assistant", "user"),
                ("user", "call", "tool", "user"),
                ("user", "call", "tool", "assistant", "user"),
            ]
        )
        assert tokenizer_alternation_rules(stub) == frozenset()

    def test_each_rule_is_probed_on_its_own(self):
        """A template that takes two user messages in a row but not a user
        message right after a tool result needs the tool rule alone."""
        assert tokenizer_alternation_rules(_Stub(fails=[("user", "call", "tool", "user")])) == {
            TOOL_USER
        }
        assert tokenizer_alternation_rules(_Stub(fails=[("user", "user")])) == {USER_USER}

    def test_the_fixture_is_the_mock_servers_mistral_template(self):
        """The inference mock's strict GGUF fixture renders the same template
        (``tools/inference-mock/make_fixture_gguf.py``)."""
        import importlib.util

        path = Path(__file__).parents[2] / "tools" / "inference-mock" / "make_fixture_gguf.py"
        spec = importlib.util.spec_from_file_location("make_fixture_gguf", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fixture = (FIXTURES / "mistral-v0.3-tools.jinja").read_text()
        assert fixture.endswith(module.MISTRAL_V03_TEMPLATE)

    def test_a_model_it_cannot_probe_is_not_strict(self, monkeypatch, caplog):
        class _Unreadable(BaseEngine):
            @classmethod
            def _load_capability_tokenizer(cls, local_path):
                raise OSError("no such artifact")

        monkeypatch.setattr(config, "LLM_Engine", _Unreadable)

        assert model_alternation_rules("org/model") == frozenset()
        assert any("alternation" in r.getMessage() for r in caplog.records)
        assert all(r.getMessage().isascii() for r in caplog.records)

    def test_a_model_without_a_template_is_not_strict(self, monkeypatch):
        class _NoTemplate(BaseEngine):
            @classmethod
            def _load_capability_tokenizer(cls, local_path):
                return None

        monkeypatch.setattr(config, "LLM_Engine", _NoTemplate)

        assert model_alternation_rules("org/model") == frozenset()

    def test_the_verdict_is_cached_per_artifact(self, monkeypatch):
        loads: list = []

        class _Counting(BaseEngine):
            @classmethod
            def _load_capability_tokenizer(cls, local_path):
                loads.append(local_path)
                return _template("gemma-3.jinja")

        monkeypatch.setattr(config, "LLM_Engine", _Counting)

        assert model_alternation_rules("org/a") == {USER_USER}
        assert model_alternation_rules("org/a") == {USER_USER}
        assert model_alternation_rules("org/b") == {USER_USER}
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

        assert model_alternation_rules("org/a") == frozenset()
        assert model_alternation_rules("org/a") == frozenset()
        assert model_alternation_rules("org/a") == {USER_USER}
        assert model_alternation_rules("org/a") == {USER_USER}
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

        sent = _AlternationSeparatorMiddleware({USER_USER})._separate(request)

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

        assert _AlternationSeparatorMiddleware({USER_USER, TOOL_USER})._separate(request) is request

    def test_only_consecutive_user_messages_are_separated(self):
        request = _Request(
            [
                HumanMessage("q0"),
                AIMessage("a0"),
                HumanMessage("q1"),
                HumanMessage("q2"),
            ]
        )

        sent = _AlternationSeparatorMiddleware({USER_USER})._separate(request)

        assert [m.type for m in sent.messages] == ["human", "ai", "human", "ai", "human"]

    def test_a_user_message_after_a_tool_result_gets_its_own_separator(self):
        """A message slipped in at a tool boundary, then a second one: each
        user message stays its own, an empty answer before each."""
        call = {"name": "calculator", "args": {"expression": "6*7"}, "id": "abcdefghi"}
        request = _Request(
            [
                HumanMessage("q1"),
                AIMessage("", tool_calls=[call]),
                ToolMessage("42", tool_call_id="abcdefghi"),
                HumanMessage("g1"),
                HumanMessage("g2"),
            ]
        )

        sent = _AlternationSeparatorMiddleware({USER_USER, TOOL_USER})._separate(request)

        assert [(m.type, m.content) for m in sent.messages] == [
            ("human", "q1"),
            ("ai", ""),
            ("tool", "42"),
            ("ai", ""),
            ("human", "g1"),
            ("ai", ""),
            ("human", "g2"),
        ]

    def test_each_rule_separates_only_its_own_junction(self):
        call = {"name": "calculator", "args": {}, "id": "abcdefghi"}
        messages = [
            HumanMessage("q1"),
            AIMessage("", tool_calls=[call]),
            ToolMessage("42", tool_call_id="abcdefghi"),
            HumanMessage("g1"),
            HumanMessage("g2"),
        ]

        tool_only = _AlternationSeparatorMiddleware({TOOL_USER})._separate(_Request(messages))
        user_only = _AlternationSeparatorMiddleware({USER_USER})._separate(_Request(messages))

        assert [m.type for m in tool_only.messages] == [
            "human",
            "ai",
            "tool",
            "ai",
            "human",
            "human",
        ]
        assert [m.type for m in user_only.messages] == [
            "human",
            "ai",
            "tool",
            "human",
            "ai",
            "human",
        ]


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
async def test_a_permissive_model_receives_the_messages_exactly_as_sent(
    test_db_session, mock_llm, monkeypatch
):
    """Llama 3's template takes the same verdict (``TestProbe``)."""
    events, seen, _thread = await _turn_after_a_settle(
        test_db_session, mock_llm, monkeypatch, "qwen2.5-instruct.jinja"
    )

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


# =====================================================================
# A message slipped in at a tool boundary, on the strict Mistral template
# =====================================================================


def _openai_roles(messages) -> list:
    """The request as the local server receives it (the OpenAI message
    shapes, tool calls and results included)."""
    import json

    out = []
    for m in messages:
        if m.type == "system":
            out.append({"role": "system", "content": m.content})
        elif m.type == "human":
            out.append({"role": "user", "content": m.content})
        elif m.type == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        elif m.tool_calls:
            calls = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                }
                for c in m.tool_calls
            ]
            out.append({"role": "assistant", "content": m.content, "tool_calls": calls})
        else:
            out.append({"role": "assistant", "content": m.content})
    return out


class _ToolRenderingModel(ToolableFakeChatModel):
    """Renders each request, tool calls and results included, through the
    model's chat template: a template error fails the call."""

    template: object = None
    seen: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        rendered = _openai_roles(messages)
        self.seen.append([m["role"] + ("(call)" if m.get("tool_calls") else "") for m in rendered])
        self.template.apply_chat_template(rendered, add_generation_prompt=True)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


class _TwoSlipped:
    """A ``MidTurnSource`` giving two messages at the first boundary."""

    def __init__(self):
        self.batches = [["first", "second"]]

    async def read(self):
        from src.agents.mid_turn import SlippedCandidate

        batch = self.batches.pop(0) if self.batches else []
        ids = ["11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"]
        return [SlippedCandidate(i, text) for i, text in zip(ids, batch)]

    async def take(self, candidates):
        from src.agents.mid_turn import SlippedMessage

        return [SlippedMessage(c.queue_id, n, c.content, []) for n, c in enumerate(candidates)]


@pytest.mark.integration
@pytest.mark.parametrize(
    "template_name, separated",
    [("mistral-v0.3-tools.jinja", True), ("qwen2.5-instruct.jinja", False)],
)
async def test_messages_slipped_in_after_a_tool_result_render_on_every_template(
    monkeypatch, template_name, separated
):
    from src.agents.runner import AgentRunner, GenParams
    from src.agents.tools import calculator

    engine, template = _engine_with(template_name)
    monkeypatch.setattr(config, "LLM_Engine", engine)
    call = {"name": "calculator", "args": {"expression": "6*7"}, "id": "abcdefghi"}
    model = _ToolRenderingModel(
        messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Done.")]), template=template
    )
    model.seen = []
    monkeypatch.setattr(agent_runner, "build_chat_model", lambda llm, **kw: model)

    class _Llm:
        id = 1
        link = "org/model"
        name = "m"
        param_size = 7.0

    events = [
        e
        async for e in AgentRunner(checkpointer=InMemorySaver()).astream_text(
            llm=_Llm(),
            user_message="q",
            system_prompt="s",
            params=GenParams(temperature=0.5, top_p=0.9, max_tokens=64),
            thread_id="strict",
            summarize=True,
            compaction_threshold=80,
            tools=[calculator],
            mid_turn=_TwoSlipped(),
        )
    ]

    assert [e["t"] for e in events if e["t"] in ("answer", "error")] == ["answer"]
    assert any(e["t"] == "user_injected" for e in events)
    roles = [r for r in model.seen[-1] if r != "system"]
    if separated:
        assert roles == [
            "user",
            "assistant(call)",
            "tool",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
    else:
        assert roles == ["user", "assistant(call)", "tool", "user", "user"]
