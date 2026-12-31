"""P3 — AgentRunner: happy path, multi-turn persistence, error policy.

Uses a real ``GenericFakeChatModel`` (not an AsyncMock — ``create_agent``
validates the model type and runs it through the LangGraph runtime) injected by
patching ``build_chat_model``. The engine is a bare ``BaseEngine`` subclass so
``generation_guard`` works without spawning a real model.
"""

import asyncio
import logging
from types import SimpleNamespace
from typing import ClassVar

import pytest
from langchain.agents import create_agent
from tests._helpers import ToolableFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.engines.base_engine import ModelRef
from src.agents import runner as runner_module
from src.agents.chat_model import PHASE_FIRST_CHUNK, PHASE_INTER_CHUNK
from src.agents.model_factory import build_chat_model
from src.agents.prompts import ANSWER_NOW_LINE, answer_language_line
from src.agents.runner import AgentRunner, GenParams, ERROR_SENTINEL
from src.agents.curated_turns import curated_text
from src.agents.tools import calculator
from src.core import config
from src.core.exceptions import GenerationTimeoutException
from src.engines.base_engine import BaseEngine

pytestmark = pytest.mark.unit


class _FakeEngine(BaseEngine):
    """Supplies generation_guard without touching real engine state."""


class _Llm:
    id = 7
    link = "/fake/path"
    name = "Test 7B"
    param_size = 7.0


_PARAMS = GenParams(temperature=0.5, top_p=0.9, max_tokens=64)


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
    yield
    _FakeEngine._last_used = None


def _patch_model(monkeypatch, fake_model):
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: fake_model)


async def test_multi_turn_restores_context_from_checkpointer(monkeypatch):
    fake = ToolableFakeChatModel(
        messages=iter([AIMessage(content="first"), AIMessage(content="second")])
    )
    _patch_model(monkeypatch, fake)
    cp = InMemorySaver()
    runner = AgentRunner(checkpointer=cp)
    cfg = {"configurable": {"thread_id": "c1"}}

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="q1",
        system_prompt="s",
        params=_PARAMS,
        thread_id="c1",
        compaction_threshold=80,
    ):
        pass
    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="q2",
        system_prompt="s",
        params=_PARAMS,
        thread_id="c1",
        compaction_threshold=80,
    ):
        pass

    # Only the new message is sent each turn; the checkpointer restores + appends.
    probe = create_agent(ToolableFakeChatModel(messages=iter([])), tools=[], checkpointer=cp)
    snap = await probe.aget_state(cfg)
    assert [m.type for m in snap.values["messages"]] == ["human", "ai", "human", "ai"]


async def test_recursion_limit_loop_ends_on_the_loop_line(monkeypatch):
    """#277: a model that loops forever on the same tool call is bounded by the
    recursion limit and ends on the curated line instead of hanging: the
    tool's result is never the answer."""
    import itertools

    from langchain_core.tools import tool

    @tool
    def loop_tool(query: str) -> str:
        """A tool that always returns the same result (drives the fixed point)."""
        return "stuck result"

    call = AIMessage(
        content="",
        tool_calls=[{"name": "loop_tool", "args": {"query": "x"}, "id": "c"}],
    )
    fake = ToolableFakeChatModel(messages=itertools.repeat(call))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    out = [
        t
        async for t in runner.astream_text(
            llm=_Llm(),
            user_message="loop please",
            system_prompt="s",
            params=_PARAMS,
            thread_id="c1",
            tools=[loop_tool],
            compaction_threshold=80,
        )
    ]
    joined = _answers(out)
    # It terminated (no 16-minute hang, no unhandled GraphRecursionError) and
    # says why rather than the generic streaming error.
    assert joined == curated_text("loop_limit")
    assert any(e["t"] == "tool_result" and e["text"] == "stuck result" for e in out)
    assert runner_module.ERROR_MESSAGE not in joined


async def test_recursion_limit_loop_no_result_yields_loop_message(monkeypatch, caplog):
    """#277: a loop on a tool that returns nothing -> curated loop-limit turn."""
    import itertools

    from langchain_core.tools import tool

    @tool
    def blank_tool(query: str) -> str:
        """A tool that returns nothing usable."""
        return ""

    call = AIMessage(
        content="",
        tool_calls=[{"name": "blank_tool", "args": {"query": "x"}, "id": "c"}],
    )
    fake = ToolableFakeChatModel(messages=itertools.repeat(call))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    with caplog.at_level(logging.WARNING, logger="erudi"):
        out = [
            t
            async for t in runner.astream_text(
                llm=_Llm(),
                user_message="loop please",
                system_prompt="s",
                params=_PARAMS,
                thread_id="c1",
                tools=[blank_tool],
                compaction_threshold=80,
            )
        ]
    answers = [e for e in out if e["t"] == "answer"]
    assert [e.get("curated") for e in answers] == [True]
    joined = "".join(e["text"] for e in answers)
    assert ERROR_SENTINEL in joined
    assert "rephrasing" in joined
    assert any("recursion limit" in r.message for r in caplog.records)


def test_build_middleware_uses_the_facts_first_summary_prompt():
    # The library default proved lossy on small local models during the
    # release recette (a user-stated name vanished from the summary); the
    # facts-first prompt is load-bearing, so its wiring is pinned.
    from langchain.agents.middleware import SummarizationMiddleware

    built = AgentRunner()._build_middleware(
        ToolableFakeChatModel(messages=iter([])), compaction_threshold=80
    )
    (mw,) = [m for m in built if isinstance(m, SummarizationMiddleware)]
    assert mw.summary_prompt == runner_module.SUMMARY_PROMPT
    assert "{messages}" in runner_module.SUMMARY_PROMPT
    assert "concrete fact" in runner_module.SUMMARY_PROMPT


async def test_summarization_compacts_checkpointer_state(monkeypatch):
    import itertools

    # The fake engine reports no window, so the message pair is the trigger
    # and the keep; lower both so summarization fires within a few turns.
    monkeypatch.setattr(runner_module, "SUMMARY_TRIGGER_MESSAGES", 6)
    monkeypatch.setattr(runner_module, "SUMMARY_KEEP_MESSAGES", 2)

    def infinite():
        for i in itertools.count():
            yield AIMessage(content=f"answer {i} with several words here")

    from src.agents.reasoning_effort import NO_REASONING_PLAN
    from tests.test_compaction_keep import SUMMARY

    fake = ToolableFakeChatModel(messages=infinite())
    # The summary client (effort "none") writes a summary; answering with the
    # main fake's answers would be a copy of the last one, which is rejected.
    summarizer = ToolableFakeChatModel(messages=itertools.repeat(AIMessage(content=SUMMARY)))
    monkeypatch.setattr(
        runner_module,
        "build_chat_model",
        lambda llm, **kw: summarizer if kw.get("effort_plan") is NO_REASONING_PLAN else fake,
    )

    cp = InMemorySaver()
    runner = AgentRunner(checkpointer=cp)
    for turn in range(5):
        async for _ in runner.astream_text(
            llm=_Llm(),
            user_message=f"q{turn}",
            system_prompt="s",
            params=_PARAMS,
            thread_id="c1",
            compaction_threshold=80,
        ):
            pass

    probe = create_agent(ToolableFakeChatModel(messages=iter([])), tools=[], checkpointer=cp)
    msgs = (await probe.aget_state({"configurable": {"thread_id": "c1"}})).values["messages"]
    # 5 turns = 10 messages un-summarized; compaction keeps the agent context bounded.
    assert len(msgs) < 10
    assert any("summary of the conversation" in m.content.lower() for m in msgs)


def test_build_chat_model_uses_engine_handle(monkeypatch):
    # build_chat_model must point ChatOpenAI at the engine base_url and use the
    # engine's _payload_model_value (MLX sentinel), not handle["alias"].
    class _Engine:
        @staticmethod
        def get_model_and_tokenizer(llm_id, link):
            return ({"base_url": "http://127.0.0.1:8080", "alias": f"erudi-{llm_id}"}, {})

        @staticmethod
        def _payload_model_value(handle):
            return "default_model"  # MLX-style sentinel

    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    chat = build_chat_model(ModelRef.of(_Llm()), temperature=0.3, top_p=0.8, max_tokens=55)
    assert chat.model_name == "default_model"
    assert chat.openai_api_base == "http://127.0.0.1:8080/v1"
    assert chat.temperature == 0.3
    # Repetition controls restored on the ChatOpenAI path (regression: tiny models
    # looped without them). Identity engine (no _translate_payload_kwargs) => HF names.
    assert chat.extra_body == {"repetition_penalty": 1.1, "repetition_context_size": 64}


class _IdentityEngine:
    """Engine stub with NO _translate_payload_kwargs (identity translation),
    mirroring MLX: mlx_vlm.server reads the HF-named fields natively."""

    @staticmethod
    def get_model_and_tokenizer(llm_id, link):
        return ({"base_url": "http://127.0.0.1:8080", "alias": f"erudi-{llm_id}"}, {})

    @staticmethod
    def _payload_model_value(handle):
        return "default_model"


def test_build_chat_model_disable_thinking_sets_enable_thinking_false(monkeypatch):
    # #266: one-shot utility calls (titles) suppress reasoning at the chat
    # template level; the flag rides extra_body next to the repetition controls.
    monkeypatch.setattr(config, "LLM_Engine", _IdentityEngine)
    chat = build_chat_model(
        ModelRef.of(_Llm()), temperature=0.3, top_p=0.8, max_tokens=12, disable_thinking=True
    )
    assert chat.extra_body == {
        "repetition_penalty": 1.1,
        "repetition_context_size": 64,
        "enable_thinking": False,
    }


def test_build_chat_model_authenticates_with_the_handles_key(monkeypatch):
    # llama-server is spawned with a per-spawn `--api-key` so that nothing else
    # on the loopback interface can drive it. Inference goes through this
    # ChatOpenAI, so it has to present that key or every turn would 401 against
    # our own child server.
    class _KeyedEngine:
        @staticmethod
        def get_model_and_tokenizer(llm_id, link):
            return (
                {
                    "base_url": "http://127.0.0.1:27201",
                    "alias": f"erudi-{llm_id}",
                    "api_key": "per-spawn-secret",
                },
                {},
            )

        @staticmethod
        def _payload_model_value(handle):
            return handle["alias"]

    monkeypatch.setattr(config, "LLM_Engine", _KeyedEngine)
    chat = build_chat_model(ModelRef.of(_Llm()), temperature=0.3, top_p=0.8, max_tokens=55)
    assert chat.openai_api_key.get_secret_value() == "per-spawn-secret"


def test_build_chat_model_keeps_the_placeholder_key_without_one(monkeypatch):
    # A handle without a key keeps the literal, because an empty api_key makes
    # the OpenAI client fall back to reading OPENAI_API_KEY from the environment.
    monkeypatch.setattr(config, "LLM_Engine", _IdentityEngine)
    chat = build_chat_model(ModelRef.of(_Llm()), temperature=0.3, top_p=0.8, max_tokens=55)
    assert chat.openai_api_key.get_secret_value() == "not-needed"


def test_build_chat_model_never_logs_the_api_key(monkeypatch, caplog):
    # The factory logs the whole ChatOpenAI construction at INFO, and backend
    # logs are shipped in bug reports; the key must not ride along.
    class _KeyedEngine:
        @staticmethod
        def get_model_and_tokenizer(llm_id, link):
            return (
                {
                    "base_url": "http://127.0.0.1:27201",
                    "alias": f"erudi-{llm_id}",
                    "api_key": "per-spawn-secret",
                },
                {},
            )

        @staticmethod
        def _payload_model_value(handle):
            return handle["alias"]

    monkeypatch.setattr(config, "LLM_Engine", _KeyedEngine)
    with caplog.at_level(logging.DEBUG):
        build_chat_model(ModelRef.of(_Llm()), temperature=0.3, top_p=0.8, max_tokens=55)
    for record in caplog.records:
        assert "per-spawn-secret" not in record.getMessage()


# ===== Integration (IT3 / IT5 / IT11) — PR1 E2E validation, runner level =====


async def test_thread_id_isolation_no_cross_bleed(monkeypatch):
    # IT3: two conversations -> two checkpointer threads; neither leaks into the
    # other (each thread's history holds only its own user messages).
    import itertools

    def infinite():
        for i in itertools.count():
            yield AIMessage(content=f"reply {i}")

    monkeypatch.setattr(
        runner_module,
        "build_chat_model",
        lambda llm, **kw: ToolableFakeChatModel(messages=infinite()),
    )
    cp = InMemorySaver()
    runner = AgentRunner(checkpointer=cp)

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="alpha",
        system_prompt="s",
        params=_PARAMS,
        thread_id="conv-1",
        compaction_threshold=80,
    ):
        pass
    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="beta",
        system_prompt="s",
        params=_PARAMS,
        thread_id="conv-2",
        compaction_threshold=80,
    ):
        pass

    probe = create_agent(ToolableFakeChatModel(messages=iter([])), tools=[], checkpointer=cp)
    msgs_1 = (await probe.aget_state({"configurable": {"thread_id": "conv-1"}})).values["messages"]
    msgs_2 = (await probe.aget_state({"configurable": {"thread_id": "conv-2"}})).values["messages"]
    assert [m.content for m in msgs_1 if m.type == "human"] == ["alpha"]
    assert [m.content for m in msgs_2 if m.type == "human"] == ["beta"]


async def test_astream_holds_generation_lock_across_whole_stream(monkeypatch):
    # IT11: the runner wraps model resolution + the ENTIRE token stream in
    # engine.generation_guard, so the shared generation lock is held for every
    # token. The idle-cleanup tick takes that same lock, so it can never reap
    # the model mid-stream.
    monkeypatch.setattr(
        runner_module,
        "build_chat_model",
        lambda llm, **kw: ToolableFakeChatModel(
            messages=iter([AIMessage(content="one two three")])
        ),
    )
    runner = AgentRunner(checkpointer=InMemorySaver())

    observed_locked = []
    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="c1",
        compaction_threshold=80,
    ):
        lock = _FakeEngine._generation_lock
        observed_locked.append(lock is not None and lock.locked())

    assert observed_locked and all(observed_locked)  # lock held for every token
    # Released once the stream completes (model reapable again).
    assert _FakeEngine._generation_lock is None or not _FakeEngine._generation_lock.locked()


# ===================== KB context middleware (PR3, issue #81) =====================

from pydantic import Field  # noqa: E402


class _RecordingModel(ToolableFakeChatModel):
    """Fake model that records the exact message lists it receives."""

    received: list = Field(default_factory=list)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


_BLOCK_1 = "[Document: a.md]\nLe préavis est de 90 jours.\n\nAnswer ONLY from the excerpts above."
_BLOCK_2 = "[Document: b.md]\nLe SLA est de 99,7 %.\n\nAnswer ONLY from the excerpts above."


async def test_kb_block_is_merged_into_the_model_request(monkeypatch):
    """The per-turn KB block rides the LAST user message of the model call
    (close to generation — system instructions dissolve over turn depth on
    small local models), with the real question kept last."""
    fake = _RecordingModel(messages=iter([AIMessage(content="90 jours.")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="Quel est le préavis ?",
        system_prompt="sys",
        params=_PARAMS,
        thread_id="c-kb",
        kb_context_block=_BLOCK_1,
        kb_language_line="Réponds en français.",
        compaction_threshold=80,
    ):
        pass

    last_call = fake.received[-1]
    merged = last_call[-1]
    assert merged.type == "human"
    assert _BLOCK_1 in merged.text
    assert "Quel est le préavis ?" in merged.text
    # The user-voiced language request is the LAST thing before generation
    # (no English "Question:" label — structural English feeds the drift).
    assert "Question:" not in merged.text
    assert merged.text.strip().endswith("Réponds en français.")
    assert merged.text.find("Quel est le préavis ?") < merged.text.find("Réponds en français.")


async def test_kb_block_is_ephemeral_history_stays_clean(monkeypatch):
    """The merge happens in the model REQUEST only: the checkpointer keeps
    the clean question, so turn 2's history must show turn 1's question
    WITHOUT its excerpts (no context pollution, no parroting fuel)."""
    fake = _RecordingModel(messages=iter([AIMessage(content="r1"), AIMessage(content="r2")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="q1",
        system_prompt="s",
        params=_PARAMS,
        thread_id="c-kb2",
        kb_context_block=_BLOCK_1,
        compaction_threshold=80,
    ):
        pass
    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="q2",
        system_prompt="s",
        params=_PARAMS,
        thread_id="c-kb2",
        kb_context_block=_BLOCK_2,
        compaction_threshold=80,
    ):
        pass

    second_call = fake.received[-1]
    history_humans = [m for m in second_call if m.type == "human"]
    # Turn 1's question is back to its clean form in the history…
    assert history_humans[0].text == "q1"
    assert _BLOCK_1 not in "".join(m.text for m in second_call)
    # …and only the current turn carries its own fresh block.
    assert _BLOCK_2 in history_humans[-1].text
    assert "q2" in history_humans[-1].text


async def test_no_kb_block_leaves_messages_untouched(monkeypatch):
    fake = _RecordingModel(messages=iter([AIMessage(content="hello")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="hi",
        system_prompt="sys",
        params=_PARAMS,
        thread_id="c-plain",
        compaction_threshold=80,
    ):
        pass

    assert fake.received[-1][-1].text == "hi"


# ===================== Calculator tool in the agent loop (PR3) =====================


async def test_non_empty_final_with_tool_does_not_append_tool_result(monkeypatch):
    """#90 guard: when the model DOES produce a real final answer after a tool
    call, the raw tool result is never appended to it."""
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "2 + 2"}, "id": "c1"}],
    )
    fake = _RecordingModel(messages=iter([tool_call_msg, AIMessage(content="The answer is four.")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    out = _answers(
        [
            t
            async for t in runner.astream_text(
                llm=_Llm(),
                user_message="2 + 2 ?",
                system_prompt="s",
                params=_PARAMS,
                thread_id="c-nonempty",
                tools=[calculator],
                compaction_threshold=80,
            )
        ]
    )

    assert out == "The answer is four."
    assert "4" not in out


# ===================== Vision input (mlx-vlm swap, image content-parts) =====================

_IMG = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANS"}}


async def test_kb_merge_preserves_image_parts(monkeypatch):
    """With a KB block AND an image, the merged last message carries the KB
    block in its text part and STILL keeps the image part."""
    fake = _RecordingModel(messages=iter([AIMessage(content="90 jours.")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message=[{"type": "text", "text": "Quel préavis ?"}, _IMG],
        system_prompt="sys",
        params=_PARAMS,
        thread_id="c-kb-img",
        kb_context_block=_BLOCK_1,
        kb_language_line="Réponds en français.",
        supports_vision=True,
        compaction_threshold=80,
    ):
        pass

    merged = fake.received[-1][-1]
    assert isinstance(merged.content, list)
    text_part = next(p for p in merged.content if p.get("type") == "text")
    assert _BLOCK_1 in text_part["text"]
    assert "Quel préavis ?" in text_part["text"]
    assert any(p.get("type") == "image_url" for p in merged.content)


async def test_latest_image_carried_forward_on_followup(monkeypatch):
    """Turn 1 sends an image; turn 2 is text-only. Turn 2's model call STILL
    carries turn 1's image, so a user can ask follow-ups about it without
    re-attaching it."""
    fake = _RecordingModel(messages=iter([AIMessage(content="r1"), AIMessage(content="r2")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    # supports_vision=True: a model that sees images keeps every one of them
    # (anything else would add _StripImagesForTextModel since #212).
    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message=[{"type": "text", "text": "see this"}, _IMG],
        system_prompt="s",
        params=_PARAMS,
        thread_id="c-carry",
        supports_vision=True,
        compaction_threshold=80,
    ):
        pass
    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="and now?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="c-carry",
        supports_vision=True,
        compaction_threshold=80,
    ):
        pass

    second_call = fake.received[-1]
    # Turn 1's image is carried into turn 2's request (kept, not flattened).
    past_human = [m for m in second_call if m.type == "human"][0]
    assert isinstance(past_human.content, list)
    assert any(p.get("type") == "image_url" for p in past_human.content)
    assert any(
        p.get("type") == "text" and "see this" in p.get("text", "") for p in past_human.content
    )


_IMG_2 = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAAN2"}}
_IMG_3 = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAAN3"}}


def _urls(message) -> list:
    content = message.content
    if not isinstance(content, list):
        return []
    return [p["image_url"]["url"] for p in content if p.get("type") == "image_url"]


async def _two_image_turns(monkeypatch, thread_id, second_images):
    fake = _RecordingModel(messages=iter([AIMessage(content="r1"), AIMessage(content="r2")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())
    events = []
    for content in (
        [{"type": "text", "text": "first pic"}, _IMG],
        [{"type": "text", "text": "second pic"}, *second_images],
    ):
        async for chunk in runner.astream_text(
            llm=_Llm(),
            user_message=content,
            system_prompt="s",
            params=_PARAMS,
            thread_id=thread_id,
            supports_vision=True,
            compaction_threshold=80,
        ):
            events.append(chunk)
    return fake.received[-1], events


async def test_every_image_stays_in_the_request_until_a_summary_absorbs_it(monkeypatch):
    """Two image-bearing turns: the second request carries BOTH images, each
    on the message it came with; nothing but a summary takes an image out."""
    second_call, _events = await _two_image_turns(monkeypatch, "c-two", [_IMG_2])

    humans = [m for m in second_call if m.type == "human"]
    assert [_urls(m) for m in humans] == [[_IMG["image_url"]["url"]], [_IMG_2["image_url"]["url"]]]
    assert any(p.get("text") == "first pic" for p in humans[0].content)


async def test_a_model_that_reads_one_image_is_sent_only_the_last(monkeypatch):
    """A family whose server takes one image per request (mlx-vlm's
    single-image models) is sent the last image only: every other one goes as
    its ``[image]`` marker, on its own message -- the second image of the
    last message included -- and the turns stay healthy."""
    monkeypatch.setattr(
        _FakeEngine, "model_reads_one_image", classmethod(lambda cls, link: True), raising=False
    )
    second_call, events = await _two_image_turns(monkeypatch, "c-one", [_IMG_2, _IMG_3])

    humans = [m for m in second_call if m.type == "human"]
    assert [_urls(m) for m in humans] == [[], [_IMG_3["image_url"]["url"]]]
    assert "[image]" in humans[0].content and "first pic" in humans[0].content
    texts = [p.get("text") for p in humans[1].content if p.get("type") == "text"]
    assert texts == ["second pic", "[image]"]
    assert len(second_call) >= 4 and not any(ERROR_SENTINEL in repr(e) for e in events)


async def test_images_stripped_for_non_vision_model(monkeypatch):
    """A text-only model (supports_vision=False) must never receive image parts:
    the CURRENT turn's image is flattened to an [image] marker so inference is
    clean text instead of broken/garbage output (#133)."""
    fake = _RecordingModel(messages=iter([AIMessage(content="ok")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message=[{"type": "text", "text": "what is this"}, _IMG],
        system_prompt="s",
        params=_PARAMS,
        supports_vision=False,
        thread_id="1",
        compaction_threshold=80,
    ):
        pass

    sent = fake.received[-1]
    for m in sent:
        if isinstance(m.content, list):
            assert all(p.get("type") != "image_url" for p in m.content)
    human = [m for m in sent if m.type == "human"][0]
    assert isinstance(human.content, str)
    assert "[image]" in human.content
    assert "what is this" in human.content


async def test_images_kept_for_vision_model(monkeypatch):
    """A vision model (supports_vision=True) keeps the current image attached (#133)."""
    fake = _RecordingModel(messages=iter([AIMessage(content="ok")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message=[{"type": "text", "text": "what is this"}, _IMG],
        system_prompt="s",
        params=_PARAMS,
        supports_vision=True,
        thread_id="1",
        compaction_threshold=80,
    ):
        pass

    last = fake.received[-1][-1]
    assert isinstance(last.content, list)
    assert any(p.get("type") == "image_url" for p in last.content)


async def test_images_stripped_when_vision_capability_unknown(monkeypatch):
    """Unknown vision capability (supports_vision=None) strips images too (#212):
    only a positively-detected vision model receives image parts, so a
    maybe-text-only model never breaks on an attachment."""
    fake = _RecordingModel(messages=iter([AIMessage(content="ok")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message=[{"type": "text", "text": "what is this"}, _IMG],
        system_prompt="s",
        params=_PARAMS,
        supports_vision=None,
        thread_id="1",
        compaction_threshold=80,
    ):
        pass

    sent = fake.received[-1]
    for m in sent:
        if isinstance(m.content, list):
            assert all(p.get("type") != "image_url" for p in m.content)
    human = [m for m in sent if m.type == "human"][0]
    assert isinstance(human.content, str)
    assert "[image]" in human.content
    assert "what is this" in human.content


# ===================== Agentic KB tool (issue #84) =====================

from unittest.mock import MagicMock  # noqa: E402

from src.agents.tools import (  # noqa: E402
    TurnToolContext,
    search_knowledge_base,
)
from src.utils.kb_utils import KbExcerpt  # noqa: E402


async def test_kb_tool_round_trip_searches_with_runtime_context(monkeypatch):
    """The model calls search_knowledge_base(query=...); the tool retrieves with
    the HIDDEN kb_id/token_budget from its runtime context, and its grounded
    result reaches the second model call as a ToolMessage."""
    excerpts = [KbExcerpt(source_file="contrat.pdf", text="Le préavis est de 90 jours.")]
    mock_retrieve = MagicMock(return_value=excerpts)
    monkeypatch.setattr("src.agents.tools.retrieve_kb_excerpts", mock_retrieve)

    tool_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_knowledge_base",
                "args": {"query": "préavis de résiliation"},
                "id": "k1",
            }
        ],
    )
    fake = _RecordingModel(messages=iter([tool_call, AIMessage(content="90 jours.")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    out = [
        t
        async for t in runner.astream_text(
            llm=_Llm(),
            user_message="Quel est le préavis ?",
            system_prompt="sys",
            params=_PARAMS,
            thread_id="c-kbtool",
            tools=[search_knowledge_base],
            context=TurnToolContext(kb_id=7, kb_token_budget=1000),
            compaction_threshold=80,
        )
    ]

    assert _answers(out) == "90 jours."
    # query from the model + kb_id/budget from the hidden runtime context
    mock_retrieve.assert_called_once_with("préavis de résiliation", 7, 1000)
    tool_messages = [m for m in fake.received[-1] if m.type == "tool"]
    assert tool_messages
    assert "[Document: contrat.pdf]" in tool_messages[-1].text
    assert "90 jours" in tool_messages[-1].text


async def test_kb_tool_returns_not_found_message_on_empty_pool(monkeypatch):
    monkeypatch.setattr("src.agents.tools.retrieve_kb_excerpts", MagicMock(return_value=[]))
    tool_call = AIMessage(
        content="",
        tool_calls=[{"name": "search_knowledge_base", "args": {"query": "x"}, "id": "k2"}],
    )
    fake = _RecordingModel(
        messages=iter([tool_call, AIMessage(content="Ce n'est pas dans les documents.")])
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    async for _ in runner.astream_text(
        llm=_Llm(),
        user_message="?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="c-empty",
        tools=[search_knowledge_base],
        context=TurnToolContext(kb_id=7, kb_token_budget=1000),
        compaction_threshold=80,
    ):
        pass

    tool_messages = [m for m in fake.received[-1] if m.type == "tool"]
    assert "not in their documents" in tool_messages[-1].text


# ===================== Structured event stream (issue #90) =====================


def _answers(events):
    return "".join(e["text"] for e in events if e["t"] == "answer")


def _thinking(events):
    return "".join(e["text"] for e in events if e["t"] == "thinking")


async def _events(runner, **kwargs):
    # The default compaction threshold (#607).
    kwargs.setdefault("compaction_threshold", 80)
    return [e async for e in runner.astream_text(**kwargs)]


async def test_events_split_thinking_from_answer(monkeypatch):
    """Inline ``<think>...</think>`` is routed to ``thinking`` events; the answer
    text stays clean (no tag leakage)."""
    fake = ToolableFakeChatModel(
        messages=iter([AIMessage(content="<think>reasoning here</think>Answer text")])
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="e2",
    )

    assert _answers(events) == "Answer text"
    assert _thinking(events) == "reasoning here"
    assert "<think>" not in _answers(events) and "</think>" not in _answers(events)


async def test_events_tool_call_then_result_then_answer(monkeypatch):
    """A full agentic loop yields, in order: one complete ``tool_call`` (args as a
    parsed dict, never raw fragments), one ``tool_result``, then ``answer``."""
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculator",
                "args": {"expression": "1240 + 1378 + 1456 + 1689"},
                "id": "call-1",
            }
        ],
    )
    fake = _RecordingModel(
        messages=iter([tool_call_msg, AIMessage(content="Le total est 5763 k€.")])
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="Additionne.",
        system_prompt="s",
        params=_PARAMS,
        thread_id="e4",
        tools=[calculator],
    )

    tool_calls = [e for e in events if e["t"] == "tool_call"]
    tool_results = [e for e in events if e["t"] == "tool_result"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["name"] == "calculator"
    assert tool_calls[0]["args"] == {"expression": "1240 + 1378 + 1456 + 1689"}
    assert len(tool_results) == 1
    assert tool_results[0]["name"] == "calculator"
    assert tool_results[0]["text"] == "5763"
    assert _answers(events) == "Le total est 5763 k€."
    # Ordering: tool_call precedes its result, which precedes the final answer.
    kinds = [e["t"] for e in events]
    assert kinds.index("tool_call") < kinds.index("tool_result") < kinds.index("answer")
    # The second model call carries the REAL tool result (5763), proof the
    # calculator executed inside the loop.
    tool_messages = [m for m in fake.received[-1] if m.type == "tool"]
    assert tool_messages and tool_messages[-1].text == "5763"


def _calculator_call(content=""):
    return AIMessage(
        content=content,
        tool_calls=[
            {
                "name": "calculator",
                "args": {"expression": "1240 + 1378 + 1456"},
                "id": "call-1",
            }
        ],
    )


class _BoundKwargsModel(ToolableFakeChatModel):
    """Notes what each request binds beside its tools, and what it sends."""

    bound: ClassVar[list] = []
    sent: ClassVar[list] = []

    def bind_tools(self, tools, **kwargs):
        type(self).bound.append(([t.name for t in tools], kwargs))
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        type(self).sent.append([(m.type, m.text) for m in messages])
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def _after_a_tool(
    monkeypatch,
    *messages,
    checkpointer=None,
    thread_id="again",
    question="1240 + 1378 + 1456 ?",
):
    _BoundKwargsModel.bound, _BoundKwargsModel.sent = [], []
    _patch_model(monkeypatch, _BoundKwargsModel(messages=iter(list(messages))))
    return await _events(
        AgentRunner(checkpointer=checkpointer),
        llm=_Llm(),
        user_message=question,
        system_prompt="s",
        params=_PARAMS,
        thread_id=thread_id if checkpointer else None,
        tools=[calculator],
    )


@pytest.mark.parametrize("stateful", [True, False], ids=["conversation", "arena"])
@pytest.mark.parametrize(
    "empty, thought",
    [("", ""), ("\n ", ""), ("<think>The total is 4074.", "The total is 4074.")],
)
async def test_an_empty_answer_after_a_tool_is_asked_for_again_without_reasoning(
    monkeypatch, stateful, empty, thought
):
    """#90: a model that called its tool and then wrote nothing (or wrote its
    answer in its reasoning) is asked once more, without reasoning and with a
    line that says what is wanted: some models know no effort value, and the
    same request would be empty again. A tool's result is never its answer."""
    checkpointer = InMemorySaver() if stateful else None
    events = await _after_a_tool(
        monkeypatch,
        _calculator_call(),
        AIMessage(content=empty),
        AIMessage(content="It is 4074 kg."),
        checkpointer=checkpointer,
    )

    assert _answers(events).strip() == "It is 4074 kg."
    assert _thinking(events) == thought
    # Told not to reason, and to answer: at the end of the last result, in no
    # message of its own (strict templates), and never in the thread.
    assert [names for names, _ in _BoundKwargsModel.bound] == [["calculator"]] * 3
    assert [kw.get("reasoning_effort") for _, kw in _BoundKwargsModel.bound] == [None, None, "none"]
    first, again = _BoundKwargsModel.sent[1:]
    assert again[:-1] == first[:-1] and first[-1] == ("tool", "4074")
    assert again[-1] == ("tool", f"4074\n\n{ANSWER_NOW_LINE} {answer_language_line('')}")
    if stateful:
        state = await checkpointer.aget({"configurable": {"thread_id": "again"}})
        messages = state["channel_values"]["messages"]
        assert [m.type for m in messages] == ["human", "ai", "tool", "ai"]
        assert messages[-1].text == "It is 4074 kg." and messages[-2].text == "4074"


async def test_the_line_asks_for_the_users_language_like_the_search_results(monkeypatch):
    question = "Combien font mille deux cent quarante plus mille quatre cents, en kilos ?"
    await _after_a_tool(
        monkeypatch,
        _calculator_call(),
        AIMessage(content=""),
        AIMessage(content="4074 kg."),
        question=question,
    )
    last = _BoundKwargsModel.sent[-1][-1][1]
    assert answer_language_line(question) != answer_language_line("")
    assert last.endswith(answer_language_line(question))


async def test_the_answer_is_asked_for_again_once_and_then_the_turn_says_so(monkeypatch):
    checkpointer = InMemorySaver()
    events = await _after_a_tool(
        monkeypatch,
        _calculator_call(),
        AIMessage(content=""),
        AIMessage(content=""),
        AIMessage(content="never asked for"),
        checkpointer=checkpointer,
    )

    answers = [e for e in events if e["t"] == "answer" and e["text"]]
    assert [a["curated_error"]["kind"] for a in answers] == ["empty_answer_after_tools"]
    assert ERROR_SENTINEL not in _answers(events) and "4074" not in _answers(events)
    assert any(e["t"] == "tool_result" and e["text"] == "4074" for e in events)
    state = await checkpointer.aget({"configurable": {"thread_id": "again"}})
    # The next question reads the line, never an empty answer.
    assert state["channel_values"]["messages"][-1].text == curated_text("empty_answer_after_tools")


async def test_asked_again_the_model_may_call_a_tool_and_go_on(monkeypatch):
    events = await _after_a_tool(
        monkeypatch,
        _calculator_call(),
        AIMessage(content=""),
        _calculator_call("Let me check."),
        AIMessage(content=""),
        checkpointer=InMemorySaver(),
    )
    kinds = [e["t"] for e in events if e["t"] in ("tool_call", "tool_result")]
    assert kinds == ["tool_call", "tool_result"] * 2
    # Bounded to one for the turn: the second empty answer ends it.
    (last,) = [e for e in events if e["t"] == "answer" and "curated_error" in e]
    assert last["curated_error"]["kind"] == "empty_answer_after_tools"


async def test_an_empty_answer_without_a_tool_is_not_asked_for_again(monkeypatch):
    events = await _after_a_tool(
        monkeypatch, AIMessage(content=""), AIMessage(content="never asked for")
    )
    (answer,) = [e for e in events if e["t"] == "answer" and e["text"]]
    assert answer["curated_error"]["kind"] == "empty_answer_stop"
    # A tool of an earlier turn, answered since, is not this turn's.
    checkpointer = InMemorySaver()
    await _after_a_tool(
        monkeypatch,
        _calculator_call(),
        AIMessage(content="4074."),
        checkpointer=checkpointer,
    )
    events = await _after_a_tool(
        monkeypatch, AIMessage(content=""), AIMessage(content="no"), checkpointer=checkpointer
    )
    (answer,) = [e for e in events if e["t"] == "answer" and e["text"]]
    assert answer["curated_error"]["kind"] == "empty_answer_stop"


def test_a_request_told_not_to_reason_says_so_on_the_wire():
    """What the second request binds wins over the turn's own effort."""
    from src.agents.chat_model import erudi_chat_openai_class

    client = erudi_chat_openai_class()(
        base_url="http://127.0.0.1:1/v1", api_key="k", model="m", reasoning_effort="high"
    )
    bound = client.bind_tools([calculator], reasoning_effort="none")
    payload = client._get_request_payload([HumanMessage("q")], **bound.kwargs)
    assert payload["reasoning_effort"] == "none" and payload["tools"]


async def test_events_generic_construction_error_carries_the_cleaned_detail(monkeypatch):
    """#615: an unexpected construction failure keeps the generic headline and
    carries the sanitised leaf cause and the request id on the same event."""
    from src.core.request_context import request_id_var

    def _boom(llm, **kw):
        raise RuntimeError("model load failed: /secret/path/q4.gguf")

    monkeypatch.setattr(runner_module, "build_chat_model", _boom)
    runner = AgentRunner(checkpointer=InMemorySaver())

    token = request_id_var.set("be-test0001")
    try:
        events = await _events(
            runner,
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="d1",
        )
    finally:
        request_id_var.reset(token)

    assert events == [
        {
            "t": "answer",
            "text": runner_module.ERROR_MESSAGE,
            "detail": "model load failed: q4.gguf",
            "request_id": "be-test0001",
        }
    ]


async def test_construction_error_message_is_sanitised(monkeypatch):
    """The sentence of a curated construction failure is shown in the red line:
    a path in it is reduced to its file name."""
    from src.core.exceptions import EngineException

    def _boom(llm, **kw):
        raise EngineException(message="Model path not found: /Users/jane/models/x.gguf")

    monkeypatch.setattr(runner_module, "build_chat_model", _boom)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="d4",
    )

    assert events[0]["text"] == f"{ERROR_SENTINEL} Model path not found: x.gguf"


async def test_events_curated_construction_error_carries_no_detail(monkeypatch):
    """An EngineException is already a curated sentence: no detail rides along."""
    from src.core.exceptions import EngineException

    def _boom(llm, **kw):
        raise EngineException(message="The model folder is missing")

    monkeypatch.setattr(runner_module, "build_chat_model", _boom)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="d2",
    )

    assert len(events) == 1
    assert "detail" not in events[0] and "request_id" not in events[0]
    # A construction failure is a real failure, not a curated turn: the
    # renderer counts it as a bug.
    assert "curated" not in events[0]
    assert events[0]["text"].endswith("The model folder is missing")


# ===== Streaming budgets (#573) =====


class _TimingOutModel(ToolableFakeChatModel):
    """A model whose stream never starts: the #573 first-chunk budget fires."""

    timeout_phase: ClassVar[str] = PHASE_FIRST_CHUNK

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        raise GenerationTimeoutException(
            "no first chunk",
            phase=self.timeout_phase,
            budget_s=305.0,
            estimated_prompt_tokens=6878,
        )
        yield  # pragma: no cover  (makes this an async generator function)


async def test_events_first_chunk_timeout_is_an_honest_sentinel_answer(monkeypatch):
    """#573: a prompt too big to prefill in the budget gets a turn that SAYS so.

    The generic "I encountered an error" turn tells the user nothing and invites
    a retry that is structurally doomed (the history only grows).
    """
    _patch_model(monkeypatch, _TimingOutModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="e573",
    )

    text = _answers(events)
    assert ERROR_SENTINEL in text
    assert text != runner_module.ERROR_MESSAGE
    assert "start answering" in text
    # It names the cause (the size of what the model has to read first) without
    # quoting the estimate: that number is a deliberate UPPER BOUND on the token
    # count (#573), so printing it as "about N tokens" would be a lie to the user.
    assert "read" in text
    assert "6878" not in text
    assert "Traceback" not in text


async def test_events_inter_chunk_timeout_says_the_model_went_silent(monkeypatch):
    """#573: once tokens flowed, silence is a hang -- a different, honest turn."""

    class _StallingModel(_TimingOutModel):
        timeout_phase: ClassVar[str] = PHASE_INTER_CHUNK

    _patch_model(monkeypatch, _StallingModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="e573b",
    )

    text = _answers(events)
    assert ERROR_SENTINEL in text
    assert text != runner_module.ERROR_MESSAGE
    assert "start answering" not in text
    assert [e.get("curated") for e in events if e["t"] == "answer"] == [True]


async def test_events_stream_timeout_logs_one_warning_with_the_budget(monkeypatch, caplog):
    """docs/logging.md: one record, at the handler, at the level of what happened."""
    _patch_model(monkeypatch, _TimingOutModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    with caplog.at_level(logging.WARNING):
        await _events(
            runner,
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="e573c",
        )

    records = [r for r in caplog.records if "timed out" in r.getMessage()]
    assert len(records) == 1
    message = records[0].getMessage()
    assert records[0].levelno == logging.WARNING
    assert PHASE_FIRST_CHUNK in message
    assert "305" in message
    assert "6878" in message
    assert message.isascii()


class _ChildQueueTimeoutModel(ToolableFakeChatModel):
    """A model whose stream surfaces mlx_vlm.server's RAW token-queue timeout.

    The child's timeout is aligned above the parent's first-chunk ceiling, so
    this should not happen in practice -- but if it ever does, the raw
    ``Increase MLX_VLM_TOKEN_QUEUE_TIMEOUT ...`` text must not reach the user.
    """

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError(
            "Timed out waiting for 600s for the next generated token. "
            "Increase MLX_VLM_TOKEN_QUEUE_TIMEOUT for long prefills, "
            "or reduce the prompt size."
        )
        yield  # pragma: no cover  (makes this an async generator function)


async def test_events_child_token_queue_timeout_maps_to_the_prefill_turn(monkeypatch):
    """Defense in depth (#573 alignment): a leaked child token-queue timeout is
    mapped to the SAME curated prefill turn as the parent watchdog, so the user
    never sees the internal env var name."""
    _patch_model(monkeypatch, _ChildQueueTimeoutModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="echildto",
    )

    text = _answers(events)
    assert ERROR_SENTINEL in text
    # The curated prefill wording (reused from the parent watchdog path).
    assert "start answering" in text
    assert "read" in text
    # The raw env var name must never reach the user.
    assert "MLX_VLM_TOKEN_QUEUE_TIMEOUT" not in text
    assert text != runner_module.ERROR_MESSAGE
    assert "Traceback" not in text
    assert [e.get("curated") for e in events if e["t"] == "answer"] == [True]


async def test_events_child_token_queue_timeout_logs_one_warning(monkeypatch, caplog):
    """The child out-waited the parent watchdog -- worth exactly one WARNING
    (docs/logging.md: at the handler, at the level of what happened)."""
    _patch_model(monkeypatch, _ChildQueueTimeoutModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    with caplog.at_level(logging.WARNING, logger="erudi"):
        await _events(
            runner,
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="echildto2",
        )

    records = [r for r in caplog.records if "token-queue timeout" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert records[0].getMessage().isascii()


# ===== Honest context-overflow errors (PR-G) =====
#
# Both local engines reject an over-budget prompt with a precise 400 that
# names the real numbers. The runner discriminates it from a generic 400 via
# ``src.agents.overflow.parse_context_overflow`` and surfaces the numbers
# instead of the generic apology -- never any silent truncation/shifting.


class _FakeBadRequestError(Exception):
    """Stands in for ``openai.BadRequestError`` -- any object with a ``.body``
    dict reaches the runner's overflow check the same way the real SDK
    exception does."""

    def __init__(self, message: str, body: dict):
        super().__init__(message)
        self.body = body


class _OverflowRaisingModel(ToolableFakeChatModel):
    """A model whose stream raises one context-overflow wire shape."""

    overflow_exc: ClassVar[Exception] = RuntimeError("unset")

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        raise self.overflow_exc
        yield  # pragma: no cover  (makes this an async generator function)


async def test_events_llama_overflow_yields_curated_turn_with_numbers(monkeypatch):
    class _LlamaOverflowModel(_OverflowRaisingModel):
        # The FLAT body the openai SDK actually stores (the wire envelope's
        # inner error object -- the SDK unwraps ``{"error": {...}}``).
        overflow_exc: ClassVar[Exception] = _FakeBadRequestError(
            "Error code: 400",
            body={
                "code": 400,
                "message": (
                    "request (9030 tokens) exceeds the available context "
                    "size (8192 tokens), try increasing it"
                ),
                "type": "exceed_context_size_error",
                "n_prompt_tokens": 9030,
                "n_ctx": 8192,
            },
        )

    _patch_model(monkeypatch, _LlamaOverflowModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="eoverflow1",
    )

    text = _answers(events)
    assert ERROR_SENTINEL in text
    assert "9030" in text
    assert "8192" in text
    assert "Traceback" not in text
    assert text != runner_module.ERROR_MESSAGE
    assert [e.get("curated") for e in events if e["t"] == "answer"] == [True]
    # llama-server's window is the model's, never the memory bound.
    assert _MODEL_WORDING in text
    assert _MEMORY_WORDING not in text


def _mlx_overflow_model(limit: int):
    class _MlxOverflowModel(_OverflowRaisingModel):
        overflow_exc: ClassVar[Exception] = _FakeBadRequestError(
            f"Request needs {limit + 941} context tokens ({limit + 933} prompt + 8 max "
            f"generation), but MAX_KV_SIZE is {limit}.",
            body={},
        )

    return _MlxOverflowModel(messages=iter([]))


_MEMORY_WORDING = "no longer fits what your computer's memory can hold for this model"
_MODEL_WORDING = "no longer fits the model's context window"


async def test_events_an_overflow_on_the_memory_bound_says_memory_limits_it(monkeypatch):
    bound = 20_000  # the child's window, lowered to the memory bound
    monkeypatch.setattr(_FakeEngine, "memory_bound_tokens", classmethod(lambda cls: bound))
    _patch_model(monkeypatch, _mlx_overflow_model(bound))
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id=f"eoverflow-memory-{bound}",
    )

    text = _answers(events)
    assert text == (
        f"{ERROR_SENTINEL} This conversation no longer fits what your computer's memory can "
        f"hold for this model (the request needs about {bound + 941} tokens; memory allows "
        f"{bound}). Start a new conversation, send less at once, or switch to a smaller model."
    )
    assert text.isascii()


async def test_events_an_overflow_on_the_trained_window_keeps_the_model_wording(monkeypatch):
    # The PATCH failed: the child still enforces its trained window, which is
    # not the memory bound -- the model's window is what refused the turn.
    monkeypatch.setattr(_FakeEngine, "memory_bound_tokens", classmethod(lambda cls: None))
    _patch_model(monkeypatch, _mlx_overflow_model(32_768))
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="eoverflow-trained",
    )

    text = _answers(events)
    assert ERROR_SENTINEL in text
    assert text != runner_module.ERROR_MESSAGE
    # The engine's own figures: what the request needs, what the window holds.
    assert f"{32_768 + 941}" in text and "32768" in text
    assert _MODEL_WORDING in text
    assert _MEMORY_WORDING not in text


async def test_events_a_real_overflow_survives_the_output_budget_retry(monkeypatch):
    """The budget's retry must never swallow a genuine overflow (PR-E).

    ``Erudi_Chat_OpenAI`` retries a call ONCE when mlx_vlm.server rejects it
    only because the output budget was sized from an estimate that
    under-counted the prompt. When the prompt fills the window ON ITS OWN, no
    budget makes it fit -- the exception has to keep travelling so the runner
    turns it into the curated turn with the real numbers. This test drives the
    REAL client (not a fake model) so the retry code actually runs.
    """
    from langchain_openai import ChatOpenAI

    from src.agents.chat_model import erudi_chat_openai_class

    attempts = []
    # The prompt alone (9000) exceeds the window (4096): unfixable by any budget.
    rejection = _FakeBadRequestError(
        "Request needs 9008 context tokens (9000 prompt + 8 max generation), "
        "but MAX_KV_SIZE is 4096.",
        body={},
    )

    async def _always_rejects(self, messages, *args, **kwargs):
        attempts.append(kwargs.get("max_tokens"))
        raise rejection
        yield  # pragma: no cover  (makes this an async generator function)

    monkeypatch.setattr(ChatOpenAI, "_astream", _always_rejects)
    client = erudi_chat_openai_class()(
        base_url="http://127.0.0.1:1/v1",
        api_key="not-needed",
        model="fake-model",
        effective_context_tokens=4096,
    )
    _patch_model(monkeypatch, client)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="eoverflow-retry",
    )

    assert len(attempts) == 1, "a prompt that alone fills the window is never retried"
    text = _answers(events)
    assert ERROR_SENTINEL in text
    # A first message with no history: the request alone is what does not
    # fit, so the turn is "this message alone", quoting the engine's 9000
    # prompt tokens plus the answer's 512-token floor.
    assert "This message alone" in text
    assert "9512" in text and "4096" in text
    assert text != runner_module.ERROR_MESSAGE


async def test_events_unrelated_bad_request_error_keeps_generic_error(monkeypatch):
    """A 400 that is NOT a context overflow (e.g. a bad sampling param) must
    keep today's generic error path -- the discrimination is strict."""

    class _UnrelatedBadRequestModel(_OverflowRaisingModel):
        overflow_exc: ClassVar[Exception] = _FakeBadRequestError(
            "Error code: 400",
            body={
                "error": {
                    "code": 400,
                    "message": "invalid 'temperature': must be between 0 and 2",
                    "type": "invalid_request_error",
                }
            },
        )

    _patch_model(monkeypatch, _UnrelatedBadRequestModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="eoverflow3",
    )

    assert _answers(events) == runner_module.ERROR_MESSAGE


async def test_events_generic_stream_failure_carries_the_cleaned_detail(monkeypatch):
    """#615: the generic streaming failure keeps its headline and carries the
    leaf cause, sanitised, plus the request id."""
    from src.core.request_context import request_id_var

    class _BrokenModel(_OverflowRaisingModel):
        overflow_exc: ClassVar[Exception] = RuntimeError(
            "upstream said no at /private/tmp/erudi/child.sock"
        )

    _patch_model(monkeypatch, _BrokenModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    token = request_id_var.set("be-test0002")
    try:
        events = await _events(
            runner,
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="d3",
        )
    finally:
        request_id_var.reset(token)

    failure = [e for e in events if e["t"] == "answer"][-1]
    assert failure["text"] == runner_module.ERROR_MESSAGE
    assert failure["detail"] == "upstream said no at child.sock"
    assert failure["request_id"] == "be-test0002"


async def test_events_overflow_logs_one_warning_with_the_numbers(monkeypatch, caplog):
    """docs/logging.md: one record, at the handler, at the level of what happened
    -- a degradation the app recovered from on its own, not a crash."""

    class _LlamaOverflowModel(_OverflowRaisingModel):
        overflow_exc: ClassVar[Exception] = _FakeBadRequestError(
            "Error code: 400",
            body={
                "error": {
                    "type": "exceed_context_size_error",
                    "n_prompt_tokens": 9030,
                    "n_ctx": 8192,
                }
            },
        )

    _patch_model(monkeypatch, _LlamaOverflowModel(messages=iter([])))
    runner = AgentRunner(checkpointer=InMemorySaver())

    with caplog.at_level(logging.WARNING):
        await _events(
            runner,
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="eoverflow4",
        )

    records = [r for r in caplog.records if "overflow" in r.getMessage().lower()]
    assert len(records) == 1
    message = records[0].getMessage()
    assert records[0].levelno == logging.WARNING
    assert "9030" in message
    assert "8192" in message
    assert message.isascii()


# ===== Pre-tool narration moved to the reasoning (#297) =====
#
# On tool-carrying turns, text the model streams BEFORE its tool call is
# narration (often hallucinated guessing), not the answer. Every hop's answer
# text streams live; the moment the hop's first tool_call_chunk arrives, the
# runner emits ONE ``answer_retracted`` event carrying exactly the answer text
# that hop streamed, which moves it from the answer to the reasoning (the rest
# of that hop streams as ``thinking``). A hop that ends without a tool call is
# the answer and is never retracted.


def _shown(events):
    """What a client shows once every retraction is applied: the answer, and
    the reasoning (``thinking`` events and retracted text, in stream order)."""
    answer, thinking = "", ""
    for e in events:
        if e["t"] == "answer":
            answer += e["text"]
        elif e["t"] == "thinking":
            thinking += e["text"]
        elif e["t"] == "answer_retracted":
            assert answer.endswith(e["text"]), (answer, e["text"])
            answer = answer[: len(answer) - len(e["text"])]
            thinking += e["text"]
    return answer, thinking


_NARRATION = "I believe the answer is around one thousand, let me verify."
_NARRATION_CALL = AIMessage(
    content=_NARRATION,
    tool_calls=[{"name": "calculator", "args": {"expression": "4 + 5"}, "id": "n1"}],
)


class _GatedModel(ToolableFakeChatModel):
    """Streams its first token, then waits for ``gate`` before the rest: a
    runner that held the hop's text until the hop ended never lets the test
    see an answer event while the model is still streaming."""

    gate: ClassVar[asyncio.Event | None] = None

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        first = True
        for chunk in self._stream(messages, stop=stop, run_manager=None, **kwargs):
            if run_manager:
                await run_manager.on_llm_new_token(chunk.message.content, chunk=chunk)
            yield chunk
            if first:
                first = False
                await type(self).gate.wait()


async def test_a_tool_carrying_turn_streams_its_answer_live(monkeypatch):
    """Tools are offered but the model answers directly: its first answer
    token reaches the consumer while the model is still streaming, and the
    events are exactly a zero-tool turn's -- no retraction, nothing as
    thinking."""
    _GatedModel.gate = asyncio.Event()
    _patch_model(
        monkeypatch, _GatedModel(messages=iter([AIMessage(content="Direct answer, no tool.")]))
    )
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = []

    async def consume():
        async for e in runner.astream_text(
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="n-live",
            tools=[calculator],
            compaction_threshold=80,
        ):
            events.append(e)
            if e["t"] == "answer":
                # The model waits for this before its second token.
                _GatedModel.gate.set()

    await asyncio.wait_for(consume(), timeout=10)

    assert [e["t"] for e in events] == ["answer"] * len(events)
    assert _shown(events) == ("Direct answer, no tool.", "")
    assert len(events) > 1


async def test_narration_streams_live_then_is_retracted_before_the_tool_call(monkeypatch):
    """narration + tool_call + tool_result + final answer: the narration streams
    as answer events, then ONE ``answer_retracted`` carrying exactly that text
    comes right before the ``tool_call``; only the final hop stays answer."""
    fake = ToolableFakeChatModel(
        messages=iter([_NARRATION_CALL, AIMessage(content="The result is 9.")])
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="4 + 5 ?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="n-a",
        tools=[calculator],
    )

    kinds = [e["t"] for e in events]
    idx_retracted = kinds.index("answer_retracted")
    assert kinds.count("answer_retracted") == 1
    assert _answers(events[:idx_retracted]) == _NARRATION
    assert events[idx_retracted] == {"t": "answer_retracted", "text": _NARRATION}
    assert kinds[idx_retracted + 1] == "tool_call"
    idx_result = kinds.index("tool_result")
    assert _answers(events[idx_result:]) == "The result is 9."
    assert _shown(events) == ("The result is 9.", _NARRATION)


async def test_tools_bound_no_tool_call_is_never_retracted(monkeypatch):
    """Tools bound but the model answers directly: answer events with the
    exact content, no retraction, nothing as thinking."""
    fake = ToolableFakeChatModel(
        messages=iter([AIMessage(content="Direct answer, no tool needed.")])
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="n-b",
        tools=[calculator],
    )

    assert all(e["t"] == "answer" for e in events)
    assert _shown(events) == ("Direct answer, no tool needed.", "")


async def test_narration_is_not_the_answer_an_empty_final_lacks(monkeypatch):
    """narration + tool result + EMPTY final answer: the narration was
    retracted, so it does not count as answer text -- the model is still
    asked for its answer again."""
    narrating_call = AIMessage(
        content="Maybe around one thousand kilograms.",
        tool_calls=[
            {
                "name": "calculator",
                "args": {"expression": "1240 + 1378 + 1456"},
                "id": "n2",
            }
        ],
    )
    fake = ToolableFakeChatModel(
        messages=iter([narrating_call, AIMessage(content=""), AIMessage(content="4074 kg.")])
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="total ?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="n-c",
        tools=[calculator],
    )

    answer, thinking = _shown(events)
    assert answer.strip() == "4074 kg."
    assert "one thousand" in thinking
    assert {"t": "answer_retracted", "text": "Maybe around one thousand kilograms."} in events
    assert all(ERROR_SENTINEL not in e.get("text", "") for e in events)


async def test_think_tags_inside_narration_no_double_wrapping(monkeypatch):
    """inline ``<think>`` inside a narrating hop: the splitter's thinking flows
    as thinking, and the retraction carries only the answer text the hop
    streamed -- never the tag nor the reasoning inside it."""
    narrating_call = AIMessage(
        content="<think>internal reasoning</think>guessing before the call",
        tool_calls=[{"name": "calculator", "args": {"expression": "4 + 5"}, "id": "n3"}],
    )
    fake = ToolableFakeChatModel(messages=iter([narrating_call, AIMessage(content="Nine.")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="4 + 5 ?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="n-d",
        tools=[calculator],
    )

    retracted = [e for e in events if e["t"] == "answer_retracted"]
    assert retracted == [{"t": "answer_retracted", "text": "guessing before the call"}]
    answer, thinking = _shown(events)
    assert thinking == "internal reasoningguessing before the call"
    assert answer == "Nine."
    for e in events:
        assert "<think>" not in e.get("text", "")
        assert "</think>" not in e.get("text", "")


async def test_zero_tool_turn_event_stream_unchanged(monkeypatch):
    """regression guard: a zero-tool turn streams answer events immediately,
    token by token, exactly as before."""
    fake = ToolableFakeChatModel(messages=iter([AIMessage(content="One two three")]))
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="n-e",
        tools=[],
    )

    assert events == [
        {"t": "answer", "text": "One"},
        {"t": "answer", "text": " "},
        {"t": "answer", "text": "two"},
        {"t": "answer", "text": " "},
        {"t": "answer", "text": "three"},
    ]


async def test_each_hop_retracts_only_its_own_narration(monkeypatch):
    """two tool rounds then a final answer: each hop retracts exactly the
    narration it streamed, right before its own tool_call; the final answer is
    intact and never retracted."""
    call_1 = AIMessage(
        content="First guess, checking.",
        tool_calls=[{"name": "calculator", "args": {"expression": "1 + 1"}, "id": "m1"}],
    )
    call_2 = AIMessage(
        content="Second guess, checking again.",
        tool_calls=[{"name": "calculator", "args": {"expression": "2 + 2"}, "id": "m2"}],
    )
    fake = ToolableFakeChatModel(
        messages=iter([call_1, call_2, AIMessage(content="Final answer.")])
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="sum things",
        system_prompt="s",
        params=_PARAMS,
        thread_id="n-f",
        tools=[calculator],
    )

    kinds = [e["t"] for e in events]
    retractions = [i for i, k in enumerate(kinds) if k == "answer_retracted"]
    assert [events[i]["text"] for i in retractions] == [
        "First guess, checking.",
        "Second guess, checking again.",
    ]
    assert all(kinds[i + 1] == "tool_call" for i in retractions)
    idx_result_1 = kinds.index("tool_result")
    assert retractions[0] < idx_result_1 < retractions[1]
    idx_result_2 = kinds.index("tool_result", idx_result_1 + 1)
    assert "answer_retracted" not in kinds[idx_result_2:]
    assert _shown(events) == (
        "Final answer.",
        "First guess, checking.Second guess, checking again.",
    )


# ===== One-shot stream (#266) — thinking must never reach the title =====


class _OneShotStreamModel:
    """astream-only stub replaying EXACT scripted chunks.

    ``ToolableFakeChatModel`` re-tokenizes content on whitespace, which cannot
    pin a ``<think>`` tag split across chunk boundaries; this stub yields each
    scripted delta verbatim as a chunk object exposing ``.text``.
    """

    def __init__(self, chunks):
        self._chunks = chunks

    async def astream(self, messages):
        for text in self._chunks:
            yield SimpleNamespace(text=text)


async def _collect_oneshot(monkeypatch, chunks):
    monkeypatch.setattr(
        runner_module, "build_chat_model", lambda llm, **kw: _OneShotStreamModel(chunks)
    )
    runner = AgentRunner(checkpointer=None)
    out = [
        t
        async for t in runner.astream_oneshot(
            llm=_Llm(), prompt_text="Title this", temperature=0.5, top_p=0.9, max_tokens=12
        )
    ]
    return "".join(out)


async def test_oneshot_strips_think_block_spanning_chunks(monkeypatch):
    # #266: inline reasoning is stripped; only the answer (the title) streams out.
    collected = await _collect_oneshot(
        monkeypatch, ["<think>reasoning", " more</think>", "Nice Title"]
    )
    assert collected == "Nice Title"


async def test_oneshot_unclosed_think_collects_to_empty(monkeypatch):
    # #266: a thinking model that burns the whole 12-token budget inside an
    # unclosed <think> yields NOTHING (caller falls back to the default title)
    # instead of the literal tag.
    collected = await _collect_oneshot(monkeypatch, ["<think>budget burned entirely"])
    assert collected == ""


async def test_oneshot_without_think_tags_passes_through(monkeypatch):
    collected = await _collect_oneshot(monkeypatch, ["A Plain", " Title"])
    assert collected == "A Plain Title"


async def test_oneshot_requests_thinking_suppression(monkeypatch):
    # #266: one-shot calls ask the engine to disable thinking at the chat
    # template level; the splitter is only the safety net.
    captured = {}

    def _capture(llm, **kw):
        captured.update(kw)
        return _OneShotStreamModel(["T"])

    monkeypatch.setattr(runner_module, "build_chat_model", _capture)
    runner = AgentRunner(checkpointer=None)
    async for _ in runner.astream_oneshot(
        llm=_Llm(), prompt_text="p", temperature=0.5, top_p=0.9, max_tokens=12
    ):
        pass
    assert captured.get("disable_thinking") is True


# ---------------------------------------------------------------------------
# #388: per-model sampling on the ChatOpenAI path. The zero-diff guard comes
# first: a row without hints must produce the EXACT request body the #129 eval
# campaign validated (kwargs + extra_body byte-identical to today's).
# ---------------------------------------------------------------------------
from src.database.generation_hints import resolve_sampling_defaults  # noqa: E402


class _HintedLlm(_Llm):
    def __init__(self, **generation_config):
        self.generation_hints = {
            "base_repo": "Qwen/Qwen3-0.6B",
            "generation_config": generation_config,
            "supports_thinking": True,
            "context_length": 40960,
            "captured_at": "d",
        }


def test_build_chat_model_zero_diff_for_a_row_without_hints(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _IdentityEngine)
    today = build_chat_model(ModelRef.of(_Llm()), temperature=0.3, top_p=0.8, max_tokens=55)
    resolved = build_chat_model(
        ModelRef.of(_Llm()),
        temperature=0.3,
        top_p=0.8,
        max_tokens=55,
        sampling=resolve_sampling_defaults(_Llm()),
    )
    assert (
        resolved.extra_body
        == today.extra_body
        == {"repetition_penalty": 1.1, "repetition_context_size": 64}
    )
    assert (
        (resolved.temperature, resolved.top_p, resolved.max_tokens)
        == (today.temperature, today.top_p, today.max_tokens)
        == (0.3, 0.8, 55)
    )
    assert resolved.model_kwargs == today.model_kwargs


def test_build_chat_model_sends_optional_keys_only_when_the_profile_defines_them(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _IdentityEngine)
    llm = _HintedLlm(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)
    chat = build_chat_model(
        ModelRef.of(llm),
        temperature=0.6,
        top_p=0.95,
        max_tokens=55,
        sampling=resolve_sampling_defaults(llm),
    )
    assert chat.extra_body == {
        "repetition_penalty": 1.1,
        "repetition_context_size": 64,
        "top_k": 20,
        "min_p": 0.0,
    }

    # presence_penalty / repetition_penalty from the profile; no top_k -> absent.
    llm = _HintedLlm(temperature=0.7, presence_penalty=1.5, repetition_penalty=1.05)
    chat = build_chat_model(
        ModelRef.of(llm),
        temperature=0.7,
        top_p=0.95,
        max_tokens=55,
        sampling=resolve_sampling_defaults(llm),
    )
    assert chat.extra_body == {
        "repetition_penalty": 1.05,
        "repetition_context_size": 64,
        "presence_penalty": 1.5,
    }


def test_build_chat_model_logs_the_resolved_extra_body(monkeypatch, caplog):
    """QA could not verify from the INFO log that a profile's top_k reached the
    server: the "ChatOpenAI built" line must list every extra_body key as sent
    (post-translation, so the wire names appear), ASCII, on the one line."""
    import logging

    monkeypatch.setattr(config, "LLM_Engine", _IdentityEngine)
    llm = _HintedLlm(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)
    with caplog.at_level(logging.INFO, logger="erudi"):
        build_chat_model(
            ModelRef.of(llm),
            temperature=0.6,
            top_p=0.95,
            max_tokens=55,
            sampling=resolve_sampling_defaults(llm),
        )
    (line,) = [r.message for r in caplog.records if r.message.startswith("ChatOpenAI built:")]
    assert "temperature=0.6" in line and "max_tokens=55" in line
    assert "extra_body=" in line
    for key in ("repetition_penalty=1.1", "repetition_context_size=64", "top_k=20", "min_p=0.0"):
        assert key in line
    assert "\n" not in line and line.isascii()


def test_build_chat_model_llama_cpp_leaves_optional_names_untouched(monkeypatch, caplog):
    # top_k / min_p / presence_penalty ARE llama-server's own names: the
    # translation renames only the repetition controls, and the INFO line
    # shows the names as sent.
    from src.engines.base_llama_cpp_engine import BaseLlamaCppEngine

    class _LlamaEngine:
        @staticmethod
        def get_model_and_tokenizer(llm_id, link):
            return ({"base_url": "http://127.0.0.1:9090", "alias": f"erudi-{llm_id}"}, {})

        @staticmethod
        def _payload_model_value(handle):
            return handle["alias"]

        _translate_payload_kwargs = BaseLlamaCppEngine._translate_payload_kwargs

    monkeypatch.setattr(config, "LLM_Engine", _LlamaEngine)
    llm = _HintedLlm(temperature=0.6, top_k=20, min_p=0.0, presence_penalty=1.5)
    with caplog.at_level(logging.INFO, logger="erudi"):
        chat = build_chat_model(
            ModelRef.of(llm),
            temperature=0.6,
            top_p=0.95,
            max_tokens=55,
            sampling=resolve_sampling_defaults(llm),
        )
    assert chat.extra_body == {
        "repeat_penalty": 1.1,
        "repeat_last_n": 64,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
    }
    (line,) = [r.message for r in caplog.records if r.message.startswith("ChatOpenAI built:")]
    assert "repeat_penalty=1.1" in line and "repeat_last_n=64" in line


async def test_runner_passes_the_resolved_sampling_to_the_factory(monkeypatch):
    captured = {}

    def _capture(llm, **kw):
        captured.update(kw)
        return ToolableFakeChatModel(messages=iter([AIMessage(content="ok")]))

    monkeypatch.setattr(runner_module, "build_chat_model", _capture)
    llm = _HintedLlm(temperature=0.6, top_k=20)
    runner = AgentRunner(checkpointer=InMemorySaver())
    async for _ in runner.astream_text(
        llm=llm,
        user_message="q",
        system_prompt="s",
        params=_PARAMS,
        thread_id="1",
        compaction_threshold=80,
    ):
        pass
    assert captured["sampling"].top_k == 20
    assert captured["sampling"].source == "base_generation_config"
    # User-facing three still come from GenParams (the conversation row / slider).
    assert (captured["temperature"], captured["top_p"], captured["max_tokens"]) == (0.5, 0.9, 64)


async def test_oneshot_passes_the_resolved_sampling_too(monkeypatch):
    captured = {}

    def _capture(llm, **kw):
        captured.update(kw)
        return _OneShotStreamModel(["T"])

    monkeypatch.setattr(runner_module, "build_chat_model", _capture)
    runner = AgentRunner(checkpointer=None)
    async for _ in runner.astream_oneshot(
        llm=_Llm(), prompt_text="p", temperature=0.5, top_p=0.9, max_tokens=12
    ):
        pass
    assert captured["sampling"].source == "none"


# ---------------------------------------------------------------------------
# Per-request seed on the MLX path: mlx_vlm.server replays DEFAULT_SEED when a
# request carries no ``seed``, so "creativity" had no run-to-run effect on Apple
# Silicon. The factory must let the engine translation stamp a fresh seed into
# extra_body and the "ChatOpenAI built" line must show it.
# ---------------------------------------------------------------------------
from src.engines.mlx_engine import MLX_Engine  # noqa: E402


class _MlxLikeEngine(_IdentityEngine):
    _translate_payload_kwargs = MLX_Engine._translate_payload_kwargs


def test_build_chat_model_mlx_extra_body_carries_a_fresh_seed(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _MlxLikeEngine)
    chats = [
        build_chat_model(ModelRef.of(_Llm()), temperature=0.6, top_p=0.95, max_tokens=55)
        for _ in range(8)
    ]
    assert all(isinstance(chat.extra_body["seed"], int) for chat in chats)
    assert len({chat.extra_body["seed"] for chat in chats}) > 1
    # The repetition controls still ride next to it, untouched.
    assert {k: v for k, v in chats[0].extra_body.items() if k != "seed"} == {
        "repetition_penalty": 1.1,
        "repetition_context_size": 64,
    }


# ===== Dedicated reasoning channel (#554) =====
#
# Both local servers extract chain-of-thought server-side (llama-server's
# default ``--reasoning-format auto``, mlx_vlm.server's native split) and the
# chat client re-attaches it to each streamed chunk as
# ``additional_kwargs["reasoning_content"]``. The runner must surface those
# chunks as ``thinking`` events, count them as stream activity (a
# reasoning-only chunk has empty ``.text``), and turn a stream that ends with
# no answer text into the honest curated turn instead of yielding nothing.
# Fixture shapes mirror the design-phase captures of both engines
# (Qwen3.5-0.8B, 2026-09-14): reasoning-only deltas, a post-tool hop that
# reasons again, and a ``finish_reason=length`` cut mid-reasoning.

import json
from typing import Any

from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk


def _raw_chunk(content="", reasoning=None, finish_reason=None, tool_calls=None):
    """One streamed model chunk as the runner receives it.

    ``reasoning`` rides ``additional_kwargs`` (what ``Erudi_Chat_OpenAI``
    attaches, pinned in test_stream_watchdog.py); ``finish_reason`` rides
    ``generation_info`` -- langchain-core's stream loop folds it into the
    yielded message's ``response_metadata``, which is the path the real client
    relies on (no stamping), so these fixtures exercise it for real.
    """
    return ChatGenerationChunk(
        message=AIMessageChunk(
            content=content,
            additional_kwargs={"reasoning_content": reasoning} if reasoning is not None else {},
            tool_call_chunks=tool_calls or [],
        ),
        generation_info={"finish_reason": finish_reason} if finish_reason else None,
    )


class _RawChunkModel(ToolableFakeChatModel):
    """Streams pre-built ``ChatGenerationChunk`` lists, one list per model hop."""

    hops: Any = None

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield from next(self.hops)


def _raw_chunk_model(*hops):
    return _RawChunkModel(messages=iter([]), hops=iter(list(hops)))


def _calc_tool_call_chunk(expression):
    return [
        {
            "name": "calculator",
            "args": json.dumps({"expression": expression}),
            "id": "call-554",
            "index": 0,
            "type": "tool_call_chunk",
        }
    ]


async def test_reasoning_only_chunks_stream_as_thinking_and_count_as_activity(monkeypatch, caplog):
    """A reasoning-only chunk has empty ``.text``: it must still produce a
    ``thinking`` event, start the first-token clock, and count in the chunk
    total -- the old ``if text:`` guard silently skipped all three."""
    fake = _raw_chunk_model(
        [
            _raw_chunk(reasoning="step one. "),
            _raw_chunk(reasoning="step two."),
            _raw_chunk(content="The answer is 4.", finish_reason="stop"),
        ]
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    with caplog.at_level(logging.INFO, logger="erudi"):
        events = await _events(
            runner,
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="r554-1",
        )

    assert _thinking(events) == "step one. step two."
    assert _answers(events) == "The answer is 4."
    # Activity accounting saw all three chunks, reasoning-only ones included.
    assert any("Agent first token" in r.getMessage() for r in caplog.records)
    (completed,) = [
        r.getMessage() for r in caplog.records if "Agent stream completed" in r.getMessage()
    ]
    assert "chunks=3" in completed


async def test_completed_turn_logs_reasoning_answer_and_finish_reason(monkeypatch, caplog):
    """#554 telemetry: the end-of-turn aggregate line carries the three fields
    that let a field report be attributed (all-reasoning turn? cut? clean stop?).
    INFO fields on the existing line -- no new WARNING anywhere."""
    fake = _raw_chunk_model(
        [
            _raw_chunk(reasoning="12345"),
            _raw_chunk(content="ok!", finish_reason="stop"),
        ]
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    with caplog.at_level(logging.INFO, logger="erudi"):
        await _events(
            runner,
            llm=_Llm(),
            user_message="hi",
            system_prompt="s",
            params=_PARAMS,
            thread_id="r554-2",
        )

    (completed,) = [
        r.getMessage() for r in caplog.records if "Agent stream completed" in r.getMessage()
    ]
    assert "reasoning_chars=5" in completed
    assert "answer_chars=3" in completed
    assert "finish_reason=stop" in completed
    assert completed.isascii()


async def test_post_tool_hop_reasoning_reaches_the_trace_on_both_sides(monkeypatch):
    """Post-tool hop (design capture ``tools2``): the prompt reopens the
    thinking block on every hop and the server extracts it again. Reasoning
    streamed BEFORE the tool call and AFTER the tool result must both reach
    the trace as ``thinking`` events, and the answer must stay clean."""
    fake = _raw_chunk_model(
        [
            _raw_chunk(reasoning="I should compute this. "),
            _raw_chunk(content="", tool_calls=_calc_tool_call_chunk("2 + 2")),
        ],
        [
            _raw_chunk(reasoning="The tool says 4. "),
            _raw_chunk(content="The answer is 4.", finish_reason="stop"),
        ],
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="2 + 2 ?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="r554-3",
        tools=[calculator],
    )

    assert _thinking(events) == "I should compute this. The tool says 4. "
    assert _answers(events) == "The answer is 4."
    kinds = [e["t"] for e in events]
    # Hop-1 reasoning precedes the tool call; hop-2 reasoning follows the
    # tool result; the final answer comes last.
    assert kinds.index("thinking") < kinds.index("tool_call") < kinds.index("tool_result")
    second_thinking = max(i for i, k in enumerate(kinds) if k == "thinking")
    assert kinds.index("tool_result") < second_thinking < kinds.index("answer")
    assert ERROR_SENTINEL not in _answers(events)


async def test_all_reasoning_length_cut_yields_the_curated_length_turn(monkeypatch):
    """Design capture ``cut`` (finish_reason=length, zero content deltas): the
    trace keeps every thinking event, the turn ends with the curated ``length``
    line as a NORMAL answer (never the sentinel -- a sentinel would drop the
    trace at persistence), and the thread state carries the curated line
    instead of an empty assistant message."""
    saver = InMemorySaver()
    fake = _raw_chunk_model(
        [
            _raw_chunk(reasoning="Okay, the user asks about X. "),
            _raw_chunk(reasoning="Let me start by", finish_reason="length"),
        ]
    )
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=saver)

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="r554-4",
    )

    assert _thinking(events) == "Okay, the user asks about X. Let me start by"
    answers = [e for e in events if e["t"] == "answer"]
    assert [a["text"] for a in answers] == [curated_text("empty_answer_length")]
    assert ERROR_SENTINEL not in _answers(events)
    # Thread state: the empty assistant message is replaced by the curated
    # line, so the next turn's template never replays an empty turn.
    tup = saver.get_tuple({"configurable": {"thread_id": "r554-4"}})
    msgs = tup.checkpoint["channel_values"]["messages"]
    assert str(msgs[-1].text) == curated_text("empty_answer_length")
    assert not any(m.type == "ai" and not str(m.text).strip() for m in msgs)


async def test_an_answer_with_no_room_left_says_so_and_the_model_knows(monkeypatch):
    """finish_reason=length after some text: a line under the answer, translated
    from its kind, and the answer marked as cut in the thread."""
    fake = _raw_chunk_model([_raw_chunk(content="One, two, thr", finish_reason="length")])
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=InMemorySaver())
    events = await _events(
        runner,
        llm=_Llm(),
        user_message="Count",
        system_prompt="s",
        params=_PARAMS,
        thread_id="long",
    )
    line = events[-1]
    assert line["curated_error"]["kind"] == "answer_too_long" and "curated" not in line
    assert line["text"] == f"\n\n{line['curated_error']['text']}"
    kept = await runner._committed_messages({"configurable": {"thread_id": "long"}})
    assert (kept[-1].type, kept[-1].content) == ("ai", "One, two, thr")
    assert kept[-1].additional_kwargs.get(runner_module.CUT_ANSWER_KWARG) is True


async def test_stop_with_no_answer_yields_the_curated_stop_turn(monkeypatch):
    """The other wording: the model closed its turn (finish_reason=stop) with
    thinking but no answer -- a different failure, a different honest line."""
    saver = InMemorySaver()
    fake = _raw_chunk_model([_raw_chunk(reasoning="hmm.", finish_reason="stop")])
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=saver)

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="r554-5",
    )

    assert _thinking(events) == "hmm."
    answers = [e for e in events if e["t"] == "answer"]
    assert [a["text"] for a in answers] == [curated_text("empty_answer_stop")]
    assert ERROR_SENTINEL not in _answers(events)
    tup = saver.get_tuple({"configurable": {"thread_id": "r554-5"}})
    msgs = tup.checkpoint["channel_values"]["messages"]
    assert str(msgs[-1].text) == curated_text("empty_answer_stop")


async def test_the_curated_turn_keeps_the_replaced_messages_usage_and_stamp():
    """The empty answer is replaced in place by a copy: same id, and the usage
    and request stamp of the call it answered survive (still a measurement)."""
    empty = AIMessage(
        content="",
        id="empty-1",
        usage_metadata={"input_tokens": 900, "output_tokens": 3, "total_tokens": 903},
        response_metadata={"erudi_request_est": 1000, "erudi_request_first_hop": True},
    )
    updates = []

    async def aget_state(config):
        return SimpleNamespace(values={"messages": [HumanMessage("q"), empty]})

    async def aupdate_state(config, values, as_node=None):
        updates.append(values["messages"][0])

    agent = SimpleNamespace(aget_state=aget_state, aupdate_state=aupdate_state)

    await AgentRunner()._write_curated_empty_turn(agent, {}, "curated line")

    (written,) = updates
    assert written.id == "empty-1"
    assert written.content == "curated line"
    assert written.usage_metadata["input_tokens"] == 900
    # Its output count would be the replaced generation's (a 20k-token
    # whitespace loop): the curated line is not that, so none is exact.
    assert written.usage_metadata["output_tokens"] == 0
    assert written.usage_metadata["total_tokens"] == 900
    assert written.response_metadata["erudi_request_est"] == 1000


async def test_a_stop_while_the_answer_is_asked_for_again_leaves_a_cut_answer(monkeypatch):
    """The empty message ended by itself (``stop``); the one that follows did
    not: stopped mid-way, it is stored as cut."""
    saver = InMemorySaver()
    fake = _raw_chunk_model(
        [_raw_chunk(tool_calls=_calc_tool_call_chunk("2 + 2"), finish_reason="tool_calls")],
        [_raw_chunk(reasoning="It is four.", finish_reason="stop")],
        [_raw_chunk(content="It "), _raw_chunk(content="is four.", finish_reason="stop")],
    )
    _patch_model(monkeypatch, fake)
    stream = AgentRunner(checkpointer=saver).astream_text(
        llm=_Llm(),
        user_message="2 + 2 ?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="r90-stop",
        compaction_threshold=80,
        tools=[calculator],
    )
    async for event in stream:
        if event["t"] == "answer":
            await stream.aclose()
            break

    tup = saver.get_tuple({"configurable": {"thread_id": "r90-stop"}})
    last = tup.checkpoint["channel_values"]["messages"][-1]
    assert last.text.strip() == "It"
    assert last.additional_kwargs.get(runner_module.CUT_ANSWER_KWARG) is True


async def test_curated_turn_state_is_written_before_the_event_is_emitted(monkeypatch):
    """A client that disconnects right after receiving the curated event closes
    the generator at that yield -- nothing after it runs. The thread-state
    write must therefore happen BEFORE the yield, or SQL (persisted by the
    service's finally) and the checkpointer silently diverge."""
    saver = InMemorySaver()
    fake = _raw_chunk_model([_raw_chunk(reasoning="hmm.", finish_reason="stop")])
    _patch_model(monkeypatch, fake)
    runner = AgentRunner(checkpointer=saver)

    stream = runner.astream_text(
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="r554-7",
        compaction_threshold=80,
    )
    async for event in stream:
        if event["t"] == "answer" and event["text"] == curated_text("empty_answer_stop"):
            # The disconnecting client: the curated event was delivered, then
            # the connection died. Close the generator right here.
            await stream.aclose()
            break

    tup = saver.get_tuple({"configurable": {"thread_id": "r554-7"}})
    msgs = tup.checkpoint["channel_values"]["messages"]
    assert str(msgs[-1].text) == curated_text("empty_answer_stop")


def test_curated_empty_answer_messages_are_one_ascii_line_without_the_sentinel():
    """Decisions (#554, final): impersonal English, ASCII, single line, never
    the ERROR sentinel (the frontend would render red and services would drop
    the trace), and the ``length`` wording never names the removed Max Tokens
    control."""
    for message in (
        curated_text("empty_answer_length"),
        curated_text("empty_answer_stop"),
    ):
        assert message.isascii()
        assert "\n" not in message
        assert ERROR_SENTINEL not in message
        assert " I " not in f" {message} "  # impersonal: no first person
    assert "Max Tokens" not in curated_text("empty_answer_length")
    assert curated_text("empty_answer_length") != curated_text("empty_answer_stop")


# ============ Compaction trigger + memory warning ============


@pytest.mark.parametrize("window", [None, 0, True, 4096.0])
def test_summarization_triggers_without_a_window_fall_back_to_the_message_count(window):
    """No known working window (``None``, non-positive, a bool, not an int):
    the message clause is the only trigger left, without which the
    conversation would grow until every turn overflows."""
    assert runner_module.SUMMARY_TRIGGER_MESSAGES == 20
    assert runner_module.summarization_triggers(window, 80) == [("messages", 20)]


def test_summarization_triggers_clamps_a_tiny_window_to_at_least_one():
    # int(0.8 * 1) == 0; the token signal must never be a non-positive count.
    assert runner_module.summarization_triggers(1, 80) == [("tokens", 1)]


# The compaction trigger is now sized from the ONE canonical working window
# (``min(allocated, memory_ceiling)`` over the known candidates), folded at the
# call site by ``canonical_working_window`` and handed in as a single value.
# These pin the fold + trigger together, exactly as ``_build_middleware`` runs
# them.


def _compaction_tokens(allocated, memory):
    # The token trigger the production fold gives: ``_fold_windows`` clamps a
    # known memory ceiling and folds it with the allocated window, then
    # ``summarization_triggers`` takes 80 % of the working window.
    budget = SimpleNamespace(tokens_at_ceiling=lambda: memory) if memory is not None else None
    _, working = AgentRunner._fold_windows(allocated, budget)
    triggers = dict(runner_module.summarization_triggers(working, 80))
    return triggers.get("tokens")


def test_compaction_matches_the_old_min_formula_when_memory_does_not_bite():
    # memory_ceiling >= allocated: the new int(0.8 * working) MUST equal the old
    # min(int(0.8 * allocated), memory_ceiling) exactly.
    allocated, memory = 10000, 12000
    old = min(int(0.8 * allocated), memory)

    assert _compaction_tokens(allocated, memory) == old == 8000


def test_compaction_without_a_memory_ceiling_is_the_allocated_window():
    assert _compaction_tokens(10000, None) == int(0.8 * 10000) == 8000


def test_compaction_with_no_window_but_a_memory_ceiling_triggers_on_memory():
    assert _compaction_tokens(None, 5000) == int(0.8 * 5000) == 4000


def test_compaction_fires_asap_when_the_fixed_part_fills_the_budget():
    # A non-positive ceiling means the model's fixed part alone already fills
    # the memory budget. The call site clamps it up to 1, so the working window is 1 and
    # compaction fires as early as it can. The clamp is on the compaction path
    # only; the output budget keeps sizing from the allocated window there.
    assert _compaction_tokens(10000, -3) == 1
    assert _compaction_tokens(10000, 0) == 1
    assert _compaction_tokens(None, -3) == 1


def test_build_middleware_triggers_on_80_percent_of_the_memory_folded_window(monkeypatch):
    from langchain.agents.middleware import SummarizationMiddleware

    monkeypatch.setattr(_FakeEngine, "effective_context_tokens", classmethod(lambda cls: 10000))
    # Memory bites (5000 < 10000): the working window is the 5000 ceiling, and
    # compaction fires at 80 % of it -- int(0.8 * 5000) == 4000, earlier than
    # the ceiling itself (the safe direction).
    budget = SimpleNamespace(tokens_at_ceiling=lambda: 5000)
    built = AgentRunner()._build_middleware(
        ToolableFakeChatModel(messages=iter([])), budget, compaction_threshold=80
    )
    mw = next(m for m in built if isinstance(m, SummarizationMiddleware))
    assert mw.trigger == [("tokens", 4000)]


def test_build_middleware_keeps_the_compact_asap_net_on_weights_overflow(monkeypatch):
    # The fixed part alone already exceeds the ceiling: tokens_at_ceiling comes back
    # non-positive. The call site clamps it up to 1 so the trigger is ("tokens",
    # 1) -- compact ASAP, exactly as before PR3.1.
    from langchain.agents.middleware import SummarizationMiddleware

    monkeypatch.setattr(_FakeEngine, "effective_context_tokens", classmethod(lambda cls: 10000))
    budget = SimpleNamespace(tokens_at_ceiling=lambda: -3)
    built = AgentRunner()._build_middleware(
        ToolableFakeChatModel(messages=iter([])), budget, compaction_threshold=80
    )
    mw = next(m for m in built if isinstance(m, SummarizationMiddleware))
    assert mw.trigger == [("tokens", 1)]


def test_build_middleware_without_window_or_budget_falls_back_to_the_message_pair():
    from langchain.agents.middleware import SummarizationMiddleware

    built = AgentRunner()._build_middleware(
        ToolableFakeChatModel(messages=iter([])), compaction_threshold=80
    )
    mw = next(m for m in built if isinstance(m, SummarizationMiddleware))
    assert mw.trigger == [("messages", 20)]
    assert mw.keep == ("messages", 10)


class _StubBudget:
    """Accounting stub: a memory ceiling in tokens plus fixed byte figures;
    records the token count every footprint is computed for."""

    def __init__(self, ceiling, conversation_bytes=1234, weights_bytes=10000):
        self._ceiling = ceiling
        self._bytes = conversation_bytes
        self.weights_bytes = weights_bytes
        self.footprint_calls = []

    def footprint_bytes(self, conversation_tokens):
        self.footprint_calls.append(conversation_tokens)
        return self._bytes + self.weights_bytes

    def used_fraction(self, conversation_tokens):
        return 0.5

    def tokens_at_ceiling(self):
        return self._ceiling


def _patch_budget(monkeypatch, budget, *, memory_bound=None):
    monkeypatch.setattr(
        runner_module, "MemoryBudget", SimpleNamespace(from_engine=lambda engine: budget)
    )
    monkeypatch.setattr(_FakeEngine, "memory_bound_tokens", classmethod(lambda cls: memory_bound))


async def test_memory_warning_emitted_once_after_the_answer(monkeypatch):
    """Memory binds and even the projected next request fills 85 % of the
    working window (a 10-token ceiling): ONE ``memory_warning`` event, after
    the answer events, carrying the footprint the copy quotes and nothing
    else."""
    fake = ToolableFakeChatModel(messages=iter([AIMessage(content="hello")]))
    _patch_model(monkeypatch, fake)
    stub = _StubBudget(ceiling=10)
    _patch_budget(monkeypatch, stub, memory_bound=4096)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="mw1",
    )

    warnings = [e for e in events if e["t"] == "memory_warning"]
    # The copy quotes conversation + model: KV bytes plus the weights.
    assert warnings == [{"t": "memory_warning", "reason": "bound", "footprint_bytes": 1234 + 10000}]
    last_answer = max(i for i, e in enumerate(events) if e["t"] == "answer")
    assert events.index(warnings[0]) > last_answer
    assert len(stub.footprint_calls) == 1 and stub.footprint_calls[0] > 0


async def test_no_memory_warning_when_compaction_could_restore_the_margin(monkeypatch):
    """[M1] The middleware only compacts on the NEXT turn's before_model, so
    the honest question at end of turn is: would compaction down to the
    keep-tail bring the next request under 85 % of the working window? Here
    the CURRENT size is over it but the projected keep-tail is comfortably
    under -> no warning (compaction will save this conversation; warning now
    would flicker for one turn)."""
    from langchain.agents import create_agent

    # A long answer lifts the thread past 85 % of the window after this
    # turn's compaction check (at 80 %, before the model) already passed.
    long_answer = "y" * 12_000
    fake = ToolableFakeChatModel(messages=iter([AIMessage(content=long_answer)]))
    _patch_model(monkeypatch, fake)
    stub = _StubBudget(ceiling=16_000)
    _patch_budget(monkeypatch, stub, memory_bound=16_000)
    seen = []
    project = AgentRunner._project_next_request

    async def _spy(self, *args, **kwargs):
        result = await project(self, *args, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(AgentRunner, "_project_next_request", _spy)
    checkpointer = InMemorySaver()
    # 18 alternating messages ending with an answer (under 80 % of the
    # window, so this turn compacts nothing; the projection keeps the tail).
    seed = [
        (HumanMessage if i % 2 == 0 else AIMessage)("x" * 2000, id=f"seed{i}") for i in range(18)
    ]
    probe = create_agent(
        ToolableFakeChatModel(messages=iter([])), tools=[], checkpointer=checkpointer
    )
    await probe.aupdate_state(
        {"configurable": {"thread_id": "mw5"}}, {"messages": seed}, as_node="model"
    )
    runner = AgentRunner(checkpointer=checkpointer)

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="mw5",
    )
    assert "".join(e["text"] for e in events if e["t"] == "answer") == long_answer
    assert not any(e["t"] == "memory_warning" for e in events)
    # Decided on the projected keep-tail, not on the current size.
    projected_tokens, conversation_tokens = seen[0]
    assert conversation_tokens >= 0.85 * 16_000 > projected_tokens > 0


async def test_no_memory_warning_when_the_projection_is_fine(monkeypatch):
    fake = ToolableFakeChatModel(messages=iter([AIMessage(content="hello")]))
    _patch_model(monkeypatch, fake)
    _patch_budget(monkeypatch, _StubBudget(ceiling=16_000), memory_bound=16_000)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="mw2",
    )
    assert not any(e["t"] == "memory_warning" for e in events)


async def test_no_memory_warning_when_the_model_window_binds(monkeypatch):
    # Even a projection far past the working window: nothing bounded the
    # child's window by memory, so memory is not what limits this turn.
    fake = ToolableFakeChatModel(messages=iter([AIMessage(content="hello")]))
    _patch_model(monkeypatch, fake)
    stub = _StubBudget(ceiling=10)
    _patch_budget(monkeypatch, stub, memory_bound=None)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="mw3",
    )
    assert not any(e["t"] == "memory_warning" for e in events)
    assert stub.footprint_calls == []


async def test_no_memory_warning_when_the_accounting_is_off(monkeypatch):
    # A model whose facts are unreadable (no ceiling) never warns.
    fake = ToolableFakeChatModel(messages=iter([AIMessage(content="hello")]))
    _patch_model(monkeypatch, fake)
    _patch_budget(monkeypatch, _StubBudget(ceiling=None), memory_bound=None)
    runner = AgentRunner(checkpointer=InMemorySaver())

    events = await _events(
        runner,
        llm=_Llm(),
        user_message="hi",
        system_prompt="s",
        params=_PARAMS,
        thread_id="mw4",
    )
    assert not any(e["t"] == "memory_warning" for e in events)
