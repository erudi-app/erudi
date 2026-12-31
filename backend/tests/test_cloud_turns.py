"""Turns, titles and compactions on a cloud model (#901): the runner against
the provider double, this computer's engine out of reach."""

import asyncio
import types

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import cloud_model, turn_target
from src.agents.curated_turns import ERROR_SENTINEL
from src.agents.reasoning_effort import plan_reasoning_effort
from src.agents.runner import CUT_ANSWER_USER_NOTE, AgentRunner, GenParams
from src.agents.tools import calculator
from src.cloud import keys, model as cloud_data, reachability
from src.core import config
from src.domains.providers import repository
from tests._provider_mock import KEY, running_provider

pytestmark = pytest.mark.integration

PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


class OutOfReach:
    """This computer's engine: a cloud turn asks it nothing."""

    def __getattr__(self, name):
        raise AssertionError(f"a cloud turn asked the local engine for {name}")


@pytest.fixture(autouse=True)
def _alone(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", OutOfReach())
    monkeypatch.setattr(cloud_model, "_refused", {})
    monkeypatch.setattr(reachability, "_known", {})
    monkeypatch.setattr(keys, "_read", {"providers/k": KEY})


@pytest.fixture
def provider():
    with running_provider() as server:
        yield server


@pytest.fixture
def learnt(monkeypatch):
    facts = {}
    monkeypatch.setattr(repository, "remember_facts", lambda llm_id, f: facts.update(f))
    return facts


def cloud_llm(provider, protocol="openai", model="mock-large", **facts):
    return types.SimpleNamespace(
        id=5,
        name=model,
        local=3,
        link=None,
        type="cloud",
        param_size=None,
        provider_id=7,
        provider_model=model,
        generation_hints=facts,
        provider=types.SimpleNamespace(
            id=7,
            name="Mock & Co",
            protocol=protocol,
            base_url=getattr(provider, f"{protocol}_url"),
            secret_name="providers/k",
        ),
    )


async def turn(runner, llm, question, *, thread="1", tools=None, vision=True, effort="medium"):
    events = []
    async for event in runner.astream_text(
        llm=llm,
        user_message=question,
        system_prompt="Be brief.",
        params=GenParams(temperature=0.2, top_p=0.95, max_tokens=4096),
        thread_id=thread,
        compaction_threshold=80,
        tools=tools,
        supports_vision=vision,
        effort_plan=plan_reasoning_effort(llm, effort),
    ):
        events.append(event)
    return events


def text(events, kind="answer"):
    return "".join(e["text"] for e in events if e["t"] == kind)


def posts(provider):
    return [r["body"] for r in provider.requests if r["method"] == "POST"]


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
async def test_a_turn_with_a_tool(provider, protocol):
    runner = AgentRunner(InMemorySaver())
    question = '[CLOUD:think] [CLOUD:tool=calculator] [CLOUD:args={"expression": "6*7"}]'
    events = await turn(runner, cloud_llm(provider, protocol), question, tools=[calculator])
    kinds = [e["t"] for e in events]
    assert kinds.index("thinking") < kinds.index("tool_call") < kinds.index("tool_result")
    assert "42" in next(e["text"] for e in events if e["t"] == "tool_result")
    assert text(events) == "tok1 tok2 tok3 tok4 tok5"
    # Nothing the user moved: the provider's own settings.
    assert not {"temperature", "top_p", "reasoning_effort"} & set(posts(provider)[0])


async def test_a_conversation_moves_between_providers(provider):
    """The thread holds the same messages whatever wrote them."""
    runner = AgentRunner(InMemorySaver())
    question = '[CLOUD:think] [CLOUD:tool=calculator] [CLOUD:args={"expression": "1+1"}]'
    for protocol in ("anthropic", "openai", "anthropic"):
        events = await turn(runner, cloud_llm(provider, protocol), question, tools=[calculator])
        assert text(events) == "tok1 tok2 tok3 tok4 tok5"
    kept = await runner._committed_messages({"configurable": {"thread_id": "1"}})
    assert [m.type for m in kept] == ["human", "ai", "tool", "ai"] * 3
    assert all(isinstance(m.content, str) for m in kept)


@pytest.mark.parametrize(
    "question, kind",
    [
        ("[CLOUD:status=429]", "cloud_rate_limited"),
        ("[CLOUD:status=402]", "cloud_no_credit"),
        ("[CLOUD:cut]", "cloud_cut"),
        ("[CLOUD:end]", "cloud_cut"),
        ("[CLOUD:page]", "cloud_wrong_address"),
        ("[CLOUD:late=overloaded_error]", "cloud_overloaded"),
        ("[CLOUD:decline]", "cloud_declined"),
    ],
)
async def test_what_the_user_reads_when_it_fails(provider, question, kind, caplog):
    runner = AgentRunner(InMemorySaver())
    llm = cloud_llm(provider)
    events = await turn(runner, llm, question)
    assert events[-1]["curated_error"]["kind"] == kind
    if kind != "cloud_declined":
        assert events[-1]["text"].startswith(ERROR_SENTINEL)
        assert "Mock & Co" in events[-1]["text"]
        assert "request_id" in events[-1]
    assert "Traceback" not in caplog.text and KEY not in caplog.text
    # The conversation goes on.
    assert text(await turn(runner, llm, "again")) == "tok1 tok2 tok3 tok4 tok5"


@pytest.mark.parametrize("protocol", ["openai", "responses", "anthropic"])
@pytest.mark.parametrize("asked", ["cut", "end", "late=overloaded_error"])
async def test_what_came_of_a_cut_answer_is_what_the_model_goes_on_from(
    provider, protocol, asked, monkeypatch
):
    if protocol == "responses":
        monkeypatch.setattr(cloud_data, "RESPONSES_HOSTS", ("127.0.0.1",))
    runner = AgentRunner(InMemorySaver())
    llm = cloud_llm(provider, "anthropic" if protocol == "anthropic" else "openai")
    events = await turn(runner, llm, f"count [CLOUD:{asked}]")
    assert text(events).startswith("tok1 tok2")
    # Details quotes what was said, and nothing was.
    assert events[-1].get("detail") != "The provider could not answer."
    await turn(runner, llm, "go on")
    sent = posts(provider)[-1]
    question, cut, follow = sent.get("messages", sent.get("input"))[-3:]
    assert "count" in str(question) and "tok1 tok2" in str(cut) and ERROR_SENTINEL not in str(sent)
    assert CUT_ANSWER_USER_NOTE in str(follow) and "go on" in str(follow)


@pytest.mark.parametrize(
    "code, kind",
    [
        ("context_length_exceeded", "context_overflow_unsized"),
        ("invalid_prompt", None),
        ("server_error", "cloud_overloaded"),
    ],
)
async def test_an_error_inside_a_responses_stream(provider, learnt, monkeypatch, code, kind):
    monkeypatch.setattr(cloud_data, "RESPONSES_HOSTS", ("127.0.0.1",))
    events = await turn(AgentRunner(InMemorySaver()), cloud_llm(provider), f"[CLOUD:late={code}]")
    assert events[-1].get("curated_error", {}).get("kind") == kind
    assert events[-1]["text"].startswith(ERROR_SENTINEL)


@pytest.mark.parametrize("protocol", ["openai", "responses", "anthropic"])
async def test_an_image_a_tool_returned(provider, protocol, monkeypatch):
    """``look``, and an MCP tool, answer with images: chat completions take
    none in a tool's result."""
    from langchain_core.tools import tool

    @tool
    def show() -> list:
        """Show a picture."""
        return [{"type": "text", "text": "seen"}, PICTURE]

    if protocol == "responses":
        monkeypatch.setattr(cloud_data, "RESPONSES_HOSTS", ("127.0.0.1",))
    llm = cloud_llm(provider, "anthropic" if protocol == "anthropic" else "openai")
    events = await turn(AgentRunner(InMemorySaver()), llm, "[CLOUD:tool=show]", tools=[show])
    assert text(events).startswith("tok1") and "curated_error" not in events[-1]
    assert "iVBORw0KGgo=" in str(posts(provider)[-1])


async def test_a_request_the_provider_refuses_for_its_own_reasons(provider):
    events = await turn(AgentRunner(InMemorySaver()), cloud_llm(provider), "[CLOUD:status=400]")
    assert events[-1]["detail"] == "Mock refusal" and "curated_error" not in events[-1]


async def test_a_key_that_cannot_be_read(provider, monkeypatch, memory_keyring):
    monkeypatch.setattr(keys, "_read", {})
    events = await turn(AgentRunner(InMemorySaver()), cloud_llm(provider), "hi")
    assert [e.get("curated_error", {}).get("kind") for e in events] == ["cloud_key_unavailable"]
    assert provider.requests == []


async def test_a_model_that_reads_no_image_is_remembered(provider, learnt):
    question = [{"type": "text", "text": "what is it?"}, PICTURE]
    runner = AgentRunner(InMemorySaver())
    events = await turn(runner, cloud_llm(provider, model="mock-blind"), question)
    assert events[-1]["curated_error"]["kind"] == "cloud_images_refused"
    assert learnt == {"images": False}
    after = cloud_llm(provider, model="mock-blind", **learnt)
    assert text(await turn(runner, after, "and now?", vision=False)).startswith("tok1")


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "asked, kind", [("long", "answer_too_long"), ("declined", "cloud_stopped")]
)
async def test_an_answer_stopped_short_says_why(provider, protocol, asked, kind):
    runner = AgentRunner(InMemorySaver())
    llm = cloud_llm(provider, protocol)
    events = await turn(runner, llm, f"[CLOUD:{asked}]")
    assert text(events).startswith("tok1 tok2")
    assert events[-1]["curated_error"]["kind"] == kind
    # The model reads, next time, that this answer was cut.
    await turn(runner, llm, "go on")
    assert CUT_ANSWER_USER_NOTE in str(posts(provider)[-1]["messages"][-1])


async def test_a_level_the_model_does_not_take_is_said_once(provider):
    runner = AgentRunner(InMemorySaver())
    llm = cloud_llm(provider)

    async def kinds():
        events = await turn(runner, llm, "hi [CLOUD:effort=low]", thread="effort", effort="high")
        return [e["curated_error"]["kind"] for e in events if "curated_error" in e]

    assert await kinds() == ["cloud_effort_changed"]
    assert await kinds() == []


async def test_a_model_that_calls_no_tool_is_remembered(provider, learnt):
    runner = AgentRunner(InMemorySaver())
    llm = cloud_llm(provider)
    events = await turn(runner, llm, "[CLOUD:notools]", tools=[calculator])
    assert events[-1]["curated_error"]["kind"] == "cloud_tools_refused"
    assert learnt == {"tools": False}
    assert text(await turn(runner, llm, "[CLOUD:notools] again")).startswith("tok1")


async def test_a_window_smaller_than_thought_is_remembered(provider, learnt, monkeypatch):
    def too_long(body):
        raise provider_mock.Refusal(
            400,
            "This model's maximum context length is 4096 tokens. However, your messages "
            "resulted in 5000 tokens.",
            code="context_length_exceeded",
        )

    from tests._provider_mock import mock as provider_mock

    monkeypatch.setattr(provider_mock, "check_openai", too_long)
    events = await turn(AgentRunner(InMemorySaver()), cloud_llm(provider), "word " * 5000)
    assert events[-1]["curated_error"]["kind"] in ("context_overflow", "message_too_long")
    assert learnt == {"context_length": 4096}


async def test_a_long_conversation_is_compacted_by_the_same_model(provider):
    runner = AgentRunner(InMemorySaver())
    llm = cloud_llm(provider, "anthropic", context_length=6000, max_output_tokens=1000)
    events = []
    for _ in range(12):
        events += await turn(runner, llm, "lorem ipsum dolor sit amet " * 60)
    assert "compaction" in [e["t"] for e in events]
    assert not [e for e in events if e["t"] == "answer" and ERROR_SENTINEL in e["text"]]


async def test_a_title(provider):
    llm = cloud_llm(provider)
    pieces = [
        piece
        async for piece in AgentRunner().astream_oneshot(
            llm=llm, prompt_text="[CLOUD:think] title", temperature=1.0, top_p=0.95, max_tokens=12
        )
    ]
    assert "".join(pieces) == "tok1 tok2 tok3 tok4 tok5"
    assert "temperature" not in posts(provider)[0]


async def test_the_context_count_uses_the_providers_window(provider):
    usage = await AgentRunner(InMemorySaver()).acontext_usage(
        llm=cloud_llm(provider, context_length=32_000),
        thread_id="1",
        system_prompt="Be brief.",
        tools=[],
        compaction_threshold=80,
    )
    assert usage["window"]["working"] == 32_000 and usage["window"]["model_loaded"] is True


async def test_stop_in_the_middle_leaves_a_conversation_that_goes_on(provider):
    runner = AgentRunner(InMemorySaver())
    llm = cloud_llm(provider)
    heard = asyncio.Event()

    async def listen():
        async for event in runner.astream_text(
            llm=llm,
            user_message="[CLOUD:hold]",
            system_prompt="",
            params=GenParams(0.2, 0.95, 4096),
            thread_id="1",
            compaction_threshold=80,
        ):
            if event["t"] == "answer":
                heard.set()

    task = asyncio.create_task(listen())
    await asyncio.wait_for(heard.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(provider.left.wait, 5)
    assert text(await turn(runner, llm, "again")).startswith("tok1")


async def test_two_cloud_turns_run_together(provider):
    """Neither waits for the other, nor for this computer's engine."""
    runner = AgentRunner(InMemorySaver())
    held = asyncio.create_task(turn(runner, cloud_llm(provider), "[CLOUD:hold]", thread="1"))
    try:
        done = await asyncio.wait_for(turn(runner, cloud_llm(provider), "hi", thread="2"), 5)
        assert text(done).startswith("tok1") and not held.done()
    finally:
        held.cancel()
        with pytest.raises(asyncio.CancelledError):
            await held


def test_the_target_is_chosen_from_the_row(provider):
    assert isinstance(turn_target.turn_target(cloud_llm(provider)), turn_target.Cloud_Target)
    local = types.SimpleNamespace(id=1, local=1, link="/models/1")
    assert isinstance(turn_target.turn_target(local), turn_target.Local_Target)
