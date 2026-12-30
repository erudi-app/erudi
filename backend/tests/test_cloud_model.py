"""The clients of the cloud providers, against the double of both protocols."""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agents import cloud_model
from src.agents.cloud_model import REASONING_FROM_KWARG, build_cloud_chat_model
from src.agents.reasoning_effort import NO_REASONING_PLAN, EffortPlan
from src.cloud import failures, reachability
from src.cloud.model import CloudModel
from src.core.exceptions import CloudCallException
from tests._provider_mock import KEY, running_provider

pytestmark = pytest.mark.unit

PROTOCOLS = ("openai", "anthropic")
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look something up.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}


@pytest.fixture(autouse=True)
def _nothing_learnt(monkeypatch):
    monkeypatch.setattr(cloud_model, "_given_up", {})
    monkeypatch.setattr(reachability, "_known", {})


@pytest.fixture
def provider():
    with running_provider() as server:
        yield server


def client(provider, protocol, *, model="mock-large", key=KEY, facts=None, **kwargs):
    cloud = CloudModel(
        llm_id=1,
        provider_id=7,
        protocol=protocol,
        base_url=getattr(provider, f"{protocol}_url"),
        secret_name="providers/x",
        provider_name="Mock",
        model=model,
        facts=facts or {},
    )
    return build_cloud_chat_model(cloud, key, **kwargs)


async def answer(model, messages):
    messages = [HumanMessage(messages)] if isinstance(messages, str) else messages
    whole = None
    async for chunk in model.astream(messages):
        whole = chunk if whole is None else whole + chunk
    return whole


def bodies(provider):
    return [r["body"] for r in provider.requests if r["method"] == "POST"]


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_both_protocols_give_the_same_message(provider, protocol):
    said = await answer(client(provider, protocol), "hi [CLOUD:think] [CLOUD:tokens=3]")
    assert said.content == "tok1 tok2 tok3"
    assert said.additional_kwargs == {
        "reasoning_content": "Mock reasoning.",
        REASONING_FROM_KWARG: "7",
    }
    assert said.response_metadata["finish_reason"] == "stop"
    assert said.usage_metadata["input_tokens"] > 0
    assert reachability.known(7) is True


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_a_tool_call_and_its_result(provider, protocol):
    model = client(provider, protocol).bind_tools([TOOL])
    question = HumanMessage('[CLOUD:think] [CLOUD:tool=lookup] [CLOUD:args={"q": "x"}]')
    called = await answer(model, [SystemMessage("Be brief."), question])
    assert [(c["name"], c["args"]) for c in called.tool_calls] == [("lookup", {"q": "x"})]
    assert called.response_metadata["finish_reason"] == "tool_calls"

    history = [
        SystemMessage("Be brief."),
        question,
        AIMessage(
            content=called.content,
            tool_calls=called.tool_calls,
            additional_kwargs=called.additional_kwargs,
        ),
        ToolMessage("found", tool_call_id=called.tool_calls[0]["id"]),
    ]
    assert (await answer(model, history)).content.startswith("tok1")


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_a_conversation_begun_on_a_local_model_goes_on(provider, protocol):
    """What a thread holds: reasoning, a tool round, an empty answer, two
    questions in a row, an image."""
    history = [
        SystemMessage("Be brief."),
        HumanMessage("one"),
        AIMessage("", tool_calls=[{"name": "calculator", "args": {"e": "1"}, "id": "abc:1"}]),
        ToolMessage("1", tool_call_id="abc:1"),
        AIMessage("One.", additional_kwargs={"reasoning_content": "local thoughts"}),
        HumanMessage("stopped"),
        HumanMessage(
            [
                {"type": "text", "text": "and this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            ]
        ),
    ]
    said = await answer(client(provider, protocol).bind_tools([TOOL]), history)
    assert said.content == "tok1 tok2 tok3 tok4 tok5"
    assert "local thoughts" not in json.dumps(bodies(provider))


async def test_what_an_openai_request_holds(provider):
    model = client(
        provider,
        "openai",
        sampling={"temperature": 0.3},
        effort_plan=EffortPlan(level="high", wire_effort="high"),
    )
    await answer(model, "hi")
    (body,) = bodies(provider)
    assert set(body) == {
        "model",
        "messages",
        "stream",
        "stream_options",
        "temperature",
        "reasoning_effort",
    }
    assert (body["temperature"], body["reasoning_effort"]) == (0.3, "high")


async def test_what_an_anthropic_request_holds(provider):
    facts = {
        "max_output_tokens": 8000,
        "context_length": 32000,
        "adaptive_thinking": True,
        "effort_levels": ["low", "medium", "high"],
    }
    model = client(
        provider,
        "anthropic",
        facts=facts,
        sampling={"temperature": 0.3},
        effort_plan=EffortPlan(level="xhigh", wire_effort="xhigh"),
    )
    await answer(model, "hi")
    (body,) = bodies(provider)
    assert set(body) == {
        "model",
        "messages",
        "stream",
        "max_tokens",
        "cache_control",
        "thinking",
        "output_config",
    }
    assert body["max_tokens"] == 8000
    assert body["output_config"] == {"effort": "high"}
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}


async def test_the_output_asked_for_fits_what_is_left_of_the_window(provider):
    facts = {"max_output_tokens": 8000, "context_length": 9000}
    await answer(client(provider, "anthropic", facts=facts), "word " * 3000)
    assert bodies(provider)[0]["max_tokens"] < 7000


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_a_title_is_short_and_asks_for_little_reasoning(provider, protocol):
    model = client(provider, protocol, title=True, effort_plan=NO_REASONING_PLAN)
    await answer(model, "hi")
    (body,) = bodies(provider)
    assert body.get("max_tokens", body.get("max_completion_tokens")) == 2048


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_a_refused_field_is_given_up_for_good(provider, protocol):
    kwargs = dict(
        model="mock-strict",
        sampling={"temperature": 0.3},
        effort_plan=EffortPlan(level="low", wire_effort="low"),
    )
    assert (await answer(client(provider, protocol, **kwargs), "hi")).content
    first = len(bodies(provider))
    assert first > 1
    assert (await answer(client(provider, protocol, **kwargs), "hi")).content
    assert len(bodies(provider)) == first + 1


async def test_a_provider_gets_its_own_reasoning_back(provider):
    model = client(provider, "openai", model="mock-reasoner").bind_tools([TOOL])
    history = [
        HumanMessage("one"),
        AIMessage(
            "One.",
            additional_kwargs={"reasoning_content": "mine", REASONING_FROM_KWARG: "7"},
        ),
        HumanMessage("two"),
        AIMessage(
            "Two.",
            additional_kwargs={"reasoning_content": "another's", REASONING_FROM_KWARG: "8"},
        ),
        HumanMessage("three"),
    ]
    await answer(model, history)
    (body,) = bodies(provider)
    assert [m.get("reasoning_content") for m in body["messages"]] == [None, "mine", None, "", None]


async def test_a_provider_that_wants_the_field_of_a_conversation_it_did_not_begin(provider):
    model = client(provider, "openai", model="mock-reasoner").bind_tools([TOOL])
    history = [HumanMessage("one"), AIMessage("One."), HumanMessage("two")]
    assert (await answer(model, history)).content
    assert [m.get("reasoning_content") for m in bodies(provider)[-1]["messages"]] == [
        None,
        "",
        None,
    ]


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "asked, kind",
    [
        ("[CLOUD:status=429]", failures.RATE_LIMITED),
        ("[CLOUD:status=402]", failures.NO_CREDIT),
        ("[CLOUD:status=529]", failures.OVERLOADED),
        ("[CLOUD:cut]", failures.UNREACHABLE),
        ("[CLOUD:late=overloaded_error]", failures.OVERLOADED),
    ],
)
async def test_failures(provider, protocol, asked, kind):
    with pytest.raises(CloudCallException) as failed:
        await answer(client(provider, protocol), asked)
    assert failed.value.kind == kind
    assert failed.value.__cause__ is None and failed.value.__suppress_context__


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_a_refused_key_is_not_quoted(provider, protocol):
    with pytest.raises(CloudCallException) as failed:
        await answer(client(provider, protocol, key="sk-wrong-key-123456"), "hi")
    assert failed.value.kind == failures.KEY_REFUSED
    assert "sk-wrong-key-123456" not in failed.value.message


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_images_a_model_does_not_read(provider, protocol):
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    message = HumanMessage([{"type": "text", "text": "what is it?"}, picture])
    with pytest.raises(CloudCallException) as failed:
        await answer(client(provider, protocol, model="mock-blind"), [message])
    assert failed.value.kind == failures.IMAGES_REFUSED


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_a_provider_that_declines(provider, protocol):
    said = await answer(client(provider, protocol), "[CLOUD:decline]")
    assert said.content == ""
    assert said.response_metadata["finish_reason"] == "content_filter"


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_stop_closes_the_answer_at_the_provider(provider, protocol):
    heard = asyncio.Event()

    async def listen():
        async for chunk in client(provider, protocol).astream([HumanMessage("[CLOUD:hold]")]):
            if chunk.content:
                heard.set()

    task = asyncio.create_task(listen())
    await asyncio.wait_for(heard.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(provider.left.wait, 5)


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_nothing_of_the_users_environment_leaves(provider, protocol, monkeypatch):
    for name in ("OPENAI", "ANTHROPIC"):
        monkeypatch.setenv(f"{name}_API_KEY", "sk-from-the-environment")
        monkeypatch.setenv(f"{name}_CUSTOM_HEADERS", "X-Company: secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-from-the-environment")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-secret")
    await answer(client(provider, protocol), "hi")
    headers = {k.lower(): v for k, v in provider.requests[0]["headers"].items()}
    assert set(headers) <= {
        "host",
        "accept",
        "accept-encoding",
        "connection",
        "content-type",
        "content-length",
        "authorization",
        "x-api-key",
        "anthropic-version",
        "user-agent",
    }
    assert headers["authorization"] == f"Bearer {KEY}"
    assert "environment" not in json.dumps(headers)
