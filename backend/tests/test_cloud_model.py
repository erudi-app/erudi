"""The clients of the cloud providers, against the double of both protocols."""

import asyncio
import json

import pytest
from langchain_core.load import dumps
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agents import cloud_model
from src.agents.cloud_model import REASONING_FROM_KWARG, build_cloud_chat_model
from src.agents.reasoning_effort import NO_REASONING_PLAN, EffortPlan
from src.cloud import failures, model as cloud_data, reachability
from src.cloud.model import CloudModel
from src.core.exceptions import CloudCallException
from tests._provider_mock import KEY, mock, running_provider

pytestmark = pytest.mark.unit

PROTOCOLS = ("openai", "responses", "anthropic")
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
    monkeypatch.setattr(cloud_model, "_refused", {})
    # The double under its other name: the host whose data says Responses API.
    monkeypatch.setattr(cloud_data, "RESPONSES_HOSTS", ("localhost",))
    monkeypatch.setattr(reachability, "_known", {})


@pytest.fixture
def provider():
    with running_provider() as server:
        yield server


def client(provider, protocol, *, model="mock-large", key=KEY, facts=None, **kwargs):
    spoken = "openai" if protocol == "responses" else protocol
    url = getattr(provider, f"{spoken}_url")
    cloud = CloudModel(
        llm_id=1,
        provider_id=7,
        protocol=spoken,
        base_url=url.replace("127.0.0.1", "localhost") if protocol == "responses" else url,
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
    sealed = said.additional_kwargs.pop("reasoning_items", None)
    assert (sealed is not None) is (protocol == "responses")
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
    # The Responses side of the double refuses "none", as OpenAI's recent models do.
    assert len(bodies(provider)) == (2 if protocol == "responses" else 1)
    body = bodies(provider)[-1]
    assert body.get("max_tokens", body.get("max_output_tokens")) == 2048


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
        ("[CLOUD:cut]", failures.CUT),
        # A server that closes cleanly before the end.
        ("[CLOUD:end]", failures.CUT),
        ("[CLOUD:page]", failures.WRONG_ADDRESS),
        ("[CLOUD:late=overloaded_error]", failures.OVERLOADED),
    ],
)
async def test_failures(provider, protocol, asked, kind):
    model = client(provider, protocol)
    with pytest.raises(CloudCallException) as failed:
        await answer(model, asked)
    assert failed.value.kind == kind
    assert failed.value.__cause__ is None and failed.value.__suppress_context__


async def test_an_answer_that_cannot_be_read_is_a_failure_of_the_provider(
    provider, monkeypatch, caplog
):
    """What the SDK raises on it is no bug of the app."""

    def odd(self, _event):
        raise KeyError("output_index")

    monkeypatch.setattr(cloud_model.Events, "read", odd)
    with pytest.raises(CloudCallException) as failed:
        await answer(client(provider, "responses"), "hi")
    assert failed.value.kind == failures.WRONG_ADDRESS
    assert "cannot be read: KeyError" in caplog.text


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
    assert said.content == (" I cannot help with that." if protocol == "responses" else "")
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
@pytest.mark.parametrize("key", [KEY, None])
async def test_nothing_of_the_users_environment_leaves(protocol, key, monkeypatch):
    names = ("Authorization: Bearer secret", "X-Api-Key: secret", "Host: secret", "X-Org: secret")
    for name in ("OPENAI", "ANTHROPIC"):
        monkeypatch.setenv(f"{name}_API_KEY", "secret")
        monkeypatch.setenv(f"{name}_CUSTOM_HEADERS", "\n".join(names))
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "secret")
    monkeypatch.setenv("OPENAI_ORG_ID", "secret")
    # A proxy sees what goes to this computer or its network: none is used.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    with running_provider(key=key) as provider:
        assert (await answer(client(provider, protocol, key=key), "hi")).content
        headers = {k.lower(): v for k, v in provider.requests[0]["headers"].items()}
    assert "secret" not in json.dumps(headers)
    credentials = {k: v for k, v in headers.items() if k in ("authorization", "x-api-key")}
    if key is None:
        assert credentials == {}
    elif protocol == "anthropic":
        assert credentials == {"authorization": f"Bearer {KEY}", "x-api-key": KEY}
    else:
        assert credentials == {"authorization": f"Bearer {KEY}"}
    assert set(headers) - set(credentials) <= {
        "host",
        "accept",
        "accept-encoding",
        "connection",
        "content-type",
        "content-length",
        "anthropic-version",
        "user-agent",
    }


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_a_client_never_shows_its_key(provider, protocol):
    model = client(provider, protocol)
    await answer(model, "hi")
    for shown in (repr(model), str(model), dumps(model), str(model.__dict__)):
        assert KEY not in shown


HIGH = EffortPlan(level="high", wire_effort="high")


async def test_openai_itself_is_asked_through_the_responses_api(provider):
    """Its chat completions refuse the tools of a model that reasons."""
    provider.openai_rules = True
    with pytest.raises(CloudCallException):
        await answer(client(provider, "openai", effort_plan=HIGH).bind_tools([TOOL]), "hi")
    model = client(provider, "responses", effort_plan=HIGH, sampling={"temperature": 0.3})
    assert (await answer(model.bind_tools([TOOL]), "hi")).content
    body = bodies(provider)[-1]
    assert (body["store"], body["reasoning"]) == (False, {"effort": "high", "summary": "auto"})
    assert (body["include"], body["temperature"]) == (["reasoning.encrypted_content"], 0.3)


def test_which_hosts_are_asked_through_the_responses_api(monkeypatch):
    monkeypatch.undo()
    of = lambda protocol, url: CloudModel(1, 1, protocol, url, None, "", "m").speaks_responses  # noqa: E731
    assert of("openai", "https://api.openai.com/v1")
    # The hosts of the projects whose data stay in one region.
    assert of("openai", "https://eu.api.openai.com/v1") and of(
        "openai", "https://us.api.openai.com"
    )
    assert not of("openai", "https://notapi.openai.com/v1")
    assert not of("openai", "https://api.openai.com.evil.example/v1")
    assert not of("openai", "https://openrouter.ai/api/v1")
    assert not of("anthropic", "https://api.openai.com")


async def test_sealed_reasoning_goes_back_within_its_answer_only(provider):
    """To its own model, with the call it led to; not past the next question,
    where an edit or a compaction may have rewritten what it was about."""
    model = client(provider, "responses").bind_tools([TOOL])
    question = HumanMessage('[CLOUD:think] [CLOUD:tool=lookup] [CLOUD:args={"q": "x"}]')
    called = await answer(model, [question])
    found = ToolMessage("found", tool_call_id=called.tool_calls[0]["id"])
    assert (await answer(model, [question, called, found])).content
    kinds = [item["type"] for item in bodies(provider)[-1]["input"]]
    assert kinds == ["message", "reasoning", "function_call", "function_call_output"]

    def sent(messages, **kwargs):
        other = client(provider, "responses", **kwargs).bind_tools([TOOL])
        payload = other.bound._get_request_payload(messages)
        return "reasoning" in [item["type"] for item in payload["input"]]

    assert sent([question, called, found])
    assert not sent([question, called, found], model="mock-small")
    assert not sent([question, called, found, AIMessage("Done."), HumanMessage("and now?")])


@pytest.mark.parametrize("protocol", ["openai", "responses"])
async def test_a_refused_level_leaves_the_others(provider, protocol):
    """A model that takes only high: what a title is refused is not the
    user's, and what one level is refused is not another's."""
    ask = "hi [CLOUD:effort=high]"
    title = client(provider, protocol, title=True, effort_plan=NO_REASONING_PLAN)
    await answer(title, ask)
    assert cloud_model._refused[(title.cloud.base_url, "mock-large")] == set()

    def efforts():
        return [
            b.get("reasoning_effort") or (b.get("reasoning") or {}).get("effort")
            for b in bodies(provider)
        ]

    low = client(provider, protocol, effort_plan=EffortPlan(level="low", wire_effort="low"))
    await answer(low, ask)
    assert low.effort_changed
    before = len(efforts())
    high = client(provider, protocol, effort_plan=HIGH)
    await answer(high, ask)
    assert efforts()[before:] == ["high"] and not high.effort_changed
    again = client(provider, protocol, effort_plan=EffortPlan(level="low", wire_effort="low"))
    await answer(again, ask)
    assert efforts()[before + 1 :] == [None] and again.effort_changed


@pytest.mark.parametrize(
    "sentence, asked_again",
    [
        ("Invalid schema for function 'x': all fields must include a type", 0),
        # It names one, wrongly: the request without it is refused too.
        ("Unsupported parameter: 'include'", 1),
    ],
)
async def test_only_a_refusal_that_the_field_caused_is_learnt(
    provider, monkeypatch, sentence, asked_again
):
    real = mock.check_responses

    def check(body):
        if "[bad]" in json.dumps(body):
            raise mock.Refusal(400, sentence)
        real(body)

    monkeypatch.setattr(mock, "check_responses", check)
    with pytest.raises(CloudCallException):
        await answer(client(provider, "responses"), "[bad]")
    assert len(bodies(provider)) == 1 + asked_again
    assert (await answer(client(provider, "responses"), "hi")).content
    assert bodies(provider)[-1]["include"] == ["reasoning.encrypted_content"]


async def test_sealed_reasoning_the_provider_cannot_open_is_left_out(provider, monkeypatch):
    monkeypatch.setattr(mock, "_sealed", lambda model: "sealed otherwise")
    items = [{"from": "7:mock-large", "item": {"type": "reasoning", "encrypted_content": "old"}}]
    history = [
        HumanMessage("one"),
        AIMessage(
            "",
            tool_calls=[{"name": "lookup", "args": {}, "id": "a"}],
            additional_kwargs={"reasoning_items": items},
        ),
        ToolMessage("found", tool_call_id="a"),
    ]
    assert (await answer(client(provider, "responses").bind_tools([TOOL]), history)).content
    kinds = [[item["type"] for item in body["input"]] for body in bodies(provider)]
    assert ["reasoning" in sent for sent in kinds] == [True, False]


async def test_two_calls_refused_together_both_go_on(provider):
    calls = [client(provider, "openai", model="mock-strict", effort_plan=HIGH) for _ in range(4)]
    said = await asyncio.gather(*(answer(model, "hi") for model in calls))
    assert all(message.content for message in said)
    before = len(bodies(provider))
    await answer(client(provider, "openai", model="mock-strict", effort_plan=HIGH), "hi")
    assert len(bodies(provider)) == before + 1


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("asked, end", [("declined", "content_filter"), ("long", "length")])
async def test_why_an_answer_stopped(provider, protocol, asked, end):
    said = await answer(client(provider, protocol), f"[CLOUD:{asked}]")
    assert said.content.startswith("tok1 tok2")
    assert said.response_metadata["finish_reason"] == end
