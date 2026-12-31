"""Reading a provider's models (``src.cloud.listing``), and whether it answers."""

import socket

import httpx
import pytest

from src.cloud import failures, listing, reachability
from src.cloud.listing import ListedModel, list_models, starting_models
from src.core.exceptions import CloudCallException
from tests._provider_mock import KEY, running_provider

pytestmark = pytest.mark.unit


@pytest.fixture
def provider():
    with running_provider() as server:
        yield server


def _nobody() -> str:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{free.getsockname()[1]}/v1"


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
async def test_every_page_is_read(provider, protocol):
    models = await list_models(getattr(provider, f"{protocol}_url"), protocol, KEY)
    assert len(models) == 7
    assert models[0].id == "mock-large" and models[0].released_at == 1_790_000_600
    assert starting_models(models) == [
        "mock-large",
        "mock-small",
        "mock-strict",
        "mock-reasoner",
        "mock-blind",
    ]


async def test_what_an_anthropic_list_says_of_a_model(provider):
    models = {m.id: m for m in await list_models(provider.anthropic_url, "anthropic", KEY)}
    assert models["mock-small"].name == "Mock Small"
    assert models["mock-small"].facts() == {
        "released_at": 1_790_000_500,
        "context_length": 32_000,
        "max_output_tokens": 8_000,
        "images": False,
        "effort_levels": ["low", "medium", "high"],
        "adaptive_thinking": True,
    }


async def test_only_the_key_and_the_plain_headers_leave(provider):
    await list_models(provider.openai_url, "openai", KEY)
    sent = {name.lower() for name in provider.requests[0]["headers"]}
    assert sent <= {
        "host",
        "accept",
        "accept-encoding",
        "connection",
        "authorization",
        "user-agent",
    }
    assert provider.requests[0]["headers"]["User-Agent"] == "Erudi"


async def test_a_refused_key(provider):
    with pytest.raises(CloudCallException) as refused:
        await list_models(provider.openai_url, "openai", "sk-wrong")
    assert refused.value.kind == failures.KEY_REFUSED


async def test_a_provider_without_a_list(provider):
    provider.lists = False
    assert await list_models(provider.openai_url, "openai", KEY) is None


async def test_a_redirect_is_never_followed(provider):
    with running_provider() as elsewhere:
        provider.redirect_to = f"{elsewhere.openai_url}/models"
        with pytest.raises(CloudCallException) as refused:
            await list_models(provider.openai_url, "openai", KEY)
        assert refused.value.kind == failures.UNREACHABLE
        assert elsewhere.requests == []


async def test_nobody_answers():
    with pytest.raises(CloudCallException) as refused:
        await list_models(_nobody(), "openai", None)
    assert refused.value.kind == failures.UNREACHABLE


async def test_a_list_without_end_is_refused(provider, monkeypatch):
    monkeypatch.setattr(listing, "MAX_BYTES", 100)
    with pytest.raises(CloudCallException):
        await list_models(provider.openai_url, "openai", KEY)


@pytest.mark.parametrize(
    "entry, expected",
    [
        # OpenRouter
        (
            {
                "id": "acme/chat",
                "name": "Acme: Chat",
                "created": 1790000000,
                "context_length": 400000,
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "top_provider": {"context_length": 400000, "max_completion_tokens": 128000},
                "supported_parameters": ["tools", "temperature"],
            },
            ListedModel(
                "acme/chat",
                "Acme: Chat",
                True,
                1790000000,
                400000,
                128000,
                images=False,
                tools=True,
            ),
        ),
        # Mistral
        (
            {
                "id": "voxtral",
                "created": 1,
                "max_context_length": 32768,
                "capabilities": {
                    "completion_chat": False,
                    "vision": False,
                    "function_calling": False,
                },
            },
            ListedModel("voxtral", "voxtral", False, 1, 32768, images=False, tools=False),
        ),
        # vLLM, with the date some servers leave at 0
        (
            {"id": "m", "created": 0, "max_model_len": 8192},
            ListedModel("m", "m", context_length=8192),
        ),
        ({"id": "gpt-image-3"}, ListedModel("gpt-image-3", "gpt-image-3", chat=False)),
        ({"id": "evil\nid"}, None),
        ({"id": "x" * 300}, None),
        ({"id": 3}, None),
        ("not an object", None),
    ],
)
def test_the_shapes_services_use(entry, expected):
    assert listing._model_of(entry) == expected


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (204, b"", failures.WRONG_ADDRESS),
        (200, b"<html>Sign in</html>", failures.WRONG_ADDRESS),
        (200, b"[" * 200_000, failures.WRONG_ADDRESS),
        (200, b'{"hello": 1}', None),
        (200, b'{"data": [{"id": "m", "created": 1e999}]}', ["m"]),
    ],
    ids=["nothing", "a page", "too deep", "no list", "an odd date"],
)
async def test_an_odd_answer_is_a_sentence_never_a_crash(monkeypatch, status, body, expected):
    def odd(_library, *_args, **_kwargs):
        answer = httpx.MockTransport(lambda _request: httpx.Response(status, content=body))
        return httpx.AsyncClient(transport=answer)

    monkeypatch.setattr(listing, "async_client", odd)
    if isinstance(expected, str):
        with pytest.raises(CloudCallException) as failed:
            await list_models("http://localhost/v1", "openai", KEY)
        assert failed.value.kind == expected
    else:
        models = await list_models("http://localhost/v1", "openai", KEY)
        assert (models and [m.id for m in models]) == expected


def test_the_newest_models_start_in_the_picker_without_their_dated_copies():
    models = [
        ListedModel("a", "a", released_at=1),
        ListedModel("b", "b", released_at=3),
        ListedModel("b-2026-12-01", "b", released_at=4),
        ListedModel("c", "c", released_at=2, chat=False),
        ListedModel("d-20261201", "d", released_at=2),
    ]
    assert starting_models(models) == ["b", "d-20261201", "a"]


def test_a_list_without_dates_keeps_its_own_order():
    models = [ListedModel(name, name) for name in "zyxwvuts"]
    assert starting_models(models) == ["z", "y", "x", "w", "v"]


async def test_asking_whether_a_provider_answers_sends_no_key(provider, monkeypatch):
    monkeypatch.setattr(reachability, "_known", {})
    await reachability.check([(1, provider.openai_url, "openai"), (2, _nobody(), "openai")])
    assert reachability.known(1) is True and reachability.known(2) is False
    assert reachability.known(3) is None
    assert "Authorization" not in provider.requests[0]["headers"]
