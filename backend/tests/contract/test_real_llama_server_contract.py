"""The full real-server contract of ``llama-server``: the mock suite's
assertions (``test_mock_contract.py``, same test ids, ``_real_servers.SHARED_IDS``)
against the real server on a small trained model, plus what only a trained
model shows (plan #739, 5.4).

The chat server runs with the CPU engine's argv from the wire contract
(``backend/tests/fixtures/wire_contract.json``) on the pinned ``qwen3-0.6b``
GGUF, a reasoning model; the embedding child runs with its own argv, its key
in ``LLAMA_API_KEY``, on the e5 Q8_0 GGUF the installers ship. Beside the
shared assertions:

- the reasoning streams apart from the answer (``reasoning_content``), and no
  reasoning tag reaches the content;
- a tool call is parsed into ``tool_calls`` with its required argument, two
  times in three (a capacity of the model, plan #739 6.16).

Runs where a workflow provides the binary and the models (the engine surface
of a pull request, the tag, a dispatch); skipped otherwise. The inputs and
the command that fetches the models: ``_real_servers.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import warnings
from typing import Any, Dict

import pytest
import requests

from tests._inference_mock import KEY
from tests.contract import _real_servers as real
from tests.contract._assertions import assert_reads, body, events, paths, send
from tests.contract._wire import generator, stored

pytestmark = pytest.mark.integration

ALIAS = "erudi-real"
EMBEDDING_ALIAS = "multilingual-e5-small"
FIXTURES = {"llama-chat": "chat", "llama-embedding": "embedding"}


@pytest.fixture(scope="module")
def given() -> real.Inputs:
    try:
        found = real.inputs(os.environ, real.LLAMA_ENV)
    except real.RealServerSetupError as exc:
        pytest.fail(str(exc), pytrace=False)
    if found is None:
        pytest.skip(real.skip_reason(real.LLAMA_ENV))
    return found


@pytest.fixture(scope="module")
def contract() -> Dict[str, Any]:
    return stored()


def _env(changes: Dict[str, str]) -> Dict[str, str]:
    env = dict(os.environ)
    for name, value in changes.items():
        env[name] = KEY if value == "<api-key>" else value
    return env


def _started(given, contract, server, tmp_path_factory, model: str):
    spawn = contract["spawn"][server]
    port = real.port()
    values = {
        "<llama-server>": str(given.paths["server"]),
        "<model>": str(given.paths[model]),
        "<port>": str(port),
        "<api-key>": KEY,
        "<alias>": ALIAS,
        "<ctx>": str(real.REAL_CTX),
    }
    argv = real.filled(spawn["argv"]["cpu"], values)
    log = tmp_path_factory.mktemp(server) / "llama-server.log"
    try:
        return real.llama_server(argv, _env(spawn["env"]["cpu"]), log, port)
    except real.RealServerSetupError as exc:
        pytest.fail(str(exc), pytrace=False)


@pytest.fixture(scope="module")
def chat(given, contract, tmp_path_factory):
    with _started(given, contract, "llama-chat", tmp_path_factory, "model") as base:
        yield base


def test_the_vision_argv_starts_the_real_server_and_reads_an_image(
    given, contract, tmp_path_factory
):
    """`cpu-vision` (`--mmproj`) on the pinned vision GGUF and its projector:
    the server starts, and answers a turn with an image (the data URL the app
    sends), then the turn whose command showed one (`shown-image`: a user
    message after the tool's result)."""
    from tests.quality.engine.actions import IMAGE_COLORS, png_data_url

    spawn = contract["spawn"]["llama-chat"]
    port = real.port()
    values = {
        "<llama-server>": str(given.paths["server"]),
        "<model>": str(given.paths["vision_model"]),
        "<mmproj>": str(given.paths["mmproj"]),
        "<port>": str(port),
        "<api-key>": KEY,
        "<alias>": ALIAS,
        "<ctx>": str(real.REAL_CTX),
    }
    argv = real.filled(spawn["argv"]["cpu-vision"], values)
    log = tmp_path_factory.mktemp("cpu-vision") / "llama-server.log"
    image = png_data_url(IMAGE_COLORS["red"])
    turn = {
        "model": ALIAS,
        "stream": True,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this image?"},
                    {"type": "image_url", "image_url": {"url": image}},
                ],
            }
        ],
    }
    try:
        with real.llama_server(argv, _env(spawn["env"]["cpu"]), log, port) as base:
            answer = requests.post(
                f"{base}/v1/chat/completions",
                json=turn,
                headers={"Authorization": f"Bearer {KEY}"},
                stream=True,
                timeout=180,
            )
            chunks = events(answer)
            recorded = contract["requests"]["llama-chat"]["shown-image"]
            shown = events(send(base, recorded, ALIAS, stream=True, timeout=180))
    except real.RealServerSetupError as exc:
        pytest.fail(str(exc), pytrace=False)
    assert chunks and chunks[-1].get("usage", {}).get("prompt_tokens", 0) > 0
    assert shown and shown[-1].get("usage", {}).get("prompt_tokens", 0) > 0


@pytest.fixture(scope="module")
def embedding(given, contract, tmp_path_factory):
    with _started(given, contract, "llama-embedding", tmp_path_factory, "embedding") as base:
        yield base


def _model_value(server: str) -> str:
    return EMBEDDING_ALIAS if server == "llama-embedding" else ALIAS


# ------------------------------------------------- the mock suite's assertions


@pytest.mark.parametrize("server", ["llama-chat", "llama-embedding"])
def test_every_route_the_backend_calls_answers(request, contract, server):
    """With the key, each route answers the body the contract records for it;
    without it, 401, except ``/health``."""
    base = request.getfixturevalue(FIXTURES[server])
    bodies = {r["route"]: r for r in contract["requests"].get(server, {}).values()}
    for route in contract["endpoints"][server]:
        recorded = bodies.get(route, {"route": route, "body": None})
        answer = send(base, recorded, _model_value(server), timeout=120)
        assert answer.status_code == 200, (route, answer.text)
        method, path = route.split(" ", 1)
        unauthenticated = requests.request(
            method, base + path, json=body(recorded, "m"), timeout=30
        )
        assert unauthenticated.status_code == (200 if path == "/health" else 401), route


@pytest.mark.parametrize("server", ["llama-chat", "llama-embedding"])
def test_every_body_the_backend_sends_is_answered(request, contract, server):
    base = request.getfixturevalue(FIXTURES[server])
    for name, recorded in contract["requests"][server].items():
        sent = body(recorded, _model_value(server))
        answer = send(base, recorded, _model_value(server), stream=True, timeout=120)
        if isinstance(sent, dict) and sent.get("stream"):
            chunks = events(answer)
            if (sent.get("stream_options") or {}).get("include_usage"):
                assert chunks[-1]["choices"] == [] and "usage" in chunks[-1], name
        else:
            assert answer.status_code == 200, (name, answer.text)
            if server == "llama-embedding":
                assert_reads(answer.json(), contract["reads"]["embeddings"], name)


def test_props_carries_every_field_the_backend_reads(chat, contract):
    props = requests.get(
        f"{chat}/props", headers={"Authorization": f"Bearer {KEY}"}, timeout=10
    ).json()
    assert_reads(props, contract["reads"]["llama-props"], "llama-server's /props")


def _reasoning_turn(contract) -> Dict[str, Any]:
    """The recorded chat turn, room left for the reasoning to start."""
    recorded = json.loads(json.dumps(contract["requests"]["llama-chat"]["chat-turn"]))
    recorded["body"]["max_tokens"] = 96
    return recorded


@pytest.mark.parametrize("server", ["llama-chat"])
def test_a_stream_carries_every_field_the_backend_reads(chat, contract, server):
    """The recorded chat turn on a reasoning model: every path the backend
    reads in a chunk is streamed, the reasoning field it reads first
    (``reasoning_content``) included."""
    chunks = events(send(chat, _reasoning_turn(contract), ALIAS, stream=True, timeout=120))
    seen = set().union(*(paths(chunk) for chunk in chunks))
    reads = set(contract["reads"]["chat-stream-chunk"])
    reads.discard("choices[].delta.reasoning")  # mlx_vlm's own name, a fallback
    assert reads <= seen, sorted(reads - seen)


def test_the_overflow_error_carries_every_field_the_backend_reads(chat, contract):
    """A prompt over the window: the backend's own client and parser read the
    real error, and every field of ``chat-error-body`` is in it."""
    from src.agents.overflow import parse_context_overflow
    from src.engines.cpu_engine import CPU_Engine

    handle = {"base_url": chat, "alias": ALIAS, "model_path": "", "api_key": KEY}
    client = generator().chat_client(CPU_Engine, handle, title=False)
    long_prompt = "hello " * (2 * real.REAL_CTX)

    async def _run() -> None:
        async for _chunk in client.astream([("user", long_prompt)]):
            pass

    with pytest.raises(Exception) as caught:
        asyncio.run(_run())
    overflow = parse_context_overflow(caught.value)
    assert overflow is not None, repr(caught.value)
    assert overflow.prompt_tokens > overflow.context_tokens
    wire = requests.post(
        f"{chat}/v1/chat/completions",
        json={"model": ALIAS, "messages": [{"role": "user", "content": long_prompt}]},
        headers={"Authorization": f"Bearer {KEY}"},
        timeout=60,
    )
    assert wire.status_code == 400
    reads = contract["reads"]["chat-error-body"]
    assert_reads(wire.json(), [p for p in reads if p.startswith("error")], "the overflow")
    assert_reads(
        wire.json()["error"], [p for p in reads if not p.startswith("error")], "the overflow"
    )


# --------------------------------------------- what only a trained model shows


def test_the_reasoning_stays_out_of_the_content(chat, contract):
    chunks = events(send(chat, _reasoning_turn(contract), ALIAS, stream=True, timeout=120))
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
    content = "".join(d.get("content") or "" for d in deltas)
    assert reasoning.strip(), "a reasoning model streamed no reasoning_content"
    assert "<think>" not in content and "</think>" not in content


def test_a_tool_call_is_reported(chat, record_property):
    """Whether the model calls a tool is a capacity (N1's O1 and O6): the
    suite records how many calls the server parsed, and never fails on it."""
    attempts = [
        real.tool_call(chat, ALIAS, {"chat_template_kwargs": {"enable_thinking": False}})
        for _ in range(real.TOOL_ATTEMPTS)
    ]
    parsed = sum(1 for a in attempts if a.ok)
    record_property("tool_calls_parsed", f"{parsed}/{real.TOOL_ATTEMPTS}")
    if parsed < real.TOOL_ATTEMPTS:
        warnings.warn(
            f"tool calls parsed {parsed}/{real.TOOL_ATTEMPTS}: {[a.detail for a in attempts]}"
        )
