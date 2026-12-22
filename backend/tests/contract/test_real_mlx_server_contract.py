"""The full real-server contract of ``mlx_vlm.server``: the mock suite's
assertions (``test_mock_contract.py``, same test ids, ``_real_servers.SHARED_IDS``)
against the real server, chat and embeddings, plus what only a trained model
shows (plan #739, 5.4). Apple Silicon only.

Both children run the way the engine starts them, ``run_mlx_vlm_server`` in a
spawned process, on the wire contract's argv
(``backend/tests/fixtures/wire_contract.json``): the chat child on the pinned
``qwen3-0.6b-mlx`` snapshot, a reasoning model; the embedding child on the e5
snapshot. ``/v1/settings``, ``/v1/cache/reset``, the keyed ``/health`` and
``/v1/embeddings`` are held; ``/props`` is llama-server's, never asked here.
Beside the shared assertions, a tool call is parsed into ``tool_calls`` with
its required argument, two times in three (a capacity of the model).

Runs where a workflow provides the models (the MLX surface of a pull request,
the tag, a dispatch); skipped otherwise. The inputs and the command that
fetches the models: ``_real_servers.py``.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Any, Dict

import pytest
import requests

from tests._helpers import is_mlx_platform
from tests._inference_mock import KEY
from tests.contract import _real_servers as real
from tests.contract._assertions import assert_reads, body, events, paths, send
from tests.contract._wire import stored

pytestmark = pytest.mark.integration

FIXTURES = {"mlx-chat": "chat", "mlx-embedding": "embedding"}


@pytest.fixture(scope="module")
def given() -> real.Inputs:
    try:
        found = real.inputs(os.environ, real.MLX_ENV)
    except real.RealServerSetupError as exc:
        pytest.fail(str(exc), pytrace=False)
    if found is None:
        pytest.skip(real.skip_reason(real.MLX_ENV))
    if not is_mlx_platform():
        pytest.fail("the MLX real-server suite runs on Apple Silicon only", pytrace=False)
    return found


@pytest.fixture(scope="module")
def contract() -> Dict[str, Any]:
    return stored()


def _started(given, contract, server, tmp_path_factory, model: str):
    port = real.port()
    values = {
        "<model>": str(given.paths[model]),
        "<port>": str(port),
        "<api-key>": KEY,
        "<ctx>": str(real.REAL_CTX),
    }
    argv = real.filled(contract["spawn"][server]["argv"]["mlx"], values)
    log = tmp_path_factory.mktemp(server) / "mlx-child.log"
    return real.mlx_server(argv, log, port)


@pytest.fixture(scope="module")
def chat(given, contract, tmp_path_factory):
    try:
        with _started(given, contract, "mlx-chat", tmp_path_factory, "model") as base:
            yield base
    except real.RealServerSetupError as exc:
        pytest.fail(str(exc), pytrace=False)


@pytest.fixture(scope="module")
def embedding(given, contract, tmp_path_factory):
    try:
        with _started(given, contract, "mlx-embedding", tmp_path_factory, "embedding") as base:
            yield base
    except real.RealServerSetupError as exc:
        pytest.fail(str(exc), pytrace=False)


def _model_value(given, server: str) -> str:
    return str(given.paths["embedding" if server == "mlx-embedding" else "model"])


# ------------------------------------------------- the mock suite's assertions


@pytest.mark.parametrize("server", ["mlx-chat", "mlx-embedding"])
def test_every_route_the_backend_calls_answers(request, given, contract, server):
    """With the key, each route answers the body the contract records for it
    (a GET sends none); without it, 401: ``/health`` included."""
    base = request.getfixturevalue(FIXTURES[server])
    bodies = {r["route"]: r for r in contract["requests"].get(server, {}).values()}
    for route in contract["endpoints"][server]:
        recorded = bodies.get(route, {"route": route, "body": None})
        answer = send(base, recorded, _model_value(given, server), timeout=120)
        assert answer.status_code == 200, (route, answer.text)
        method, path = route.split(" ", 1)
        unauthenticated = requests.request(
            method, base + path, json=body(recorded, "m"), timeout=30
        )
        assert unauthenticated.status_code == 401, route


@pytest.mark.parametrize("server", ["mlx-chat", "mlx-embedding"])
def test_every_body_the_backend_sends_is_answered(request, given, contract, server):
    base = request.getfixturevalue(FIXTURES[server])
    for name, recorded in contract["requests"][server].items():
        sent = body(recorded, _model_value(given, server))
        answer = send(base, recorded, _model_value(given, server), stream=True, timeout=120)
        if isinstance(sent, dict) and sent.get("stream"):
            chunks = events(answer)
            if (sent.get("stream_options") or {}).get("include_usage"):
                assert chunks[-1]["choices"] == [] and "usage" in chunks[-1], name
        else:
            assert answer.status_code == 200, (name, answer.text)


def test_settings_carry_every_field_the_backend_reads(chat, given, contract):
    recorded = contract["requests"]["mlx-chat"]["settings"]
    patched = send(chat, recorded, _model_value(given, "mlx-chat")).json()
    current = send(chat, {"route": "GET /v1/settings", "body": None}, "m").json()
    assert_reads(
        {**patched, **current}, contract["reads"]["mlx-settings"], "mlx_vlm's /v1/settings"
    )


def test_embeddings_carry_every_field_the_backend_reads(embedding, given, contract):
    for name, recorded in contract["requests"]["mlx-embedding"].items():
        answer = send(embedding, recorded, _model_value(given, "mlx-embedding")).json()
        assert_reads(answer, contract["reads"]["embeddings"], f"mlx_vlm's {name}")
        vectors = [item["embedding"] for item in answer["data"]]
        assert all(len(vector) == 384 for vector in vectors), name


@pytest.mark.parametrize("server", ["mlx-chat"])
def test_a_stream_carries_every_field_the_backend_reads(chat, given, contract, server):
    """The recorded chat turn on a reasoning model: every path the backend
    reads in a chunk is streamed; ``reasoning`` (mlx_vlm's own name) and
    ``reasoning_content`` (the name the backend reads first) both."""
    recorded = json.loads(json.dumps(contract["requests"]["mlx-chat"]["chat-turn"]))
    recorded["body"]["max_tokens"] = 96
    chunks = events(send(chat, recorded, _model_value(given, server), stream=True, timeout=180))
    seen = set().union(*(paths(chunk) for chunk in chunks))
    reads = set(contract["reads"]["chat-stream-chunk"])
    assert reads <= seen, sorted(reads - seen)


# --------------------------------------------- what only a trained model shows


def test_a_tool_call_is_reported(chat, given, record_property):
    """Whether the model calls a tool is a capacity (N1's O1 and O6): the
    suite records how many calls the server parsed, and never fails on it."""
    attempts = [
        real.tool_call(chat, _model_value(given, "mlx-chat"), {"enable_thinking": False})
        for _ in range(real.TOOL_ATTEMPTS)
    ]
    parsed = sum(1 for a in attempts if a.ok)
    record_property("tool_calls_parsed", f"{parsed}/{real.TOOL_ATTEMPTS}")
    if parsed < real.TOOL_ATTEMPTS:
        warnings.warn(
            f"tool calls parsed {parsed}/{real.TOOL_ATTEMPTS}: {[a.detail for a in attempts]}"
        )
