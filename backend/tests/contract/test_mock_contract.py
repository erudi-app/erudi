"""The inference mock implements the engine wire contract.

``tools/inference-mock/mock_server.py`` stands in for ``llama-server``,
``mlx_vlm.server`` and the MLX embedding child in the end-to-end suites; the
embedding double (``tests/fixtures/fake_llama_embedding_server.py``) stands in
for the embedding ``llama-server``. Each is held here to
``backend/tests/fixtures/wire_contract.json``, which the backend's own code
generates (``test_wire_contract.py``):

- every argv of the contract starts the double that replaces its server, in
  the right mode, and the mock accepts no flag that no real spawn passes;
- every route the backend calls answers the body the contract records for it,
  with the key, and refuses without it wherever the real server does;
- every body the backend sends (recorded from its code) is answered;
- every field the backend reads is in what the mock answers, the overflow
  error of ``[MOCK:error=overflow]`` included;
- the wire names of the ``kwargs`` section are the ones the recorded bodies
  carry (no server reports the sampling it applied).

The same assertions run against a real ``llama-server`` in
``test_real_llama_contract.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests

from tests._inference_mock import (
    KEY,
    MAKE_FIXTURE_GGUF,
    MAKE_FIXTURE_MLX,
    MOCK_SERVER,
    free_port,
    load,
    running,
)
from tests.contract._wire import generator, stored

pytestmark = pytest.mark.unit

FIXTURE_DOUBLE = Path(__file__).resolve().parents[1] / "fixtures" / "fake_llama_embedding_server.py"

#: Which double replaces each server of the contract, and in which mode.
MOCK_MODES = {
    "llama-chat": "llama",
    "llama-list-devices": "list-devices",
    "mlx-chat": "mlx",
    "mlx-embedding": "mlx-embeddings",
}


@pytest.fixture(scope="module")
def mock():
    return load(MOCK_SERVER)


@pytest.fixture(scope="module")
def contract() -> Dict[str, Any]:
    return stored()


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> Dict[str, Path]:
    out = tmp_path_factory.mktemp("contract-models")
    vision = load(MAKE_FIXTURE_GGUF).build("vision", out / "gguf")
    return {
        "<model>": next(p for p in vision.glob("*.gguf") if not p.name.startswith("mmproj")),
        "<mmproj>": next(vision.glob("mmproj-*.gguf")),
        "<mlx>": load(MAKE_FIXTURE_MLX).build(out / "mlx"),
    }


def _filled(argv: List[str], models: Dict[str, Path], *, mlx: bool, port: int = 0) -> List[str]:
    """The contract's argv with its placeholders given values; the program
    (``argv[0]``) is left out, the double runs in its place."""
    values = {
        "<model>": str(models["<mlx>"] if mlx else models["<model>"]),
        "<mmproj>": str(models["<mmproj>"]),
        "<port>": str(port),
        "<api-key>": KEY,
        "<alias>": "erudi-1",
        "<ctx>": "4096",
        "<value>": "1",
    }
    return [values.get(item, item) for item in argv[1:]]


def _mock_argvs(contract, models) -> List[tuple]:
    """``(server, variant, argv)`` of every argv the mock replaces."""
    out = []
    for server, mode in MOCK_MODES.items():
        spawn = contract["spawn"][server]
        for variant, argv in spawn["argv"].items():
            full = list(argv) + list(spawn.get("runner_flags", {}).get(variant, []))
            out.append((server, variant, _filled(full, models, mlx=mode.startswith("mlx"))))
    return out


def _flags(argv: List[str]) -> set[str]:
    return {item for item in argv if item.startswith("-") and not item.lstrip("-").isdigit()}


# ---------------------------------------------------------------- the argv


def test_every_contract_argv_starts_the_mock_in_its_mode(mock, contract, models):
    for server, variant, argv in _mock_argvs(contract, models):
        config = mock.parse_argv(argv)
        assert config.mode == MOCK_MODES[server], (server, variant)


def test_the_mock_accepts_no_flag_a_real_spawn_never_passes(mock, contract, models):
    """Its flag tables are exactly the contract's flags, mode by mode (plus
    its own ``--mock-*`` options): a flag Erudi stopped passing leaves the
    mock in the same change."""
    tables = {
        "llama": set(mock.LLAMA_FLAGS),
        "mlx": set(mock.MLX_CHAT_FLAGS),
        "mlx-embeddings": set(mock.MLX_EMBEDDING_FLAGS),
    }
    seen: Dict[str, set] = {mode: set() for mode in tables}
    for server, _variant, argv in _mock_argvs(contract, models):
        mode = MOCK_MODES[server]
        if mode in seen:
            seen[mode] |= _flags(argv)
    for mode, table in tables.items():
        assert table == seen[mode], (
            f"{mode}: the mock accepts {sorted(table - seen[mode])} that no real spawn passes, "
            f"and refuses {sorted(seen[mode] - table)} that one does"
        )


def test_the_mock_only_options_are_its_own(mock, contract):
    every_flag = {
        item
        for spawn in contract["spawn"].values()
        for argv in [*spawn["argv"].values(), *spawn.get("runner_flags", {}).values()]
        for item in argv
    }
    assert not set(mock.MOCK_FLAGS) & every_flag
    assert all(flag.startswith("--mock-") for flag in mock.MOCK_FLAGS)


def _paths(value: Any, prefix: str = "", out: set | None = None) -> set:
    """Every field path of a JSON value, in the contract's notation."""
    out = set() if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            out.add(path)
            _paths(item, path, out)
    elif isinstance(value, list):
        for item in value:
            _paths(item, f"{prefix}[]", out)
    return out


def _assert_reads(answer: Any, reads: List[str], who: str) -> None:
    missing = sorted(set(reads) - _paths(answer))
    assert not missing, f"{who} answers without {missing}, which the backend reads"


def _body(request: Dict[str, Any], model_value: str) -> Any:
    """A body the contract records, with its placeholders given values."""
    if request["body"] is None:
        return None
    text = json.dumps(request["body"])
    for placeholder in ("<alias>", "<model>"):
        text = text.replace(f'"{placeholder}"', json.dumps(model_value))
    return json.loads(text.replace('"<seed>"', "1").replace('"<ctx>"', "4096"))


def _send(base: str, request: Dict[str, Any], model_value: str, **kwargs) -> requests.Response:
    method, path = request["route"].split(" ", 1)
    return requests.request(
        method,
        base + path,
        json=_body(request, model_value),
        headers={"Authorization": f"Bearer {KEY}"},
        timeout=30,
        **kwargs,
    )


def _events(answer: requests.Response) -> List[Any]:
    assert answer.status_code == 200, answer.text
    events = [
        line[len("data: ") :]
        for line in answer.iter_lines(decode_unicode=True)
        if line and line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    return [json.loads(event) for event in events[:-1]]


def test_the_embedding_double_serves_the_embedding_spawn(contract, models):
    """The Windows/Linux embedding child's argv and environment (the key
    travels in ``LLAMA_API_KEY``) start the embedding double, which answers
    every body the contract records for that child."""
    spawn = contract["spawn"]["llama-embedding"]
    port = free_port()
    argv = [
        sys.executable,
        str(FIXTURE_DOUBLE),
        *_filled(spawn["argv"]["cpu"], models, mlx=False, port=port),
    ]
    env = dict(os.environ)
    for name, value in spawn["env"]["cpu"].items():
        env[name] = KEY if value == "<api-key>" else value
    proc = subprocess.Popen(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            assert proc.poll() is None, proc.stderr.read().decode("utf-8", "replace")
            try:
                if requests.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass  # Not listening yet.
            assert time.monotonic() < deadline, "the embedding double never became healthy"
            time.sleep(0.1)
        for name, request in contract["requests"]["llama-embedding"].items():
            answer = _send(base, request, "e5")
            assert answer.status_code == 200, (name, answer.text)
            _assert_reads(answer.json(), contract["reads"]["embeddings"], "the embedding double")
        refused = requests.post(f"{base}/v1/embeddings", json={"input": ["x"]}, timeout=10)
        assert refused.status_code == 401
    finally:
        proc.terminate()
        proc.wait(timeout=30)


# ---------------------------------------------------------- routes and reads


def _server_argv(contract, models, server: str, variant: str) -> List[str]:
    spawn = contract["spawn"][server]
    full = list(spawn["argv"][variant]) + list(spawn.get("runner_flags", {}).get(variant, []))
    return _filled(full, models, mlx=server.startswith("mlx"))


@pytest.mark.parametrize("server", ["llama-chat", "mlx-chat", "mlx-embedding"])
def test_every_route_the_backend_calls_answers(mock, contract, models, server):
    """With the key, each route answers the body the contract records for it
    (a GET sends none); without it, 401, except llama-server's /health."""
    variant = next(iter(contract["spawn"][server]["argv"]))
    bodies = {r["route"]: r for r in contract["requests"].get(server, {}).values()}
    with running(_server_argv(contract, models, server, variant)) as (_srv, base):
        for route in contract["endpoints"][server]:
            request = bodies.get(route, {"route": route, "body": None})
            answer = _send(base, request, str(models["<mlx>"]))
            assert answer.status_code == 200, (route, answer.text)
            method, path = route.split(" ", 1)
            unauthenticated = requests.request(
                method, base + path, json=_body(request, "m"), timeout=10
            )
            public = server == "llama-chat" and path == "/health"
            assert unauthenticated.status_code == (200 if public else 401), route


@pytest.mark.parametrize("server", ["llama-chat", "mlx-chat", "mlx-embedding"])
def test_every_body_the_backend_sends_is_answered(contract, models, server):
    """Each recorded body, as the backend sends it, gets the answer its
    caller expects: a stream that ends with the usage it asked for, a
    completion, a settings confirmation, embeddings."""
    variant = next(iter(contract["spawn"][server]["argv"]))
    with running(_server_argv(contract, models, server, variant)) as (_srv, base):
        for name, request in contract["requests"][server].items():
            body = _body(request, str(models["<mlx>"]))
            answer = _send(base, request, str(models["<mlx>"]), stream=True)
            if isinstance(body, dict) and body.get("stream"):
                chunks = _events(answer)
                if (body.get("stream_options") or {}).get("include_usage"):
                    assert chunks[-1]["choices"] == [] and "usage" in chunks[-1], name
            else:
                assert answer.status_code == 200, (name, answer.text)


def test_props_carries_every_field_the_backend_reads(contract, models):
    with running(_server_argv(contract, models, "llama-chat", "cpu")) as (_srv, base):
        props = requests.get(
            f"{base}/props", headers={"Authorization": f"Bearer {KEY}"}, timeout=10
        ).json()
    _assert_reads(props, contract["reads"]["llama-props"], "the mock's /props")


def test_settings_carry_every_field_the_backend_reads(contract, models):
    request = contract["requests"]["mlx-chat"]["settings"]
    with running(_server_argv(contract, models, "mlx-chat", "mlx")) as (_srv, base):
        patched = _send(base, request, "m").json()
        current = _send(base, {"route": "GET /v1/settings", "body": None}, "m").json()
    _assert_reads(
        {**patched, **current}, contract["reads"]["mlx-settings"], "the mock's /v1/settings"
    )


def test_embeddings_carry_every_field_the_backend_reads(contract, models):
    with running(_server_argv(contract, models, "mlx-embedding", "mlx")) as (_srv, base):
        for name, request in contract["requests"]["mlx-embedding"].items():
            answer = _send(base, request, str(models["<mlx>"])).json()
            _assert_reads(answer, contract["reads"]["embeddings"], f"the mock's {name}")


@pytest.mark.parametrize("server", ["llama-chat", "mlx-chat"])
def test_a_stream_carries_every_field_the_backend_reads(contract, models, server):
    """The recorded chat turn, scripted to reason (``[MOCK:think]``): every
    path the backend reads in a chunk is in the mock's chunks; the reasoning
    field the backend reads first (``reasoning_content``) is in both modes."""
    variant = next(iter(contract["spawn"][server]["argv"]))
    request = json.loads(json.dumps(contract["requests"][server]["chat-turn"]))
    request["body"]["messages"][-1]["content"] += " [MOCK:think] [MOCK:tokens=2]"
    with running(_server_argv(contract, models, server, variant)) as (_srv, base):
        chunks = _events(_send(base, request, str(models["<mlx>"]), stream=True))
    seen = set().union(*(_paths(chunk) for chunk in chunks))
    reads = set(contract["reads"]["chat-stream-chunk"])
    reads.discard("choices[].delta.reasoning")  # mlx_vlm's own name, a fallback
    assert reads <= seen, sorted(reads - seen)
    if server == "mlx-chat":
        assert "choices[].delta.reasoning" in seen


def test_the_overflow_error_carries_every_field_the_backend_reads(contract, models):
    """``[MOCK:error=overflow]`` answers llama-server's context error; the
    backend's own client and parser read it, and every field of the
    contract's ``chat-error-body`` is in it (enveloped on the wire, the
    openai SDK unwraps it)."""
    from src.agents.overflow import parse_context_overflow
    from src.engines.cpu_engine import CPU_Engine

    request = json.loads(json.dumps(contract["requests"]["llama-chat"]["chat-turn"]))
    request["body"]["messages"][-1]["content"] += " [MOCK:error=overflow]"
    with running(_server_argv(contract, models, "llama-chat", "cpu")) as (_srv, base):
        wire = _send(base, request, "erudi-1")
        handle = {"base_url": base, "alias": "erudi-1", "model_path": "", "api_key": KEY}
        client = generator().chat_client(CPU_Engine, handle, title=False)

        async def _run() -> None:
            async for _chunk in client.astream([("user", "long [MOCK:error=overflow]")]):
                pass

        with pytest.raises(Exception) as caught:
            asyncio.run(_run())
    assert wire.status_code == 400
    reads = contract["reads"]["chat-error-body"]
    enveloped = {p for p in reads if p.startswith("error")}
    _assert_reads(wire.json(), sorted(enveloped), "the mock's overflow error")
    unwrapped = {p for p in reads if not p.startswith("error")}
    _assert_reads(wire.json()["error"], sorted(unwrapped), "the mock's overflow error")
    overflow = parse_context_overflow(caught.value)
    assert overflow is not None and overflow.prompt_tokens > overflow.context_tokens


def test_the_kwargs_section_is_held_by_the_recorded_bodies(contract):
    """Neither the mock nor llama-server's OpenAI route reports the sampling
    it applied (``/slots``, which would, is off by ``--no-slots``), so the
    renamed names cannot be observed on a server. What can be held: the
    wire names ``kwargs`` promises are the ones the recorded chat turns carry,
    which the mock and the real server answer."""
    for family, server in (("llama", "llama-chat"), ("mlx", "mlx-chat")):
        body = contract["requests"][server]["chat-turn"]["body"]
        for name, wire in contract["kwargs"][family].items():
            if name == "enable_thinking":
                title = contract["requests"][server]["title"]["body"]
                node = title
                for part in wire.split("."):
                    node = node[part]
                continue
            if name.startswith("+"):
                assert name[1:] in body, (family, name)
                continue
            assert wire in body, (family, name, wire)
