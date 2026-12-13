"""The inference mock implements the engine wire contract.

``tools/inference-mock/mock_server.py`` stands in for ``llama-server``,
``mlx_vlm.server`` and the MLX embedding child in the end-to-end suites; the
embedding double (``tests/fixtures/fake_llama_embedding_server.py``) stands in
for the embedding ``llama-server``. Each is held here to
``backend/tests/fixtures/wire_contract.json``, which the backend's own code
generates (``test_wire_contract.py``):

- every argv of the contract starts the double that replaces its server, in
  the right mode, and the mock accepts no flag that no real spawn passes;
- every route the backend calls answers, with the key, and refuses without it
  wherever the real server does;
- every body the backend sends is answered;
- every field the backend reads is in what the mock answers.

The same assertions run against a real ``llama-server`` in
``test_real_llama_contract.py``.
"""

from __future__ import annotations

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
from tests.contract._wire import stored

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


def test_the_embedding_double_serves_the_embedding_spawn(contract, models):
    """The Windows/Linux embedding child's argv and environment (the key
    travels in ``LLAMA_API_KEY``) start the embedding double."""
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
                pass
            assert time.monotonic() < deadline, "the embedding double never became healthy"
            time.sleep(0.1)
        headers = {"Authorization": f"Bearer {KEY}"}
        for route in contract["endpoints"]["llama-embedding"]:
            method, path = route.split(" ", 1)
            body = {"model": "e5", "input": ["passage: x"]} if method == "POST" else None
            answer = requests.request(method, base + path, json=body, headers=headers, timeout=10)
            assert answer.status_code == 200, route
            if path == "/v1/embeddings":
                _assert_reads(
                    answer.json(), contract["reads"]["embeddings"], "the embedding double"
                )
        refused = requests.post(f"{base}/v1/embeddings", json={"input": ["x"]}, timeout=10)
        assert refused.status_code == 401
    finally:
        proc.terminate()
        proc.wait(timeout=30)


# ---------------------------------------------------------- routes and reads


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


def _server_argv(contract, models, server: str, variant: str) -> List[str]:
    spawn = contract["spawn"][server]
    full = list(spawn["argv"][variant]) + list(spawn.get("runner_flags", {}).get(variant, []))
    return _filled(full, models, mlx=server.startswith("mlx"))


def _body_for(route: str, server: str, model: str) -> Dict[str, Any] | None:
    method, path = route.split(" ", 1)
    if method == "GET":
        return None
    if path == "/v1/chat/completions":
        return {"model": model, "messages": [{"role": "user", "content": "hi [MOCK:tokens=2]"}]}
    if path == "/v1/settings":
        return {"max_kv_size": 2048}
    if path == "/v1/embeddings":
        return {"model": model, "input": ["passage: x"]}
    return {}


@pytest.mark.parametrize("server", ["llama-chat", "mlx-chat", "mlx-embedding"])
def test_every_route_the_backend_calls_answers(mock, contract, models, server):
    variant = next(iter(contract["spawn"][server]["argv"]))
    with running(_server_argv(contract, models, server, variant)) as (_srv, base):
        headers = {"Authorization": f"Bearer {KEY}"}
        for route in contract["endpoints"][server]:
            method, path = route.split(" ", 1)
            body = _body_for(route, server, str(models["<mlx>"]))
            answer = requests.request(method, base + path, json=body, headers=headers, timeout=10)
            assert answer.status_code == 200, (route, answer.text)
            unauthenticated = requests.request(method, base + path, json=body, timeout=10)
            # llama-server leaves /health public; every other route of every
            # server needs the key (test_real_llama_contract.py holds the real one).
            public = server == "llama-chat" and path == "/health"
            assert unauthenticated.status_code == (200 if public else 401), route


def test_props_carries_every_field_the_backend_reads(contract, models):
    with running(_server_argv(contract, models, "llama-chat", "cpu")) as (_srv, base):
        props = requests.get(
            f"{base}/props", headers={"Authorization": f"Bearer {KEY}"}, timeout=10
        ).json()
    _assert_reads(props, contract["reads"]["llama-props"], "the mock's /props")


def test_settings_carry_every_field_the_backend_reads(contract, models):
    headers = {"Authorization": f"Bearer {KEY}"}
    with running(_server_argv(contract, models, "mlx-chat", "mlx")) as (_srv, base):
        patched = requests.patch(
            f"{base}/v1/settings", json={"max_kv_size": 2048}, headers=headers, timeout=10
        ).json()
        current = requests.get(f"{base}/v1/settings", headers=headers, timeout=10).json()
    _assert_reads(
        {**patched, **current}, contract["reads"]["mlx-settings"], "the mock's /v1/settings"
    )


def test_embeddings_carry_every_field_the_backend_reads(contract, models):
    with running(_server_argv(contract, models, "mlx-embedding", "mlx")) as (_srv, base):
        answer = requests.post(
            f"{base}/v1/embeddings",
            json={"model": "e5", "input": ["passage: a", "passage: b"]},
            headers={"Authorization": f"Bearer {KEY}"},
            timeout=30,
        ).json()
    _assert_reads(answer, contract["reads"]["embeddings"], "the mock's /v1/embeddings")


def _stream_chunks(base: str, body: Dict[str, Any]) -> List[Any]:
    answer = requests.post(
        f"{base}/v1/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {KEY}"},
        timeout=30,
        stream=True,
    )
    assert answer.status_code == 200, answer.text
    events = [
        line[len("data: ") :]
        for line in answer.iter_lines(decode_unicode=True)
        if line and line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    return [json.loads(event) for event in events[:-1]]


@pytest.mark.parametrize("server", ["llama-chat", "mlx-chat"])
def test_a_stream_carries_every_field_the_backend_reads(contract, models, server):
    """A reasoning turn streams the reasoning field the backend reads first
    (``reasoning_content``, which both real servers send); every path the
    backend reads in a chunk is in the mock's chunks."""
    variant = next(iter(contract["spawn"][server]["argv"]))
    with running(_server_argv(contract, models, server, variant)) as (_srv, base):
        chunks = _stream_chunks(
            base,
            {
                "model": str(models["<mlx>"]),
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "hi [MOCK:think] [MOCK:tokens=2]"}],
            },
        )
    seen = set().union(*(_paths(chunk) for chunk in chunks))
    reads = set(contract["reads"]["chat-stream-chunk"])
    reads.discard("choices[].delta.reasoning")  # mlx_vlm's own name, a fallback
    assert reads <= seen, sorted(reads - seen)
    if server == "mlx-chat":
        assert "choices[].delta.reasoning" in seen


def _body_from_shape(shape: Dict[str, str], model: str) -> Dict[str, Any]:
    """A body with every field of a contract request shape."""
    body: Dict[str, Any] = {}
    samples = {"number": 1, "string": "x", "object": {}, "array": [], "null": None}
    for path, kind in sorted(shape.items()):
        if path == "<path>" or path.startswith("tools[]") or path.startswith("messages[]"):
            continue
        value = {"bool:true": True, "bool:false": False}.get(kind, samples.get(kind))
        node = body
        *parents, leaf = path.split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node.setdefault(leaf, value)
    body["model"] = model
    body["messages"] = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "what is 6*7? [MOCK:tool=calculator]"},
    ]
    if "tools" in shape:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "Evaluate an arithmetic expression.",
                    "parameters": {
                        "type": "object",
                        "properties": {"expression": {"type": "string"}},
                        "required": ["expression"],
                    },
                },
            }
        ]
    else:
        body["messages"][1]["content"] = "a title please [MOCK:tokens=2]"
    return body


@pytest.mark.parametrize(
    "request_name", ["llama-chat-turn", "llama-title", "mlx-chat-turn", "mlx-title"]
)
def test_every_body_the_backend_sends_is_answered(contract, models, request_name):
    shape = contract["requests"][request_name]
    server = "mlx-chat" if request_name.startswith("mlx") else "llama-chat"
    variant = next(iter(contract["spawn"][server]["argv"]))
    body = _body_from_shape(shape, str(models["<mlx>"]))
    with running(_server_argv(contract, models, server, variant)) as (_srv, base):
        chunks = _stream_chunks(base, body)
    if shape.get("stream_options.include_usage") == "bool:true":
        assert chunks[-1]["choices"] == [] and "usage" in chunks[-1]
    finishes = [c["choices"][0].get("finish_reason") for c in chunks if c["choices"]]
    assert finishes[-1] == ("tool_calls" if "tools" in shape else "stop")
