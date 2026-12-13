"""The minimal real-server contract: the real ``llama-server`` answers the wire
contract the mock is held to (plan #739 §5.3).

The server is the one compiled from the pinned llama.cpp submodule
(``ERUDI_LLAMA_CONTRACT_SERVER``), started with the argv ``CPU_Engine``
builds, on a GGUF the suite generates from the submodule's
``ggml-vocab-gpt-2.gguf`` (``_real_llama.py``). It asserts what the per-PR
contract can prove without a trained model:

- the engine's argv is the contract's, and the server starts on it;
- ``/health`` answers without the key, every other route refuses a request
  without it;
- ``/props`` carries every field the backend reads, and the backend's own
  ``/props`` read takes its window and template from it;
- the stream has the shape the mock reproduces: every field the mock emits,
  the real server emits too;
- the bodies the backend's client sends (a chat turn with every sampling
  field, a reasoning effort and a tool; a title) are answered and parsed;
- a prompt over the window is refused with the error the backend parses.

Not here: a reasoning stream and a tool call. A model with random weights
never writes the markers either is parsed from, and llama-server's Qwen tool
grammar is lazy (it constrains a call only once the model opens one), so
``tool_choice: required`` does not force a call. The full real-server suites
of the quality layer assert both on a small real model.

Skipped when ``ERUDI_LLAMA_CONTRACT_SERVER`` is unset (only backend-ci's
ubuntu leg sets it); when it is set, a missing binary or submodule fails.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import requests

from tests._inference_mock import KEY, MOCK_SERVER, free_port, load, running
from tests.contract import _real_llama
from tests.contract._wire import generator, stored

pytestmark = pytest.mark.integration

ALIAS = "erudi-contract"
READY_TIMEOUT_S = 60


@pytest.fixture(scope="module")
def inputs() -> _real_llama.Inputs:
    try:
        found = _real_llama.contract_inputs(os.environ)
    except _real_llama.ContractSetupError as exc:
        pytest.fail(str(exc), pytrace=False)
    if found is None:
        pytest.skip(
            f"{_real_llama.SERVER_ENV} is not set: backend-ci's ubuntu leg compiles "
            f"llama-server and runs this suite"
        )
    return found


@pytest.fixture(scope="module")
def contract() -> Dict[str, Any]:
    return stored()


@pytest.fixture(scope="module")
def server(inputs, tmp_path_factory):
    from src.engines.cpu_engine import CPU_Engine

    work = tmp_path_factory.mktemp("real-llama")
    model = _real_llama.build_gguf(inputs, work / "erudi-contract-f32.gguf")
    port = free_port()
    argv = CPU_Engine._full_spawn_argv(
        program=[str(inputs.server)],
        model_path=model,
        alias=ALIAS,
        port=port,
        api_key=KEY,
        ctx_size=_real_llama.CONTEXT_LENGTH,
    )
    log = work / "llama-server.log"
    with open(log, "wb") as sink:
        proc = subprocess.Popen(
            argv, env=CPU_Engine._build_spawn_env(), stdout=sink, stderr=subprocess.STDOUT
        )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            if proc.poll() is not None:
                pytest.fail(
                    f"llama-server exited {proc.returncode} on the engine's argv:\n" + _tail(log),
                    pytrace=False,
                )
            try:
                if requests.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass  # Not listening yet.
            if time.monotonic() > deadline:
                pytest.fail(
                    f"llama-server not ready after {READY_TIMEOUT_S} s:\n" + _tail(log),
                    pytrace=False,
                )
            time.sleep(0.1)
        yield SimpleNamespace(
            base=base, argv=argv, model=model, port=port, program=inputs.server, log=log
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)


def _tail(log: Path, lines: int = 40) -> str:
    try:
        return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError as exc:
        return f"(no log: {exc})"


def _key() -> Dict[str, str]:
    return {"Authorization": f"Bearer {KEY}"}


def _paths(value: Any, prefix: str = "", out: set | None = None) -> set:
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


def _sse(answer: requests.Response) -> List[Any]:
    assert answer.status_code == 200, answer.text
    events = [
        line[len("data: ") :]
        for line in answer.iter_lines(decode_unicode=True)
        if line and line.startswith("data: ")
    ]
    assert events and events[-1] == "[DONE]", events[-3:]
    return [json.loads(event) for event in events[:-1]]


STREAM_BODY = {
    "model": ALIAS,
    "stream": True,
    "stream_options": {"include_usage": True},
    "max_tokens": 4,
    "messages": [{"role": "user", "content": "hello [MOCK:tokens=4]"}],
}


# ----------------------------------------------------------------- inputs


def test_a_run_that_does_not_ask_for_the_server_is_skipped():
    assert _real_llama.contract_inputs({}) is None


def test_a_missing_binary_fails_by_name(tmp_path):
    with pytest.raises(_real_llama.ContractSetupError, match="no llama-server there"):
        _real_llama.contract_inputs({_real_llama.SERVER_ENV: str(tmp_path / "llama-server")})


def test_a_cached_server_without_its_submodule_fails_by_name(tmp_path):
    """The binary restored from the cache, the submodule not initialised: a
    failure naming the fix, never a skip."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")
    environ = {_real_llama.SERVER_ENV: str(binary), _real_llama.SOURCE_ENV: str(tmp_path)}
    with pytest.raises(_real_llama.ContractSetupError, match="submodule is not initialised"):
        _real_llama.contract_inputs(environ)


# ------------------------------------------------------------------- argv


def test_the_engine_argv_is_the_contract_argv(server, contract):
    placeholders = {
        str(server.program): "<llama-server>",
        str(server.model): "<model>",
        str(server.port): "<port>",
        KEY: "<api-key>",
        ALIAS: "<alias>",
        str(_real_llama.CONTEXT_LENGTH): "<ctx>",
    }
    normalized = [placeholders.get(item, item) for item in server.argv]
    assert normalized == contract["spawn"]["llama-chat"]["argv"]["cpu"]


# ----------------------------------------------------------------- routes


def test_health_answers_without_the_key(server):
    assert requests.get(f"{server.base}/health", timeout=5).status_code == 200


def test_every_other_route_refuses_a_request_without_the_key(server, contract):
    for route in contract["endpoints"]["llama-chat"]:
        method, path = route.split(" ", 1)
        if path == "/health":
            continue
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            answer = requests.request(
                method, server.base + path, json={}, headers=headers, timeout=10
            )
            assert answer.status_code == 401, (route, headers, answer.text)


def test_props_carries_every_field_the_backend_reads(server, contract):
    props = requests.get(f"{server.base}/props", headers=_key(), timeout=10).json()
    missing = sorted(set(contract["reads"]["llama-props"]) - _paths(props))
    assert not missing, f"llama-server's /props lacks {missing}"


def test_the_backend_reads_its_window_and_template_from_props(server):
    from src.engines.cpu_engine import CPU_Engine

    handle = {
        "base_url": server.base,
        "port": server.port,
        "api_key": KEY,
        "ctx_size": _real_llama.CONTEXT_LENGTH,
    }
    CPU_Engine._read_props(handle)
    assert handle["context_tokens"] == _real_llama.CONTEXT_LENGTH
    assert "<|im_start|>" in (handle["chat_template"] or "")
    assert handle["chat_template_caps"].get("supports_tools") is True


# ----------------------------------------------------------------- stream


def test_the_stream_has_the_shape_the_mock_reproduces(server, contract):
    real = _sse(
        requests.post(
            f"{server.base}/v1/chat/completions",
            json=STREAM_BODY,
            headers=_key(),
            stream=True,
            timeout=30,
        )
    )
    # The opening delta the mock copies, the end of the answer, then the usage.
    assert real[0]["choices"][0]["delta"] == {"role": "assistant", "content": None}
    assert real[-2]["choices"][0]["finish_reason"] in ("stop", "length")
    assert real[-1]["choices"] == [] and real[-1]["usage"]["prompt_tokens"] > 0
    real_paths = set().union(*(_paths(chunk) for chunk in real))
    reads = set(contract["reads"]["chat-stream-chunk"])
    reasoning = {"choices[].delta.reasoning", "choices[].delta.reasoning_content"}
    assert reads - reasoning <= real_paths

    llama = contract["spawn"]["llama-chat"]["argv"]["cpu"]
    values = {
        "<model>": str(server.model),
        "<port>": "0",
        "<api-key>": KEY,
        "<alias>": ALIAS,
        "<ctx>": str(_real_llama.CONTEXT_LENGTH),
    }
    argv = [values.get(item, item) for item in llama[1:]]
    load(MOCK_SERVER)
    with running(argv) as (_srv, base):
        mocked = _sse(
            requests.post(
                f"{base}/v1/chat/completions",
                json=STREAM_BODY,
                headers=_key(),
                stream=True,
                timeout=30,
            )
        )
    mocked_paths = set().union(*(_paths(chunk) for chunk in mocked))
    invented = sorted(mocked_paths - real_paths)
    assert not invented, f"the mock streams fields llama-server never sends: {invented}"


def _stream_with_the_backend_client(server, *, title: bool, messages) -> List[Any]:
    from src.engines.cpu_engine import CPU_Engine

    handle = {"base_url": server.base, "alias": ALIAS, "model_path": "", "api_key": KEY}
    client = generator().chat_client(CPU_Engine, handle, title=title)

    async def _run() -> List[Any]:
        return [chunk async for chunk in client.astream(messages)]

    return asyncio.run(_run())


@pytest.mark.parametrize("title", [False, True], ids=["chat-turn", "title"])
def test_the_bodies_the_backend_sends_are_answered(server, contract, title):
    """The client the backend builds (every sampling field, the reasoning
    effort and the tool of a chat turn; a title's thinking switch) streams an
    answer and its usage from the real server."""
    chunks = _stream_with_the_backend_client(
        server, title=title, messages=[("system", "be brief"), ("user", "what is 6*7?")]
    )
    text = "".join(chunk.content for chunk in chunks if isinstance(chunk.content, str))
    assert text
    usage = [chunk.usage_metadata for chunk in chunks if chunk.usage_metadata]
    assert usage and usage[-1]["input_tokens"] > 0


def test_a_prompt_over_the_window_is_the_overflow_the_backend_parses(server):
    from src.agents.overflow import parse_context_overflow

    with pytest.raises(Exception) as caught:
        _stream_with_the_backend_client(
            server, title=False, messages=[("user", "hello " * (2 * _real_llama.CONTEXT_LENGTH))]
        )
    overflow = parse_context_overflow(caught.value)
    assert overflow is not None, repr(caught.value)
    assert overflow.context_tokens == _real_llama.CONTEXT_LENGTH
    assert overflow.prompt_tokens > _real_llama.CONTEXT_LENGTH
