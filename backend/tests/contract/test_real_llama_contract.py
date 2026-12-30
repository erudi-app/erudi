"""The minimal real-server contract: the real ``llama-server`` answers the wire
contract the mock is held to (plan #739 §5.3).

The server is the one compiled from the pinned llama.cpp submodule
(``ERUDI_LLAMA_CONTRACT_SERVER``), and its ``--version`` must name the commit
the llama.cpp source is at. It is started with the argv the contract records
(``backend/tests/fixtures/wire_contract.json``, which ``test_wire_contract.py``
holds to the engine's code), on a GGUF the suite generates from the
submodule's ``ggml-vocab-gpt-2.gguf`` (``_real_llama.py``). It asserts what
the per-PR contract can prove without a trained model:

- every llama.cpp argv of the contract starts the real server: the chat
  variants (all but the vision one, for which the suite generates no
  projector), the embedding child with its key in ``LLAMA_API_KEY``, and
  ``--list-devices``;
- ``/health`` answers without the key, every other route refuses a request
  without it;
- ``/props`` carries every field the backend reads, and the backend's own
  ``/props`` read takes its window and template from it;
- the stream has the shape the mock reproduces: every field the mock emits,
  the real server emits too;
- every body the contract records for llama-server (a chat turn with every
  sampling field, a reasoning effort and a tool; a title; a compaction's
  summary; the readiness ping; the embedding probe and batch) is answered,
  but the summary that reads an image (no projector is generated), and the
  embedding answer carries every field the backend reads;
- a prompt over the window is refused with the error the backend parses.

Not here: a reasoning stream and a tool call. A model with random weights
never writes the markers either is parsed from, and llama-server's Qwen tool
grammar is lazy (it constrains a call only once the model opens one), so
``tool_choice: required`` does not force a call. The full real-server suites
of the quality layer (P6, class Κ) assert both on a small real model.

Skipped when ``ERUDI_LLAMA_CONTRACT_SERVER`` is unset (only backend-ci's
ubuntu leg sets it); when it is set, a missing binary, a missing submodule or
a binary built from another commit fails.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List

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
        if found is not None:
            _real_llama.check_version(found)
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
def model(inputs, tmp_path_factory) -> Path:
    work = tmp_path_factory.mktemp("real-llama")
    return _real_llama.build_gguf(inputs, work / "erudi-contract-f32.gguf")


def _filled(argv: List[str], inputs, model: Path, port: int) -> List[str]:
    """A contract argv with its placeholders given this run's values."""
    values = {
        "<llama-server>": str(inputs.server),
        "<model>": str(model),
        "<port>": str(port),
        "<api-key>": KEY,
        "<alias>": ALIAS,
        "<ctx>": str(_real_llama.CONTEXT_LENGTH),
    }
    return [values.get(item, item) for item in argv]


def _child_env(changes: Dict[str, str]) -> Dict[str, str]:
    env = dict(os.environ)
    for name, value in changes.items():
        env[name] = KEY if value == "<api-key>" else value
    return env


@contextlib.contextmanager
def _started(argv: List[str], env: Dict[str, str], log: Path, port: int) -> Iterator[str]:
    """The server started on ``argv``, once ``/health`` answers 200."""
    with open(log, "wb") as sink:
        proc = subprocess.Popen(argv, env=env, stdout=sink, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            if proc.poll() is not None:
                pytest.fail(
                    f"llama-server exited {proc.returncode} on the contract's argv "
                    f"{argv[1:]}:\n" + _tail(log),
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
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)


@pytest.fixture(scope="module")
def server(inputs, model, contract, tmp_path_factory):
    spawn = contract["spawn"]["llama-chat"]
    port = free_port()
    argv = _filled(spawn["argv"]["cpu"], inputs, model, port)
    log = tmp_path_factory.mktemp("real-llama-log") / "llama-server.log"
    with _started(argv, _child_env(spawn["env"]["cpu"]), log, port) as base:
        yield SimpleNamespace(base=base, model=model, port=port)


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


def _body(request: Dict[str, Any], model_value: str) -> Dict[str, Any]:
    """A recorded body with its placeholders given this run's values."""
    text = json.dumps(request["body"])
    for placeholder in ("<alias>", "<model>"):
        text = text.replace(f'"{placeholder}"', json.dumps(model_value))
    return json.loads(text.replace('"<seed>"', "1"))


STREAM_BODY = {
    "model": ALIAS,
    "stream": True,
    "stream_options": {"include_usage": True},
    "max_tokens": 4,
    "messages": [{"role": "user", "content": "hello [MOCK:tokens=4]"}],
}


# ----------------------------------------------------------------- inputs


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


def test_the_version_names_the_commit_it_was_built_from():
    output = "version: 0.4.0-dev (build 10883, commit 91f6a6cf3)\nbuilt with clang"
    assert _real_llama.version_commit(output) == "91f6a6cf3"
    assert _real_llama.version_problem(output, "91f6a6cf361385700bbe15981f0f39909df77498") is None


def test_a_server_built_from_another_commit_is_refused():
    output = "version: 0.4.0-dev (build 10883, commit 91f6a6cf3)"
    problem = _real_llama.version_problem(output, "0123456789abcdef0123456789abcdef01234567")
    assert problem is not None and "91f6a6cf3" in problem and "0123456789ab" in problem
    assert _real_llama.version_problem("no version here", "0123456") is not None


# ------------------------------------------------------------------- argv


@pytest.mark.parametrize("variant", ["cpu-unsized", "cuda", "cuda-unsized"])
def test_every_chat_argv_of_the_contract_starts_the_real_server(
    inputs, model, contract, tmp_path, variant
):
    """``cpu`` is the module's server; ``cpu-vision`` needs a projector the
    suite does not generate."""
    spawn = contract["spawn"]["llama-chat"]
    port = free_port()
    argv = _filled(spawn["argv"][variant], inputs, model, port)
    env = _child_env(spawn["env"]["cpu"])  # no GPU on the runner
    with _started(argv, env, tmp_path / "llama-server.log", port) as base:
        assert requests.get(f"{base}/props", headers=_key(), timeout=10).status_code == 200


def test_the_embedding_argv_starts_the_real_server_and_answers_its_bodies(
    inputs, model, contract, tmp_path
):
    spawn = contract["spawn"]["llama-embedding"]
    port = free_port()
    argv = _filled(spawn["argv"]["cpu"], inputs, model, port)
    with _started(argv, _child_env(spawn["env"]["cpu"]), tmp_path / "embed.log", port) as base:
        for name, request in contract["requests"]["llama-embedding"].items():
            method, path = request["route"].split(" ", 1)
            alias = argv[argv.index("--alias") + 1]
            answer = requests.request(
                method, base + path, json=_body(request, alias), headers=_key(), timeout=30
            )
            assert answer.status_code == 200, (name, answer.text)
            missing = sorted(set(contract["reads"]["embeddings"]) - _paths(answer.json()))
            assert not missing, f"{name}: llama-server's embeddings lack {missing}"
        refused = requests.post(f"{base}/v1/embeddings", json={"input": ["x"]}, timeout=10)
        assert refused.status_code == 401


def test_the_list_devices_argv_runs_on_the_real_server(inputs, contract):
    argv = _filled(contract["spawn"]["llama-list-devices"]["argv"]["cuda"], inputs, Path(), 0)
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Available devices" in result.stdout + result.stderr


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
    assert isinstance(handle["chat_template_caps"].get("supports_reasoning_effort"), bool)


# ----------------------------------------------------------------- bodies


# ``summary-images`` and ``shown-image`` need a projector, which the suite does not generate.
@pytest.mark.parametrize("name", ["chat-turn", "title", "summary", "ping"])
def test_every_chat_body_the_contract_records_is_answered(server, contract, name):
    request = contract["requests"]["llama-chat"][name]
    method, path = request["route"].split(" ", 1)
    body = _body(request, ALIAS)
    answer = requests.request(
        method, server.base + path, json=body, headers=_key(), stream=True, timeout=30
    )
    if body.get("stream"):
        chunks = _sse(answer)
        if (body.get("stream_options") or {}).get("include_usage"):
            assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] > 0
    else:
        assert answer.status_code == 200, answer.text
        assert answer.json()["choices"][0]["message"]["role"] == "assistant"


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
    load(MOCK_SERVER)
    with running([values.get(item, item) for item in llama[1:]]) as (_srv, base):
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


def test_a_prompt_over_the_window_is_the_overflow_the_backend_parses(server, contract):
    """The backend's own client and overflow parser, against the real error;
    every field the contract says the backend reads in it is there."""
    from src.agents.overflow import parse_context_overflow
    from src.engines.cpu_engine import CPU_Engine

    handle = {"base_url": server.base, "alias": ALIAS, "model_path": "", "api_key": KEY}
    client = generator().chat_client(CPU_Engine, handle, title=False)
    messages = [("user", "hello " * (2 * _real_llama.CONTEXT_LENGTH))]

    async def _run() -> None:
        async for _chunk in client.astream(messages):
            pass

    with pytest.raises(Exception) as caught:
        asyncio.run(_run())
    overflow = parse_context_overflow(caught.value)
    assert overflow is not None, repr(caught.value)
    assert overflow.context_tokens == _real_llama.CONTEXT_LENGTH
    assert overflow.prompt_tokens > _real_llama.CONTEXT_LENGTH
    wire = requests.post(
        f"{server.base}/v1/chat/completions",
        json={"model": ALIAS, "messages": [{"role": "user", "content": messages[0][1]}]},
        headers=_key(),
        timeout=30,
    ).json()
    reads = {p for p in contract["reads"]["chat-error-body"] if p.startswith("error")}
    assert reads <= _paths(wire), sorted(reads - _paths(wire))
