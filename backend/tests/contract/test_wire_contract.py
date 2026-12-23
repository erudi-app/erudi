"""The engine wire contract is what the backend's code builds, and the
inference mock declares the contract it implements.

``backend/tests/fixtures/wire_contract.json`` holds the argv and environment
of every inference child, the routes the backend calls, the sampling names
each engine renames, the chat-completions bodies ``Erudi_Chat_OpenAI`` sends
and the fields the backend reads in the answers (``scripts/dev/
wire_contract.py``). Red when the backend's code builds something else
(regenerate, then bring the mock in line), when the file is not laid out as
the generator writes it, and when ``tools/inference-mock/CONTRACT`` declares
another contract than the stored one. How to update: ``docs/dev/contracts.md``.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import PurePosixPath, PureWindowsPath

import pytest

from tests.contract._wire import REGENERATE, generated, generator, stored

pytestmark = pytest.mark.unit


def declaration_problems(contract: dict, declared: str) -> list[str]:
    """What is wrong with the mock's ``CONTRACT`` for ``contract``."""
    wire = generator()
    expected = wire.contract_hash(contract)
    value = declared.strip()
    if value == expected:
        return []
    return [
        f"tools/inference-mock/CONTRACT declares {value or 'nothing'}, the contract hashes "
        f"to {expected}: bring the mock in line with backend/tests/fixtures/"
        f"wire_contract.json (tests/contract/test_mock_contract.py), then write the hash"
    ]


def test_the_contract_is_what_the_backend_builds():
    problems = generator().differences(stored(), generated())
    assert problems == [], (
        f"The engine wire format changed. Run `{REGENERATE}`, update the inference mock "
        f"(tools/inference-mock) to match, then its CONTRACT hash:\n" + "\n".join(problems)
    )


def test_the_file_is_laid_out_as_the_generator_writes_it():
    snapshots = generator()
    text = snapshots.WIRE_CONTRACT_FILE.read_text(encoding="utf-8")

    expected = json.dumps(stored(), indent=2, sort_keys=False, ensure_ascii=True) + "\n"
    assert text.replace("\r\n", "\n") == expected, f"Run `{REGENERATE}`"


def test_the_mock_declares_the_stored_contract():
    declared = generator().MOCK_CONTRACT_FILE.read_text(encoding="utf-8")
    assert declaration_problems(stored(), declared) == []


# ------------------------------------------------------- the guards themselves


def test_a_new_field_read_is_a_difference():
    live = generated()
    mutated = copy.deepcopy(live)
    mutated["reads"]["chat-stream-chunk"].remove("choices[].delta.reasoning")
    problems = generator().differences(mutated, live)
    assert problems == [
        "reads.chat-stream-chunk: contract "
        f"{mutated['reads']['chat-stream-chunk']!r}, backend "
        f"{live['reads']['chat-stream-chunk']!r}"
    ]


def test_a_route_the_backend_no_longer_calls_is_a_difference():
    live = generated()
    mutated = copy.deepcopy(live)
    mutated["endpoints"]["llama-retired"] = ["GET /slots"]
    assert generator().differences(mutated, live) == [
        "endpoints.llama-retired: in the contract, no longer built by the backend"
    ]


def test_a_stale_declaration_is_refused():
    contract = stored()
    assert declaration_problems(contract, generator().contract_hash(contract)) == []
    mutated = copy.deepcopy(contract)
    mutated["kwargs"]["llama"]["repetition_penalty"] = "repetition_penalty"
    problems = declaration_problems(mutated, generator().contract_hash(contract))
    assert len(problems) == 1 and "CONTRACT declares" in problems[0]
    assert declaration_problems(contract, "") != []


def test_machine_values_never_reach_the_contract():
    """No path, port or key of the machine that generated it: the file is the
    same on every OS."""

    text = json.dumps(generated())
    wire = generator()
    for value in (str(wire.PORT), wire.API_KEY, str(wire.REPO_ROOT), "\\\\", "/tmp/", "/var/"):
        assert value not in text, value


# ------------------------------------------------------------ the sections


def test_every_body_the_backend_sends_is_recorded():
    """Each route that carries a body has a request of the contract: the chat
    turns and titles, the readiness ping, the MLX barrier, the settings
    PATCH, the embedding probe and batches."""
    contract = stored()
    recorded = {
        (server, request["route"])
        for server, requests in contract["requests"].items()
        for request in requests.values()
    }
    for server, routes in contract["endpoints"].items():
        for route in routes:
            if not route.startswith("GET "):
                assert (server, route) in recorded, (server, route)
    for server, route in recorded:
        assert route in contract["endpoints"][server], (server, route)


def test_the_summary_is_recorded_with_the_conversation_s_sampling():
    """The summary client takes the conversation's sampling profile, as
    ``AgentRunner._compaction_setup`` builds it: every sampling field of the
    chat turn is in the summary bodies (only the tools are not)."""
    contract = stored()
    for server in ("llama-chat", "mlx-chat"):
        turn = set(contract["requests"][server]["chat-turn"]["body"]) - {"tools"}
        for name in ("summary", "summary-images"):
            body = contract["requests"][server][name]["body"]
            assert turn <= set(body), (server, name, sorted(turn - set(body)))
            assert body["reasoning_effort"] == "none", (server, name)


def test_the_readiness_ping_is_recorded_as_sent():
    ping = stored()["requests"]["llama-chat"]["ping"]
    assert ping["route"] == "POST /v1/chat/completions"
    assert ping["body"]["stream"] is False and ping["body"]["max_tokens"] == 1


def test_every_spawn_branch_is_covered_by_a_variant():
    uncovered = generator().uncovered_spawn_branches()
    assert uncovered == [], (
        "The spawn argv branches on these, and no variant of SPAWN_VARIANTS "
        "(scripts/dev/wire_contract.py) takes both sides: " + ", ".join(uncovered)
    )


def test_the_branches_of_a_spawn_are_found():
    source = (
        "class E:\n"
        "    def _build_spawn_argv(cls, *, llama_server, model_gguf, alias, port,"
        " ctx_size=None, flash=None, **_):\n"
        "        argv = []\n"
        "        if ctx_size is not None:\n"
        "            argv += ['-c']\n"
        "        if flash:\n"
        "            argv += ['-fa']\n"
        "        return argv\n"
    )
    assert generator().spawn_branches(source, "E._build_spawn_argv") == {"ctx_size", "flash"}


def test_endpoints_are_found_in_every_http_call_form():
    source = (
        "import requests, httpx\n"
        "def a(base):\n"
        "    requests.request('GET', f'{base}/props')\n"
        "    s = requests.Session()\n"
        "    s.post(f'{base}/v1/x')\n"
        "    httpx.patch(f'{base}/v1/settings')\n"
        "    with httpx.Client() as client:\n"
        "        client.get(f'{base}/health')\n"
    )
    assert generator().http_calls(source, "m.py") == {
        ("GET", "/props"),
        ("POST", "/v1/x"),
        ("PATCH", "/v1/settings"),
        ("GET", "/health"),
    }


def test_an_http_call_whose_route_cannot_be_resolved_is_refused():
    with pytest.raises(ValueError, match="no literal route"):
        generator().http_calls("import requests\ndef a(url):\n    requests.get(url)\n", "m.py")


def test_every_module_making_http_calls_is_mapped_to_a_server():
    assert generator().unmapped_http_modules() == []


def test_the_environment_normalizes_paths_before_numbers():
    norm = generator()._Normalizer()
    norm.add("/opt/cuda-3072/bin", "<cuda-bin>")
    assert norm.env({"PATH": "/opt/cuda-3072/bin"}, {}) == {"PATH": "<cuda-bin>"}


# --------------------------------------------- the same file on every OS


def test_the_bodies_are_the_same_whatever_the_path_form(monkeypatch):
    """The machine paths the request capture hands the backend (the MLX
    embedder's model folder) built as Windows or POSIX paths: the bodies
    normalize to the committed contract either way. The native form is the
    generation ``test_the_contract_is_what_the_backend_builds`` compares
    (``PATH_FACTORY`` is ``Path``); this one builds the other OS's form."""
    wire = generator()
    foreign = PurePosixPath if os.name == "nt" else PureWindowsPath
    monkeypatch.setattr(wire, "PATH_FACTORY", foreign)
    assert wire.requests_section() == stored()["requests"]


@pytest.mark.parametrize(
    "raw",
    [
        PureWindowsPath("C:/Users/runner/AppData/Local/Temp/erudi-wire-x/text/model.gguf"),
        PurePosixPath("/tmp/erudi-wire-x/text/model.gguf"),
    ],
    ids=["windows", "posix"],
)
def test_a_machine_path_is_replaced_in_every_form(raw):
    """``str``, ``as_posix``, without the drive, JSON-escaped: an argv token,
    an environment value and a body string all become the placeholder."""
    wire = generator()
    norm = wire._Normalizer()
    norm.add(raw, "<model>")
    forms = {
        str(raw),
        raw.as_posix(),
        str(raw)[len(raw.drive) :],
        raw.as_posix()[len(raw.drive) :],
    }
    for form in forms:
        assert norm.argv(["-m", form]) == ["-m", "<model>"], form
        assert norm.env({"X": form}, {}) == {"X": "<model>"}, form
        assert wire._normalized_body({"model": form}, norm) == {"model": "<model>"}, form
    escaped = json.dumps(str(raw))[1:-1]
    assert norm.env({"X": escaped}, {}) == {"X": "<model>"}
