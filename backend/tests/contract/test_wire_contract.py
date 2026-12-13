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


def test_a_changed_spawn_flag_is_a_difference():
    live = generated()
    mutated = copy.deepcopy(live)
    argv = mutated["spawn"]["llama-chat"]["argv"]["cpu"]
    argv[argv.index("--no-webui")] = "--webui"
    problems = generator().differences(mutated, live)
    assert problems and all("spawn.llama-chat.argv.cpu" in p for p in problems)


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


def test_the_hash_ignores_layout_and_line_endings():
    wire = generator()
    contract = stored()
    reordered = dict(reversed(list(contract.items())))
    assert wire.contract_hash(reordered) == wire.contract_hash(contract)


def test_machine_values_never_reach_the_contract():
    """No path, port or key of the machine that generated it: the file is the
    same on every OS."""

    text = json.dumps(generated())
    wire = generator()
    for value in (str(wire.PORT), wire.API_KEY, str(wire.REPO_ROOT), "\\\\", "/tmp/", "/var/"):
        assert value not in text, value
