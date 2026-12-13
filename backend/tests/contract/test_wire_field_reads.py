"""The fields the backend reads in what its inference children answer.

An AST walk follows the decoded JSON through each designated parsing
function (``FIELD_READERS`` in ``scripts/dev/wire_contract.py``) and records
every ``x.get("k")`` and ``x["k"]`` on it as a dotted path
(``choices[].delta.reasoning``). The paths are part of the wire contract,
which the mock suite holds the mock to. Red when a field read changes without
the contract, when a function decodes a child's JSON (``<response>.json()``)
and is not designated, and when a read's key is not a literal the walk can
resolve.

Its written limit: what ``langchain_openai`` reads itself (``content``,
``tool_calls``, ``finish_reason``, ``usage``) is not in ``backend/src``; the
real-server suites cover it (``docs/dev/contracts.md``).
"""

from __future__ import annotations

import textwrap

import pytest

from tests.contract._wire import REGENERATE, generator, stored

pytestmark = pytest.mark.unit


def _reads(source: str, function: str = "parse", root: str | None = "chunk") -> list[str]:
    return sorted(generator().field_reads(textwrap.dedent(source), function, root))


def test_the_reads_are_in_the_contract():
    assert generator().reads_section() == stored()["reads"], f"Run `{REGENERATE}`"


def test_every_json_decoder_is_designated():
    undesignated = generator().undesignated_json_decoders()
    assert undesignated == [], (
        "These functions decode an answer with .json() and are not in FIELD_READERS "
        "(scripts/dev/wire_contract.py): designate each one, so its reads enter the "
        "wire contract:\n" + "\n".join(undesignated)
    )


def test_the_stream_reads_follow_the_chunk():
    assert stored()["reads"]["chat-stream-chunk"] == [
        "choices",
        "choices[].delta",
        "choices[].delta.reasoning",
        "choices[].delta.reasoning_content",
    ]


# ----------------------------------------------------------- the walk itself


def test_a_new_read_is_found():
    reads = _reads(
        """
        def parse(chunk):
            delta = chunk["choices"][0].get("delta") or {}
            return delta.get("tool_calls")
        """
    )
    assert reads == ["choices", "choices[].delta", "choices[].delta.tool_calls"]


def test_a_key_from_a_module_constant_is_resolved():
    reads = _reads(
        """
        FIELDS = ("reasoning_content", "reasoning")
        KEY = "delta"

        def parse(chunk):
            delta = chunk.get(KEY)
            for field in FIELDS:
                delta.get(field)
        """
    )
    assert reads == ["delta", "delta.reasoning", "delta.reasoning_content"]


def test_a_decoded_answer_is_followed_through_loops_and_comprehensions():
    reads = _reads(
        """
        def parse(response):
            payload = response.json()
            rows = sorted(payload["data"], key=lambda item: item["index"])
            return [row["embedding"] for row in rows]
        """,
        root=None,
    )
    assert reads == ["data", "data[].embedding", "data[].index"]


def test_values_that_are_not_the_answer_are_ignored():
    reads = _reads(
        """
        def parse(chunk, handle):
            handle.get("port")
            settings = {"a": 1}
            settings["a"]
            return chunk.get("model")
        """
    )
    assert reads == ["model"]


def test_a_key_the_walk_cannot_resolve_is_refused():
    with pytest.raises(generator().UnresolvedRead, match="name"):
        _reads(
            """
            def parse(chunk, name):
                return chunk.get(name)
            """
        )
