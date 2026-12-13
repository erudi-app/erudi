"""The fields the backend reads in what its inference children answer.

An AST walk follows the decoded JSON through each designated parsing
function (``FIELD_READERS`` in ``scripts/dev/wire_contract.py``) and records
every ``x.get("k")`` and ``x["k"]`` on it as a dotted path
(``choices[].delta.reasoning``). The paths are part of the wire contract,
which the mock suite holds the mock to.

The walk fails closed: any use of the decoded JSON in a form it does not
resolve (handed to a function that is not designated, a walrus, an ``in``
test, ``.items()``, ``dict(...)``, a nested function or lambda, tuple
unpacking, ``match``, an attribute, ...) is an error naming the form, and so
is a value leaving the function (returned, stored, passed on) without a
declared escape. A function of ``backend/src/engines``, ``ingestion`` or
``agents`` that decodes JSON (``.json()``, ``json.loads``, ``json.load``) or
receives langchain_openai's raw chunks (``_convert_chunk_to_generation_chunk``)
must be designated, or listed as decoding something other than a child's
answer.

Its written limit: what ``langchain_openai`` reads itself (``content``,
``tool_calls``, ``finish_reason``, ``usage``) is not in ``backend/src``; the
real-server suites cover it (``docs/dev/contracts.md``).
"""

from __future__ import annotations

import textwrap

import pytest

from tests.contract._wire import REGENERATE, generator, stored

pytestmark = pytest.mark.unit


def _reads(source: str, **options) -> list[str]:
    options.setdefault("roots", {"chunk": ""})
    return sorted(generator().field_reads(textwrap.dedent(source), "parse", **options))


def _refused(source: str, form: str, **options) -> None:
    with pytest.raises(generator().UnresolvedRead, match=form):
        _reads(source, **options)


def test_the_reads_are_in_the_contract():
    assert generator().reads_section() == stored()["reads"], f"Run `{REGENERATE}`"


def test_every_json_decoder_is_designated():
    undesignated = generator().undesignated_json_decoders()
    assert undesignated == [], (
        "These functions decode JSON or receive raw stream chunks and are not in "
        "FIELD_READERS (scripts/dev/wire_contract.py): designate each one, so its reads "
        "enter the wire contract, or list it in NOT_WIRE_DECODERS with its reason:\n"
        + "\n".join(undesignated)
    )


def test_no_listed_non_wire_decoder_is_stale():
    assert generator().stale_non_wire_decoders() == []


def test_the_stream_reads_follow_the_chunk():
    assert stored()["reads"]["chat-stream-chunk"] == [
        "choices",
        "choices[].delta",
        "choices[].delta.reasoning",
        "choices[].delta.reasoning_content",
    ]


def test_the_reasoning_effort_capability_is_read_from_props():
    """``_read_props`` hands ``chat_template_caps`` over on the handle; the
    reasoning lever reads it there (``reasoning_lever.py``)."""
    assert "chat_template_caps.supports_reasoning_effort" in stored()["reads"]["llama-props"]


def test_the_langchain_chunk_override_is_designated():
    readers = {(r["file"], r["function"]) for r in generator().FIELD_READERS}
    assert (
        "backend/src/agents/chat_model.py",
        "erudi_chat_openai_class.Erudi_Chat_OpenAI._convert_chunk_to_generation_chunk",
    ) in readers


# ----------------------------------------------------------- the walk itself


def test_a_new_read_is_found():
    reads = _reads(
        """
        def parse(chunk):
            delta = chunk["choices"][0].get("delta") or {}
            delta.get("tool_calls")
        """
    )
    assert reads == ["choices", "choices[].delta", "choices[].delta.tool_calls"]


def test_a_chained_get_with_a_default_is_followed():
    assert _reads("def parse(chunk):\n    chunk.get('a', {}).get('b')\n") == ["a", "a.b"]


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
        def parse(response, out):
            payload = response.json()
            rows = sorted(payload["data"], key=lambda item: item["index"])
            out.extend([row["embedding"] for row in rows])
        """,
        roots={},
        decodes=True,
        escapes={"out.extend(...)": "leaf"},
    )
    assert reads == ["data", "data[].embedding", "data[].index"]


def test_json_loads_is_a_decoder():
    reads = _reads(
        "import json\ndef parse(raw):\n    json.loads(raw).get('k')\n",
        roots={},
        decodes=True,
    )
    assert reads == ["k"]


def test_values_that_are_not_the_answer_are_ignored():
    reads = _reads(
        """
        def parse(chunk, handle):
            handle.get("port")
            settings = {"a": 1}
            settings["a"]
            isinstance(chunk, dict)
            chunk.get("model")
        """
    )
    assert reads == ["model"]


def test_a_designated_helper_is_followed():
    source = "def _h(c):\n    c['secret']\ndef parse(chunk):\n    _h(chunk['x'])\n"
    assert _reads(source, helpers={"_h": {"roots": {"c": ""}, "escapes": {}}}) == [
        "x",
        "x.secret",
    ]


def test_a_declared_escape_is_allowed_and_an_unused_one_is_stale():
    assert _reads("def parse(chunk):\n    return chunk['r']\n", escapes={"return": "leaf"}) == ["r"]
    _refused("def parse(chunk):\n    chunk['r']\n", "stale escape", escapes={"return": "leaf"})


@pytest.mark.parametrize(
    ("form", "source"),
    [
        ("_h", "def _h(c):\n    return c['secret']\ndef parse(chunk):\n    return _h(chunk)\n"),
        ("walrus", "def parse(chunk):\n    if (d := chunk.get('delta')):\n        d.get('x')\n"),
        ("items", "def parse(chunk):\n    for k, v in chunk.items():\n        pass\n"),
        ("'in' test", "def parse(chunk):\n    return 'flag' in chunk\n"),
        ("nested function", "def parse(chunk):\n    def inner():\n        chunk['n']\n"),
        (
            "match",
            "def parse(chunk):\n    match chunk:\n        case {'k': k}:\n            pass\n",
        ),
        ("attribute", "def parse(chunk):\n    d = chunk.get('delta')\n    d.content\n"),
        ("tuple unpacking", "def parse(chunk):\n    a, b = chunk.get('x'), chunk.get('y')\n"),
        ("return", "def parse(chunk):\n    return chunk['r']['s']\n"),
        ("dict", "def parse(chunk):\n    d = dict(chunk)\n"),
        ("iter", "def parse(chunk):\n    first = next(iter(chunk['choices']))\n"),
        ("max", "def parse(chunk):\n    max(chunk['data'], key=lambda r: r['score'])\n"),
        ("lambda", "def parse(chunk):\n    later = lambda: chunk['x']\n"),
        ("dict unpacking", "def parse(chunk):\n    merged = {**chunk}\n"),
        ("handle", "def parse(chunk, handle):\n    handle['caps'] = chunk.get('caps')\n"),
        ("dynamic key", "def parse(chunk, name):\n    chunk.get(name)\n"),
    ],
)
def test_a_form_the_walk_cannot_resolve_is_refused(form, source):
    _refused(source, form)
