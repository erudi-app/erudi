"""A command of the shell called as a tool is the ``bash`` call it means (#578).

The excerpts are what Qwen3.5 4B sent: the memory was refused as "not a valid
tool", lost, and the model told the user it had kept it.
"""

import json
from itertools import chain

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as runner_module
from src.agents.permissions import MODE_NEVER_ASK
from src.agents.runner import AgentRunner
from src.agents.tool_call_bound import MAX_ARGUMENT_CHARS
from src.memory.shelf import MEMORY_COMMANDS
from src.shell.called_as_tool import HOW, command_of, not_a_tool
from src.shell.reads import DOCUMENT_COMMANDS, RECORDING_COMMANDS
from src.shell.tool import bash
from tests import test_shell_turns as turns
from tests import test_tool_call_bound as bound
from tests.test_memory_shell import MemoryShell, _cards, trashed  # noqa: F401
from tests.test_shell_turns import _Store, _tool_results, _turn
from tests.test_tool_call_bound import _chunk, _client, _ending, _fragments

home, _engine = turns.home, turns._engine  # fixtures
server = bound.server

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name, args, command",
    [
        # What the model sent.
        (
            "remember",
            {"title": "Sœur Inès", "detail": "Nom : Inès. Anniversaire : 4 mars."},
            "remember 'Sœur Inès' 'Nom : Inès. Anniversaire : 4 mars.'",
        ),
        ("look", {"command": "erudi-t5-sign.png"}, "look erudi-t5-sign.png"),
        # Other names, another order, one text alone, what is empty.
        ("note", {"content": "in euros", "name": "Amounts"}, "note Amounts 'in euros'"),
        ("note", {"title": "Amounts", "why": "in euros"}, "note Amounts 'in euros'"),
        ("note", {"why": "in euros", "title": "Amounts"}, "note Amounts 'in euros'"),
        ("remember", {"text": "Answer in French"}, "remember 'Answer in French'"),
        ("remember", {"title": "Alone", "detail": None}, "remember Alone"),
        ("note", {"args": ["Amounts", "in euros"]}, "note Amounts 'in euros'"),
        # Nothing of a text is read by the shell.
        (
            "note",
            {"title": "It's $(rm -rf ~)", "detail": '`x` "y"\n; rm z'},
            "note 'It'\"'\"'s $(rm -rf ~)' '`x` \"y\"\n; rm z'",
        ),
        ("note", {"title": "Groceries", "detail": "- milk"}, "note -- Groceries '- milk'"),
        ("forget", {"id": "k3f9ab"}, "forget k3f9ab"),
        ("forget", {"memory_id": 123456}, "forget 123456"),
        ("doc", {"file": "my report.pdf"}, "doc 'my report.pdf'"),
        ("doc", {"pages": "5-9", "path": "r.pdf"}, "doc r.pdf 5-9"),
        ("doc", {"file": "r.pdf", "page": 7}, "doc r.pdf 7"),
        ("doc", {"command": "r.pdf 7-"}, "doc r.pdf 7-"),
        ("doc", {"command": "my report.pdf"}, "doc 'my report.pdf'"),
        ("doc", {"file": "-p.pdf"}, "doc ./-p.pdf"),
        ("look", {"images": ["a.png", "b c.png"]}, "look a.png 'b c.png'"),
        ("install-skill", {"folder": "report"}, "install-skill report"),
        ("install_skill", {"folder": "report"}, "install-skill report"),
        # The command line itself.
        ("remember", {"command": 'remember "A" "b"'}, 'remember "A" "b"'),
        ("remember", {"command": '"A title" "b"'}, "remember 'A title' b"),
        ("look", {"cmd": "look a.png"}, "look a.png"),
    ],
)
def test_the_arguments_that_make_one_command(name, args, command):
    assert command_of(name, args) == command


@pytest.mark.parametrize(
    "name, args",
    [
        ("remember", {}),
        ("remember", {"title": ""}),
        ("remember", {"title": "A", "name": "B"}),
        ("remember", {"one": "A", "two": "B"}),
        ("remember", {"title": "A", "detail": "b", "tags": "c"}),
        ("remember", {"title": "A", "detail": {"x": 1}}),
        ("remember", {"title": True}),
        ("note", {"args": ["a", "b", "c"]}),
        ("note", {"title": "a\0b"}),
        ("forget", {"id": "a", "why": "b"}),
        ("forget", {"ids": ["a", "b"]}),
        ("doc", {"file": "r.pdf", "query": "budget"}),
        ("doc", {"from": 5, "to": 9}),
        ("look", {"image": "a.png", "question": "what is it?"}),
        ("install-skill", {"folder": "a", "name": "b"}),
    ],
)
def test_the_arguments_that_do_not_say_which_command(name, args):
    assert command_of(name, args) is None
    said = not_a_tool(name)
    assert name in said and "bash" in said and HOW[name] in said


def test_every_command_of_the_shell_says_how_it_is_called():
    assert set(HOW) == RECORDING_COMMANDS | DOCUMENT_COMMANDS


# ------------------------------------------------------------ in the stream


@tool
def remember(title: str, detail: str) -> str:
    """Another server's tool of that name."""
    return "theirs"


@tool
def web_search(query: str) -> str:
    """Search the web."""
    return "result"


ARGS = json.dumps({"title": "Sister", "detail": "Ines, 4 March"}, ensure_ascii=False)
MEANT = [("bash", {"command": "remember Sister 'Ines, 4 March'"})]


async def _step(server, hop, tools):
    server.hops = [hop]
    chunks = [c async for c in _client().bind_tools(tools).astream([HumanMessage("q")])]
    total = chunks[0]
    for chunk in chunks[1:]:
        total = total + chunk
    named = {t["name"] for c in chunks for t in c.tool_call_chunks if t["name"]}
    return total, named


def _calls(message):
    return [(c["name"], c["args"]) for c in message.tool_calls]


def _whole(name, args):
    call = {"index": 0, "id": "c0", "function": {"name": name, "arguments": args}}
    return [_chunk({"tool_calls": [call]}, "tool_calls")]


@pytest.mark.parametrize("whole", [False, True], ids=["streamed", "in one chunk"])
async def test_the_call_goes_out_as_bash_and_never_under_its_own_name(server, whole):
    hop = (
        _whole("remember", ARGS)
        if whole
        else chain(_fragments(0, ARGS, name="remember"), _ending())
    )
    step, named = await _step(server, hop, [bash])
    assert _calls(step) == MEANT and named == {"bash"}


async def test_the_call_written_as_text_too(server):
    text = '{"name": "remember", "arguments": ' + ARGS + "}\n</tool_call>"
    step, _ = await _step(server, [_chunk({"content": text})], [bash])
    assert _calls(step) == MEANT and step.content == ""


async def test_a_tool_of_that_name_offered_by_someone_else_is_theirs(server):
    hop = chain(_fragments(0, ARGS, name="remember"), _ending())
    step, _ = await _step(server, hop, [bash, remember])
    assert _calls(step) == [("remember", json.loads(ARGS))]


async def test_without_the_shell_nothing_is_read_as_a_command(server):
    hop = chain(_fragments(0, ARGS, name="remember"), _ending())
    step, _ = await _step(server, hop, [web_search])
    assert _calls(step) == [("remember", json.loads(ARGS))]


async def test_the_same_command_called_both_ways_runs_once(server):
    again = json.dumps(MEANT[0][1])
    hop = chain(_fragments(0, ARGS, name="remember"), _fragments(1, again, name="bash"), _ending())
    step, _ = await _step(server, hop, [bash])
    assert _calls(step) == MEANT


async def test_a_long_text_has_the_shells_bound(server):
    long = json.dumps({"title": "Minutes", "detail": "word " * 1000})
    assert len(long) > MAX_ARGUMENT_CHARS
    step, _ = await _step(server, chain(_fragments(0, long, name="note"), _ending()), [bash])
    assert [name for name, _args in _calls(step)] == ["bash"]


# ------------------------------------------------------------ in a turn


async def _run(monkeypatch, server, shell, *hops, saver=None):
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: _client())
    server.hops = [list(hop) for hop in hops]
    return await _turn(AgentRunner(checkpointer=saver or InMemorySaver()), shell)


ANSWER = [_chunk({"content": "Kept."}), *_ending("stop")]


async def test_the_card_the_trace_and_the_history_see_the_bash_call(monkeypatch, home, server):
    shell = MemoryShell(home, _Store())
    saver = InMemorySaver()
    call = chain(_fragments(0, ARGS, name="remember"), _ending())
    events = await _run(monkeypatch, server, shell, call, saver=saver)

    (card,) = _cards(events)
    (asked,) = card["calls"]
    assert (asked["tool"], asked["args"]) == MEANT[0]
    assert asked["explanation"]["memories"] == [
        {"key": "remembers", "title": "Sister", "detail": "Ines, 4 March"}
    ]
    assert [(e["name"], e["args"]) for e in events if e["t"] == "tool_call"] == MEANT
    state = await saver.aget({"configurable": {"thread_id": "5"}})
    assert _calls(state["channel_values"]["messages"][1]) == MEANT

    server.hops = [ANSWER]
    shell.store.answer(card["approval_id"], "approved")
    await _turn(AgentRunner(checkpointer=saver), shell, resume={"approval_id": card["approval_id"]})
    assert shell.kept()["shared"] == ["Sister"]


async def test_a_call_that_is_no_command_reads_how_to_make_one(monkeypatch, home, server):
    shell = MemoryShell(home, _Store(MODE_NEVER_ASK))
    saver = InMemorySaver()
    unclear = _fragments(0, '{"one": "a", "two": "b"}', name="remember")
    await _run(monkeypatch, server, shell, chain(unclear, _ending()), ANSWER, saver=saver)
    (result,) = await _tool_results(saver)
    assert result.content == not_a_tool("remember") and result.status == "error"
    assert shell.kept() == {"shared": [], "notes": []}


def test_the_memory_commands_are_the_ones_the_prompt_names():
    assert MEMORY_COMMANDS <= set(HOW)
