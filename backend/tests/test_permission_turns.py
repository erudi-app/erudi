"""Turns that pause on an approval card and resume from its answer (#902).

The runner's half of the T6 recipes (work/160/trial-t6): a step that asks
pauses the turn on one interrupt; the card's answer flips the step's rows and
resumes it, and the resumed step takes each call's fate from its row -- a
refused call never runs (E1); a mixed step runs its allowed call and refuses
the asked one in call order; a pause skips the curated empty turn and the
second request of #90 (X2); the tool-step count survives the resumes (E2); the Arena has
no permission step, a turn without a checkpointer refuses what would ask
(fail closed) and a pausing step refuses to run without one (X3); a name
the model invented is no permission matter (B1); the rules are read again
at the resume (S4).
The model is scripted, the store in memory; the graph and the checkpointer
are the real ones.
"""

from __future__ import annotations

import itertools

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import runner as runner_module
from src.agents.curated_turns import curated_text
from src.agents.permission_middleware import (
    NOT_AUTHORIZED,
    REFUSED_BY_RULE,
    REFUSED_SHARED_ID,
    _PermissionMiddleware,
)
from src.agents.permissions import (
    MODE_ASK,
    MODE_NEVER_ASK,
    PermissionSettings,
    StepRow,
)
from src.agents.runner import AgentRunner, GenParams, TurnPermissions, recursion_limit_for
from src.core import config
from src.engines.base_engine import BaseEngine
from tests._helpers import ToolableFakeChatModel

pytestmark = pytest.mark.unit

_PARAMS = GenParams(temperature=0.5, top_p=0.9, max_tokens=64)


class _Engine(BaseEngine):
    pass


class _Llm:
    id = 7
    link = "/fake/path"
    name = "Test 7B"
    param_size = 7.0


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    yield
    _Engine._last_used = None


class _Store:
    """The permission store, in memory: the rows of each step, by the
    thread's AI message id."""

    def __init__(self, mode=MODE_ASK, rules=None):
        self.mode = mode
        self.rules = dict(rules or {})
        self.rows: dict = {}

    async def settings(self, conversation_id):
        return PermissionSettings(self.mode, {}, dict(self.rules))

    async def step_rows(self, conversation_id, message_id):
        return list(self.rows.get(message_id, []))

    async def record_step(self, conversation_id, message_id, calls):
        approval_id = f"card-{len(self.rows) + 1}"
        self.recorded = list(calls)
        self.rows[message_id] = [
            StepRow(approval_id, c.tool_call_id, c.status, None, c.decided_by) for c in calls
        ]
        return approval_id

    def answer(self, approval_id, status, reason=None):
        """The route's flip: the pending rows of the card take ``status``."""
        flipped = 0
        for message_id, rows in self.rows.items():
            new = []
            for row in rows:
                if row.approval_id == approval_id and row.status == "pending":
                    row = StepRow(row.approval_id, row.tool_call_id, status, reason, "user")
                    flipped += 1
                new.append(row)
            self.rows[message_id] = new
        return flipped

    def statuses(self):
        return {r.tool_call_id: r.status for rows in self.rows.values() for r in rows}


RUNS: list = []


@tool
def delete_file(path: str) -> str:
    """Delete a file."""
    RUNS.append(("delete_file", path))
    return f"deleted {path}"


@tool
def read_file(path: str) -> str:
    """Read a file."""
    RUNS.append(("read_file", path))
    return f"contents of {path}"


@pytest.fixture(autouse=True)
def _runs():
    RUNS.clear()
    yield


def _call(name, path, call_id):
    return {"name": name, "args": {"path": path}, "id": call_id}


def _patch_model(monkeypatch, model):
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: model)


async def _turn(runner, store, *, resume=None, question="go", tools=(delete_file, read_file)):
    return [
        e
        async for e in runner.astream_text(
            llm=_Llm(),
            user_message=question,
            system_prompt="s",
            params=_PARAMS,
            thread_id="5",
            summarize=False,
            tools=list(tools),
            permissions=TurnPermissions(5, store),
            resume=resume,
        )
    ]


async def _messages(checkpointer):
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": "5"}})
    return tup.checkpoint["channel_values"]["messages"]


def _answer(events):
    return "".join(e["text"] for e in events if e["t"] == "answer")


async def test_a_step_that_asks_pauses_the_turn_on_one_card(monkeypatch):
    model = ToolableFakeChatModel(
        messages=iter([AIMessage(content="", tool_calls=[_call("delete_file", "x.txt", "c1")])])
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    store = _Store()

    events = await _turn(AgentRunner(checkpointer=checkpointer), store)

    assert [e["t"] for e in events] == ["tool_call", "approval_request"]
    card = events[-1]
    assert card["approval_id"] == "card-1"
    assert card["mode"] == MODE_ASK
    assert [c["tool_call_id"] for c in card["calls"]] == ["c1"]
    assert card["calls"][0]["tool"] == "delete_file"
    assert card["calls"][0]["args"] == {"path": "x.txt"}
    assert card["calls"][0]["explanation"] == {"key": "generic", "params": {"tool": "delete_file"}}
    assert RUNS == []
    assert store.statuses() == {"c1": "pending"}
    # Nothing closed the turn (X2): no curated empty answer, no closure.
    assert [m.type for m in await _messages(checkpointer)] == ["human", "ai"]


async def test_an_approved_call_runs_once_when_the_turn_resumes(monkeypatch):
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("delete_file", "x.txt", "c1")]),
                AIMessage(content="Deleted."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store()
    card = (await _turn(runner, store))[-1]

    assert store.answer(card["approval_id"], "approved") == 1
    events = await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert RUNS == [("delete_file", "x.txt")]
    assert _answer(events) == "Deleted."
    assert [m.type for m in await _messages(checkpointer)] == ["human", "ai", "tool", "ai"]


async def test_a_refused_call_never_runs_and_the_model_reads_the_reason(monkeypatch):
    """E1's rule: the route flips the row before it resumes, so the resumed
    step finds no pending row and must take the refusal from the row."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("delete_file", "x.txt", "c1")]),
                AIMessage(content="Kept."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store()
    card = (await _turn(runner, store))[-1]

    store.answer(card["approval_id"], "refused", "keep it")
    events = await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert RUNS == []
    messages = await _messages(checkpointer)
    result = messages[2]
    assert result.type == "tool" and result.status == "error"
    assert result.content == "Refused by the user: keep it"
    assert _answer(events) == "Kept."


async def test_a_mixed_step_asks_only_for_its_asked_call_and_keeps_the_call_order(monkeypatch):
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        _call("read_file", "a.txt", "r1"),
                        _call("delete_file", "x.txt", "d1"),
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store(rules={"read_file": "allow"})
    card = (await _turn(runner, store))[-1]

    assert [c["tool_call_id"] for c in card["calls"]] == ["d1"]
    assert RUNS == []  # nothing runs while the step waits
    assert store.statuses() == {"r1": "approved", "d1": "pending"}
    store.answer(card["approval_id"], "refused")
    await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert RUNS == [("read_file", "a.txt")]
    messages = await _messages(checkpointer)
    assert [(m.type, getattr(m, "tool_call_id", None)) for m in messages[2:4]] == [
        ("tool", "r1"),
        ("tool", "d1"),
    ]
    assert messages[3].content == "Refused by the user."


async def test_a_refuse_rule_refuses_without_a_card_and_says_so_on_the_call(monkeypatch):
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("delete_file", "x.txt", "c1")]),
                AIMessage(content="Not allowed."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    store = _Store(rules={"delete_file": "refuse"})

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), store)

    assert RUNS == []
    assert not any(e["t"] == "approval_request" for e in events)
    call = next(e for e in events if e["t"] == "tool_call")
    assert call["permission"] == "refused_by_rule"
    assert store.rows == {}  # nothing asked: nothing recorded
    assert _answer(events) == "Not allowed."


async def test_never_ask_runs_an_ask_rule_and_marks_the_call(monkeypatch):
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("delete_file", "x.txt", "c1")]),
                AIMessage(content="Gone."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    store = _Store(mode=MODE_NEVER_ASK)

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), store)

    assert RUNS == [("delete_file", "x.txt")]
    assert next(e for e in events if e["t"] == "tool_call")["permission"] == "never_ask"


async def test_an_allow_rule_runs_silently(monkeypatch):
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("read_file", "a.txt", "c1")]),
                AIMessage(content="Read."),
            ]
        )
    )
    _patch_model(monkeypatch, model)

    events = await _turn(
        AgentRunner(checkpointer=InMemorySaver()), _Store(rules={"read_file": "allow"})
    )

    assert RUNS == [("read_file", "a.txt")]
    assert "permission" not in next(e for e in events if e["t"] == "tool_call")


async def test_a_pause_after_a_tool_result_does_not_answer_with_that_result(monkeypatch):
    """X2: a pause at a later step has a tool result in hand, and no answer:
    neither that result nor a curated line may close the turn."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("read_file", "a.txt", "r1")]),
                AIMessage(content="", tool_calls=[_call("delete_file", "a.txt", "d1")]),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    store = _Store(rules={"read_file": "allow"})

    events = await _turn(AgentRunner(checkpointer=checkpointer), store)

    assert _answer(events) == ""
    assert events[-1]["t"] == "approval_request"
    assert [m.type for m in await _messages(checkpointer)] == ["human", "ai", "tool", "ai"]


async def test_the_tool_step_count_survives_the_resumes(monkeypatch):
    """E2: every resume starts LangGraph's budget again; the permission step
    counts the turn's steps from the thread and stops it past the budget."""
    monkeypatch.setattr(runner_module, "MAX_TOOL_HOPS", 2)
    calls = (
        AIMessage(content="", tool_calls=[_call("delete_file", f"f{i}", f"c{i}")])
        for i in itertools.count()
    )
    _patch_model(monkeypatch, ToolableFakeChatModel(messages=calls))
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store()

    card = (await _turn(runner, store))[-1]
    store.answer(card["approval_id"], "approved")
    card = (await _turn(runner, store, resume={"approval_id": card["approval_id"]}))[-1]
    assert card["t"] == "approval_request"
    store.answer(card["approval_id"], "approved")
    events = await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert not any(e["t"] == "approval_request" for e in events)
    assert RUNS == [("delete_file", "f0"), ("delete_file", "f1")]
    # The loop-limit ending of #277: a curated line, never the last tool result.
    assert _answer(events) == curated_text("loop_limit")
    messages = await _messages(checkpointer)
    assert messages[-1].type == "ai" and not messages[-1].tool_calls


async def test_a_call_to_a_tool_the_turn_does_not_offer_gets_no_card(monkeypatch):
    """B1: a name the model invented is no permission matter. No row, no
    card: the agent's own unknown-tool error answers it, as before #902."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("python", "x.py", "p1")]),
                AIMessage(content="Sorry."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    store = _Store()

    events = await _turn(AgentRunner(checkpointer=checkpointer), store)

    assert not any(e["t"] == "approval_request" for e in events)
    assert store.rows == {}
    result = (await _messages(checkpointer))[2]
    assert result.type == "tool" and result.status == "error"
    assert "is not a valid tool" in result.content
    assert _answer(events) == "Sorry."


async def test_a_mixed_step_asks_only_about_its_offered_calls(monkeypatch):
    """B1: the invented call beside an asked one is neither recorded nor on
    the card; once the card is answered it gets the unknown-tool error."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "files.delete", "args": {"path": "/"}, "id": "f1"},
                        _call("delete_file", "x.txt", "d1"),
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store()
    card = (await _turn(runner, store))[-1]

    assert [c["tool"] for c in card["calls"]] == ["delete_file"]
    assert [c.tool_name for c in store.recorded] == ["delete_file"]
    store.answer(card["approval_id"], "approved")
    await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert RUNS == [("delete_file", "x.txt")]
    messages = await _messages(checkpointer)
    assert "is not a valid tool" in messages[2].content
    assert messages[3].content == "deleted x.txt"


async def test_a_repeated_id_never_runs_a_call_the_card_did_not_show(monkeypatch):
    """R2-S1: two calls under one id that would ask cannot both be shown on
    one card row: every call under that id is refused (fail closed), and
    the card shows the other asked calls of the step, which alone run."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        _call("delete_file", "shown.txt", "same"),
                        _call("delete_file", "unseen.txt", "same"),
                        _call("delete_file", "own.txt", "own"),
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store()
    card = (await _turn(runner, store))[-1]

    assert [c["args"] for c in card["calls"]] == [{"path": "own.txt"}]
    assert [c.tool_call_id for c in store.recorded] == ["own"]
    store.answer(card["approval_id"], "approved")
    await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert RUNS == [("delete_file", "own.txt")]
    results = [m.content for m in (await _messages(checkpointer))[2:5]]
    assert results == [REFUSED_SHARED_ID, REFUSED_SHARED_ID, "deleted own.txt"]


async def test_a_repeated_id_with_a_call_that_asks_is_refused_without_a_card(monkeypatch):
    """R2-S1: an allowed call sharing its id with an asked one is refused
    with it; with nothing else to ask, no card shows."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        _call("read_file", "a.txt", "same"),
                        _call("delete_file", "x.txt", "same"),
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    store = _Store(rules={"read_file": "allow"})

    events = await _turn(AgentRunner(checkpointer=checkpointer), store)

    assert not any(e["t"] == "approval_request" for e in events)
    assert store.rows == {}
    assert RUNS == []
    results = [m.content for m in (await _messages(checkpointer))[2:4]]
    assert results == [REFUSED_SHARED_ID, REFUSED_SHARED_ID]
    assert _answer(events) == "Done."


async def test_calls_that_all_run_may_share_an_id(monkeypatch):
    """A repeated id with no call to ask about runs as before."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        _call("read_file", "a.txt", "same"),
                        _call("read_file", "b.txt", "same"),
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)

    events = await _turn(
        AgentRunner(checkpointer=InMemorySaver()), _Store(rules={"read_file": "allow"})
    )

    assert RUNS == [("read_file", "a.txt"), ("read_file", "b.txt")]
    assert _answer(events) == "Done."


async def test_a_refuse_rule_set_while_the_card_waits_wins_at_the_resume(monkeypatch):
    """S4: the rules are read again when the step resumes. A Refuse set
    meanwhile refuses the call a rule had approved at the pause, and the
    asked call the user allowed once."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        _call("read_file", "a.txt", "r1"),
                        _call("delete_file", "x.txt", "d1"),
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store(rules={"read_file": "allow"})
    card = (await _turn(runner, store))[-1]

    store.rules = {"read_file": "refuse", "delete_file": "refuse"}
    store.answer(card["approval_id"], "approved")
    events = await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert RUNS == []
    messages = await _messages(checkpointer)
    assert [m.content for m in messages[2:4]] == [REFUSED_BY_RULE, REFUSED_BY_RULE]
    assert _answer(events) == "Done."


async def test_a_call_a_rule_refused_at_the_pause_keeps_the_rule_s_text(monkeypatch):
    """N1: in a resumed mixed step, a call refused by a rule tells the model
    so, never "Refused by the user."."""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        _call("read_file", "a.txt", "r1"),
                        _call("delete_file", "x.txt", "d1"),
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store(rules={"read_file": "refuse"})
    card = (await _turn(runner, store))[-1]

    store.answer(card["approval_id"], "approved")
    events = await _turn(runner, store, resume={"approval_id": card["approval_id"]})

    assert RUNS == [("delete_file", "x.txt")]
    messages = await _messages(checkpointer)
    assert messages[2].content == REFUSED_BY_RULE
    assert _answer(events) == "Done."


@pytest.mark.parametrize("rule", ["ask", "refuse"])
async def test_a_turn_without_a_checkpointer_refuses_what_would_ask(monkeypatch, rule):
    """S7: a turn that cannot pause (no checkpointer) fails closed: a call
    that would ask, or a rule refuses, never runs, and no card is shown.
    (The Arena passes no permissions at all: tests/test_arena.py.)"""
    model = ToolableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[_call("delete_file", "x.txt", "c1")]),
                AIMessage(content="Done."),
            ]
        )
    )
    _patch_model(monkeypatch, model)
    store = _Store(rules={"delete_file": rule})

    events = [
        e
        async for e in AgentRunner(checkpointer=None).astream_text(
            llm=_Llm(),
            user_message="go",
            system_prompt="s",
            params=_PARAMS,
            thread_id=None,
            summarize=False,
            tools=[delete_file],
            permissions=TurnPermissions(5, store),
        )
    ]

    assert RUNS == []
    assert not any(e["t"] == "approval_request" for e in events)
    assert store.rows == {}
    assert _answer(events) == "Done."
    results = [e["text"] for e in events if e["t"] == "tool_result"]
    assert results == [NOT_AUTHORIZED if rule == "ask" else REFUSED_BY_RULE]


async def test_the_permission_step_refuses_to_run_without_a_checkpointer():
    """X3: ``interrupt()`` without a checkpointer ends the graph silently."""
    model = ToolableFakeChatModel(
        messages=iter([AIMessage(content="", tool_calls=[_call("delete_file", "x.txt", "c1")])])
    )
    agent = create_agent(
        model,
        tools=[delete_file],
        middleware=[
            _PermissionMiddleware(5, _Store(), max_hops=3, offered=frozenset({"delete_file"}))
        ],
    )

    with pytest.raises(RuntimeError, match="checkpointed"):
        await agent.ainvoke({"messages": [("user", "go")]})
    assert RUNS == []


def test_the_recursion_limit_follows_the_nodes_of_the_agent():
    model = ToolableFakeChatModel(messages=iter([]))
    bare = create_agent(model, tools=[read_file])
    guarded = create_agent(
        model,
        tools=[read_file],
        middleware=[
            _PermissionMiddleware(5, _Store(), max_hops=3, offered=frozenset({"read_file"}))
        ],
    )

    assert recursion_limit_for(bare, 10) == 2 * 11
    assert recursion_limit_for(guarded, 10) == 3 * 11


def test_the_permission_step_is_always_told_which_tools_are_offered():
    """N8 (round 2): no default that would count every name as offered (an
    invented ``files.delete`` would then get a real card and rule)."""
    with pytest.raises(TypeError):
        _PermissionMiddleware(5, _Store(), max_hops=3)
