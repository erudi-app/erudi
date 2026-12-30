"""The turn scope of slipped messages (#798, V7-2).

During the turn they slipped into, the messages taken from the queue at a
tool boundary are not turn boundaries: every internal bound of the turn (its
tool results sent whole, the compaction's cutoff and pause, the measured
hops, the refusal of a message too long) is its question's. Outside that turn
a slipped message is an ordinary user message, marked nowhere. The bounds all
find the turn's question through ``last_human_index``; the registry reaches
them through a context variable the runner sets in the task that iterates the
agent.
"""

from __future__ import annotations

import asyncio
import contextvars
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agents.middleware import past_tool_result_ids
from src.agents.mid_turn import TurnSlipped, bounds_a_turn, enter_turn
from src.agents.token_accounting import last_human_index

pytestmark = pytest.mark.unit

CALL = {"name": "search_knowledge_base", "args": {"query": "x"}, "id": "abcdefghi"}


def _history():
    return [
        HumanMessage("q1", id="q1"),
        AIMessage("", id="call", tool_calls=[CALL]),
        ToolMessage("excerpts", tool_call_id="abcdefghi", name="search_knowledge_base", id="kb"),
        HumanMessage("slipped", id="g1"),
    ]


def _in_turn(fn, slipped_ids):
    """``fn()`` run in a fresh context whose running turn slipped ``slipped_ids``."""
    registry = TurnSlipped()
    registry.add([HumanMessage("", id=i) for i in slipped_ids])

    def run():
        enter_turn(registry)
        return fn()

    return contextvars.copy_context().run(run)


def test_outside_a_turn_a_slipped_message_is_the_last_user_message():
    assert last_human_index(_history()) == 3
    assert bounds_a_turn(_history()[3]) is True


def test_during_its_turn_the_bounds_are_the_turns_question():
    assert _in_turn(lambda: last_human_index(_history()), {"g1"}) == 0
    assert _in_turn(lambda: bounds_a_turn(_history()[3]), {"g1"}) is False


def test_the_turns_own_search_result_is_not_past_during_the_turn():
    """Its result is sent whole on the hop after the slipped message; on the
    next turn it is a past result like any other."""
    assert _in_turn(lambda: past_tool_result_ids(_history()), {"g1"}) == frozenset()
    assert past_tool_result_ids(_history()) == frozenset({"kb"})


async def test_the_registry_reaches_the_tasks_of_the_turn_and_nothing_else():
    registry = TurnSlipped()

    async def turn():
        enter_turn(registry)
        registry.add([HumanMessage("slipped", id="g1")])

        async def node():
            return last_human_index(_history())

        return await asyncio.create_task(node())

    assert await asyncio.create_task(turn()) == 0
    # The caller's context never saw the registry.
    assert last_human_index(_history()) == 3


def test_a_message_is_written_once_and_the_missing_ones_are_found():
    registry = TurnSlipped()
    g1, g2 = HumanMessage("a", id="g1"), HumanMessage("b", id="g2")
    registry.add([g1])
    registry.add([g1, g2])

    assert [h.id for h in registry.humans] == ["g1", "g2"]
    assert [h.id for h in registry.missing_from([HumanMessage("a", id="g1")])] == ["g2"]


# =====================================================================
# Every site that tells a user message goes through the scope
# =====================================================================

AGENTS = Path(__file__).resolve().parents[1] / "src" / "agents"

# The comparisons on the ``human`` type that are structural, not a turn's
# bound: what a template or a thread needs whatever the message is.
STRUCTURAL = {
    # The helpers themselves.
    ("mid_turn.py", "bounds_a_turn"),
    # A thread ending with a user message needs an answer to close it.
    ("runner.py", "_closing_messages"),
    # A take-back or a truncation finds its anchor by id among the user
    # messages, out of any turn, and tells a later question from the
    # messages that slipped into the turn it takes back.
    ("runner.py", "_truncate_committed"),
    ("runner.py", "_later_question"),
    # The settle of the queue finds the latest question of a thread.
    ("runner.py", "athread_questions"),
    # The system prompt folds into the first user message of the request.
    ("middleware.py", "_fold"),
    # Two user messages in a row need a separator on a strict template.
    ("middleware.py", "_separate"),
    # Image costs live on user messages.
    ("middleware.py", "aafter_model"),
    # The user messages an interrupted-answer line closes, in past turns:
    # the question and the messages that slipped into its turn alike, which
    # a turn's bounds would tell apart.
    ("middleware.py", "stopped_question_ids"),
    # Every user message of the thread, the turn's question and the messages
    # slipped into its answer alike: the latest that tells says which language
    # to answer in, and an earlier request for the answers' language lasts.
    ("tools.py", "turn_question"),
    # A paused step (#902) is an AI message whose calls have no results: a
    # user message after it, slipped or not, means the step is no longer the
    # thread's open one (messages slip in after a step's results only).
    ("runner.py", "ahas_open_step"),
}

_HUMAN = re.compile(r"""(==|!=)\s*["']human["']|["']human["']\s*(==|!=)""")


def _enclosing_function(lines: list, index: int) -> str:
    for line in reversed(lines[: index + 1]):
        match = re.match(r"\s*(?:async\s+)?def\s+(\w+)", line)
        if match:
            return match.group(1)
    return "<module>"


def test_every_user_message_test_is_a_turn_bound_or_structural():
    found = set()
    for path in sorted(AGENTS.glob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if _HUMAN.search(line):
                found.add((path.name, _enclosing_function(lines, index)))
    unexplained = found - STRUCTURAL
    assert not unexplained, (
        f"{sorted(unexplained)} tell a user message by its type: a turn's bound goes through "
        f"last_human_index or bounds_a_turn (src/agents/mid_turn.py); a structural test is "
        f"listed in STRUCTURAL with its reason"
    )
    assert STRUCTURAL - found == set(), f"{sorted(STRUCTURAL - found)} no longer exist"
