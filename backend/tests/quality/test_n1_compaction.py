"""`n1.compaction.auto` compacts, offline: its turns, counted the way the
backend counts them, cross the trigger of a 4,096-token window at 50 % and
leave the summarizer a gain above its futility guard, on the turn that judges
C1 and not before; the turn that recalls the fact comes after.

The counts bound Qwen's tokenizer on English prose from both sides (it reads
`corpus/lindmark-history.md` as 1,193 tokens, 4.8 characters a token): the
compaction must happen even under a count of 5.5 characters a token, and the
longest message must fit the window even over one of 4.
"""

from __future__ import annotations

import pytest

from tests.quality.engine import load_scenarios
from tests.quality.n1.plan import SCENARIOS_DIR
from tests.quality.session.api import CORPUS_DIR

WINDOW, THRESHOLD = 4096, 50
UNDER, OVER = 5.5, 4.0  # characters per token, below and above Qwen's on this prose
OVERHEAD_OVER = 600  # the system prompt and the request's frame, counted high


def _scenario():
    (found,) = [s for s in load_scenarios(SCENARIOS_DIR) if s.id == "n1.compaction.auto"]
    return found


def _question(step) -> str:
    texts = [
        (CORPUS_DIR / name).read_text(encoding="utf-8") for name in step.args.get("prefix", [])
    ]
    return "\n\n".join([*texts, step.question])


def _history(upto: str):
    """The messages before the model call of step `upto`, answers short."""
    from langchain_core.messages import AIMessage, HumanMessage

    messages = []
    for step in _scenario().steps:
        if step.do != "ask":
            continue
        messages.append(HumanMessage(content=_question(step)))
        if step.label == upto:
            return messages
        messages.append(AIMessage(content="4417" if step.label == "plant" else "A harbour town."))
    raise AssertionError(upto)


def _counter(chars_per_token: float):
    return lambda messages: sum(int(len(str(m.content)) / chars_per_token) for m in messages)


@pytest.mark.unit
def test_the_scenario_compacts_on_the_step_that_judges_c1_and_not_before():
    from src.agents.runner import compaction_cutoff, summary_cap
    from src.engines.working_window import trigger_tokens

    steps = {step.label: step for step in _scenario().steps}
    judged = [label for label, step in steps.items() if any(c.id == "C1" for c in step.checks)]
    assert judged == ["fill"]
    count = _counter(UNDER)
    trigger = trigger_tokens(WINDOW, THRESHOLD)

    plant = _history("plant")
    assert count(plant) < trigger, "the plant turn alone does not compact"
    assert compaction_cutoff(plant, WINDOW, count, pct=THRESHOLD) == 0

    fill = _history("fill")
    assert count(fill) >= trigger, (count(fill), trigger)
    cutoff = compaction_cutoff(fill, WINDOW, count, pct=THRESHOLD)
    assert cutoff > 0, "the futility guard would cancel the compaction"
    assert count(fill) - count(fill[cutoff:]) - summary_cap(WINDOW) >= 256
    assert any("4417" in str(m.content) for m in fill[:cutoff]), "the fact is summarized"

    order = list(steps)
    assert order.index("recall") > order.index("fill"), "the recall comes after the compaction"


@pytest.mark.unit
def test_the_longest_message_fits_the_window_on_its_own():
    """No turn is refused as too long for the window (`message_too_long`)."""
    from src.agents.output_budget import OUTPUT_BUDGET_FLOOR_TOKENS

    longest = max(len(_question(s)) for s in _scenario().steps if s.do == "ask")
    assert longest / OVER + OVERHEAD_OVER + OUTPUT_BUDGET_FLOOR_TOKENS < WINDOW
