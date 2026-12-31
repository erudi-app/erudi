"""What a summary says of the files attached to the conversation (#890).

The summary replaces the messages that carried them: the names are written
after it, once, so the model knows they are still there.
"""

import json
from functools import partial

import pytest
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.prompts import ATTACHMENTS_SHOWN, attachments_listing
from src.agents.runner import AgentRunner
from src.shell.documents import reading_command
from tests.test_compaction_keep import (
    _PREVIOUS,
    SUMMARY,
    _after,
    _alternating,
    _previous_summary_message,
    _ScriptedSummaryModel,
    _WindowEngine,
    _engine,  # noqa: F401 -- the autouse engine of that suite
)

pytestmark = pytest.mark.unit


def _compactor(summary, listing, manual=False):
    _WindowEngine.window = 2048
    built = AgentRunner()._build_middleware(
        summary, None, compaction_threshold=80, manual=manual, attachments=listing
    )
    return next(m for m in built if isinstance(m, SummarizationMiddleware))


async def _compact(mw, messages):
    return _after(await mw.abefore_model({"messages": messages}, None))


async def test_the_names_follow_the_summary_and_the_event_shows_the_summary_alone():
    listing = attachments_listing(["report.pdf"])
    mw = _compactor(_ScriptedSummaryModel(messages=iter([]), script=[SUMMARY]), listing)
    first = (await _compact(mw, _alternating(12, 400)))[0]
    assert first.content.endswith(f"{SUMMARY}{listing}")
    assert mw._last_compaction["summary"] == SUMMARY


async def test_the_next_summary_does_not_read_them_and_writes_the_ones_of_now():
    old, new = attachments_listing(["old.pdf"]), attachments_listing(["old.pdf", "new.png"])
    summary = _ScriptedSummaryModel(messages=iter([]), script=[SUMMARY])
    mw = _compactor(summary, new, manual=True)
    previous = _previous_summary_message()
    previous = previous.model_copy(update={"content": previous.content + old})
    update, _facts = await mw.asummarize_head([previous, *_alternating(6, 400)], 5)
    (prompt,) = summary.prompts
    assert _PREVIOUS in prompt and "old.pdf" not in prompt
    assert update[1].content.count("old.pdf") == 1 and "new.png" in update[1].content


async def test_a_conversation_without_files_says_nothing():
    mw = _compactor(
        _ScriptedSummaryModel(messages=iter([]), script=[SUMMARY]), attachments_listing([])
    )
    assert (await _compact(mw, _alternating(12, 400)))[0].content.endswith(SUMMARY)


def test_a_model_with_the_shell_reads_the_command_of_each_file():
    names = ["report.pdf", "my table.xlsx", "photo.png", "all.zip"]
    at = "/erudi/attachments"
    seen = attachments_listing(names, partial(reading_command, vision=True)).splitlines()[-4:]
    assert seen == [
        f"- doc {at}/report.pdf",
        f"- doc '{at}/my table.xlsx'",
        f"- look {at}/photo.png",
        '- "all.zip"]',
    ]
    blind = attachments_listing(names, partial(reading_command, vision=False))
    assert '- "photo.png"' in blind and "look" not in blind


def test_a_model_without_the_shell_is_promised_no_command():
    line = attachments_listing(["report.pdf"])
    assert "bash" not in line and "/erudi" not in line


def test_a_name_is_quoted_on_its_line_and_the_list_is_bounded():
    names = [f"{i:02d} " + "x" * 90 + ".pdf" for i in range(40)]
    listing = attachments_listing(names)
    assert listing == attachments_listing(names)
    assert len(listing) < 1100
    shown = [line for line in listing.splitlines() if line.startswith("- ")]
    assert 0 < len(shown) <= ATTACHMENTS_SHOWN
    assert json.loads(shown[0][2:]) == names[0]
    assert f"and {40 - len(shown)} more" in listing


def test_the_language_of_the_answers_is_not_read_from_it():
    from src.agents.tools import turn_question

    summary = HumanMessage(
        "Here is a summary of the conversation to date:\n\nx" + attachments_listing(["a.pdf"]),
        additional_kwargs={"lc_source": "summarization"},
    )
    question = "Quel est le montant total de la facture ?"
    assert question in turn_question(
        {"messages": [summary, AIMessage("ok"), HumanMessage(question)]}
    )
