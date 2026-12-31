"""Take back my message: ``POST /conversations/{id}/turns/{client_turn_id}/retract``.

The renderer aborts the turn's stream, then retracts it. The retract runs in
an exclusive section of the conversation (``ConversationTurns.exclusive``): it
waits, bounded, for the work already open on it -- the stopped turn persisting
its answer, a title -- and new work arriving meanwhile waits for it, never
refused. Then, by the turn's identity (its ``client_turn_id``, the id of its
question's ``HumanMessage``), never by position:

* the thread loses the question and everything after it, on the committed
  checkpoint; a question that never entered it (a Stop before the agent
  started) means no thread write at all;
* the table loses the user row and every row after it; the automatic summary
  marker the removed answer carried moves to the previous answer;
* a turn above the summarized-zone boundary (``truncation.in_summarized_zone``,
  the rule the edit and the regenerate share) is refused ``summarized_zone``
  and nothing is written: the summary holds its question, and the screen must
  not forget what the model still remembers;
* a conversation left empty takes the default name back;
* the pasted images of the removed question are deleted, a picked file never;
* the prefix cache the conversation owns is marked stale, without the
  generation lock.

Both stores are re-read after every operation. Run against the real
throwaway cluster; pk values are never asserted.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately as approx_token_count
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
import src.domains.conversations.turns as turns_module
from src.agents.runner import INTERRUPTED_ANSWER_MESSAGE, compaction_cutoff
from src.core import config
from src.core.exceptions import (
    ConversationNotFoundException,
    DatabaseException,
    StateConflictException,
)
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import DEFAULT_CONVERSATION_NAME, ConversationService
from src.domains.conversations.turns import ConversationTurns, conversation_turns
from src.engines.base_engine import BaseEngine
from tests._helpers import ToolableFakeChatModel
from tests.test_ephemeral_conversations import checkpointer_tables  # noqa: F401
from tests.test_turn_lifecycle import (
    TURN_1,
    TURN_2,
    TURN_3,
    _consume,
    _HangingModel,
    _model,
    _rows,
    _thread,
    settle_checkpoint_prunes,
)

pytestmark = pytest.mark.integration


class _PrefixEngine(BaseEngine):
    """Engine stub: the generation guard, and the prefix-cache release it
    records (``forget_prefix``)."""

    forgotten: list = []

    @classmethod
    def forget_prefix(cls, owner: str) -> None:
        cls.forgotten.append(owner)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _PrefixEngine)
    monkeypatch.setattr(_PrefixEngine, "forgotten", [])
    return _PrefixEngine


@pytest.fixture
def pasted_dir(tmp_path, monkeypatch):
    """The app's pasted-images folder, under a throwaway data folder."""
    folder = tmp_path / "data" / "pasted-images"
    folder.mkdir(parents=True)
    monkeypatch.setattr(conversation_services, "pasted_images_dir", lambda: folder)
    return folder


def _marker(path) -> str:
    return f"[image_path:{ConversationService._encode_marker_path(str(path))}]"


def _answers(monkeypatch, *texts):
    """Every model call answers the next of ``texts`` (one script shared by
    every model built)."""
    script = iter([AIMessage(content=text) for text in texts])
    _model(monkeypatch, lambda: ToolableFakeChatModel(messages=script))


async def _send(service, conversation_id, question, turn_id=None) -> list:
    events: list = []
    task, _ = _consume(
        service,
        conversation_id,
        ConversationQuery(question=question, client_turn_id=turn_id),
        events,
    )
    await asyncio.wait_for(task, 10)
    # The prune of older checkpoints the turn queued (#815), on the real
    # checkpointer: what the test reads next never races it.
    await settle_checkpoint_prunes()
    return events


def _config(conversation_id) -> dict:
    return {"configurable": {"thread_id": str(conversation_id)}}


async def _checkpoint_id(checkpointer, conversation_id):
    tup = await checkpointer.aget_tuple(_config(conversation_id))
    return None if tup is None else tup.config["configurable"]["checkpoint_id"]


async def _seed_thread(checkpointer, conversation_id, messages, pause=None):
    """Write ``messages`` (and the compaction pause ``pause``, when given)
    into the thread as the agent's ``model`` node; returns the agent."""
    from langchain.agents import create_agent

    from src.agents.middleware import CompactionState
    from src.agents.runner import COMPACTION_PAUSE_KEY

    agent = create_agent(
        ToolableFakeChatModel(messages=iter([])),
        tools=[],
        checkpointer=checkpointer,
        state_schema=CompactionState,
    )
    values = {"messages": messages}
    if pause is not None:
        values[COMPACTION_PAUSE_KEY] = pause
    await agent.aupdate_state(_config(conversation_id), values, as_node="model")
    return agent


def _seed_rows(service, conversation_id, rows) -> None:
    """``rows``: ``(sender, content, client_turn_id, trace)`` tuples."""
    for sender, content, turn_id, trace in rows:
        service.message_repo.create_message(
            conversation_id=conversation_id,
            sender=sender,
            content=content,
            trace=trace,
            client_turn_id=turn_id,
        )
    service.db.commit()


def _shape(thread) -> list[tuple[str, str]]:
    return [(m.type, m.content) for m in thread]


# =====================================================================
# The two stores
# =====================================================================


class TestRetract:
    async def test_a_turn_goes_from_both_stores_and_the_exchange_before_stays(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1", "A2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        service._save_title(conversation.id, "Pizza Recipe")
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)

        result = await service.retract_turn(conversation.id, TURN_2)

        assert result == {"removed": True, "title_reset": False}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [("human", "q1"), ("ai", "A1")]
        assert thread[0].id == TURN_1
        test_db_session.refresh(conversation)
        assert conversation.name == "Pizza Recipe"

    async def test_a_question_that_never_reached_the_thread_leaves_the_thread_untouched(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A Stop while the model was loading: the question and its interrupted
        marker are rows, the thread still ends on the previous answer. The
        thread is never cut "from the last question" -- that would remove the
        exchange before."""
        _answers(monkeypatch, "A0")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q0", TURN_1)
        _seed_rows(
            service,
            conversation.id,
            [("user", "q1", TURN_2, None), ("llm", INTERRUPTED_ANSWER_MESSAGE, None, None)],
        )
        before = await _thread(checkpointer, conversation.id)
        checkpoint_before = await _checkpoint_id(checkpointer, conversation.id)

        result = await service.retract_turn(conversation.id, TURN_2)

        assert result == {"removed": True, "title_reset": False}
        assert _rows(service, conversation.id) == [("user", "q0"), ("llm", "A0")]
        after = await _thread(checkpointer, conversation.id)
        assert _shape(after) == [("human", "q0"), ("ai", "A0")]
        assert [m.id for m in after] == [m.id for m in before]
        # No thread write at all, and so no stale prefix to forget.
        assert await _checkpoint_id(checkpointer, conversation.id) == checkpoint_before
        assert engine.forgotten == []

    async def test_a_second_retract_of_the_same_turn_removes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1", "A2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        assert (await service.retract_turn(conversation.id, TURN_2))["removed"] is True
        checkpoint = await _checkpoint_id(checkpointer, conversation.id)

        result = await service.retract_turn(conversation.id, TURN_2)

        assert result == {"removed": False, "title_reset": False}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
        ]
        assert await _checkpoint_id(checkpointer, conversation.id) == checkpoint

    async def test_an_unknown_turn_touches_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        checkpoint = await _checkpoint_id(checkpointer, conversation.id)

        result = await service.retract_turn(conversation.id, TURN_3)

        assert result == {"removed": False, "title_reset": False}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        assert await _checkpoint_id(checkpointer, conversation.id) == checkpoint
        assert engine.forgotten == []

    async def test_tool_rounds_and_reasoning_in_the_tail_go_with_the_turn(
        self, test_db_session, mock_llm, engine
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        call = {"name": "search_knowledge_base", "args": {"query": "x"}, "id": "call-1"}
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q0", id=TURN_1),
                AIMessage("a0", id="a0"),
                HumanMessage("q1", id=TURN_2),
                AIMessage(
                    "",
                    id="a1-call",
                    tool_calls=[call],
                    additional_kwargs={"reasoning_content": "Let me look it up"},
                ),
                ToolMessage("found", tool_call_id="call-1", id="a1-result"),
                AIMessage("a1", id="a1"),
            ],
        )
        trace = [
            {"t": "thinking", "text": "Let me look it up"},
            {"t": "tool_call", "name": "search_knowledge_base", "args": {"query": "x"}},
            {"t": "tool_result", "name": "search_knowledge_base", "text": "found"},
        ]
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, None),
                ("user", "q1", TURN_2, None),
                ("llm", "a1", None, trace),
            ],
        )

        result = await service.retract_turn(conversation.id, TURN_2)

        assert result["removed"] is True
        assert _rows(service, conversation.id) == [("user", "q0"), ("llm", "a0")]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread] == [TURN_1, "a0"]
        assert engine.forgotten == [f"conv:{conversation.id}"]

    async def test_every_row_after_the_question_goes_an_extra_error_row_included(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, None),
                ("user", "q1", TURN_2, None),
                ("llm", "partial", None, None),
                ("llm", "[ERROR] extra", None, None),
            ],
        )

        assert (await service.retract_turn(conversation.id, TURN_2))["removed"] is True

        assert _rows(service, conversation.id) == [("user", "q0"), ("llm", "a0")]

    async def test_an_ephemeral_conversation_is_retracted_the_same_way(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1", "A2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id, ephemeral=True)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)

        assert (await service.retract_turn(conversation.id, TURN_2))["removed"] is True

        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
        ]

    @pytest.mark.usefixtures("checkpointer_tables")
    async def test_the_postgres_checkpointer_removes_the_turn_too(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine
    ):
        from src.agents.checkpoint import open_checkpointer

        _answers(monkeypatch, "A1", "A2")
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            try:
                await _send(service, conversation.id, "q1", TURN_1)
                await _send(service, conversation.id, "q2", TURN_2)
                result = await service.retract_turn(conversation.id, TURN_2)
                thread = await _thread(saver, conversation.id)
            finally:
                await saver.adelete_thread(str(conversation.id))

        assert result["removed"] is True
        assert _shape(thread) == [("human", "q1"), ("ai", "A1")]
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]


# =====================================================================
# The thread's older checkpoints
# =====================================================================


class TestSlippedMessages:
    """A take-back of the live turn removes the messages that slipped into
    its answer with it (#798): they lie between its question and its answer,
    in both stores. A question after the turn's answer still refuses it."""

    _G1 = "11111111-1111-4111-8111-111111111111"
    _G2 = "22222222-2222-4222-8222-222222222222"
    _CALL = {"name": "calculator", "args": {"expression": "6*7"}, "id": "abcdefghi"}

    def _thread(self, *after):
        return [
            HumanMessage("q0", id=TURN_1),
            AIMessage("a0", id="a0"),
            HumanMessage("q1", id=TURN_2),
            AIMessage("", id="call", tool_calls=[self._CALL]),
            ToolMessage("42", tool_call_id="abcdefghi", id="result"),
            HumanMessage("slipped 1", id=self._G1),
            HumanMessage("slipped 2", id=self._G2),
            *after,
        ]

    def _rows(self, *after):
        return [
            ("user", "q0", TURN_1, None),
            ("llm", "a0", None, None),
            ("user", "q1", TURN_2, None),
            ("user", "slipped 1", self._G1, None),
            ("user", "slipped 2", self._G2, None),
            *after,
        ]

    @pytest.mark.parametrize("answered", [False, True], ids=["stopped-early", "answered"])
    async def test_the_live_turn_goes_with_what_slipped_into_it(
        self, test_db_session, mock_llm, engine, answered
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        answer_messages = [AIMessage("a1", id="a1")] if answered else []
        answer_rows = [("llm", "a1", None, None)] if answered else []
        await _seed_thread(checkpointer, conversation.id, self._thread(*answer_messages))
        _seed_rows(service, conversation.id, self._rows(*answer_rows))

        result = await service.retract_turn(conversation.id, TURN_2)

        assert result == {"removed": True, "title_reset": False}
        assert _rows(service, conversation.id) == [("user", "q0"), ("llm", "a0")]
        assert [m.id for m in await _thread(checkpointer, conversation.id)] == [TURN_1, "a0"]

    async def test_the_last_slipped_message_is_what_a_finished_exchange_gives_back(
        self, test_db_session, mock_llm, engine
    ):
        """After the turn, Delete takes back the last user row -- a slipped
        one -- and its answer; the tool steps before it stay."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(checkpointer, conversation.id, self._thread(AIMessage("a1", id="a1")))
        _seed_rows(service, conversation.id, self._rows(("llm", "a1", None, None)))

        result = await service.retract_turn(conversation.id, self._G2)

        assert result["removed"] is True
        assert [content for _s, content in _rows(service, conversation.id)][-1] == "slipped 1"
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread][-2:] == ["result", self._G1]

    async def test_a_question_after_the_turns_answer_still_refuses_it(
        self, test_db_session, mock_llm, engine
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            self._thread(AIMessage("a1", id="a1"), HumanMessage("q2", id=TURN_3)),
        )
        _seed_rows(
            service,
            conversation.id,
            self._rows(("llm", "a1", None, None), ("user", "q2", TURN_3, None)),
        )
        checkpoint = await _checkpoint_id(checkpointer, conversation.id)

        with pytest.raises(StateConflictException) as refused:
            await service.retract_turn(conversation.id, TURN_2)

        assert refused.value.detail == {"reason": "not_last_turn"}
        assert len(_rows(service, conversation.id)) == 7
        assert await _checkpoint_id(checkpointer, conversation.id) == checkpoint

    async def test_the_thread_refuses_a_question_after_an_answer_the_table_lacks(
        self, test_db_session, mock_llm, engine
    ):
        """The two stores decide alike: an answer in the thread whose row was
        never written still makes the next user message a later question."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            self._thread(AIMessage("a1", id="a1"), HumanMessage("q2", id=TURN_3)),
        )
        _seed_rows(service, conversation.id, self._rows(("user", "q2", TURN_3, None)))

        with pytest.raises(StateConflictException) as refused:
            await service.retract_turn(conversation.id, TURN_2)

        assert refused.value.detail == {"reason": "not_last_turn"}
        assert len(_rows(service, conversation.id)) == 6


class TestNothingOfItIsKept:
    """A turn leaves its thread's latest checkpoint only (#815), which holds
    it; the take-back writes a newer one without it and deletes every older
    one, so the taken-back text is in no row of the thread
    (``keep_latest_checkpoint``)."""

    @pytest.mark.usefixtures("checkpointer_tables")
    async def test_no_row_of_the_thread_holds_the_taken_back_turn(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine
    ):
        from src.agents.checkpoint import open_checkpointer
        from tests.test_checkpoint_history import SECRET, TABLES, row_counts, rows_holding

        url = pg_test_cluster.psycopg_url
        _answers(monkeypatch, "A1", f"A2 {SECRET}", f"B1 {SECRET}", "A3")
        async with open_checkpointer(url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            other = service.create_conversation(llm_id=mock_llm.id)
            try:
                await _send(service, conversation.id, "q1", TURN_1)
                await _send(service, conversation.id, f"q2 {SECRET}", TURN_2)
                await _send(service, other.id, f"p1 {SECRET}")
                other_rows = await row_counts(url, str(other.id))
                assert sum((await rows_holding(url, str(conversation.id), SECRET)).values()) > 0

                result = await service.retract_turn(conversation.id, TURN_2)

                assert result["removed"] is True
                assert await rows_holding(url, str(conversation.id), SECRET) == dict.fromkeys(
                    TABLES, 0
                )
                assert (await row_counts(url, str(conversation.id)))["checkpoints"] == 1
                # Another conversation is not touched.
                assert await row_counts(url, str(other.id)) == other_rows
                assert sum((await rows_holding(url, str(other.id), SECRET)).values()) > 0

                # The conversation goes on from the turn before.
                await _send(service, conversation.id, "q3", TURN_3)
                thread = await _thread(saver, conversation.id)
            finally:
                await saver.adelete_thread(str(conversation.id))
                await saver.adelete_thread(str(other.id))

        assert _shape(thread) == [("human", "q1"), ("ai", "A1"), ("human", "q3"), ("ai", "A3")]
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q3"),
            ("llm", "A3"),
        ]

    @pytest.mark.usefixtures("checkpointer_tables")
    async def test_the_compaction_pause_and_the_summary_stay(
        self, pg_test_cluster, test_db_session, mock_llm, engine
    ):
        from src.agents.checkpoint import open_checkpointer
        from src.agents.runner import COMPACTION_PAUSE_KEY, SUMMARY_SOURCE_MARKER

        summary = HumanMessage(
            "summary of the start",
            id="summary",
            additional_kwargs={"lc_source": SUMMARY_SOURCE_MARKER},
        )

        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            try:
                await _seed_thread(
                    saver,
                    conversation.id,
                    [summary, HumanMessage("q0", id=TURN_1), AIMessage("a0")],
                    pause=TURN_1,
                )
                await _seed_thread(saver, conversation.id, [HumanMessage("q1", id=TURN_2)])

                await service.retract_turn(conversation.id, TURN_2)

                tup = await saver.aget_tuple(_config(conversation.id))
            finally:
                await saver.adelete_thread(str(conversation.id))

        assert tup.checkpoint["channel_values"][COMPACTION_PAUSE_KEY] == TURN_1
        assert _shape(tup.checkpoint["channel_values"]["messages"]) == [
            ("human", "summary of the start"),
            ("human", "q0"),
            ("ai", "a0"),
        ]

    async def test_a_deletion_that_fails_is_one_warning_and_the_turn_is_still_taken_back(
        self, test_db_session, mock_llm, monkeypatch, engine, caplog
    ):
        async def broken(checkpointer, thread_id):
            raise RuntimeError("disk gone")

        monkeypatch.setattr(agent_runner, "keep_latest_checkpoint", broken)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q", id=TURN_1), AIMessage("a")]
        )
        _seed_rows(
            service, conversation.id, [("user", "q", TURN_1, None), ("llm", "a", None, None)]
        )

        with caplog.at_level(logging.WARNING):
            result = await service.retract_turn(conversation.id, TURN_1)

        assert result["removed"] is True
        assert _rows(service, conversation.id) == []
        assert await _thread(checkpointer, conversation.id) == []
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "older checkpoints" in warnings[0].getMessage()

    async def test_a_deletion_that_hangs_is_bounded_and_the_turn_is_still_taken_back(
        self, test_db_session, mock_llm, monkeypatch, engine, caplog
    ):
        async def hanging(checkpointer, thread_id):
            await asyncio.sleep(30)

        monkeypatch.setattr(agent_runner, "keep_latest_checkpoint", hanging)
        monkeypatch.setattr(agent_runner, "HISTORY_PRUNE_TIMEOUT_S", 0.1)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q", id=TURN_1), AIMessage("a")]
        )
        _seed_rows(
            service, conversation.id, [("user", "q", TURN_1, None), ("llm", "a", None, None)]
        )

        with caplog.at_level(logging.WARNING):
            result = await asyncio.wait_for(service.retract_turn(conversation.id, TURN_1), 5)

        assert result["removed"] is True
        assert _rows(service, conversation.id) == []
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "older checkpoints" in warnings[0].getMessage()

    async def test_the_older_checkpoints_go_once_the_section_is_over(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The deletion runs after the section: the work registered after the
        take-back (a query sent again at once) no longer waits for it."""
        seen: list = []

        async def spy(checkpointer, thread_id):
            probe = conversation_turns.begin(int(thread_id), kind="title")
            try:
                seen.append(conversation_turns.open_before(int(thread_id), probe))
            finally:
                conversation_turns.end(int(thread_id), probe)
            return {}

        monkeypatch.setattr(agent_runner, "keep_latest_checkpoint", spy)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q", id=TURN_1), AIMessage("a")]
        )
        _seed_rows(
            service, conversation.id, [("user", "q", TURN_1, None), ("llm", "a", None, None)]
        )

        await service.retract_turn(conversation.id, TURN_1)

        assert seen == [[]]

    async def test_a_take_back_cancelled_meanwhile_still_deletes_them_then_ends_cancelled(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        started, release = asyncio.Event(), asyncio.Event()
        done: list = []

        async def slow(checkpointer, thread_id):
            started.set()
            await release.wait()
            done.append(thread_id)
            return {}

        monkeypatch.setattr(agent_runner, "keep_latest_checkpoint", slow)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q", id=TURN_1), AIMessage("a")]
        )
        _seed_rows(
            service, conversation.id, [("user", "q", TURN_1, None), ("llm", "a", None, None)]
        )

        task = asyncio.get_running_loop().create_task(service.retract_turn(conversation.id, TURN_1))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        release.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert done == [str(conversation.id)]
        assert _rows(service, conversation.id) == []

    async def test_they_go_even_when_the_table_fails_after_the_thread_was_written(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A retry would find the thread without the question and write
        nothing: the older checkpoints go with the write that removed it."""
        calls: list = []

        async def spy(checkpointer, thread_id):
            calls.append(thread_id)
            return {}

        def broken_rows(conversation_id, tail):
            raise RuntimeError("table gone")

        monkeypatch.setattr(agent_runner, "keep_latest_checkpoint", spy)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        monkeypatch.setattr(service, "_retract_rows", broken_rows)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q", id=TURN_1), AIMessage("a")]
        )
        _seed_rows(
            service, conversation.id, [("user", "q", TURN_1, None), ("llm", "a", None, None)]
        )

        with pytest.raises(RuntimeError):
            await service.retract_turn(conversation.id, TURN_1)

        assert calls == [str(conversation.id)]
        assert await _thread(checkpointer, conversation.id) == []

    async def test_nothing_is_deleted_when_the_thread_was_not_written(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        calls: list = []

        async def spy(checkpointer, thread_id):
            calls.append(thread_id)
            return {}

        monkeypatch.setattr(agent_runner, "keep_latest_checkpoint", spy)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(service, conversation.id, [("user", "q", TURN_1, None)])

        await service.retract_turn(conversation.id, TURN_1)

        assert calls == []


# =====================================================================
# Title, pasted images, the summary marker
# =====================================================================


class TestWhatGoesWithIt:
    async def test_taking_back_the_first_message_gives_the_default_name_back(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "Pizza recipe please", TURN_1)
        service._save_title(conversation.id, "Pizza Recipe")

        result = await service.retract_turn(conversation.id, TURN_1)

        assert result == {"removed": True, "title_reset": True}
        test_db_session.refresh(conversation)
        assert conversation.name == DEFAULT_CONVERSATION_NAME
        assert _rows(service, conversation.id) == []
        assert await _thread(checkpointer, conversation.id) == []

    async def test_the_pasted_image_goes_and_a_picked_one_stays(
        self, test_db_session, mock_llm, pasted_dir, tmp_path, engine
    ):
        pasted = pasted_dir / "paste-1.png"
        pasted.write_bytes(b"png")
        earlier = pasted_dir / "paste-0.png"
        earlier.write_bytes(b"png")
        picked = tmp_path / "Pictures" / "holiday.png"
        picked.parent.mkdir()
        picked.write_bytes(b"png")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", f"Before {_marker(earlier)}", TURN_1, None),
                ("llm", "a0", None, None),
                ("user", f"Look {_marker(pasted)} {_marker(picked)}", TURN_2, None),
                ("llm", INTERRUPTED_ANSWER_MESSAGE, None, None),
            ],
        )

        assert (await service.retract_turn(conversation.id, TURN_2))["removed"] is True

        assert not pasted.exists()
        assert picked.exists()
        assert earlier.exists()

    async def test_the_automatic_summary_marker_moves_to_the_previous_answer(
        self, test_db_session, mock_llm, engine
    ):
        """Guard: a compaction that ran during the retracted turn summarized
        only the history before its question (the cutoff never passes it, so
        ``kept_from`` names it and the take-back is allowed): the thread
        keeps the summary, and the marker the removed answer carried goes to
        the answer before, where a manual compaction's separator goes."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        summary = HumanMessage("Here is a summary of the conversation to date: q0", id="summary")
        await _seed_thread(
            checkpointer,
            conversation.id,
            [summary, AIMessage("a0", id="a0"), HumanMessage("q1", id=TURN_2), AIMessage("a1")],
        )
        compaction = {
            "t": "compaction",
            "phase": "done",
            "summarized": 2,
            "reason": "length",
            "summary": "q0",
            "kept_from": TURN_2,
        }
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, [{"t": "thinking", "text": "earlier"}]),
                ("user", "q1", TURN_2, None),
                ("llm", "a1", None, [compaction, {"t": "thinking", "text": "hmm"}]),
            ],
        )
        q1_row_id = next(
            m.id
            for m in service.message_repo.get_messages_by_conversation(conversation.id)
            if m.content == "q1"
        )

        assert (await service.retract_turn(conversation.id, TURN_2))["removed"] is True

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [("user", "q0"), ("llm", "a0")]
        test_db_session.refresh(rows[1])
        # The moved copy remembers where the deletion started.
        assert rows[1].trace == [
            {"t": "thinking", "text": "earlier"},
            {**compaction, "removed_from": q1_row_id},
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread] == ["summary", "a0"]
        assert thread[0].content == summary.content

    async def test_a_slipped_in_row_is_taken_back_like_any_last_message(
        self, test_db_session, mock_llm, engine
    ):
        """Guard: the take-back anchors on the conversation's last user row,
        a slipped-in one included -- the tool steps before it stay in the
        thread, the row and everything after it leave both stores."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q1", id=TURN_1),
                AIMessage("", id="call", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
                ToolMessage("result", tool_call_id="c1", id="t1"),
                HumanMessage("slipped", id=TURN_2),
                AIMessage("a1", id="a1"),
            ],
        )
        _seed_rows(service, conversation.id, [("user", "q1", TURN_1, None)])
        service.message_repo.create_message(
            conversation_id=conversation.id,
            sender="user",
            content="slipped",
            client_turn_id=TURN_2,
            attachments={"question": "slipped"},
        )
        _seed_rows(service, conversation.id, [("llm", "a1", None, None)])

        result = await service.retract_turn(conversation.id, TURN_2)

        assert result["removed"] is True
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in rows] == ["q1"]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", ""),
            ("tool", "result"),
        ]


def test_the_cutoff_never_summarizes_the_current_question():
    """What makes a retract leave the summary alone: mid-turn, with a keep
    budget of one token, the kept tail still starts on the answer before the
    current question, so removing that question onward leaves
    ``[summary, previous answer]`` -- never the summary alone, never a
    summary of the retracted question."""
    long = "word " * 4000
    messages = [
        HumanMessage(long, id="h0"),
        AIMessage(long, id="a0"),
        HumanMessage(long, id="h1"),
        AIMessage(long, id="a1"),
        HumanMessage(long, id="current"),
        AIMessage("", id="call", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
        ToolMessage(long, tool_call_id="c1", id="result"),
    ]

    cut = compaction_cutoff(
        messages, 8192, approx_token_count, pct=80, keep_budget=1, futility=False
    )

    assert messages[cut].id == "a1"
    assert all(m.id != "current" for m in messages[:cut])


# =====================================================================
# The summarized zone
# =====================================================================


def _kept_marker(kept_from=None) -> dict:
    """A compaction separator as an answer's trace stores it; ``kept_from``
    names the first user message the compaction kept (absent on a marker
    stored by 1.4.x)."""
    event = {"t": "compaction", "phase": "done", "summarized": 2, "reason": "length"}
    if kept_from is not None:
        event["kept_from"] = kept_from
    return event


def _summary_message() -> HumanMessage:
    return HumanMessage(
        "Here is a summary of the conversation to date:\n\nq0 asked about trains.",
        id="summary",
        additional_kwargs={"lc_source": "summarization"},
    )


class TestSummarizedZone:
    """The take-back refuses ``summarized_zone`` when its target sits above
    the conversation's summarized-zone boundary, decided on the row's
    position in the table, and writes nothing -- without the refusal, the
    table lost the rows while the thread kept the summary: the screen
    forgot what the model still remembered."""

    async def test_a_second_take_back_into_the_summarized_zone_is_refused_and_writes_nothing(
        self, test_db_session, mock_llm, engine
    ):
        """A compaction, then two take-backs. The first targets the
        message the compaction kept (``kept_from``) and succeeds, moving the
        marker; the second targets a message the summary absorbed and is a
        409 ``summarized_zone`` -- both stores untouched."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                _summary_message(),
                AIMessage("a1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("a2", id="a2"),
            ],
        )
        marker = _kept_marker(kept_from=TURN_2)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, [marker]),
            ],
        )

        q2_row_id = next(
            m.id
            for m in service.message_repo.get_messages_by_conversation(conversation.id)
            if m.content == "q2"
        )

        # The first take-back: the compaction kept q2, so it is retractable.
        assert (await service.retract_turn(conversation.id, TURN_2))["removed"] is True
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [("user", "q1"), ("llm", "a1")]
        test_db_session.refresh(rows[1])
        assert rows[1].trace == [{**marker, "removed_from": q2_row_id}]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", _summary_message().content),
            ("ai", "a1"),
        ]

        # The second: q1 was absorbed by the summary -- refused, nothing written.
        with pytest.raises(StateConflictException) as err:
            await service.retract_turn(conversation.id, TURN_1)

        assert err.value.detail == {"reason": "summarized_zone"}
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [("user", "q1"), ("llm", "a1")]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", _summary_message().content),
            ("ai", "a1"),
        ]

    async def test_a_1_4_marker_freezes_its_own_turn_conservatively(
        self, test_db_session, mock_llm, engine
    ):
        """A marker stored by 1.4.x carries no ``kept_from``: whether it was
        moved there by an old take-back (its turn absorbed) or written by the
        compaction itself (its turn kept) cannot be told from the table, so
        everything above the marker row is refused, the marker turn's own
        question included. The next compaction writes ``kept_from`` and the
        last exchange is retractable again."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [_summary_message(), AIMessage("a1", id="a1"), HumanMessage("q2", id=TURN_2)],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, [_kept_marker()]),
            ],
        )

        with pytest.raises(StateConflictException) as err:
            await service.retract_turn(conversation.id, TURN_2)

        assert err.value.detail == {"reason": "summarized_zone"}
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in rows] == ["q1", "a1", "q2", "a2"]

    async def test_an_absorbed_question_stays_frozen_after_the_kept_row_left(
        self, test_db_session, mock_llm, engine
    ):
        """A question with no answer row (its write failed, or a message
        slipped in before it got one) can be ABOVE the first kept message:
        the compaction absorbed it while keeping a later row. Taking back
        the kept row moves the marker to an answer BELOW the absorbed
        question -- the moved marker must still freeze it (it remembers
        where the deletion started), or the next take-back deletes rows the
        summary still holds."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                _summary_message(),
                AIMessage("a0", id="a0"),
                HumanMessage("S", id=TURN_3),
                AIMessage("ak", id="ak"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, None),
                # Absorbed by the summary, no answer row of its own.
                ("user", "qk", TURN_2, None),
                ("user", "S", TURN_3, None),
                ("llm", "ak", None, [_kept_marker(kept_from=TURN_3)]),
            ],
        )

        # The kept row S is retractable; the marker moves to a0, BELOW qk.
        assert (await service.retract_turn(conversation.id, TURN_3))["removed"] is True
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in rows] == ["q0", "a0", "qk"]

        # qk was absorbed: frozen, although it sits after the marker's row.
        with pytest.raises(StateConflictException) as err:
            await service.retract_turn(conversation.id, TURN_2)

        assert err.value.detail == {"reason": "summarized_zone"}
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in rows] == ["q0", "a0", "qk"]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", _summary_message().content),
            ("ai", "a0"),
        ]

    async def test_the_boundary_survives_when_no_answer_remains_to_carry_the_marker(
        self, test_db_session, mock_llm, engine
    ):
        """No answer row before the taken-back turn (the conversation's
        first answered exchange leaves, an unanswered question before it):
        the marker is parked on the last remaining row -- a user row -- so
        the boundary survives and the absorbed question stays frozen,
        instead of the markers being dropped and the zone vanishing."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [_summary_message(), HumanMessage("q2", id=TURN_2), AIMessage("a2", id="a2")],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                # Absorbed by the summary, never answered in the table.
                ("user", "q1", TURN_1, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, [_kept_marker(kept_from=TURN_2)]),
            ],
        )

        assert (await service.retract_turn(conversation.id, TURN_2))["removed"] is True
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in rows] == ["q1"]
        # The separator survives on the remaining row.
        test_db_session.refresh(rows[0])
        assert any(e.get("t") == "compaction" for e in rows[0].trace or [])

        with pytest.raises(StateConflictException) as err:
            await service.retract_turn(conversation.id, TURN_1)

        assert err.value.detail == {"reason": "summarized_zone"}
        assert [
            m.content for m in service.message_repo.get_messages_by_conversation(conversation.id)
        ] == ["q1"]

    async def test_a_refusal_right_after_a_repair_says_the_repair_happened(
        self, test_db_session, mock_llm, engine
    ):
        """The take-back's entry finishes a half-done edit truncation first;
        when the take-back is then refused ``summarized_zone``, its line says
        the repair happened instead of "nothing was changed"."""
        from src.agents.runner import PENDING_TRUNCATION_KEY
        from src.domains.conversations.truncation import SUMMARIZED_ZONE_AFTER_REPAIR_MESSAGE

        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, [_kept_marker(kept_from=TURN_2)]),
            ],
        )
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        pending = {
            "message_id": rows[2].id,
            "client_turn_id": TURN_2,
            "ceiling": rows[3].id,
        }
        # The thread as the half-done edit left it: truncated from q2, the
        # pending key committed with it.
        agent = await _seed_thread(
            checkpointer, conversation.id, [_summary_message(), AIMessage("a1", id="a1")]
        )
        await agent.aupdate_state(
            {"configurable": {"thread_id": str(conversation.id)}},
            {PENDING_TRUNCATION_KEY: pending},
            as_node="model",
        )
        agent_runner._NO_PENDING_TRUNCATION.discard(str(conversation.id))

        with pytest.raises(StateConflictException) as err:
            await service.retract_turn(conversation.id, TURN_1)

        assert err.value.detail == {"reason": "summarized_zone"}
        assert err.value.message == SUMMARIZED_ZONE_AFTER_REPAIR_MESSAGE
        # The repair removed q2's stale rows; the refusal removed nothing else.
        left = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in left] == ["q1", "a1"]

    async def test_a_take_back_above_a_compact_separator_is_refused(
        self, test_db_session, mock_llm, engine
    ):
        """A /compact saves its separator on the last answer with no
        ``kept_from``: everything above it is frozen, the kept last exchange
        included -- the take-back of that exchange is refused
        ``summarized_zone`` and writes nothing (the separator the interface
        draws under that answer stays the boundary)."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                _summary_message(),
                AIMessage("a1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("a2", id="a2"),
            ],
        )
        manual = {**_kept_marker(), "manual": True, "summary": "q0 and q1"}
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, [manual]),
            ],
        )

        with pytest.raises(StateConflictException) as err:
            await service.retract_turn(conversation.id, TURN_2)

        assert err.value.detail == {"reason": "summarized_zone"}
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in rows] == ["q1", "a1", "q2", "a2"]
        assert len(await _thread(checkpointer, conversation.id)) == 4

    async def test_a_stopped_question_after_the_boundary_stays_retractable(
        self, test_db_session, mock_llm, engine
    ):
        """Guard: a question absent from the thread (its turn was
        stopped while the model loaded) sits below the boundary: the
        take-back removes its rows and leaves the thread untouched -- never
        refused for being absent from the thread while a summary exists."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                _summary_message(),
                AIMessage("a1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("a2", id="a2"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, [_kept_marker(kept_from=TURN_2)]),
                ("user", "q3", TURN_3, None),
                ("llm", INTERRUPTED_ANSWER_MESSAGE, None, None),
            ],
        )

        result = await service.retract_turn(conversation.id, TURN_3)

        assert result["removed"] is True
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.content for m in rows] == ["q1", "a1", "q2", "a2"]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", _summary_message().content),
            ("ai", "a1"),
            ("human", "q2"),
            ("ai", "a2"),
        ]


# =====================================================================
# The exclusive section: waiting, never refusing
# =====================================================================


class TestTheSection:
    async def test_a_retract_waits_for_the_stopped_turn_to_persist(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        called = asyncio.Event()
        _model(monkeypatch, lambda: _HangingModel(messages=iter([]), called=called))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(service, conversation.id, [("user", "q0", TURN_1, None)])
        _seed_rows(service, conversation.id, [("llm", "a0", None, None)])
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q0", id=TURN_1), AIMessage("a0", id="a0")],
        )
        turn, holder = _consume(
            service, conversation.id, ConversationQuery(question="q1", client_turn_id=TURN_2), []
        )
        await asyncio.wait_for(called.wait(), 5)

        retract = asyncio.create_task(service.retract_turn(conversation.id, TURN_2))
        await asyncio.sleep(0.1)
        assert not retract.done()
        holder["scope"].cancel()
        result = await asyncio.wait_for(retract, 10)
        await asyncio.wait_for(turn, 10)

        assert result["removed"] is True
        assert _rows(service, conversation.id) == [("user", "q0"), ("llm", "a0")]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q0"),
            ("ai", "a0"),
        ]

    async def test_a_query_sent_during_a_retract_waits_and_is_answered_after_it(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        # Work still open on the conversation holds the retract's section.
        title = conversation_turns.begin(conversation.id, kind="title")
        retract = asyncio.create_task(service.retract_turn(conversation.id, TURN_2))
        await asyncio.sleep(0.05)
        events: list = []
        query, _ = _consume(
            service,
            conversation.id,
            ConversationQuery(question="q2 again", client_turn_id=TURN_3),
            events,
        )
        await asyncio.sleep(0.1)
        assert not retract.done()
        assert events == []
        conversation_turns.end(conversation.id, title)
        await asyncio.wait_for(asyncio.gather(retract, query), 10)

        assert retract.result()["removed"] is True
        assert [e["t"] for e in events if e["t"] == "error"] == []
        assert events[-1]["t"] == "done" and events[-1]["user_message_id"] is not None
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2 again"),
            ("llm", "A3"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.type for m in thread] == ["human", "ai", "human", "ai"]
        assert thread[2].id == TURN_3

    @pytest.mark.parametrize("kind", ["title", "compact"])
    async def test_a_title_or_a_compaction_waits_for_the_section(
        self, test_db_session, mock_llm, monkeypatch, kind
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        started: list = []

        async def title_stream(self, conversation_id, question, work):
            started.append("title")
            yield "Title"

        async def compact(self, conversation_id):
            started.append("compact")
            return {"summarized": 0}

        monkeypatch.setattr(ConversationService, "_title_stream", title_stream)
        monkeypatch.setattr(ConversationService, "_compact", compact)

        async def run():
            if kind == "title":
                async for _ in service.generate_title_stream(conversation.id, "Hi"):
                    pass
            else:
                await service.compact_conversation(conversation.id)

        async with conversation_turns.exclusive(conversation.id) as held:
            assert held
            task = asyncio.create_task(run())
            await asyncio.sleep(0.1)
            assert started == []
        await asyncio.wait_for(task, 5)
        assert started == [kind]

    async def test_the_prefix_is_released_without_the_generation_lock(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Another conversation generating holds the lock: the retract does not
        queue behind it (the stale prefix is reset by the next claim)."""
        _answers(monkeypatch, "A1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)

        async with engine.generation_guard():
            result = await asyncio.wait_for(service.retract_turn(conversation.id, TURN_1), 2)

        assert result["removed"] is True
        assert engine.forgotten == [f"conv:{conversation.id}"]

    async def test_a_conversation_being_deleted_is_not_found(self, test_db_session, mock_llm):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(service, conversation.id, [("user", "q", TURN_1, None)])

        async with conversation_turns.closing(conversation.id):
            with pytest.raises(ConversationNotFoundException):
                await service.retract_turn(conversation.id, TURN_1)

        assert _rows(service, conversation.id) == [("user", "q")]

    async def test_a_deleted_conversation_is_not_found(self, test_db_session, mock_llm):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await service.delete_conversation(conversation.id)

        with pytest.raises(ConversationNotFoundException):
            await service.retract_turn(conversation.id, TURN_1)

    async def test_a_turn_that_is_not_the_last_is_refused_and_nothing_changes(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1", "A2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        checkpoint = await _checkpoint_id(checkpointer, conversation.id)

        with pytest.raises(StateConflictException) as refused:
            await service.retract_turn(conversation.id, TURN_1)

        assert refused.value.status_code == 409
        assert refused.value.detail == {"reason": "not_last_turn"}
        assert len(_rows(service, conversation.id)) == 4
        assert await _checkpoint_id(checkpointer, conversation.id) == checkpoint
        assert engine.forgotten == []

    async def test_a_thread_write_that_hangs_is_bounded_and_changes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        class _HangingSaver(InMemorySaver):
            hang = False

            async def aput(self, *args, **kwargs):
                if self.hang:
                    await asyncio.sleep(30)
                return await super().aput(*args, **kwargs)

        monkeypatch.setattr(agent_runner, "RETRACT_WRITE_TIMEOUT_S", 0.1)
        checkpointer = _HangingSaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q", id=TURN_1), AIMessage("a")]
        )
        _seed_rows(
            service, conversation.id, [("user", "q", TURN_1, None), ("llm", "a", None, None)]
        )
        checkpointer.hang = True

        with pytest.raises(DatabaseException):
            await asyncio.wait_for(service.retract_turn(conversation.id, TURN_1), 5)

        checkpointer.hang = False
        assert _rows(service, conversation.id) == [("user", "q"), ("llm", "a")]
        assert _shape(await _thread(checkpointer, conversation.id)) == [("human", "q"), ("ai", "a")]


# =====================================================================
# What a stopped turn, or a title, could still write after the section
# =====================================================================


class TestAfterTheSection:
    async def test_a_turn_stopped_while_loading_is_taken_back_whole_while_the_load_goes_on(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A turn stopped while its model loads settles at once (#818): its
        interrupted answer is written and the load goes on in the background.
        The retract then removes the question and that answer, and the load
        that ends later writes nothing."""
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.2)
        loading, release = threading.Event(), threading.Event()

        def build(llm, **kwargs):
            loading.set()
            release.wait(10)
            return ToolableFakeChatModel(messages=iter([AIMessage(content="never")]))

        monkeypatch.setattr(agent_runner, "build_chat_model", build)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q0", TURN_1, None), ("llm", "a0", None, None)]
        )
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q0", id=TURN_1), AIMessage("a0")]
        )
        turn, holder = _consume(
            service, conversation.id, ConversationQuery(question="q1", client_turn_id=TURN_2), []
        )
        for _ in range(250):
            if loading.is_set():
                break
            await asyncio.sleep(0.02)
        holder["scope"].cancel()
        await asyncio.wait_for(turn, 2)
        assert not release.is_set()

        result = await asyncio.wait_for(service.retract_turn(conversation.id, TURN_2), 5)
        assert result["removed"] is True
        release.set()
        pending = BaseEngine._pending_load
        if pending is not None:
            await asyncio.wait({pending.task}, timeout=10)

        assert _rows(service, conversation.id) == [("user", "q0"), ("llm", "a0")]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q0"),
            ("ai", "a0"),
        ]

    def test_an_answer_is_never_written_once_its_question_is_gone(self, test_db_session, mock_llm):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        question_id, _queued = service._persist_user_message(conversation.id, "q", TURN_1)
        service.message_repo.delete_messages(
            service.message_repo.get_messages_by_conversation(conversation.id)
        )
        test_db_session.commit()

        assert service._persist_assistant_message(conversation.id, question_id, "late") is None
        assert _rows(service, conversation.id) == []

    async def test_the_thread_closure_writes_nothing_when_the_question_never_entered(self):
        """A turn stopped before the agent started: the thread still ends on
        the previous answer, so the closure has nothing to close -- it never
        appends an answer after an exchange a retract left."""
        from src.agents.runner import AgentRunner

        checkpointer = InMemorySaver()
        agent = await _seed_thread(checkpointer, 5, [HumanMessage("q0"), AIMessage("a0")])
        checkpoint = await _checkpoint_id(checkpointer, 5)

        await AgentRunner(checkpointer=checkpointer)._write_interrupted_turn(agent, _config(5), "")

        assert await _checkpoint_id(checkpointer, 5) == checkpoint

    async def test_an_emptied_conversation_gets_the_default_name_even_without_a_row(
        self, test_db_session, mock_llm, engine
    ):
        """The question was never written (the abort landed first), but a
        title was: a conversation with no message takes the default name
        back all the same."""
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        service._save_title(conversation.id, "Pizza Recipe")

        result = await service.retract_turn(conversation.id, TURN_1)

        assert result == {"removed": False, "title_reset": True}
        test_db_session.refresh(conversation)
        assert conversation.name == DEFAULT_CONVERSATION_NAME

    async def test_a_title_finishing_after_the_take_back_does_not_rename_the_emptied_conversation(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.1)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service,
            conversation.id,
            [("user", "Pizza recipe please", TURN_1, None), ("llm", "a", None, None)],
        )
        started, release = asyncio.Event(), asyncio.Event()

        async def oneshot(**kwargs):
            started.set()
            await release.wait()
            yield "Pizza Recipe"

        monkeypatch.setattr(service.runner, "astream_oneshot", oneshot)

        async def title():
            return [c async for c in service.generate_title_stream(conversation.id, "Pizza")]

        titling = asyncio.create_task(title())
        await asyncio.wait_for(started.wait(), 5)
        result = await asyncio.wait_for(service.retract_turn(conversation.id, TURN_1), 5)
        release.set()
        await asyncio.wait_for(titling, 5)

        assert result == {"removed": True, "title_reset": True}
        test_db_session.refresh(conversation)
        assert conversation.name == DEFAULT_CONVERSATION_NAME

    async def test_a_compaction_pause_on_the_taken_back_question_ends_with_it(
        self, test_db_session, mock_llm, engine
    ):
        from src.agents.runner import COMPACTION_PAUSE_KEY

        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q0", id=TURN_1), AIMessage("a0"), HumanMessage("q1", id=TURN_2)],
            pause=TURN_2,
        )

        await service.retract_turn(conversation.id, TURN_2)

        tup = await checkpointer.aget_tuple(_config(conversation.id))
        assert tup.checkpoint["channel_values"].get(COMPACTION_PAUSE_KEY) is None

    async def test_a_compaction_pause_on_an_earlier_question_stays(
        self, test_db_session, mock_llm, engine
    ):
        from src.agents.runner import COMPACTION_PAUSE_KEY

        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q0", id=TURN_1), AIMessage("a0"), HumanMessage("q1", id=TURN_2)],
            pause=TURN_1,
        )

        await service.retract_turn(conversation.id, TURN_2)

        tup = await checkpointer.aget_tuple(_config(conversation.id))
        assert tup.checkpoint["channel_values"][COMPACTION_PAUSE_KEY] == TURN_1


# =====================================================================
# The registry: ConversationTurns.exclusive
# =====================================================================


class TestExclusive:
    async def test_the_body_runs_once_the_earlier_work_ended(self):
        turns = ConversationTurns()
        earlier = turns.begin(7)
        entered = asyncio.Event()

        async def section():
            async with turns.exclusive(7) as held:
                assert held
                entered.set()

        task = asyncio.create_task(section())
        await asyncio.sleep(0.05)
        assert not entered.is_set()
        turns.end(7, earlier)
        await asyncio.wait_for(task, 1)

    async def test_new_work_waits_for_the_section_past_its_own_bound(self):
        turns = ConversationTurns()
        release = asyncio.Event()

        async def section():
            async with turns.exclusive(7):
                await release.wait()

        holding = asyncio.create_task(section())
        await asyncio.sleep(0.01)
        mine = turns.begin(7)
        assert mine is not None
        waiting = asyncio.create_task(turns.wait_for_open(7, exclude=mine, timeout=0.05))
        await asyncio.sleep(0.2)
        assert not waiting.done()
        release.set()
        await asyncio.wait_for(asyncio.gather(holding, waiting), 1)
        turns.end(7, mine)

    async def test_wait_for_sections_waits_for_a_section_never_for_a_turn(self):
        turns = ConversationTurns()
        turn = turns.begin(7)
        mine = turns.begin(7, kind="title")
        await asyncio.wait_for(turns.wait_for_sections(7, exclude=mine), 1)
        turns.end(7, mine)
        turns.end(7, turn)

    async def test_a_closing_conversation_gives_no_section(self):
        turns = ConversationTurns()
        async with turns.closing(7):
            async with turns.exclusive(7) as held:
                assert held is None
        assert turns._open == {}

    async def test_a_stuck_earlier_turn_is_waited_for_at_most_the_bound(self, caplog, monkeypatch):
        turns = ConversationTurns()
        stuck = turns.begin(7)

        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.1)
        with caplog.at_level(logging.WARNING):
            started = time.perf_counter()
            async with turns.exclusive(7) as held:
                elapsed = time.perf_counter() - started
                assert held

        assert 0.06 <= elapsed < 1  # the event loop steps by about 16 ms on Windows
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert warnings[0].getMessage().isascii()
        assert not stuck.is_set()
        turns.end(7, stuck)

    @pytest.mark.parametrize("waiter", ["turn", "title"])
    async def test_a_stuck_section_is_waited_for_at_most_its_bound(
        self, caplog, monkeypatch, waiter
    ):
        """A section whose body never ends (a checkpointer that hangs) costs
        the work after it ``SECTION_WAIT_S``, then one WARNING, never the
        conversation."""
        monkeypatch.setattr(turns_module, "SECTION_WAIT_S", 0.1)
        turns = ConversationTurns()
        release = asyncio.Event()

        async def section():
            async with turns.exclusive(7):
                await release.wait()

        holding = asyncio.create_task(section())
        await asyncio.sleep(0.01)
        mine = turns.begin(7, kind=waiter)
        with caplog.at_level(logging.WARNING):
            started = time.perf_counter()
            if waiter == "turn":
                await turns.wait_for_open(7, exclude=mine, timeout=5)
            else:
                await turns.wait_for_sections(7, exclude=mine)
            elapsed = time.perf_counter() - started

        assert 0.06 <= elapsed < 1  # the event loop steps by about 16 ms on Windows
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "conversation 7" in warnings[0].getMessage().lower()
        assert warnings[0].getMessage().isascii()
        release.set()
        await asyncio.wait_for(holding, 1)
        turns.end(7, mine)

    async def test_a_delete_waits_for_the_section(self):
        turns = ConversationTurns()
        release = asyncio.Event()
        order: list = []

        async def section():
            async with turns.exclusive(7):
                await release.wait()
                order.append("section")

        async def delete():
            async with turns.closing(7):
                order.append("delete")

        holding = asyncio.create_task(section())
        await asyncio.sleep(0.01)
        deleting = asyncio.create_task(delete())
        await asyncio.sleep(0.05)
        assert order == []
        release.set()
        await asyncio.wait_for(asyncio.gather(holding, deleting), 1)
        assert order == ["section", "delete"]


# =====================================================================
# The endpoint
# =====================================================================


class TestEndpoint:
    def test_an_unknown_turn_is_a_200_that_removed_nothing(self, client, mock_llm, test_db_session):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        service = ConversationService(test_db_session)
        _seed_rows(service, conversation["id"], [("user", "q", TURN_1, None)])

        response = client.post(f"/erudi/conversations/{conversation['id']}/turns/{TURN_2}/retract")

        assert response.status_code == 200
        assert response.json() == {"removed": False, "title_reset": False}

    def test_a_turn_that_is_not_the_last_is_a_409(self, client, mock_llm, test_db_session):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        service = ConversationService(test_db_session)
        _seed_rows(
            service,
            conversation["id"],
            [("user", "q1", TURN_1, None), ("llm", "a1", None, None), ("user", "q2", TURN_2, None)],
        )

        response = client.post(f"/erudi/conversations/{conversation['id']}/turns/{TURN_1}/retract")

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "not_last_turn"}

    def test_a_turn_in_the_summarized_zone_is_a_409(self, client, mock_llm, test_db_session):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        service = ConversationService(test_db_session)
        _seed_rows(
            service,
            conversation["id"],
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, [_kept_marker()]),
            ],
        )

        response = client.post(f"/erudi/conversations/{conversation['id']}/turns/{TURN_1}/retract")

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "summarized_zone"}

    def test_an_unknown_conversation_is_a_404(self, client):
        response = client.post(f"/erudi/conversations/987654321/turns/{TURN_1}/retract")

        assert response.status_code == 404

    @pytest.mark.parametrize(
        "bad", ["turn-1", "erudi-next-request", "0b6f2f5e2a434f7e9a517c3d2b1e9f00", "x" * 36]
    )
    def test_a_turn_id_that_is_not_a_uuid_is_a_422(self, client, mock_llm, bad):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()

        response = client.post(f"/erudi/conversations/{conversation['id']}/turns/{bad}/retract")

        assert response.status_code == 422

    def test_an_uppercase_uuid_names_the_same_turn(self, client, mock_llm, test_db_session):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        service = ConversationService(test_db_session)
        _seed_rows(service, conversation["id"], [("user", "q", TURN_1, None)])

        response = client.post(
            f"/erudi/conversations/{conversation['id']}/turns/{TURN_1.upper()}/retract"
        )

        assert response.status_code == 200
        assert response.json() == {"removed": True, "title_reset": True}
