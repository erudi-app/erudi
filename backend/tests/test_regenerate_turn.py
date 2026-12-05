"""Regenerate the answer: ``POST /conversations/{id}/query`` with ``regenerate: true``.

The request names a NEW turn (``client_turn_id``) and carries no question: the
server takes the conversation's last user row, removes it and every row after
it, removes the question and everything after it from the thread, and runs the
same question again as a fresh turn -- its text, its images read from disk, its
documents read again -- under the new name. Found by identity, never by
position:

* a row that carries a ``client_turn_id`` is removed from the thread by that
  id, and not at all when its question never reached the thread (a Stop
  before the agent started);
* a row written before turn ids existed matches the thread's last question
  only by its text, and anything else (or a doubt) removes nothing there;
* the exchange before is always intact, in both stores;
* the pasted images stay (the question uses them again), the title stays, and
  an automatic summary marker moves to the previous answer.

The regenerate runs in the conversation's exclusive section while it is
itself registered work on the conversation: it never waits for itself.

Both stores are re-read after every operation. Run against the real
throwaway cluster; pk values are never asserted.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.domains.conversations.services as conversation_services
import src.domains.conversations.turns as turns_module
from src.agents.runner import ERROR_MESSAGE, ERROR_SENTINEL, INTERRUPTED_ANSWER_MESSAGE
from src.core import config
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import ConversationTurns, conversation_turns
from src.engines.base_engine import BaseEngine
from tests._helpers import ToolableFakeChatModel
from tests.test_conversations import _parse_ndjson
from tests.test_ephemeral_conversations import checkpointer_tables  # noqa: F401
from tests.test_retract_turn import _seed_rows, _seed_thread, _send, _shape
from tests.test_turn_lifecycle import (
    TURN_1,
    TURN_2,
    TURN_3,
    _consume,
    _HangingModel,
    _model,
    _rows,
    _thread,
)

pytestmark = pytest.mark.integration

TURN_4 = "0c9e8d7f-6a5b-4c3d-8e2f-1a0b9c8d7e6f"

# The smallest file a PNG reader recognizes as one.
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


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
    folder = tmp_path / "data" / "pasted-images"
    folder.mkdir(parents=True)
    monkeypatch.setattr(conversation_services, "pasted_images_dir", lambda: folder)
    return folder


class _RecordingModel(ToolableFakeChatModel):
    """Answers the scripted messages and records what each call was asked;
    a scripted exception is raised instead."""

    seen: Any = None

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        if result.generations[0].message.content == BROKEN:
            raise RuntimeError("the model broke")
        return result


# A model call scripted to fail.
BROKEN = "<broken>"


def _recording(monkeypatch, *texts) -> list:
    """Every model call answers the next of ``texts`` (``BROKEN``: raises);
    returns the list of what each call was asked."""
    seen: list = []
    script = iter([AIMessage(content=text) for text in texts])
    _model(monkeypatch, lambda: _RecordingModel(messages=script, seen=seen))
    return seen


def _spy_user_message(monkeypatch, service) -> dict:
    """Capture the keyword arguments of the turn's ``astream_text`` call."""
    captured: dict = {}
    original = service.runner.astream_text

    def spy(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(service.runner, "astream_text", spy)
    return captured


async def _regenerate(service, conversation_id, turn_id) -> list:
    events: list = []
    task, _ = _consume(
        service,
        conversation_id,
        ConversationQuery(regenerate=True, client_turn_id=turn_id),
        events,
    )
    await asyncio.wait_for(task, 10)
    return events


def _humans(request) -> list[str]:
    return [m.content for m in request if m.type == "human"]


def _marker(path) -> str:
    return f"[image_path:{ConversationService._encode_marker_path(str(path))}]"


# =====================================================================
# The two stores
# =====================================================================


class TestRegenerate:
    async def test_a_finished_answer_is_replaced_and_the_exchange_before_stays(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        seen = _recording(monkeypatch, "A1", "A2", "A2 again")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        service._save_title(conversation.id, "Pizza Recipe")
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)

        events = await _regenerate(service, conversation.id, TURN_3)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2"),
            ("llm", "A2 again"),
        ]
        assert rows[2].client_turn_id == TURN_3
        assert events[0] == {"t": "turn", "user_message_id": rows[2].id, "client_turn_id": TURN_3}
        assert events[-1] == {
            "t": "done",
            "user_message_id": rows[2].id,
            "assistant_message_id": rows[3].id,
        }
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2"),
            ("ai", "A2 again"),
        ]
        assert [thread[0].id, thread[2].id] == [TURN_1, TURN_3]
        # The model was asked q2 once, after the exchange before, never the
        # replaced answer.
        assert _humans(seen[-1]) == ["q1", "q2"]
        assert all(m.content != "A2" for m in seen[-1])
        test_db_session.refresh(conversation)
        assert conversation.name == "Pizza Recipe"
        assert engine.forgotten == [f"conv:{conversation.id}"]

    async def test_an_errored_answer_is_replaced_and_its_thread_repair_goes_with_it(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        seen = _recording(monkeypatch, "A1", BROKEN, "A2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        failed = await _send(service, conversation.id, "q2", TURN_2)
        assert any(e["t"] == "error" for e in failed)
        # The failing turn repaired the thread itself: its question is closed
        # by the error line, and the error row holds the sentinel.
        assert _shape(await _thread(checkpointer, conversation.id))[2:] == [
            ("human", "q2"),
            ("ai", ERROR_MESSAGE),
        ]
        assert ERROR_SENTINEL in _rows(service, conversation.id)[-1][1]

        await _regenerate(service, conversation.id, TURN_3)

        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2"),
            ("llm", "A2"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [("human", "q1"), ("ai", "A1"), ("human", "q2"), ("ai", "A2")]
        assert all(ERROR_SENTINEL not in str(m.content) for m in seen[-1])

    async def test_a_stopped_answer_is_replaced(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q0", id=TURN_1),
                AIMessage("a0", id="a0"),
                HumanMessage("q1", id=TURN_2),
                AIMessage(INTERRUPTED_ANSWER_MESSAGE, id="stopped"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, None),
                ("user", "q1", TURN_2, None),
                ("llm", INTERRUPTED_ANSWER_MESSAGE, None, [{"t": "thinking", "text": "hm"}]),
            ],
        )

        await _regenerate(service, conversation.id, TURN_3)

        assert _rows(service, conversation.id) == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "A1"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == [TURN_1, "a0", TURN_3]
        assert _shape(thread) == [("human", "q0"), ("ai", "a0"), ("human", "q1"), ("ai", "A1")]

    async def test_a_question_stopped_before_the_agent_started_leaves_the_exchange_before(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The question and its interrupted marker are rows; the thread still
        ends on the previous answer. Nothing is removed from the thread --
        "from the last question" would remove the exchange before."""
        seen = _recording(monkeypatch, "A1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q0", id=TURN_1), AIMessage("a0", id="a0")]
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, None),
                ("user", "q1", TURN_2, None),
                ("llm", INTERRUPTED_ANSWER_MESSAGE, None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_3)

        assert _rows(service, conversation.id) == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "A1"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == [TURN_1, "a0", TURN_3]
        assert _humans(seen[-1]) == ["q0", "q1"]

    async def test_tool_rounds_and_reasoning_in_the_tail_go(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1 again")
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

        await _regenerate(service, conversation.id, TURN_3)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "A1 again"),
        ]
        assert rows[3].trace is None
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == [TURN_1, "a0", TURN_3]
        assert len(thread) == 4

    async def test_every_row_after_the_question_goes_an_extra_error_row_included(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1")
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
                ("llm", ERROR_MESSAGE, None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_3)

        assert _rows(service, conversation.id) == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "A1"),
        ]

    async def test_a_stopped_regenerate_keeps_the_question_and_can_run_again(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A Stop while the regenerated answer is being written: the question
        stays with the interrupted line, in both stores, under the new turn's
        name; regenerating again replaces that, and the exchange before stays."""
        called = asyncio.Event()
        models = iter(
            [
                ToolableFakeChatModel(messages=iter([AIMessage(content="A0")])),
                ToolableFakeChatModel(messages=iter([AIMessage(content="A1")])),
                _HangingModel(messages=iter([]), called=called),
                ToolableFakeChatModel(messages=iter([AIMessage(content="A1 at last")])),
            ]
        )
        current: dict = {}

        def build():
            # One model per turn (a turn may build it more than once).
            return current["model"]

        _model(monkeypatch, build)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        current["model"] = next(models)
        await _send(service, conversation.id, "q0", TURN_1)
        current["model"] = next(models)
        await _send(service, conversation.id, "q1", TURN_2)

        current["model"] = next(models)
        events: list = []
        task, holder = _consume(
            service,
            conversation.id,
            ConversationQuery(regenerate=True, client_turn_id=TURN_3),
            events,
        )
        await asyncio.wait_for(called.wait(), 5)
        holder["scope"].cancel()
        await asyncio.wait_for(task, 10)

        assert _rows(service, conversation.id) == [
            ("user", "q0"),
            ("llm", "A0"),
            ("user", "q1"),
            ("llm", INTERRUPTED_ANSWER_MESSAGE),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [
            ("human", "q0"),
            ("ai", "A0"),
            ("human", "q1"),
            ("ai", INTERRUPTED_ANSWER_MESSAGE),
        ]
        assert thread[2].id == TURN_3

        current["model"] = next(models)
        await _regenerate(service, conversation.id, TURN_4)

        assert _rows(service, conversation.id)[2:] == [("user", "q1"), ("llm", "A1 at last")]
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [
            ("human", "q0"),
            ("ai", "A0"),
            ("human", "q1"),
            ("ai", "A1 at last"),
        ]
        assert [thread[0].id, thread[2].id] == [TURN_1, TURN_4]

    @pytest.mark.usefixtures("checkpointer_tables")
    async def test_the_postgres_checkpointer_replaces_the_turn_too(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine
    ):
        from src.agents.checkpoint import open_checkpointer

        _recording(monkeypatch, "A1", "A2", "A2 again")
        async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            try:
                await _send(service, conversation.id, "q1", TURN_1)
                await _send(service, conversation.id, "q2", TURN_2)
                await _regenerate(service, conversation.id, TURN_3)
                thread = await _thread(saver, conversation.id)
            finally:
                await saver.adelete_thread(str(conversation.id))

        assert _shape(thread) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2"),
            ("ai", "A2 again"),
        ]
        assert thread[2].id == TURN_3
        assert _rows(service, conversation.id)[2:] == [("user", "q2"), ("llm", "A2 again")]


# =====================================================================
# Rows written before turn ids existed
# =====================================================================


class TestRowsWithoutATurnId:
    async def test_the_last_question_is_matched_by_its_text(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "a1 again")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q0", id="h0"),
                AIMessage("a0", id="a0"),
                HumanMessage("q1", id="h1"),
                AIMessage("a1", id="a1"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", None, None),
                ("llm", "a0", None, None),
                ("user", "q1", None, None),
                ("llm", "a1", None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_3)

        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == ["h0", "a0", TURN_3]
        assert _shape(thread) == [
            ("human", "q0"),
            ("ai", "a0"),
            ("human", "q1"),
            ("ai", "a1 again"),
        ]
        assert _rows(service, conversation.id)[2:] == [("user", "q1"), ("llm", "a1 again")]

    async def test_a_question_with_documents_is_matched_by_its_words_after_the_block(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "It says hello.")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        doc = tmp_path / "note.txt"
        doc.write_text("hello", encoding="utf-8")
        sent = "[Attached file: note.txt]\nhello\n[End of attached file]\n\nWhat does it say?"
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q0", id="h0"),
                AIMessage("a0", id="a0"),
                HumanMessage(sent, id="h1"),
                AIMessage("a1", id="a1"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", None, None),
                ("llm", "a0", None, None),
                ("user", f"What does it say? [file_path:{doc}]", None, None),
                ("llm", "a1", None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_3)

        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == ["h0", "a0", TURN_3]
        assert len(thread) == 4

    async def test_a_question_that_never_reached_the_thread_removes_nothing_there(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        seen = _recording(monkeypatch, "a1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q0", id="h0"), AIMessage("a0", id="a0")]
        )
        _seed_rows(
            service,
            conversation.id,
            [("user", "q0", None, None), ("llm", "a0", None, None), ("user", "q1", None, None)],
        )

        await _regenerate(service, conversation.id, TURN_3)

        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == ["h0", "a0", TURN_3]
        assert _humans(seen[-1]) == ["q0", "q1"]
        assert _rows(service, conversation.id) == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "a1"),
        ]

    async def test_the_same_words_asked_twice_leave_the_thread_alone(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The thread's last question reads like the row, but so does the
        question before it: whether the last one reached the thread cannot be
        told, and removing it could remove the exchange before. Nothing is
        removed from the thread."""
        _recording(monkeypatch, "more again")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("continue", id="h0"), AIMessage("more", id="a0")],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "continue", None, None),
                ("llm", "more", None, None),
                ("user", "continue", None, None),
                ("llm", INTERRUPTED_ANSWER_MESSAGE, None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_3)

        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == ["h0", "a0", TURN_3]
        assert _rows(service, conversation.id) == [
            ("user", "continue"),
            ("llm", "more"),
            ("user", "continue"),
            ("llm", "more again"),
        ]


# =====================================================================
# The question, rebuilt from its row
# =====================================================================


class TestTheQuestionRebuilt:
    async def test_a_settled_last_question_reads_its_document_this_time(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        """A message put back after a restart (no answer, its document never
        read): regenerating it answers it, and the document's text reaches
        the model."""
        _recording(monkeypatch, "Revenue grew.")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        doc = tmp_path / "report.txt"
        doc.write_text("Revenue grew by twelve percent.", encoding="utf-8")
        content = (
            f"What does it say? [file_path:{ConversationService._encode_marker_path(str(doc))}]"
        )
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage("q0", id=TURN_1), AIMessage("a0", id="a0")]
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, None),
                ("user", content, None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_2)

        user_message = captured["user_message"]
        assert "[Attached file: report.txt]" in user_message
        assert "Revenue grew by twelve percent." in user_message
        assert user_message.endswith("What does it say?")
        assert captured["turn_id"] == TURN_2
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", content),
            ("llm", "Revenue grew."),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == [TURN_1, "a0", TURN_2]

    async def test_a_document_that_is_gone_is_named_in_a_notice(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "Sorry.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        gone = tmp_path / "gone.txt"
        _seed_rows(service, conversation.id, [("user", f"Read it [file_path:{gone}]", None, None)])

        events = await _regenerate(service, conversation.id, TURN_1)

        notices = [e["notice"] for e in events if e.get("notice")]
        assert notices == [
            {
                "kind": "attachments_unreadable",
                "params": {"files": [{"name": "gone.txt", "reason": "missing"}]},
            }
        ]

    async def test_a_pasted_image_is_read_again_and_kept(
        self, test_db_session, mock_llm, monkeypatch, engine, pasted_dir
    ):
        _recording(monkeypatch, "A cat.", "A cat again.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        image = pasted_dir / "paste-1.png"
        image.write_bytes(PNG_BYTES)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", f"What is it? {_marker(image)}", TURN_1, None),
                ("llm", "A cat.", None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_2)

        user_message = captured["user_message"]
        assert user_message[0] == {"type": "text", "text": "What is it?"}
        assert user_message[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert image.exists()
        rows = _rows(service, conversation.id)
        assert rows[0] == ("user", f"What is it? {_marker(image)}")
        assert rows[1][1].endswith("A cat.")

    async def test_an_image_that_is_gone_is_named_in_a_notice(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "No image.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        gone = tmp_path / "gone.png"
        _seed_rows(service, conversation.id, [("user", f"What is it? {_marker(gone)}", None, None)])

        events = await _regenerate(service, conversation.id, TURN_1)

        assert captured["user_message"] == "What is it?"
        notices = [e["notice"] for e in events if e.get("notice")]
        assert notices == [
            {
                "kind": "attachments_unreadable",
                "params": {"files": [{"name": "gone.png", "reason": "missing"}]},
            }
        ]
        assert _rows(service, conversation.id)[0] == ("user", f"What is it? {_marker(gone)}")

    async def test_a_file_that_is_not_an_image_is_never_sent_as_one(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "No image.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        fake = tmp_path / "secret.png"
        fake.write_text("not an image", encoding="utf-8")
        _seed_rows(service, conversation.id, [("user", f"Look {_marker(fake)}", None, None)])

        events = await _regenerate(service, conversation.id, TURN_1)

        assert captured["user_message"] == "Look"
        notices = [e["notice"] for e in events if e.get("notice")]
        assert notices[0]["params"]["files"] == [{"name": "secret.png", "reason": "unreadable"}]

    async def test_a_question_whose_words_hold_a_marker_like_text_keeps_them(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Only the markers the backend appended at the end are attachments."""
        _recording(monkeypatch, "It is a placeholder.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        question = "What does [image] mean in [file_path:x] here?"
        _seed_rows(service, conversation.id, [("user", question, None, None)])

        await _regenerate(service, conversation.id, TURN_1)

        assert captured["user_message"] == question

    async def test_the_star_on_the_question_stays(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )
        question = service.message_repo.get_messages_by_conversation(conversation.id)[0]
        service.message_repo.star_message(question.id)
        test_db_session.commit()

        await _regenerate(service, conversation.id, TURN_2)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert rows[0].client_turn_id == TURN_2
        assert rows[0].starred is True

    async def test_the_automatic_summary_marker_moves_to_the_previous_answer(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "a1 again")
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
        }
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, [{"t": "thinking", "text": "earlier"}]),
                ("user", "q1", TURN_2, None),
                ("llm", "a1", None, [compaction]),
            ],
        )

        await _regenerate(service, conversation.id, TURN_3)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "a1 again"),
        ]
        test_db_session.refresh(rows[1])
        assert rows[1].trace == [{"t": "thinking", "text": "earlier"}, compaction]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == ["summary", "a0", TURN_3]


@pytest.mark.parametrize(
    ("question", "images", "image_paths", "files"),
    [
        ("plain words", None, None, None),
        ("  spaced  ", None, None, None),
        ("look", ["data:a", "data:b"], ["/p/one].png", ""], ["/d/50%5D off.txt"]),
        ("", ["data:a"], ["/p/a.png"], None),
        ("", None, None, ["/d/a.txt", "/d/b.txt"]),
    ],
)
def test_a_stored_question_reads_back_as_it_was_sent(question, images, image_paths, files):
    from src.domains.conversations.services import StoredQuestion

    content = ConversationService._user_display_content(question, images, image_paths, files)

    stored = StoredQuestion.parse(content)

    assert stored.question == (question.strip() if (images or files) else question)
    assert list(stored.image_paths) == list(image_paths or [])
    assert list(stored.attachment_paths) == list(files or [])


class TestImageFiles:
    def test_an_image_is_read_as_a_data_url_of_its_signature(self, tmp_path):
        from src.utils.image_files import read_image_data_url

        # A JPEG named .png: the bytes decide the type.
        image = tmp_path / "photo.png"
        image.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 8)

        data_url, reason = read_image_data_url(str(image))

        assert reason is None
        assert data_url.startswith("data:image/jpeg;base64,")

    def test_a_file_past_the_cap_is_unreadable(self, tmp_path, monkeypatch):
        import src.utils.image_files as image_files

        monkeypatch.setattr(image_files, "MAX_IMAGE_BYTES", 16)
        image = tmp_path / "big.png"
        image.write_bytes(PNG_BYTES)

        assert image_files.read_image_data_url(str(image)) == (None, "unreadable")

    def test_an_extension_that_is_not_an_image_is_unreadable(self, tmp_path):
        from src.utils.image_files import read_image_data_url

        text = tmp_path / "notes.txt"
        text.write_bytes(PNG_BYTES)

        assert read_image_data_url(str(text)) == (None, "unreadable")

    def test_a_folder_is_unreadable(self, tmp_path):
        from src.utils.image_files import read_image_data_url

        folder = tmp_path / "album.png"
        folder.mkdir()

        assert read_image_data_url(str(folder)) == (None, "unreadable")


# =====================================================================
# Refusals and the section
# =====================================================================


class TestRefusals:
    async def test_a_conversation_without_a_question_has_nothing_to_regenerate(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)

        events = await _regenerate(service, conversation.id, TURN_1)

        assert events[0]["t"] == "error"
        assert events[0]["refused"] == "nothing_to_regenerate"
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == []

    async def test_a_thread_that_holds_a_later_question_is_refused_and_nothing_changes(
        self, test_db_session, mock_llm, engine
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q1", id=TURN_1),
                AIMessage("a1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("a2", id="a2"),
            ],
        )
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )

        events = await _regenerate(service, conversation.id, TURN_3)

        assert events[0]["refused"] == "not_last_turn"
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "a1")]
        assert [m.id for m in await _thread(checkpointer, conversation.id)] == [
            TURN_1,
            "a1",
            TURN_2,
            "a2",
        ]

    async def test_a_reused_turn_id_is_refused_before_anything_is_removed(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )

        events = await _regenerate(service, conversation.id, TURN_1)

        assert events[0]["refused"] == "turn_id_reused"
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "a1")]

    async def test_a_conversation_being_deleted_writes_nothing(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(service, conversation.id, [("user", "q1", TURN_1, None)])

        async with conversation_turns.closing(conversation.id):
            events = await _regenerate(service, conversation.id, TURN_2)

        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [("user", "q1")]


class TestTheSection:
    async def test_a_regenerate_never_waits_for_itself(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The regenerate is registered work on its conversation, and its
        section comes after that registration: a section that waited for the
        work registered before it would wait for its own turn, up to the
        bound. It must not wait at all."""
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 30.0)
        _recording(monkeypatch, "A1 again")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )

        events: list = []
        task, _ = _consume(
            service,
            conversation.id,
            ConversationQuery(regenerate=True, client_turn_id=TURN_2),
            events,
        )
        await asyncio.wait_for(task, 3)

        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1 again")]
        assert conversation_turns._open.get(conversation.id) is None

    async def test_the_section_waits_for_the_work_before_the_caller_only(self):
        turns = ConversationTurns()
        earlier = turns.begin(7)
        mine = turns.begin(7)
        later = turns.begin(7)
        entered = asyncio.Event()

        async def section():
            async with turns.exclusive(7, exclude=mine) as held:
                assert held
                entered.set()

        task = asyncio.create_task(section())
        await asyncio.sleep(0.05)
        # Waiting for the work registered before the caller...
        assert not entered.is_set()
        turns.end(7, earlier)
        # ...never for the caller itself, nor for the work after it.
        await asyncio.wait_for(task, 1)
        assert not later.is_set()
        turns.end(7, mine)
        turns.end(7, later)

    async def test_work_registered_after_the_section_waits_for_it(self):
        turns = ConversationTurns()
        mine = turns.begin(7)
        release = asyncio.Event()

        async def section():
            async with turns.exclusive(7, exclude=mine):
                await release.wait()

        holding = asyncio.create_task(section())
        await asyncio.sleep(0.01)
        title = turns.begin(7, kind="title")
        waiting = asyncio.create_task(turns.wait_for_sections(7, exclude=title))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        release.set()
        await asyncio.wait_for(asyncio.gather(holding, waiting), 1)
        turns.end(7, title)
        turns.end(7, mine)


# =====================================================================
# The endpoint
# =====================================================================


class TestEndpoint:
    def test_a_conversation_without_a_question_is_a_409(self, client, mock_llm):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()

        response = client.post(
            f"/erudi/conversations/{conversation['id']}/query",
            json={"regenerate": True, "client_turn_id": TURN_1},
        )

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "nothing_to_regenerate"}

    def test_an_unknown_conversation_is_a_404(self, client):
        response = client.post(
            "/erudi/conversations/987654321/query",
            json={"regenerate": True, "client_turn_id": TURN_1},
        )

        assert response.status_code == 404

    @pytest.mark.parametrize(
        "body",
        [
            {"regenerate": True},
            {"regenerate": True, "client_turn_id": TURN_1, "question": "other words"},
            {"regenerate": True, "client_turn_id": TURN_1, "images": ["data:image/png;base64,AA"]},
            {"regenerate": True, "client_turn_id": TURN_1, "attachments": ["/tmp/a.txt"]},
            {"client_turn_id": TURN_1},
        ],
    )
    def test_a_malformed_request_is_a_422(self, client, mock_llm, body):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()

        response = client.post(f"/erudi/conversations/{conversation['id']}/query", json=body)

        assert response.status_code == 422

    def test_an_empty_question_is_accepted_with_regenerate(
        self, client, mock_llm, test_db_session, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1 again")
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        service = ConversationService(test_db_session)
        _seed_rows(service, conversation["id"], [("user", "q1", TURN_1, None)])

        response = client.post(
            f"/erudi/conversations/{conversation['id']}/query",
            json={"regenerate": True, "client_turn_id": TURN_2, "question": ""},
        )

        assert response.status_code == 200
        events = _parse_ndjson(response.text)
        assert events[0]["t"] == "turn"
        assert events[0]["client_turn_id"] == TURN_2
        assert events[-1]["t"] == "done"
