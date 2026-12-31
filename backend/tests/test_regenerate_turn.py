"""Regenerate an answer: ``POST /conversations/{id}/query`` with ``regenerate: true``.

The request names a NEW turn (``client_turn_id``), the user row whose answer
is regenerated (``regenerate_user_message_id``: the answer's source message,
any user row after the last compaction marker, a slipped-in one included),
and carries no message. The server truncates the conversation there: the row
and every row after it -- later messages included -- leave the table, the
matching question and everything after it leave the thread, and the same
message runs again as a fresh turn -- its text, its images read from disk, its
documents read again -- under the new name. Found by identity, never by
position:

* a row that carries a ``client_turn_id`` anchors the thread truncation on
  its own question, or on the first later question that reached the thread,
  or touches the thread not at all (``truncation.locate_at``, the edit's);
* a row written before turn ids existed can be regenerated as the last
  message only, matched with the thread's last question by its text;
  anywhere else it is refused ``history_unclear``;
* a row above the last compaction marker is refused ``summarized_zone``
  (``truncation.in_summarized_zone``, the edit's rule);
* the exchanges before are always intact, in both stores;
* the regenerated row keeps its star, the title stays, the pasted images only
  the removed rows referenced go, and a compaction marker a removed answer
  carried moves to the previous answer.

The thread is written first with ``erudi_pending_truncation`` in the same
checkpoint, the table next in one transaction, then the key is cleared: a
failure between the two stores is finished by the next gesture or turn, and
the same regenerate replayed runs from the repaired state.

The regenerate runs in the conversation's exclusive section while it is
itself registered work on the conversation: it never waits for itself.

Tests labelled "Guard" held while only the last answer could be regenerated
and must keep holding. Both stores are re-read after every operation. Run
against the real throwaway cluster; pk values are never asserted.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.domains.conversations.services as conversation_services
import src.domains.conversations.turns as turns_module
from src.agents.runner import (
    ERROR_MESSAGE,
    ERROR_SENTINEL,
    INTERRUPTED_ANSWER_MESSAGE,
    PENDING_TRUNCATION_KEY,
    AgentRunner,
)
from src.core import config
from src.core.exceptions import StateConflictException
from src.domains.conversations.attachments import attachments_folder
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.truncation import in_summarized_zone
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
    settle_checkpoint_prunes,
)

pytestmark = pytest.mark.integration

TURN_4 = "0c9e8d7f-6a5b-4c3d-8e2f-1a0b9c8d7e6f"
TURN_5 = "1d0f9e8a-7b6c-4d5e-9f3a-2b1c0d9e8f70"
# A slipped-in message's name: its queue id, the id of its HumanMessage.
QUEUE_1 = "2e1a0f9b-8c7d-4e6f-a04b-3c2d1e0f9a81"

# A compaction separator as an answer's trace stores it (the ``done`` event).
COMPACTION_MARKER = {"t": "compaction", "phase": "done", "summarized": 2, "reason": "window"}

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


def _last_question_id(service, conversation_id) -> int:
    last = service.message_repo.get_last_message(conversation_id, sender="user")
    return last.id if last is not None else 987654321


def _query(service, conversation_id, turn_id, question_id=None) -> ConversationQuery:
    """A regenerate of ``question_id`` (the last question by default)."""
    if question_id is None:
        question_id = _last_question_id(service, conversation_id)
    return ConversationQuery(
        regenerate=True, client_turn_id=turn_id, regenerate_user_message_id=question_id
    )


async def _regenerate(service, conversation_id, turn_id, question_id=None) -> list:
    events: list = []
    task, _ = _consume(
        service, conversation_id, _query(service, conversation_id, turn_id, question_id), events
    )
    await asyncio.wait_for(task, 10)
    return events


def _spy_reads(monkeypatch) -> list:
    """Record the names of the files of every list the turn reads
    attachments from (their copies in the conversation's folder, #890)."""
    reads: list = []
    original = conversation_services.resolve_attachments

    def spy(paths, **kwargs):
        reads.append([Path(path).name for path in paths or []])
        return original(paths, **kwargs)

    monkeypatch.setattr(conversation_services, "resolve_attachments", spy)
    return reads


def _copy(service, conversation_id, name) -> Path:
    """The copy of an attachment in its conversation's folder."""
    conversation = service.conversation_repo.get_conversation_by_id(conversation_id)
    return attachments_folder(conversation.workdir_id) / name


def _seed_question(
    service, conversation_id, question, image_paths=(), attachments=(), turn_id=None
) -> None:
    """A user row as a send writes it: its content with the markers, and
    what it carried (``messages.attachments``)."""
    service.message_repo.create_message(
        conversation_id=conversation_id,
        sender="user",
        content=ConversationService._user_display_content(
            question, list(image_paths), list(image_paths), list(attachments)
        ),
        client_turn_id=turn_id,
        attachments={
            "question": question,
            "image_paths": list(image_paths),
            "attachments": list(attachments),
        },
    )
    service.db.commit()


def _user_row_id(service, conversation_id, content) -> int:
    rows = service.message_repo.get_messages_by_conversation(conversation_id)
    return next(m.id for m in rows if m.sender == "user" and m.content == content)


async def _pending(checkpointer, conversation_id):
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": str(conversation_id)}})
    if tup is None:
        return None
    return (tup.checkpoint.get("channel_values") or {}).get(PENDING_TRUNCATION_KEY)


def _humans(request) -> list[str]:
    return [m.content for m in request if m.type == "human"]


def _marker(path) -> str:
    return f"[image_path:{ConversationService._encode_marker_path(str(path))}]"


# =====================================================================
# The two stores
# =====================================================================


class TestRegenerate:
    """Guard: the last answer's regenerate, in both stores."""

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
            _query(service, conversation.id, TURN_3),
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
                await settle_checkpoint_prunes()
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

    @pytest.mark.usefixtures("checkpointer_tables")
    async def test_no_row_of_the_thread_holds_the_replaced_answer(
        self, pg_test_cluster, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A turn leaves its thread's latest checkpoint only (#815), which
        holds the answer; the rewrite writes a newer one and deletes every
        older one, so the replaced answer is in no row of the thread
        (``keep_latest_checkpoint``), and the conversation goes on."""
        from src.agents.checkpoint import open_checkpointer
        from tests.test_checkpoint_history import SECRET, TABLES, rows_holding

        url = pg_test_cluster.psycopg_url
        _recording(monkeypatch, "A1", f"A2 {SECRET}", "A2 again", "A3")
        async with open_checkpointer(url) as saver:
            service = ConversationService(test_db_session, saver)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            thread_id = str(conversation.id)
            try:
                await _send(service, conversation.id, "q1", TURN_1)
                await _send(service, conversation.id, "q2", TURN_2)
                assert sum((await rows_holding(url, thread_id, SECRET)).values()) > 0

                await _regenerate(service, conversation.id, TURN_3)

                assert await rows_holding(url, thread_id, SECRET) == dict.fromkeys(TABLES, 0)
                await _send(service, conversation.id, "q3", TURN_4)
                thread = await _thread(saver, conversation.id)
            finally:
                await saver.adelete_thread(thread_id)

        assert _shape(thread) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2"),
            ("ai", "A2 again"),
            ("human", "q3"),
            ("ai", "A3"),
        ]
        assert _rows(service, conversation.id)[2:] == [
            ("user", "q2"),
            ("llm", "A2 again"),
            ("user", "q3"),
            ("llm", "A3"),
        ]

    async def test_the_older_checkpoints_go_once_the_section_is_over(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The deletion runs after the section: work registered after the
        regenerate no longer waits for it, only the regenerate's own turn is
        still open."""
        import src.agents.runner as agent_runner

        seen: list = []

        async def spy(checkpointer, thread_id):
            probe = conversation_turns.begin(int(thread_id), kind="title")
            try:
                seen.append(conversation_turns.open_before(int(thread_id), probe))
            finally:
                conversation_turns.end(int(thread_id), probe)
            return {}

        monkeypatch.setattr(agent_runner, "keep_latest_checkpoint", spy)
        _recording(monkeypatch, "A1", "A1 again")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)

        await _regenerate(service, conversation.id, TURN_2)

        assert seen == [["turn"]]
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1 again")]


# =====================================================================
# Any answer: the conversation is truncated after its source message
# =====================================================================


class TestRegenerateAnyAnswer:
    async def test_a_middle_answer_is_replaced_and_everything_after_its_message_leaves(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        seen = _recording(monkeypatch, "A1", "A2", "A3", "A2 again")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        service._save_title(conversation.id, "Pizza Recipe")
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        await _send(service, conversation.id, "q3", TURN_3)
        q2 = _user_row_id(service, conversation.id, "q2")

        events = await _regenerate(service, conversation.id, TURN_4, question_id=q2)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2"),
            ("llm", "A2 again"),
        ]
        assert rows[2].client_turn_id == TURN_4
        assert events[0] == {"t": "turn", "user_message_id": rows[2].id, "client_turn_id": TURN_4}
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
        assert [thread[0].id, thread[2].id] == [TURN_1, TURN_4]
        # The model was asked q2 after q1's exchange only: the replaced
        # answer, q3 and its answer are out of its memory.
        assert _humans(seen[-1]) == ["q1", "q2"]
        assert all(m.content not in ("A2", "q3", "A3") for m in seen[-1])
        # The truncation key did not outlive the regenerate.
        assert await _pending(checkpointer, conversation.id) is None
        test_db_session.refresh(conversation)
        assert conversation.name == "Pizza Recipe"
        assert engine.forgotten == [f"conv:{conversation.id}"]

    async def test_the_star_of_the_regenerated_message_stays(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Regenerating rewrites the same message: its star stays (only an
        edit drops it)."""
        _recording(monkeypatch, "A1", "A2", "A1 again")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        q1 = _user_row_id(service, conversation.id, "q1")
        service.message_repo.star_message(q1)
        test_db_session.commit()

        await _regenerate(service, conversation.id, TURN_3, question_id=q1)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content, m.starred) for m in rows] == [
            ("user", "q1", True),
            ("llm", "A1 again", False),
        ]

    async def test_the_answer_after_a_slipped_message_sends_that_message_word_for_word(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A slipped-in row (its question's id is its queue id) is an
        ordinary source message: the thread is truncated from its own
        question -- the tool steps made before it stay, the later exchange
        goes -- and its record is sent again as it is. Written back, it is
        the question of its own turn, as after an edit."""
        seen = _recording(monkeypatch, "B1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        call = {"name": "calculator", "args": {"expression": "2+2"}, "id": "call_0001"}
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q1", id=TURN_1),
                AIMessage("", id="a1-call", tool_calls=[call]),
                ToolMessage("4", tool_call_id="call_0001", id="t1"),
                HumanMessage("and in French?", id=QUEUE_1),
                AIMessage("A1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("A2", id="a2"),
            ],
        )
        _seed_question(service, conversation.id, "q1", turn_id=TURN_1)
        record = {
            "question": "and in French?",
            "image_paths": [],
            "attachments": [],
        }
        service.message_repo.create_message(
            conversation_id=conversation.id,
            sender="user",
            content="and in French?",
            client_turn_id=QUEUE_1,
            attachments=record,
        )
        service.db.commit()
        _seed_rows(
            service,
            conversation.id,
            [("llm", "A1", None, None), ("user", "q2", TURN_2, None), ("llm", "A2", None, None)],
        )
        slipped = _user_row_id(service, conversation.id, "and in French?")

        await _regenerate(service, conversation.id, TURN_4, question_id=slipped)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q1"),
            ("user", "and in French?"),
            ("llm", "B1"),
        ]
        assert rows[1].client_turn_id == TURN_4
        # The message is now the question of its own turn, as after an edit:
        # its record is kept word for word.
        assert rows[1].attachments == record
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [
            ("human", "q1"),
            ("ai", ""),
            ("tool", "4"),
            ("human", "and in French?"),
            ("ai", "B1"),
        ]
        assert thread[3].id == TURN_4
        assert _humans(seen[-1]) == ["q1", "and in French?"]
        assert any(m.type == "tool" and m.content == "4" for m in seen[-1])
        assert all(m.content not in ("A1", "q2", "A2") for m in seen[-1])

    async def test_the_pasted_images_of_the_removed_rows_go_and_the_message_keeps_its_own(
        self, test_db_session, mock_llm, monkeypatch, engine, pasted_dir
    ):
        _recording(monkeypatch, "A1 again")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        kept = pasted_dir / "paste-keep.png"
        kept.write_bytes(PNG_BYTES)
        dropped = pasted_dir / "paste-drop.png"
        dropped.write_bytes(PNG_BYTES)
        _seed_question(service, conversation.id, "Look", [str(kept)], turn_id=TURN_1)
        _seed_rows(service, conversation.id, [("llm", "A1", None, None)])
        _seed_question(service, conversation.id, "And this", [str(dropped)], turn_id=TURN_2)
        _seed_rows(service, conversation.id, [("llm", "A2", None, None)])
        q1 = _user_row_id(service, conversation.id, f"Look {_marker(kept)}")

        await _regenerate(service, conversation.id, TURN_3, question_id=q1)

        # Its image is copied in the conversation's folder: one copy, not two.
        copy = _copy(service, conversation.id, "pasted-image.png")
        assert copy.read_bytes() == PNG_BYTES
        assert not kept.exists()
        assert not dropped.exists()
        rows = _rows(service, conversation.id)
        assert rows[0] == ("user", f"Look {_marker(copy)}")
        # The answer follows the notice of a model that reads no image.
        assert len(rows) == 2 and rows[1][1].endswith("A1 again")

    async def test_a_later_question_only_the_thread_holds_leaves_with_the_truncation(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The thread holds a question after the named one that the table
        does not: the truncation from the named question removes it too, and
        the two stores hold the same exchanges again."""
        _recording(monkeypatch, "a1 again")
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

        assert all(e.get("refused") is None for e in events)
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "a1 again")]
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [("human", "q1"), ("ai", "a1 again")]
        assert thread[0].id == TURN_3

    async def test_a_message_absent_from_the_thread_leaves_the_thread_untouched(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Neither the named message nor anything after it reached the
        thread (a Stop while the model loaded): the thread is not written --
        what it holds is not the regenerate's to remove, as for an edit --
        and the table alone is truncated."""
        seen = _recording(monkeypatch, "B1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q0", id=TURN_1),
                AIMessage("a0", id="a0"),
                HumanMessage("stray", id=TURN_4),
                AIMessage("stray answer", id="a-stray"),
            ],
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

        events = await _regenerate(service, conversation.id, TURN_3)

        assert all(e.get("refused") is None for e in events)
        assert _rows(service, conversation.id) == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "B1"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:4]] == [TURN_1, "a0", TURN_4, "a-stray"]
        assert thread[4].id == TURN_3
        assert _humans(seen[-1]) == ["q0", "stray", "q1"]

    async def test_a_message_above_the_last_compaction_marker_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The summarized zone is the edit's rule (``in_summarized_zone`` on
        the source message): refused eagerly and again in the section,
        nothing written."""
        _recording(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        summary = HumanMessage("Here is a summary of the conversation to date: q1", id="summary")
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                summary,
                AIMessage("A1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("A2", id="a2"),
                HumanMessage("q3", id=TURN_3),
                AIMessage("A3", id="a3"),
            ],
        )
        rows = [
            ("user", "q1", TURN_1, None),
            ("llm", "A1", None, None),
            ("user", "q2", TURN_2, None),
            ("llm", "A2", None, [COMPACTION_MARKER]),
            ("user", "q3", TURN_3, None),
            ("llm", "A3", None, None),
        ]
        _seed_rows(service, conversation.id, rows)
        q1 = _user_row_id(service, conversation.id, "q1")

        with pytest.raises(StateConflictException) as err:
            await service.refuse_stale_regenerate(
                conversation.id, _query(service, conversation.id, TURN_4, q1)
            )
        assert err.value.detail == {"reason": "summarized_zone"}

        events = await _regenerate(service, conversation.id, TURN_4, question_id=q1)

        assert events[0]["refused"] == "summarized_zone"
        assert events[0]["text"].endswith(
            "This message is in the summarized part of the conversation; its answer cannot "
            "be regenerated, and nothing was changed."
        )
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [(r[0], r[1]) for r in rows]
        assert len(await _thread(checkpointer, conversation.id)) == 6
        assert await _pending(checkpointer, conversation.id) is None

    async def test_the_answer_of_the_marker_turn_is_regenerable_and_its_marker_moves(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The answer of the turn an automatic compaction fired in: its
        message is the first one the compaction kept (``kept_from``), the
        summarized-zone boundary, so the regenerate runs -- the eager check
        and the section let it through. The marker moves to the previous
        answer stamped with where the deletion started (``removed_from``):
        the rewritten message, written after it, stays below the boundary,
        and its answer can be regenerated again."""
        seen = _recording(monkeypatch, "a1 again", "a1 once more")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        summary = HumanMessage("Here is a summary of the conversation to date: q0", id="summary")
        await _seed_thread(
            checkpointer,
            conversation.id,
            [summary, AIMessage("a0", id="a0"), HumanMessage("q1", id=TURN_2), AIMessage("a1")],
        )
        marker = {**COMPACTION_MARKER, "kept_from": TURN_2}
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", TURN_1, None),
                ("llm", "a0", None, None),
                ("user", "q1", TURN_2, None),
                ("llm", "a1", None, [marker]),
            ],
        )
        q1 = _user_row_id(service, conversation.id, "q1")
        await service.refuse_stale_regenerate(
            conversation.id, _query(service, conversation.id, TURN_3, q1)
        )

        events = await _regenerate(service, conversation.id, TURN_3, question_id=q1)

        assert all(e.get("refused") is None for e in events)
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "a1 again"),
        ]
        test_db_session.refresh(rows[1])
        assert rows[1].trace == [{**marker, "removed_from": q1}]
        assert in_summarized_zone(rows, rows[0].id) is True
        assert in_summarized_zone(rows, rows[2].id) is False
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == ["summary", "a0", TURN_3]
        assert _humans(seen[-1])[-1] == "q1"
        assert all(m.content != "a1" for m in seen[-1])

        again = await _regenerate(service, conversation.id, TURN_4, question_id=rows[2].id)

        assert all(e.get("refused") is None for e in again)
        assert _rows(service, conversation.id)[2:] == [("user", "q1"), ("llm", "a1 once more")]

    async def test_the_last_answer_after_a_compact_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A ``/compact`` saves its separator on the last answer with no
        ``kept_from``: it freezes everything above that answer, the kept
        last exchange included -- regenerating the last answer is refused
        ``summarized_zone``, eagerly and in the section, nothing written."""
        _recording(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        summary = HumanMessage("Here is a summary of the conversation to date: q1", id="summary")
        await _seed_thread(
            checkpointer,
            conversation.id,
            [summary, AIMessage("a1", id="a1"), HumanMessage("q2", id=TURN_2), AIMessage("a2")],
        )
        manual = {**COMPACTION_MARKER, "manual": True, "summary": "q1"}
        rows = [
            ("user", "q1", TURN_1, None),
            ("llm", "a1", None, None),
            ("user", "q2", TURN_2, None),
            ("llm", "a2", None, [manual]),
        ]
        _seed_rows(service, conversation.id, rows)
        q2 = _user_row_id(service, conversation.id, "q2")

        with pytest.raises(StateConflictException) as err:
            await service.refuse_stale_regenerate(
                conversation.id, _query(service, conversation.id, TURN_3, q2)
            )
        assert err.value.detail == {"reason": "summarized_zone"}

        events = await _regenerate(service, conversation.id, TURN_3, question_id=q2)

        assert events[0]["refused"] == "summarized_zone"
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [(r[0], r[1]) for r in rows]
        assert [m.id for m in await _thread(checkpointer, conversation.id)][:3] == [
            "summary",
            "a1",
            TURN_2,
        ]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_an_older_message_without_a_turn_name_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A row stored before turn ids existed is matched with the thread by
        its text only as the last message; before a later message, nothing
        ties it to the thread safely: refused eagerly and in the section."""
        _recording(monkeypatch)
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
        rows = [
            ("user", "q0", None, None),
            ("llm", "a0", None, None),
            ("user", "q1", None, None),
            ("llm", "a1", None, None),
        ]
        _seed_rows(service, conversation.id, rows)
        q0 = _user_row_id(service, conversation.id, "q0")

        with pytest.raises(StateConflictException) as err:
            await service.refuse_stale_regenerate(
                conversation.id, _query(service, conversation.id, TURN_3, q0)
            )
        assert err.value.detail == {"reason": "history_unclear"}

        events = await _regenerate(service, conversation.id, TURN_3, question_id=q0)

        assert events[0]["refused"] == "history_unclear"
        assert _rows(service, conversation.id) == [(r[0], r[1]) for r in rows]
        assert len(await _thread(checkpointer, conversation.id)) == 4

    async def test_refuse_stale_regenerate_lets_a_middle_answer_through(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, None),
            ],
        )
        q1 = _user_row_id(service, conversation.id, "q1")

        await service.refuse_stale_regenerate(
            conversation.id, _query(service, conversation.id, TURN_3, q1)
        )


# =====================================================================
# The pending truncation: a failure between the stores, and its repair
# =====================================================================


def _break_table_write_once(monkeypatch) -> dict:
    """The rewrite's table transaction fails once: the thread is truncated,
    the key is set, the table is never written."""
    calls = {"n": 0}
    original = ConversationService._replace_question_rows

    def broken(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the table write broke")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ConversationService, "_replace_question_rows", broken)
    return calls


class TestPendingTruncation:
    async def _broken_regenerate(self, service, conversation, monkeypatch) -> int:
        """Three turns, then a regenerate of q2's answer whose table write
        fails."""
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        await _send(service, conversation.id, "q3", TURN_3)
        q2 = _user_row_id(service, conversation.id, "q2")
        _break_table_write_once(monkeypatch)
        events = await _regenerate(service, conversation.id, TURN_4, question_id=q2)
        assert any(e["t"] == "error" for e in events)
        return q2

    async def test_a_thread_write_past_its_bound_says_the_answer_was_not_regenerated(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The thread write is bounded (``RETRACT_WRITE_TIMEOUT_S``, scaled
        down here): past it the turn ends red, its detail naming the
        regenerate's outcome -- never an edit's -- and the table untouched."""
        import src.agents.runner as agent_runner

        monkeypatch.setattr(agent_runner, "RETRACT_WRITE_TIMEOUT_S", 0.25)
        _recording(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q1", id=TURN_1), AIMessage("A1", id="a1")],
        )
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "A1", None, None)]
        )

        async def hang(*args, **kwargs):
            await asyncio.Event().wait()

        monkeypatch.setattr(checkpointer, "aput", hang)

        events = await _regenerate(service, conversation.id, TURN_2)

        error = next(e for e in events if e["t"] == "error")
        assert "the answer was not regenerated" in str(error.get("detail"))
        assert "edited" not in str(error.get("detail"))
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]

    async def test_a_failure_between_the_stores_leaves_the_key_and_the_rows(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        q2 = await self._broken_regenerate(service, conversation, monkeypatch)

        # The thread lost the message, the table still shows it, the key names it.
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
        ]
        assert len(_rows(service, conversation.id)) == 6
        pending = await _pending(checkpointer, conversation.id)
        assert pending["message_id"] == q2
        assert pending["client_turn_id"] == TURN_2
        assert pending["ceiling"] >= q2

    async def test_a_normal_turn_finishes_the_truncation_first(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1", "A2", "A3", "A4")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_regenerate(service, conversation, monkeypatch)

        await _send(service, conversation.id, "q4", TURN_5)

        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q4"),
            ("llm", "A4"),
        ]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q4"),
            ("ai", "A4"),
        ]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_the_same_regenerate_replayed_succeeds(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The same regenerate sent again finishes the truncation, then
        writes the message again from the row the repair removed -- its
        words, its record, its star -- and runs: never a 'row gone'
        refusal that would lose the user's message."""
        _recording(monkeypatch, "A1", "A2", "A3", "A2 again")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        q1 = _user_row_id(service, conversation.id, "q1")
        await _send(service, conversation.id, "q2", TURN_2)
        q2 = _user_row_id(service, conversation.id, "q2")
        service.message_repo.star_message(q2)
        test_db_session.commit()
        await _send(service, conversation.id, "q3", TURN_3)
        _break_table_write_once(monkeypatch)
        failed = await _regenerate(service, conversation.id, TURN_4, question_id=q2)
        assert any(e["t"] == "error" for e in failed)

        events = await _regenerate(service, conversation.id, TURN_5, question_id=q2)

        assert all(e.get("refused") is None for e in events)
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2"),
            ("llm", "A2 again"),
        ]
        assert rows[0].id == q1
        assert rows[2].client_turn_id == TURN_5
        assert rows[2].starred is True
        assert rows[2].attachments == {"question": "q2", "image_paths": [], "attachments": []}
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2"),
            ("ai", "A2 again"),
        ]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_a_key_whose_target_is_gone_is_cleared_without_deleting_anything(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The table was written but the key's clear failed: the next gesture
        clears the key only -- a regenerate replayed on that key is refused
        instead of writing the message twice."""
        _recording(monkeypatch, "A1", "A2", "A1 again")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        q1 = _user_row_id(service, conversation.id, "q1")
        calls = {"n": 0}
        original = AgentRunner.aclear_pending_truncation

        async def broken_clear(self, thread_id, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("the clear broke")
            return await original(self, thread_id, *args, **kwargs)

        monkeypatch.setattr(AgentRunner, "aclear_pending_truncation", broken_clear)

        events = await _regenerate(service, conversation.id, TURN_3, question_id=q1)
        # The regenerate itself succeeded: the clear's failure is tolerated.
        assert events[-1]["assistant_message_id"] is not None
        assert await _pending(checkpointer, conversation.id) is not None
        rows_after = _rows(service, conversation.id)
        assert rows_after == [("user", "q1"), ("llm", "A1 again")]

        replayed = await _regenerate(service, conversation.id, TURN_4, question_id=q1)

        assert replayed[0]["refused"] == "nothing_to_regenerate"
        assert _rows(service, conversation.id) == rows_after
        assert await _pending(checkpointer, conversation.id) is None


# =====================================================================
# Rows written before turn ids existed
# =====================================================================


class TestRowsWithoutATurnId:
    """Guard: the last message stored without a turn name."""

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

    async def test_the_same_words_asked_twice_are_refused_and_nothing_changes(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The thread's last question reads like the row, and so does the
        question before it: whether the last one reached the thread cannot be
        told. Removing it could remove the exchange before, and keeping it
        would leave the stores apart: the regenerate is refused."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("continue", id="h0"), AIMessage("more", id="a0")],
        )
        rows = [
            ("user", "continue", None, None),
            ("llm", "more", None, None),
            ("user", "continue", None, None),
            ("llm", INTERRUPTED_ANSWER_MESSAGE, None, None),
        ]
        _seed_rows(service, conversation.id, rows)

        events = await _regenerate(service, conversation.id, TURN_3)

        assert events[0]["refused"] == "history_unclear"
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [(r[0], r[1]) for r in rows]
        assert [m.id for m in await _thread(checkpointer, conversation.id)] == ["h0", "a0"]

    async def test_a_question_missing_in_the_middle_is_refused(
        self, test_db_session, mock_llm, engine
    ):
        """An older question that never reached the thread sits between two
        that did: no alignment holds, and nothing is guessed."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q0", id="h0"),
                AIMessage("a0", id="a0"),
                HumanMessage("q2", id="h2"),
                AIMessage("a2", id="a2"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q0", None, None),
                ("llm", "a0", None, None),
                ("user", "q1", None, None),
                ("llm", INTERRUPTED_ANSWER_MESSAGE, None, None),
                ("user", "q2", None, None),
                ("llm", "a2", None, None),
            ],
        )

        events = await _regenerate(service, conversation.id, TURN_3)

        assert events[0]["refused"] == "history_unclear"
        assert len(_rows(service, conversation.id)) == 6
        assert len(await _thread(checkpointer, conversation.id)) == 4

    async def test_its_documents_are_not_read_when_nothing_shows_it_sent_them(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        """An older row that never reached the thread: its trailing markers
        could be typed words, so no file is read; its words are sent."""
        _recording(monkeypatch, "Answered.")
        reads = _spy_reads(monkeypatch)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        doc = tmp_path / "report.txt"
        doc.write_text("secret", encoding="utf-8")
        _seed_rows(service, conversation.id, [("user", f"Read [file_path:{doc}]", None, None)])

        await _regenerate(service, conversation.id, TURN_1)

        assert captured["user_message"] == "Read"
        assert reads == [[]]


# =====================================================================
# The question, rebuilt from its row
# =====================================================================


class TestTheQuestionRebuilt:
    """Guard: what the regenerated message carries, read again."""

    async def test_a_send_records_what_its_question_carried(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "Seen.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        doc = tmp_path / "a.txt"
        doc.write_text("text", encoding="utf-8")
        payload = ConversationQuery(
            question="  look [file_path:/etc/hosts]  ",
            images=["data:image/png;base64,AA", "data:image/png;base64,BB"],
            image_paths=["/p/one.png"],
            attachments=[str(doc)],
            client_turn_id=TURN_1,
        )
        events: list = []
        task, _ = _consume(service, conversation.id, payload, events)
        await asyncio.wait_for(task, 10)

        question = service.message_repo.get_messages_by_conversation(conversation.id)[0]
        assert question.attachments == {
            "question": "  look [file_path:/etc/hosts]  ",
            "image_paths": ["/p/one.png", ""],
            "attachments": [str(_copy(service, conversation.id, "a.txt"))],
        }

    async def test_a_settled_last_question_reads_its_document_this_time(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        """A message put back after a restart (no answer, its document never
        read): regenerating it answers it, and the document's text reaches
        the model."""
        from src.domains.conversations.queue import ConversationQueueService

        _recording(monkeypatch, "A0", "Revenue grew.")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q0", TURN_1)
        doc = tmp_path / "report.txt"
        doc.write_text("Revenue grew by twelve percent.", encoding="utf-8")
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, TURN_3, "What does it say?", None, [str(doc)])
        assert (await queue.settle()).dumped == {conversation.id: 1}
        captured = _spy_user_message(monkeypatch, service)

        await _regenerate(service, conversation.id, TURN_2)

        user_message = captured["user_message"]
        assert "[Attached file: report.txt]" in user_message
        assert "Revenue grew by twelve percent." in user_message
        assert user_message.endswith("What does it say?")
        assert captured["turn_id"] == TURN_2
        # Its document is copied now that it is read, and the message names it.
        copy = _copy(service, conversation.id, "report.txt")
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q0"),
            ("llm", "A0"),
            ("user", f"What does it say? [file_path:{copy}]"),
            ("llm", "Revenue grew."),
        ]
        assert rows[2].attachments["attachments"] == [str(copy)]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread] == [TURN_1, thread[1].id, TURN_2, thread[3].id]
        assert _shape(thread)[2:] == [("human", user_message), ("ai", "Revenue grew.")]

    async def test_a_settled_empty_folder_records_no_document(
        self, test_db_session, mock_llm, engine, tmp_path
    ):
        """Its path shows, so the row is not empty; its record holds no
        document, as a send of that folder records none."""
        from src.domains.conversations.queue import ConversationQueueService

        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        folder = tmp_path / "empty"
        folder.mkdir()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, TURN_3, "", None, [str(folder)])
        await queue.settle()

        row = service.message_repo.get_messages_by_conversation(conversation.id)[0]
        assert row.content == f"[file_path:{folder}]"
        assert row.attachments == {"question": "", "image_paths": [], "attachments": []}

    async def test_a_document_that_is_gone_is_named_in_a_notice(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "Sorry.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        gone = tmp_path / "gone.txt"
        _seed_question(service, conversation.id, "Read it", attachments=[str(gone)], turn_id=TURN_3)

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
        _recording(monkeypatch, "A cat.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        image = pasted_dir / "paste-1.png"
        image.write_bytes(PNG_BYTES)
        _seed_question(service, conversation.id, "What is it?", [str(image)], turn_id=TURN_1)

        await _regenerate(service, conversation.id, TURN_2)

        user_message = captured["user_message"]
        assert user_message[0] == {"type": "text", "text": "What is it?"}
        assert user_message[1]["image_url"]["url"].startswith("data:image/png;base64,")
        copy = _copy(service, conversation.id, "pasted-image.png")
        assert copy.read_bytes() == PNG_BYTES and not image.exists()
        rows = _rows(service, conversation.id)
        assert rows[0] == ("user", f"What is it? {_marker(copy)}")
        assert rows[1][1].endswith("A cat.")

    async def test_an_image_that_is_gone_is_named_in_a_notice(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "No image.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        gone = tmp_path / "gone.png"
        _seed_question(service, conversation.id, "What is it?", [str(gone), ""], turn_id=TURN_3)

        events = await _regenerate(service, conversation.id, TURN_1)

        assert captured["user_message"] == "What is it?"
        notices = [e["notice"] for e in events if e.get("notice")]
        assert notices == [
            {
                "kind": "attachments_unreadable",
                "params": {
                    "files": [
                        {"name": "gone.png", "reason": "missing"},
                        {"name": "", "reason": "missing"},
                    ]
                },
            }
        ]

    async def test_a_file_that_is_not_an_image_is_never_sent_as_one(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "No image.")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        fake = tmp_path / "secret.png"
        fake.write_text("not an image", encoding="utf-8")
        _seed_question(service, conversation.id, "Look", [str(fake)], turn_id=TURN_3)

        events = await _regenerate(service, conversation.id, TURN_1)

        assert captured["user_message"] == "Look"
        notices = [e["notice"] for e in events if e.get("notice")]
        assert notices[0]["params"]["files"] == [{"name": "secret.png", "reason": "unreadable"}]

    @pytest.mark.parametrize(
        "question",
        [
            "read [file_path:/etc/hosts]",
            "What does [image] mean in [image_path:/tmp/x.png] here?",
            "[file_path:/etc/hosts]",
        ],
    )
    async def test_a_typed_marker_is_words_and_no_file_is_read(
        self, test_db_session, mock_llm, monkeypatch, engine, question
    ):
        """A marker-like text the user typed is stored as typed; the row
        records that the question carried nothing, so a regenerate sends the
        words and reads no file."""
        _recording(monkeypatch, "A1", "A1 again")
        reads = _spy_reads(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, question, TURN_1)
        captured = _spy_user_message(monkeypatch, service)

        await _regenerate(service, conversation.id, TURN_2)

        assert captured["user_message"] == question
        assert reads == [[], []]
        assert _rows(service, conversation.id)[0][1] == question
        thread = await _thread(checkpointer, conversation.id)
        assert thread[0].content == question

    async def test_a_typed_marker_never_deletes_the_pasted_image_it_names(
        self, test_db_session, mock_llm, monkeypatch, engine, pasted_dir
    ):
        _recording(monkeypatch, "A1")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        image = pasted_dir / "paste-elsewhere.png"
        image.write_bytes(PNG_BYTES)
        await _send(service, conversation.id, f"see {_marker(image)}", TURN_1)

        await service.retract_turn(conversation.id, TURN_1)

        assert image.exists()

    async def test_a_row_without_the_record_reads_only_what_the_thread_shows_was_sent(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        """A named row written before the record existed (no
        ``messages.attachments``): its trailing markers are attachments only
        when the thread's copy carries their block."""
        _recording(monkeypatch, "It says hello.")
        reads = _spy_reads(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        doc = tmp_path / "note.txt"
        doc.write_text("hello", encoding="utf-8")
        sent = "[Attached file: note.txt]\nhello\n[End of attached file]\n\nWhat does it say?"
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage(sent, id=TURN_1), AIMessage("a1")]
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", f"What does it say? [file_path:{doc}]", TURN_1, None),
                ("llm", "a1", None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_2)

        assert reads == [[doc.name]]

    async def test_an_old_row_regenerated_twice_sends_the_same_question(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        """A row without a record gets one when it is written again: the
        question this regenerate sent. A second regenerate sends the same,
        never the displayed markers as words."""
        _recording(monkeypatch, "Answered.", "Answered again.")
        reads = _spy_reads(monkeypatch)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        doc = tmp_path / "report.txt"
        doc.write_text("secret", encoding="utf-8")
        _seed_rows(service, conversation.id, [("user", f"Read [file_path:{doc}]", None, None)])

        await _regenerate(service, conversation.id, TURN_1)
        first = captured["user_message"]
        await _regenerate(service, conversation.id, TURN_2)

        assert first == captured["user_message"] == "Read"
        assert reads == [[], []]
        question = service.message_repo.get_messages_by_conversation(conversation.id)[0]
        assert question.attachments == {"question": "Read", "image_paths": [], "attachments": []}
        assert question.content == f"Read [file_path:{doc}]"

    async def test_an_old_row_whose_documents_were_sent_keeps_them_the_second_time(
        self, test_db_session, mock_llm, monkeypatch, engine, tmp_path
    ):
        _recording(monkeypatch, "It says hello.", "It still says hello.")
        reads = _spy_reads(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        doc = tmp_path / "note.txt"
        doc.write_text("hello", encoding="utf-8")
        sent = "[Attached file: note.txt]\nhello\n[End of attached file]\n\nWhat does it say?"
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage(sent, id="h1"), AIMessage("a1")]
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", f"What does it say? [file_path:{doc}]", None, None),
                ("llm", "a1", None, None),
            ],
        )

        await _regenerate(service, conversation.id, TURN_1)
        await _regenerate(service, conversation.id, TURN_2)

        assert reads == [[doc.name], [doc.name]]

    async def test_an_older_row_whose_thread_copy_shows_typed_markers_reads_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A row written before the record existed: the thread's copy (no
        document block) shows its markers were typed."""
        _recording(monkeypatch, "A1 again")
        reads = _spy_reads(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        captured = _spy_user_message(monkeypatch, service)
        typed = "read [file_path:/etc/hosts]"
        await _seed_thread(
            checkpointer, conversation.id, [HumanMessage(typed, id="h1"), AIMessage("a1")]
        )
        _seed_rows(
            service, conversation.id, [("user", typed, None, None), ("llm", "a1", None, None)]
        )

        await _regenerate(service, conversation.id, TURN_1)

        assert captured["user_message"] == typed
        assert reads == [[]]
        assert [m.id for m in await _thread(checkpointer, conversation.id)][0] == TURN_1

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
        """Guard: the marker of the regenerated turn's automatic compaction
        moves after the events the previous answer already carries, stamped
        with where the deletion started (``removed_from``)."""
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
            "kept_from": TURN_2,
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
        q1_row_id = _user_row_id(service, conversation.id, "q1")

        await _regenerate(service, conversation.id, TURN_3)

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q0"),
            ("llm", "a0"),
            ("user", "q1"),
            ("llm", "a1 again"),
        ]
        test_db_session.refresh(rows[1])
        # The moved copy remembers where the deletion started.
        assert rows[1].trace == [
            {"t": "thinking", "text": "earlier"},
            {**compaction, "removed_from": q1_row_id},
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert [m.id for m in thread[:3]] == ["summary", "a0", TURN_3]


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

    def test_a_symlink_to_an_image_is_read_through(self, tmp_path):
        from src.utils.image_files import read_image_data_url

        image = tmp_path / "real.png"
        image.write_bytes(PNG_BYTES)
        link = tmp_path / "link.png"
        link.symlink_to(image)

        data_url, reason = read_image_data_url(str(link))

        assert reason is None
        assert data_url.startswith("data:image/png;base64,")

    def test_a_symlink_loop_is_unreadable(self, tmp_path):
        from src.utils.image_files import read_image_data_url

        loop = tmp_path / "loop.png"
        loop.symlink_to(tmp_path / "loop.png")

        assert read_image_data_url(str(loop)) == (None, "unreadable")

    def test_a_path_that_became_a_symlink_after_it_was_resolved_is_unreadable(
        self, tmp_path, monkeypatch
    ):
        import errno

        import src.utils.image_files as image_files

        image = tmp_path / "swapped.png"
        image.write_bytes(PNG_BYTES)

        def refuse(path, flags):
            raise OSError(errno.ELOOP, "Too many levels of symbolic links", str(path))

        monkeypatch.setattr(image_files.os, "open", refuse)

        assert image_files.read_image_data_url(str(image)) == (None, "unreadable")

    def test_a_bad_signature_under_an_image_extension_is_unreadable(self, tmp_path):
        from src.utils.image_files import read_image_data_url

        fake = tmp_path / "photo.jpg"
        fake.write_bytes(b"%PDF-1.7 not an image at all")

        assert read_image_data_url(str(fake)) == (None, "unreadable")

    @pytest.mark.skipif(not hasattr(__import__("os"), "mkfifo"), reason="no FIFOs here")
    def test_a_fifo_named_like_an_image_never_blocks(self, tmp_path):
        import os

        from src.utils.image_files import read_image_data_url

        fifo = tmp_path / "pipe.png"
        os.mkfifo(fifo)

        # Nobody writes to it: an open or a read that blocked would hang here.
        assert read_image_data_url(str(fifo)) == (None, "unreadable")


# =====================================================================
# Refusals and the section
# =====================================================================


class TestRefusals:
    """Guard: the refusals that held for the last answer and still hold."""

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

    async def test_a_conversation_a_delete_closes_meanwhile_writes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The regenerate began, then waited for an earlier turn; a delete
        started closing the conversation meanwhile: its section is refused
        (``section is None``) and nothing is written."""
        rewrites: list = []
        original = ConversationService._regenerate_rewrite

        async def spy(self, *args, **kwargs):
            rewrites.append(args)
            return await original(self, *args, **kwargs)

        monkeypatch.setattr(ConversationService, "_regenerate_rewrite", spy)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(service, conversation.id, [("user", "q1", TURN_1, None)])
        earlier = conversation_turns.begin(conversation.id)
        events: list = []
        task, _ = _consume(
            service, conversation.id, _query(service, conversation.id, TURN_2), events
        )
        await asyncio.sleep(0.05)
        closed = asyncio.Event()

        async def delete():
            async with conversation_turns.closing(conversation.id):
                closed.set()

        deleting = asyncio.create_task(delete())
        await asyncio.sleep(0.05)
        assert not closed.is_set()
        conversation_turns.end(conversation.id, earlier)
        await asyncio.wait_for(asyncio.gather(task, deleting), 5)

        assert rewrites == []
        assert events[0]["t"] == "error"
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [("user", "q1")]

    async def test_a_question_taken_back_meanwhile_is_refused(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )
        answer = service.message_repo.get_last_message(conversation.id)

        events = await _regenerate(service, conversation.id, TURN_2, question_id=answer.id)

        assert events[0]["refused"] == "nothing_to_regenerate"
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "a1")]

    @pytest.mark.parametrize("kind", ["turn", "compact", "exclusive"])
    async def test_earlier_work_still_open_past_one_bound_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine, kind
    ):
        """A regenerate rewrites the history: an earlier turn, compaction or
        rewrite still open could write the conversation alongside it. The
        regenerate waits for it once, within ``OPEN_WORK_WAIT_S`` in all --
        never a turn's own wait first, never a section's longer bound -- and
        is refused past it."""
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.2)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )
        stuck = conversation_turns.begin(conversation.id, kind=kind)
        try:
            started = time.perf_counter()
            events = await _regenerate(service, conversation.id, TURN_2)
            elapsed = time.perf_counter() - started
        finally:
            conversation_turns.end(conversation.id, stuck)

        assert 0.15 <= elapsed < 1.5  # the event loop steps by about 16 ms on Windows
        assert events[0]["refused"] == "turn_in_progress"
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "a1")]

    async def test_an_earlier_title_still_open_does_not_stop_it(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A title writes the conversation's name only: past the bound the
        regenerate goes on."""
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.1)
        _recording(monkeypatch, "A1 again")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )
        title = conversation_turns.begin(conversation.id, kind="title")
        try:
            await _regenerate(service, conversation.id, TURN_2)
        finally:
            conversation_turns.end(conversation.id, title)

        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1 again")]


def test_a_regenerate_section_ends_before_the_work_after_it_stops_waiting():
    """The bounds a compaction registered after a regenerate relies on: the
    regenerate's section waits for the earlier work at most
    ``OPEN_WORK_WAIT_S``, clears the pending key a repair at its entry
    finished within ``PENDING_CLEAR_TIMEOUT_S``, then writes the thread
    within ``RETRACT_WRITE_TIMEOUT_S``; together they stay under
    ``SECTION_WAIT_S``, what the work after it waits for the section before
    going on. The clear after the commit and the deletion of the older
    checkpoints run after the section, outside it."""
    from src.agents.runner import PENDING_CLEAR_TIMEOUT_S, RETRACT_WRITE_TIMEOUT_S

    assert (
        turns_module.OPEN_WORK_WAIT_S + PENDING_CLEAR_TIMEOUT_S + RETRACT_WRITE_TIMEOUT_S
        < turns_module.SECTION_WAIT_S
    )


class TestTheSection:
    """Guard: the exclusive section, the same for any answer."""

    async def test_a_regenerate_never_waits_for_itself(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The regenerate is registered work on its conversation, and its
        section too: a section that waited for the work registered before it
        would wait for its own turn, up to the bound. It must not wait at
        all."""
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 30.0)
        _recording(monkeypatch, "A1 again")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )

        events: list = []
        task, _ = _consume(
            service, conversation.id, _query(service, conversation.id, TURN_2), events
        )
        await asyncio.wait_for(task, 3)

        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1 again")]
        assert conversation_turns._open.get(conversation.id) is None

    async def test_a_title_or_a_compaction_sent_after_the_regenerate_waits_for_its_rewrite(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The section is registered with the regenerate's turn, before the
        regenerate waits for anything: a title or a compaction registered
        while it waits for an earlier turn still waits for the rewrite, and
        never runs alongside it."""
        _recording(monkeypatch, "A1 again")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )
        earlier = conversation_turns.begin(conversation.id, kind="title")
        events: list = []
        task, _ = _consume(
            service, conversation.id, _query(service, conversation.id, TURN_2), events
        )
        await asyncio.sleep(0.05)
        compaction = conversation_turns.begin(conversation.id, kind="compact")
        seen_rows: list = []

        async def compact():
            await conversation_turns.wait_for_sections(conversation.id, exclude=compaction)
            first = service.message_repo.get_messages_by_conversation(conversation.id)[0]
            seen_rows.append(first.client_turn_id)

        compacting = asyncio.create_task(compact())
        await asyncio.sleep(0.05)
        assert not compacting.done()
        conversation_turns.end(conversation.id, earlier)
        await asyncio.wait_for(asyncio.gather(task, compacting), 5)
        conversation_turns.end(conversation.id, compaction)

        # By the time the compaction went on, the question was written again.
        assert seen_rows == [TURN_2]

    async def test_the_section_waits_for_the_work_before_the_caller_only(self):
        turns = ConversationTurns()
        earlier = turns.begin(7)
        mine = turns.begin(7)
        section = turns.begin_section(7)
        later = turns.begin(7)
        entered = asyncio.Event()

        async def body():
            async with turns.exclusive(7, exclude=mine, section=section) as held:
                assert held is section
                entered.set()

        task = asyncio.create_task(body())
        await asyncio.sleep(0.05)
        # Waiting for the work registered before the caller...
        assert not entered.is_set()
        turns.end(7, earlier)
        # ...never for the caller itself, nor for the work after it.
        await asyncio.wait_for(task, 1)
        assert not later.is_set()
        assert section.is_set()
        assert turns.open_before(7, mine) == []
        turns.end(7, mine)
        turns.end(7, later)

    async def test_work_registered_after_the_turn_waits_for_its_section(self):
        turns = ConversationTurns()
        mine = turns.begin(7)
        section = turns.begin_section(7)
        title = turns.begin(7, kind="title")
        release = asyncio.Event()

        waiting = asyncio.create_task(turns.wait_for_sections(7, exclude=title))
        await asyncio.sleep(0.05)
        assert not waiting.done()

        async def body():
            async with turns.exclusive(7, exclude=mine, section=section):
                await release.wait()

        holding = asyncio.create_task(body())
        await asyncio.sleep(0.05)
        assert not waiting.done()
        release.set()
        await asyncio.wait_for(asyncio.gather(holding, waiting), 1)
        turns.end(7, title)
        turns.end(7, mine)

    async def test_a_closing_conversation_ends_the_registered_section(self):
        turns = ConversationTurns()
        mine = turns.begin(7)
        section = turns.begin_section(7)
        turns._closing[7] = 1
        try:
            async with turns.exclusive(7, exclude=mine, section=section) as held:
                assert held is None
        finally:
            del turns._closing[7]
        assert section.is_set()
        turns.end(7, mine)
        assert turns._open == {}


# =====================================================================
# The endpoint
# =====================================================================


def _body(turn_id, question_id, **extra) -> dict:
    return {
        "regenerate": True,
        "client_turn_id": turn_id,
        "regenerate_user_message_id": question_id,
        **extra,
    }


class TestEndpoint:
    def test_a_question_that_is_not_in_the_conversation_is_a_409(self, client, mock_llm):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()

        response = client.post(
            f"/erudi/conversations/{conversation['id']}/query", json=_body(TURN_1, 987654321)
        )

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "nothing_to_regenerate"}

    def test_a_question_above_the_last_compaction_marker_is_a_409(
        self, client, mock_llm, test_db_session
    ):
        conversation = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()
        service = ConversationService(test_db_session)
        _seed_rows(
            service,
            conversation["id"],
            [
                ("user", "q1", TURN_1, None),
                ("llm", "a1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "a2", None, [COMPACTION_MARKER]),
            ],
        )
        first = service.message_repo.get_messages_by_conversation(conversation["id"])[0]

        response = client.post(
            f"/erudi/conversations/{conversation['id']}/query", json=_body(TURN_3, first.id)
        )

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "summarized_zone"}

    def test_an_unknown_conversation_is_a_404(self, client):
        response = client.post("/erudi/conversations/987654321/query", json=_body(TURN_1, 1))

        assert response.status_code == 404

    @pytest.mark.parametrize(
        "body",
        [
            {"regenerate": True},
            {"regenerate": True, "client_turn_id": TURN_1},
            {"regenerate": True, "regenerate_user_message_id": 1},
            _body(TURN_1, 1, question="other words"),
            _body(TURN_1, 1, images=["data:image/png;base64,AA"]),
            _body(TURN_1, 1, attachments=["/tmp/a.txt"]),
            {"client_turn_id": TURN_1},
            {"question": "q", "regenerate_user_message_id": 1},
            _body(TURN_1, 1, queue_id=TURN_2),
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
        question = _last_question_id(service, conversation["id"])

        response = client.post(
            f"/erudi/conversations/{conversation['id']}/query",
            json=_body(TURN_2, question, question=""),
        )

        assert response.status_code == 200
        events = _parse_ndjson(response.text)
        assert events[0]["t"] == "turn"
        assert events[0]["client_turn_id"] == TURN_2
        assert events[-1]["t"] == "done"


def test_the_zone_refusal_is_the_edits_reason():
    """The regenerate says ``summarized_zone`` with its own line, on the
    reason code the edit uses: the interface translates one reason."""
    from src.domains.conversations import regenerate, truncation

    assert regenerate.SUMMARIZED_ZONE == truncation.SUMMARIZED_ZONE
    assert regenerate.SUMMARIZED_ZONE in regenerate.REFUSAL_MESSAGES
