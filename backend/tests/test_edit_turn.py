"""Edit a message: ``POST /conversations/{id}/query`` with ``edit_of_message_id``.

The request names the user row being edited and a NEW turn
(``client_turn_id``), and carries the edited content like a normal send. The
server removes the named row and every row after it from the table, the
matching question and everything after it from the thread -- later questions
included -- writes the edited message in their place as the new turn, and the
conversation goes on from it. Found by identity, never by position
(``src.domains.conversations.truncation.locate_at``):

* a row whose question is in the thread anchors the truncation on its own id;
* a row whose question never reached the thread (a Stop while the model
  loaded) anchors it on the first later question that did, or touches the
  thread not at all when none did;
* a row above the summarized-zone boundary is refused ``summarized_zone``,
  decided on the row's position in the table, never on its absence from the
  thread (a stopped question after the boundary stays editable). The boundary
  is the row the last compaction marker's ``kept_from`` names -- the first
  user message the compaction kept, which stays editable -- or,
  when the marker carries none (1.4.x) or the named row is gone (the marker
  was moved), the marker row itself, conservatively;
* a row without a turn name (pre-1.4.0) is refused ``history_unclear``.

The thread is written first, with ``erudi_pending_truncation`` set in the
same checkpoint; the table follows in one transaction (delete + the edited
row); the key is then cleared. A failure between the two leaves the key, and
the next gesture or turn finishes the truncation (the same edit replayed
succeeds); ``fetch_messages`` detects it without writing.

Both stores are re-read after every operation. Run against the real
throwaway cluster; pk values are never asserted.
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
import src.domains.conversations.turns as turns_module
from src.agents.runner import (
    PENDING_TRUNCATION_KEY,
    AgentRunner,
    ThreadQuestion,
)
from src.core import config
from src.core.exceptions import StateConflictException
from src.domains.conversations.queue import ConversationQueueService
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.truncation import (
    HISTORY_UNCLEAR,
    NOTHING_TO_EDIT,
    SUMMARIZED_ZONE,
    edit_conflict,
    in_summarized_zone,
    locate_at,
    summarized_zone_boundary_row_id,
)
from src.domains.conversations.turns import ConversationTurns, conversation_turns
from src.engines.base_engine import BaseEngine
from tests.test_ephemeral_conversations import checkpointer_tables  # noqa: F401
from tests.test_regenerate_turn import _recording
from tests.test_retract_turn import _answers, _seed_rows, _seed_thread, _send, _shape
from tests.test_turn_lifecycle import (
    TURN_1,
    TURN_2,
    TURN_3,
    _consume,
    _rows,
    _thread,
    settle_checkpoint_prunes,
)

pytestmark = pytest.mark.integration

TURN_4 = "0c9e8d7f-6a5b-4c3d-8e2f-1a0b9c8d7e6f"
TURN_5 = "1d0f9e8a-7b6c-4d5e-9f3a-2b1c0d9e8f70"
QUEUE_1 = "2e1a0f9b-8c7d-4e6f-a04b-3c2d1e0f9a81"

# A compaction separator as an answer's trace stores it (the ``done`` event).
COMPACTION_MARKER = {"t": "compaction", "phase": "done", "summarized": 2, "reason": "window"}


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
    import src.domains.conversations.services as conversation_services

    folder = tmp_path / "data" / "pasted-images"
    folder.mkdir(parents=True)
    monkeypatch.setattr(conversation_services, "pasted_images_dir", lambda: folder)
    return folder


def _marker(path) -> str:
    return f"[image_path:{ConversationService._encode_marker_path(str(path))}]"


def _user_row_id(service, conversation_id, content) -> int:
    rows = service.message_repo.get_messages_by_conversation(conversation_id)
    return next(m.id for m in rows if m.sender == "user" and m.content == content)


def _edit_query(message_id, turn_id, question, **kwargs) -> ConversationQuery:
    return ConversationQuery(
        question=question, client_turn_id=turn_id, edit_of_message_id=message_id, **kwargs
    )


async def _edit(service, conversation_id, message_id, turn_id, question, **kwargs) -> list:
    events: list = []
    task, _ = _consume(
        service, conversation_id, _edit_query(message_id, turn_id, question, **kwargs), events
    )
    await asyncio.wait_for(task, 10)
    await settle_checkpoint_prunes()
    return events


async def _pending(checkpointer, conversation_id):
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": str(conversation_id)}})
    if tup is None:
        return None
    return (tup.checkpoint.get("channel_values") or {}).get(PENDING_TRUNCATION_KEY)


# =====================================================================
# locate_at and the summarized-zone rule (pure)
# =====================================================================


class TestLocateAt:
    def test_a_question_in_the_thread_anchors_on_itself(self):
        thread = [ThreadQuestion(id=TURN_1, text="q1"), ThreadQuestion(id=TURN_2, text="q2")]
        assert locate_at(thread, TURN_2, []) == TURN_2

    def test_a_question_that_never_reached_the_thread_anchors_on_the_first_later_one(self):
        thread = [ThreadQuestion(id=TURN_1, text="q1"), ThreadQuestion(id=TURN_3, text="q3")]
        assert locate_at(thread, TURN_2, [TURN_3]) == TURN_3

    def test_no_later_question_in_the_thread_means_no_anchor(self):
        thread = [ThreadQuestion(id=TURN_1, text="q1")]
        assert locate_at(thread, TURN_2, []) is None
        assert locate_at(thread, TURN_2, [TURN_3]) is None

    def test_a_target_without_a_turn_name_is_refused(self):
        with pytest.raises(StateConflictException) as err:
            locate_at([], None, [])
        assert err.value.detail == {"reason": HISTORY_UNCLEAR}

    def test_a_later_row_without_a_turn_name_is_refused_when_the_target_is_not_in_the_thread(
        self,
    ):
        thread = [ThreadQuestion(id=TURN_3, text="q3")]
        with pytest.raises(StateConflictException) as err:
            locate_at(thread, TURN_2, [None, TURN_3])
        assert err.value.detail == {"reason": HISTORY_UNCLEAR}

    def test_a_later_row_without_a_turn_name_does_not_matter_when_the_target_is_anchored(self):
        thread = [ThreadQuestion(id=TURN_2, text="q2")]
        assert locate_at(thread, TURN_2, [None]) == TURN_2


class _Row:
    def __init__(self, id, sender, trace=None, turn=None):
        self.id = id
        self.sender = sender
        self.trace = trace
        self.client_turn_id = turn


def _kept(turn_id) -> dict:
    """A compaction separator whose ``kept_from`` names the first user
    message the compaction kept."""
    return {**COMPACTION_MARKER, "kept_from": turn_id}


class TestSummarizedZone:
    def test_the_newest_marker_row_wins(self):
        rows = [
            _Row(1, "user"),
            _Row(2, "llm", [COMPACTION_MARKER]),
            _Row(3, "user"),
            _Row(4, "llm", [{"t": "thinking"}, COMPACTION_MARKER]),
        ]
        assert summarized_zone_boundary_row_id(rows) == 4

    def test_no_marker_means_no_zone(self):
        assert summarized_zone_boundary_row_id([_Row(1, "user"), _Row(2, "llm")]) is None

    def test_a_marker_parked_on_a_user_row_counts(self):
        """A take-back with no remaining answer to carry the separator parks
        it on the last remaining row, whatever its sender: the boundary
        survives (the deletion point it remembers), instead of the zone
        vanishing with the dropped marker."""
        rows = [_Row(1, "user", [{**COMPACTION_MARKER, "removed_from": 4}], turn=TURN_1)]
        assert summarized_zone_boundary_row_id(rows) == 4
        assert in_summarized_zone(rows, 1) is True

    def test_a_moved_marker_remembers_where_the_deletion_started(self):
        """A moved marker whose ``kept_from`` row left carries the id the
        deletion started at (``removed_from``): every row older than that
        point is frozen -- a question the summary absorbed can sit AFTER the
        marker's new row (it never had an answer row), and must stay frozen
        -- while rows written later (higher ids) stay free."""
        rows = [
            _Row(1, "user", turn=TURN_1),
            _Row(2, "llm", [{**_kept(TURN_3), "removed_from": 5}]),
            _Row(3, "user", turn=TURN_2),
            _Row(7, "user", turn=TURN_4),
        ]
        assert in_summarized_zone(rows, 3) is True
        assert in_summarized_zone(rows, 1) is True
        assert in_summarized_zone(rows, 7) is False

    def test_the_marker_turn_is_frozen_but_its_answer_row_is_not(self):
        """Pins the conservative reading of a 1.4.x marker (no ``kept_from``):
        the question of the turn whose answer carries the last marker is
        frozen -- whether the marker was written by the compaction (its turn
        kept) or moved there by a take-back (its turn absorbed) cannot be
        told from the table. The marker row itself is not below the marker;
        regenerating that answer follows the zone rule of its source message
        (the question above, frozen here)."""
        rows = [_Row(1, "user"), _Row(2, "llm", [COMPACTION_MARKER])]
        assert in_summarized_zone(rows, 1) is True
        assert in_summarized_zone(rows, 2) is False

    def test_the_row_kept_from_names_stays_editable_and_what_came_before_is_frozen(self):
        """The compaction kept the message of the turn it fired in
        (``kept_from`` names it): the boundary sits above that message, not
        above the marker row, so it stays editable."""
        rows = [
            _Row(1, "user", turn=TURN_1),
            _Row(2, "llm"),
            _Row(3, "user", turn=TURN_2),
            _Row(4, "llm", [_kept(TURN_2)]),
        ]
        assert in_summarized_zone(rows, 3) is False
        assert in_summarized_zone(rows, 1) is True

    def test_a_kept_row_the_summary_absorbed_at_a_later_hop_is_refused(self):
        """Had a compaction at a later hop of the turn absorbed the turn's
        own question, ``kept_from`` would name a later message (it records
        what was REALLY kept): every row before it is refused, the absorbed
        question included."""
        rows = [
            _Row(1, "user", turn=TURN_1),
            _Row(2, "llm"),
            _Row(3, "user", turn=TURN_2),
            _Row(4, "llm"),
            _Row(5, "user", turn=TURN_3),
            _Row(6, "llm", [_kept(TURN_3)]),
        ]
        assert in_summarized_zone(rows, 3) is True
        assert in_summarized_zone(rows, 5) is False

    def test_a_marker_whose_kept_row_is_gone_reads_conservatively(self):
        """A take-back or an edit of the kept row moved the marker and
        deleted the row ``kept_from`` names: everything above the marker row
        is frozen, like a 1.4.x marker."""
        rows = [
            _Row(1, "user", turn=TURN_1),
            _Row(2, "llm", [_kept(TURN_3)]),
            _Row(3, "user", turn=TURN_2),
        ]
        assert in_summarized_zone(rows, 1) is True
        assert in_summarized_zone(rows, 3) is False

    def test_the_last_marker_event_of_the_last_marker_row_decides(self):
        """A moved marker is appended after the events the answer already
        carried: the LAST compaction event is the latest compaction's, and
        its ``kept_from`` alone places the boundary."""
        rows = [
            _Row(1, "user", turn=TURN_1),
            _Row(2, "llm", [_kept(TURN_1), _kept(TURN_2)]),
            _Row(3, "user", turn=TURN_2),
            _Row(4, "llm"),
        ]
        assert in_summarized_zone(rows, 1) is True
        assert in_summarized_zone(rows, 3) is False

    def test_a_compact_separator_freezes_its_own_exchange(self):
        """A /compact saves its marker on the last answer A_m with no
        ``kept_from`` -- its separator sits UNDER A_m and freezes everything
        above it (only an automatic compaction leaves its own message
        editable): editing that last question -- and regenerating its answer
        (the regenerate asks this same rule with the question's row id) --
        is refused, although the thread keeps the exchange."""
        rows = [
            _Row(1, "user", turn=TURN_1),
            _Row(2, "llm"),
            _Row(3, "user", turn=TURN_2),
            _Row(4, "llm", [{**COMPACTION_MARKER, "manual": True}]),
        ]
        assert in_summarized_zone(rows, 3) is True
        assert in_summarized_zone(rows, 1) is True

    def test_rows_slipped_in_after_the_kept_row_stay_out_of_the_zone(self):
        """A turn may hold several user rows (a slipped-in message, PR-7):
        the boundary is the kept row's identity, so the rows after it stay
        editable whatever the marker row's position."""
        rows = [
            _Row(1, "user", turn=TURN_1),
            _Row(2, "llm"),
            _Row(3, "user", turn=TURN_2),
            _Row(4, "user", turn=TURN_3),
            _Row(5, "llm", [_kept(TURN_2)]),
        ]
        assert in_summarized_zone(rows, 3) is False
        assert in_summarized_zone(rows, 4) is False
        assert in_summarized_zone(rows, 1) is True


def _turn_uuid(i: int) -> str:
    return f"aaaaaaaa-0000-4000-8000-{i:012d}"


async def test_a_real_compaction_marks_the_boundary_and_the_kept_question_stays_editable(
    test_db_session, mock_llm, monkeypatch, engine
):
    """A turn whose automatic compaction fires for real (fake model, the
    real middleware): the saved answer's trace holds the separator with
    ``kept_from`` naming the first kept question -- that question is still
    editable, and the question before the kept part is refused."""
    summary_text = (
        "The user walked through eleven questions about tides, moons and "
        "harbours; the assistant answered each one with the schedule and "
        "the reasons behind it."
    )
    _answers(monkeypatch, summary_text, "A fresh answer.", "An edited answer.")
    checkpointer = InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    thread = []
    rows = []
    for i in range(1, 12):
        thread.append(HumanMessage(f"Question {i} about the tides?", id=_turn_uuid(i)))
        thread.append(AIMessage(f"Answer {i} about the tides.", id=f"answer-{i}"))
        rows.append(("user", f"Question {i} about the tides?", _turn_uuid(i), None))
        rows.append(("llm", f"Answer {i} about the tides.", None, None))
    await _seed_thread(checkpointer, conversation.id, thread)
    _seed_rows(service, conversation.id, rows)

    events = await _send(service, conversation.id, "One more question?", _turn_uuid(50))

    # The message-count trigger: the last ten messages are kept, so the
    # first kept question is the eighth.
    done = next(e for e in events if e.get("t") == "compaction" and e.get("phase") == "done")
    assert done["kept_from"] == _turn_uuid(8)
    answer_row = service.message_repo.get_last_message(conversation.id, sender="llm")
    stored = [e for e in (answer_row.trace or []) if e.get("t") == "compaction"]
    assert [e["kept_from"] for e in stored] == [_turn_uuid(8)]

    # The question before the kept part was absorbed: refused.
    frozen_id = _user_row_id(service, conversation.id, "Question 7 about the tides?")
    refused = await _edit(service, conversation.id, frozen_id, TURN_4, "Question 7 edited")
    assert refused[0]["refused"] == SUMMARIZED_ZONE

    # The first kept question is editable.
    kept_id = _user_row_id(service, conversation.id, "Question 8 about the tides?")
    edited = await _edit(service, conversation.id, kept_id, TURN_5, "Question 8 edited")
    assert all(e.get("refused") is None for e in edited)
    contents = [
        m.content for m in service.message_repo.get_messages_by_conversation(conversation.id)
    ]
    assert contents[-2:] == ["Question 8 edited", "An edited answer."]


# =====================================================================
# The two stores
# =====================================================================


class TestEditTruncation:
    async def test_editing_a_middle_message_truncates_both_stores_and_runs_the_new_turn(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        seen = _recording(monkeypatch, "A1", "A2", "A3", "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        service._save_title(conversation.id, "Pizza Recipe")
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        await _send(service, conversation.id, "q3", TURN_3)
        target_id = _user_row_id(service, conversation.id, "q2")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2 edited"),
            ("llm", "B2"),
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
            ("human", "q2 edited"),
            ("ai", "B2"),
        ]
        assert [thread[0].id, thread[2].id] == [TURN_1, TURN_4]
        # The model was asked the edited message after q1 only: q2, q3 and
        # their answers are out of its memory.
        humans = [m.content for m in seen[-1] if m.type == "human"]
        assert humans == ["q1", "q2 edited"]
        assert all("q3" not in str(m.content) and "A2" not in str(m.content) for m in seen[-1])
        # The truncation key did not outlive the edit.
        assert await _pending(checkpointer, conversation.id) is None
        test_db_session.refresh(conversation)
        assert conversation.name == "Pizza Recipe"
        assert engine.forgotten == [f"conv:{conversation.id}"]

    async def test_the_star_falls_and_the_title_stays(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1", "B1")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        service._save_title(conversation.id, "Pizza Recipe")
        await _send(service, conversation.id, "q1", TURN_1)
        target_id = _user_row_id(service, conversation.id, "q1")
        service.message_repo.star_message(target_id)
        service.db.commit()

        await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")

        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content, m.starred) for m in rows] == [
            ("user", "q1 edited", False),
            ("llm", "B1", False),
        ]
        test_db_session.refresh(conversation)
        assert conversation.name == "Pizza Recipe"

    async def test_the_tool_blocks_of_the_removed_turns_leave_and_earlier_ones_stay(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Search results stay in the context until a compaction (#840): a
        truncation removes the tool blocks of the removed turns with them,
        and keeps the blocks of the turns before the edited message."""
        seen = _recording(monkeypatch, "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        calls_1 = [{"name": "search_knowledge_base", "args": {"query": "a"}, "id": "call_0001"}]
        calls_2 = [{"name": "search_knowledge_base", "args": {"query": "b"}, "id": "call_0002"}]
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q1", id=TURN_1),
                AIMessage("", id="a1-call", tool_calls=calls_1),
                ToolMessage("results one", tool_call_id="call_0001", id="t1"),
                AIMessage("A1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("", id="a2-call", tool_calls=calls_2),
                ToolMessage("results two", tool_call_id="call_0002", id="t2"),
                AIMessage("A2", id="a2"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "A2", None, None),
            ],
        )
        target_id = _user_row_id(service, conversation.id, "q2")

        await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")

        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread)[:4] == [
            ("human", "q1"),
            ("ai", ""),
            ("tool", "results one"),
            ("ai", "A1"),
        ]
        assert all("results two" not in str(m.content) for m in thread)
        request = seen[-1]
        assert any("results one" in str(m.content) for m in request)
        assert all("results two" not in str(m.content) for m in request)

    async def test_editing_a_slipped_message_is_the_ordinary_truncation(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A mid-turn row (its record carries ``"mid_turn": true``) is an
        ordinary message: editing it truncates from its own question."""
        seen = _recording(monkeypatch, "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage("q1", id=TURN_1),
                HumanMessage("slipped", id=TURN_2),
                AIMessage("A1", id="a1"),
            ],
        )
        service.message_repo.create_message(
            conversation_id=conversation.id, sender="user", content="q1", client_turn_id=TURN_1
        )
        service.message_repo.create_message(
            conversation_id=conversation.id,
            sender="user",
            content="slipped",
            client_turn_id=TURN_2,
            attachments={
                "question": "slipped",
                "image_paths": [],
                "attachments": [],
                "mid_turn": True,
            },
        )
        service.message_repo.create_message(
            conversation_id=conversation.id, sender="llm", content="A1"
        )
        service.db.commit()
        target_id = _user_row_id(service, conversation.id, "slipped")

        await _edit(service, conversation.id, target_id, TURN_4, "slipped edited")

        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("user", "slipped edited"),
            ("llm", "B2"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [
            ("human", "q1"),
            ("human", "slipped edited"),
            ("ai", "B2"),
        ]
        humans = [m.content for m in seen[-1] if m.type == "human"]
        assert humans == ["q1", "slipped edited"]

    async def test_the_pasted_images_of_the_removed_rows_go_unless_the_edit_reuses_them(
        self, test_db_session, mock_llm, monkeypatch, engine, pasted_dir
    ):
        """The removed rows' pasted images are deleted after the commit; the
        ones the edited message reuses are protected by its own markers."""
        kept = pasted_dir / "paste-keep.png"
        kept.write_bytes(b"png")
        dropped = pasted_dir / "paste-drop.png"
        dropped.write_bytes(b"png")
        _recording(monkeypatch, "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q1", id=TURN_1), AIMessage("A1", id="a1")],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, None),
                ("user", f"Look {_marker(kept)} {_marker(dropped)}", TURN_2, None),
                ("llm", "A2", None, None),
            ],
        )
        target_id = _user_row_id(
            service, conversation.id, f"Look {_marker(kept)} {_marker(dropped)}"
        )

        # The edit keeps one image and drops the other; an unreadable data
        # URL is sent as it came (``model_images``), the model is scripted.
        await _edit(
            service,
            conversation.id,
            target_id,
            TURN_4,
            "Look again",
            images=["data:image/png;base64,cG5n"],
            image_paths=[str(kept)],
        )

        assert kept.exists()
        assert not dropped.exists()
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert rows[2].content == f"Look again {_marker(kept)}"
        assert rows[2].attachments["image_paths"] == [str(kept)]

    async def test_a_question_stopped_during_the_model_load_truncates_the_table_alone(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The target never reached the thread and nothing after it did: the
        thread is left untouched (truncating 'from the last question' would
        remove the exchange before) and the edited message runs."""
        seen = _recording(monkeypatch, "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q1", id=TURN_1), AIMessage("A1", id="a1")],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "[The answer was interrupted.]", None, None),
            ],
        )
        target_id = _user_row_id(service, conversation.id, "q2")

        await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")

        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2 edited"),
            ("llm", "B2"),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert _shape(thread) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2 edited"),
            ("ai", "B2"),
        ]
        humans = [m.content for m in seen[-1] if m.type == "human"]
        assert humans == ["q1", "q2 edited"]


# =====================================================================
# Refusals
# =====================================================================


class TestEditRefusals:
    async def test_a_message_above_the_last_compaction_marker_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The refusal is decided on the row's position relative to the row
        carrying the last compaction marker, in the table -- never on its
        absence from the thread."""
        _answers(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q2", id=TURN_2), AIMessage("A2", id="a2")],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "A2", None, [COMPACTION_MARKER]),
            ],
        )
        target_id = _user_row_id(service, conversation.id, "q1")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")

        assert events[0]["refused"] == SUMMARIZED_ZONE
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2"),
            ("llm", "A2"),
        ]
        assert len(await _thread(checkpointer, conversation.id)) == 2

    async def test_the_question_of_the_marker_turn_is_editable_when_kept_from_names_it(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The message of the turn during which an automatic compaction
        fired stays editable -- the compaction kept it (``kept_from`` names
        it), the separator sits above it."""
        _recording(monkeypatch, "B1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q1", id=TURN_1), AIMessage("A1", id="a1")],
        )
        _seed_rows(
            service,
            conversation.id,
            [("user", "q1", TURN_1, None), ("llm", "A1", None, [_kept(TURN_1)])],
        )
        target_id = _user_row_id(service, conversation.id, "q1")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")

        assert all(e.get("refused") is None for e in events)
        assert _rows(service, conversation.id) == [("user", "q1 edited"), ("llm", "B1")]

    async def test_editing_the_kept_question_moves_the_marker_and_freezes_what_came_before(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Editing the row ``kept_from`` names deletes it: the marker moves to
        the answer before, its ``kept_from`` resolves to nothing any more,
        and the boundary falls back to the deletion point the moved copy
        remembers -- the new row (written later, a greater id) is editable,
        every row that predates the edit is frozen."""
        _recording(monkeypatch, "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        summary = HumanMessage(
            "Here is a summary of the conversation to date:\n\nq0.",
            id="summary",
            additional_kwargs={"lc_source": "summarization"},
        )
        await _seed_thread(
            checkpointer,
            conversation.id,
            [summary, AIMessage("A1", id="a1"), HumanMessage("q2", id=TURN_2)],
        )
        marker = _kept(TURN_2)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "A2", None, [marker]),
            ],
        )
        target_id = _user_row_id(service, conversation.id, "q2")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")

        assert all(e.get("refused") is None for e in events)
        rows = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [(m.sender, m.content) for m in rows] == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2 edited"),
            ("llm", "B2"),
        ]
        test_db_session.refresh(rows[1])
        assert rows[1].trace == [{**marker, "removed_from": target_id}]
        # The moved marker's kept row is gone: the fallback freezes q1, and
        # the edited row (a later id) stays editable.
        assert in_summarized_zone(rows, rows[0].id) is True
        assert in_summarized_zone(rows, rows[2].id) is False

    async def test_editing_the_last_question_after_a_compact_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """After a /compact, its separator (saved on the last answer, no
        ``kept_from``) freezes the conversation up to that answer: editing
        the last question is refused ``summarized_zone`` and nothing is
        written, although the thread keeps the exchange."""
        _answers(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [
                HumanMessage(
                    "Here is a summary of the conversation to date:\n\nq0.",
                    id="summary",
                    additional_kwargs={"lc_source": "summarization"},
                ),
                AIMessage("A1", id="a1"),
                HumanMessage("q2", id=TURN_2),
                AIMessage("A2", id="a2"),
            ],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "A2", None, [{**COMPACTION_MARKER, "manual": True, "summary": "q0 q1"}]),
            ],
        )
        target_id = _user_row_id(service, conversation.id, "q2")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")

        assert events[0]["refused"] == SUMMARIZED_ZONE
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2"),
            ("llm", "A2"),
        ]
        assert len(await _thread(checkpointer, conversation.id)) == 4

    async def test_the_question_of_the_marker_turn_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A 1.4.x marker (no ``kept_from``): the question whose own answer
        carries the last marker is refused, although the thread preserves it
        -- the conservative reading of a marker that does not say what the
        compaction kept (a moved one, and a /compact separator, read the
        same). The next automatic compaction writes ``kept_from`` and the
        kept part is editable again."""
        _answers(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q1", id=TURN_1), AIMessage("A1", id="a1")],
        )
        _seed_rows(
            service,
            conversation.id,
            [("user", "q1", TURN_1, None), ("llm", "A1", None, [COMPACTION_MARKER])],
        )
        target_id = _user_row_id(service, conversation.id, "q1")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")

        assert events[0]["refused"] == SUMMARIZED_ZONE
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]

    async def test_a_stopped_question_after_the_marker_stays_editable(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """N4: a question absent from the thread (stopped during the model
        load) with a summary in the conversation is NOT in the summarized
        zone when its row is below the last marker; the edit succeeds."""
        _recording(monkeypatch, "B3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _seed_thread(
            checkpointer,
            conversation.id,
            [HumanMessage("q2", id=TURN_2), AIMessage("A2", id="a2")],
        )
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, None),
                ("user", "q2", TURN_2, None),
                ("llm", "A2", None, [COMPACTION_MARKER]),
                ("user", "q3", TURN_3, None),
                ("llm", "[The answer was interrupted.]", None, None),
            ],
        )
        target_id = _user_row_id(service, conversation.id, "q3")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q3 edited")

        assert all(e.get("refused") is None for e in events)
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2"),
            ("llm", "A2"),
            ("user", "q3 edited"),
            ("llm", "B3"),
        ]
        # The thread kept its exchange and gained the edited one.
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q2"),
            ("ai", "A2"),
            ("human", "q3 edited"),
            ("ai", "B3"),
        ]

    async def test_a_row_without_a_turn_name_is_refused_history_unclear(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", None, None), ("llm", "A1", None, None)]
        )
        target_id = _user_row_id(service, conversation.id, "q1")

        events = await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")

        assert events[0]["refused"] == HISTORY_UNCLEAR
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]

    async def test_a_target_that_is_gone_or_not_a_user_row_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _answers(monkeypatch, "A1")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        answer = service.message_repo.get_last_message(conversation.id, sender="llm")

        events = await _edit(service, conversation.id, answer.id, TURN_4, "edited")
        assert events[0]["refused"] == NOTHING_TO_EDIT

        events = await _edit(service, conversation.id, 987654321, TURN_5, "edited")
        assert events[0]["refused"] == NOTHING_TO_EDIT
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]

    @pytest.mark.parametrize("kind", ["turn", "compact", "exclusive"])
    async def test_earlier_work_still_open_past_one_bound_is_refused(
        self, test_db_session, mock_llm, monkeypatch, engine, kind
    ):
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.2)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service, conversation.id, [("user", "q1", TURN_1, None), ("llm", "a1", None, None)]
        )
        target_id = _user_row_id(service, conversation.id, "q1")
        stuck = conversation_turns.begin(conversation.id, kind=kind)
        try:
            started = time.perf_counter()
            events = await _edit(service, conversation.id, target_id, TURN_4, "edited")
            elapsed = time.perf_counter() - started
        finally:
            conversation_turns.end(conversation.id, stuck)

        assert 0.19 <= elapsed < 1.5
        assert events[0]["refused"] == "turn_in_progress"
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "a1")]

    async def test_the_endpoint_refuses_eagerly_before_the_stream(
        self, test_db_session, mock_llm, engine
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        _seed_rows(
            service,
            conversation.id,
            [
                ("user", "q1", TURN_1, None),
                ("llm", "A1", None, [COMPACTION_MARKER]),
                ("user", "q2", TURN_2, None),
                ("llm", "A2", None, None),
            ],
        )
        q1 = _user_row_id(service, conversation.id, "q1")

        with pytest.raises(StateConflictException) as err:
            await service.refuse_stale_edit(conversation.id, _edit_query(q1, TURN_4, "q1 edited"))
        assert err.value.detail == {"reason": SUMMARIZED_ZONE}

        with pytest.raises(StateConflictException) as err:
            await service.refuse_stale_edit(
                conversation.id, _edit_query(987654321, TURN_4, "edited")
            )
        assert err.value.detail == {"reason": NOTHING_TO_EDIT}

        # A query that edits nothing passes untouched.
        await service.refuse_stale_edit(conversation.id, ConversationQuery(question="hello"))


class TestEditPayload:
    def test_an_edit_needs_a_new_turn_name(self):
        with pytest.raises(ValueError):
            ConversationQuery(question="edited", edit_of_message_id=7)

    def test_an_edit_is_exclusive_with_a_regenerate(self):
        with pytest.raises(ValueError):
            ConversationQuery(
                regenerate=True,
                client_turn_id=TURN_4,
                regenerate_user_message_id=3,
                edit_of_message_id=7,
            )

    def test_an_edit_sends_no_queued_message(self):
        with pytest.raises(ValueError):
            ConversationQuery(
                question="edited",
                client_turn_id=TURN_4,
                edit_of_message_id=7,
                queue_id=TURN_5,
            )


# =====================================================================
# The pending truncation: crash between the stores, repairs, detection
# =====================================================================


def _break_table_write_once(monkeypatch):
    """The edit's table transaction fails once: the thread is truncated, the
    key is set, the table never written."""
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
    async def _broken_edit(self, service, conversation, monkeypatch):
        """Three turns, then an edit of q2 whose table write fails."""
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        await _send(service, conversation.id, "q3", TURN_3)
        target_id = _user_row_id(service, conversation.id, "q2")
        _break_table_write_once(monkeypatch)
        events = await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")
        assert any(e["t"] == "error" for e in events)
        return target_id

    async def test_a_failure_between_the_stores_leaves_the_key_and_the_rows(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        target_id = await self._broken_edit(service, conversation, monkeypatch)

        # The thread lost the turn, the table still shows it, the key names it.
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
        ]
        assert len(_rows(service, conversation.id)) == 6
        pending = await _pending(checkpointer, conversation.id)
        assert pending["message_id"] == target_id
        assert pending["client_turn_id"] == TURN_2
        # The repair's ceiling: the conversation's last row id at the edit.
        assert pending["ceiling"] >= target_id

    async def test_a_normal_turn_finishes_the_truncation_first(
        self, test_db_session, mock_llm, monkeypatch, engine, caplog
    ):
        _recording(monkeypatch, "A1", "A2", "A3", "A4")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)

        with caplog.at_level(logging.WARNING):
            await _send(service, conversation.id, "q4", TURN_5)

        # The stale rows went with the repair -- one WARNING line (the app
        # degrading on its own after the edit's already-logged failure, per
        # docs/logging.md) -- and the new turn ran on the repaired state.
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
        repairs = [
            record
            for record in caplog.records
            if "truncation" in record.getMessage() and "finishing" in record.getMessage()
        ]
        assert [record.levelno for record in repairs] == [logging.WARNING]

    async def test_the_same_edit_replayed_succeeds(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """m-J: a gesture whose target is the pending key's target finishes
        the truncation, then executes -- never a 'row gone' refusal."""
        _recording(monkeypatch, "A1", "A2", "A3", "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        target_id = await self._broken_edit(service, conversation, monkeypatch)

        events = await _edit(service, conversation.id, target_id, TURN_5, "q2 edited")

        assert all(e.get("refused") is None for e in events)
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2 edited"),
            ("llm", "B2"),
        ]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "q2 edited"),
            ("ai", "B2"),
        ]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_a_key_whose_target_is_gone_is_cleared_without_deleting_anything(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The table was written but the key's clear failed (a crash between
        the commit and the clear): the next turn clears the key only."""
        _recording(monkeypatch, "A1", "A2", "A3", "B2", "A4")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        await _send(service, conversation.id, "q3", TURN_3)
        target_id = _user_row_id(service, conversation.id, "q2")
        calls = {"n": 0}
        original = AgentRunner.aclear_pending_truncation

        async def broken_clear(self, thread_id, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("the clear broke")
            return await original(self, thread_id, *args, **kwargs)

        monkeypatch.setattr(AgentRunner, "aclear_pending_truncation", broken_clear)

        events = await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")
        # The edit itself succeeded: the clear's failure is tolerated.
        assert events[-1]["assistant_message_id"] is not None
        assert await _pending(checkpointer, conversation.id) is not None

        await _send(service, conversation.id, "q4", TURN_5)

        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2 edited"),
            ("llm", "B2"),
            ("user", "q4"),
            ("llm", "A4"),
        ]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_fetch_messages_detects_without_writing(
        self, test_db_session, mock_llm, monkeypatch, engine, caplog
    ):
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)
        rows_before = _rows(service, conversation.id)

        with caplog.at_level(logging.WARNING):
            await service.warn_pending_truncation(conversation.id)
            await service.warn_pending_truncation(conversation.id)

        # Detected once (deduplicated), nothing written, the key stays.
        warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "truncation" in r.getMessage()
        ]
        assert len(warnings) == 1
        assert _rows(service, conversation.id) == rows_before
        assert await _pending(checkpointer, conversation.id) is not None

    def test_the_section_budget_constants_hold(self):
        """What the section may await, bounded: its open-work wait, the
        repair's clear and the truncation's thread write, under what the
        work registered after it waits for the section."""
        assert (
            turns_module.OPEN_WORK_WAIT_S
            + agent_runner.PENDING_CLEAR_TIMEOUT_S
            + agent_runner.RETRACT_WRITE_TIMEOUT_S
            < turns_module.SECTION_WAIT_S
        )

    async def test_the_section_ends_within_its_budget_on_a_stalled_saver(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The repair's clear and the truncation's thread write are each
        really bounded under a saver that hangs (the edit ends red instead
        of hanging); the bounds are scaled down. The open-work wait is not
        exercised here (no earlier work): the constants test above holds the
        whole budget."""
        monkeypatch.setattr(turns_module, "OPEN_WORK_WAIT_S", 0.2)
        monkeypatch.setattr(agent_runner, "PENDING_CLEAR_TIMEOUT_S", 0.1)
        monkeypatch.setattr(agent_runner, "RETRACT_WRITE_TIMEOUT_S", 0.25)
        _answers(monkeypatch)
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
        # A stale pending key whose target is long gone: the entry repair
        # tries to clear it on the stalled saver.
        agent = await _seed_thread(checkpointer, conversation.id, [])
        await agent.aupdate_state(
            {"configurable": {"thread_id": str(conversation.id)}},
            {PENDING_TRUNCATION_KEY: {"message_id": 987654321, "client_turn_id": TURN_3}},
            as_node="model",
        )
        agent_runner._NO_PENDING_TRUNCATION.discard(str(conversation.id))
        target_id = _user_row_id(service, conversation.id, "q1")

        async def hang(*args, **kwargs):
            await asyncio.Event().wait()

        monkeypatch.setattr(checkpointer, "aput", hang)
        started = time.perf_counter()
        events = await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")
        elapsed = time.perf_counter() - started

        error = next(e for e in events if e["t"] == "error")
        assert "the message was not edited" in str(error.get("detail"))
        # The clear's bound, the thread write's bound and some slack: far
        # under the (unscaled) section wait the later work would pay.
        assert elapsed < 1.5
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]

    async def test_a_clean_thread_is_not_read_again(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A turn's start caches 'no pending key' for its thread: the next
        fetch detection answers from the cache, without deserializing a
        checkpoint; an edit that writes the key drops the entry first."""
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        assert str(conversation.id) in agent_runner._NO_PENDING_TRUNCATION

        reads = {"n": 0}
        original = checkpointer.aget_tuple

        async def counting(config):
            reads["n"] += 1
            return await original(config)

        monkeypatch.setattr(checkpointer, "aget_tuple", counting)
        await service.warn_pending_truncation(conversation.id)
        assert reads["n"] == 0

        # A broken edit writes the key: the thread leaves the clean cache,
        # and the detection reads again.
        await _send(service, conversation.id, "q2", TURN_2)
        target_id = _user_row_id(service, conversation.id, "q2")
        _break_table_write_once(monkeypatch)
        await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")
        assert str(conversation.id) not in agent_runner._NO_PENDING_TRUNCATION
        await service.warn_pending_truncation(conversation.id)
        assert reads["n"] > 0

    async def test_a_fetch_during_open_work_says_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine, caplog
    ):
        """A key seen while a gesture or a turn is in flight is not a defect
        (the edit sits between its two writes): the detection stays silent
        while work is open on the conversation."""
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)
        stuck = conversation_turns.begin(conversation.id, kind="turn")
        try:
            with caplog.at_level(logging.WARNING):
                await service.warn_pending_truncation(conversation.id)
        finally:
            conversation_turns.end(conversation.id, stuck)
        assert not [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "truncation" in r.getMessage()
        ]

    async def test_a_title_still_open_does_not_defer_the_repair(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A title writes the conversation's name only: the turn's repair
        runs despite it, so the next question lands on a repaired table and
        the stores never diverge."""

        async def quick_wait(*args, **kwargs):
            return None

        # The turn's bounded wait for the open title is not what this test
        # measures: skipped, the title stays open when the repair decides.
        monkeypatch.setattr(ConversationTurns, "wait_for_open", quick_wait)
        _recording(monkeypatch, "A1", "A2", "A3", "A4")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)
        title = conversation_turns.begin(conversation.id, kind="title")
        try:
            await _send(service, conversation.id, "q4", TURN_5)
        finally:
            conversation_turns.end(conversation.id, title)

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

    async def test_rows_written_after_the_crash_survive_the_repair(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The key records a ceiling (the conversation's greatest row id when
        the thread was truncated): a question written in between by a writer
        that could not repair first (here: a turn that skipped the repair
        because earlier work was still open) is above the ceiling, and the
        later repair deletes only the stale rows -- the two stores converge
        instead of diverging forever."""

        async def quick_wait(*args, **kwargs):
            return None

        # The turn's bounded wait for the stuck turn is not what this test
        # measures: skipped, the work stays open when the repair decides.
        monkeypatch.setattr(ConversationTurns, "wait_for_open", quick_wait)
        _recording(monkeypatch, "A1", "A2", "A3", "A4", "A5")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)
        stuck = conversation_turns.begin(conversation.id, kind="turn")
        try:
            # q4 writes without repairing: a turn is (apparently) still open.
            await _send(service, conversation.id, "q4", TURN_5)
        finally:
            conversation_turns.end(conversation.id, stuck)
        assert await _pending(checkpointer, conversation.id) is not None

        await _send(service, conversation.id, "q5", "3f2b1c0d-9e8f-4a5b-8c7d-4e3f2a1b0c92")

        expected = [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q4"),
            ("llm", "A4"),
            ("user", "q5"),
            ("llm", "A5"),
        ]
        assert _rows(service, conversation.id) == expected
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            (kind.replace("user", "human").replace("llm", "ai"), text) for kind, text in expected
        ]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_the_queue_settle_finishes_the_truncation_first(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The settle writes user rows and thread questions at every reload
        -- right after a crash included: it finishes the truncation first, so
        the put-back messages land on a repaired conversation."""
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)
        queue_service = ConversationQueueService(test_db_session, checkpointer)
        await asyncio.get_running_loop().run_in_executor(
            None, queue_service.add, conversation.id, QUEUE_1, "qq"
        )

        outcome = await queue_service.settle()

        assert outcome.dumped == {conversation.id: 1}
        assert _rows(service, conversation.id) == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "qq"),
        ]
        assert _shape(await _thread(checkpointer, conversation.id)) == [
            ("human", "q1"),
            ("ai", "A1"),
            ("human", "qq"),
        ]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_a_replayed_edit_on_a_stale_key_refuses(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A key whose work is done (the edit committed, only its clear
        failed) must not make a repeated send of the same edit append the
        message a second time: the replay path only follows a repair that
        actually deleted the target's rows; a stale key is cleared and the
        repeat is refused."""
        _recording(monkeypatch, "A1", "A2", "A3", "B2")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        await _send(service, conversation.id, "q2", TURN_2)
        await _send(service, conversation.id, "q3", TURN_3)
        target_id = _user_row_id(service, conversation.id, "q2")
        calls = {"n": 0}
        original = AgentRunner.aclear_pending_truncation

        async def broken_clear(self, thread_id, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("the clear broke")
            return await original(self, thread_id, *args, **kwargs)

        monkeypatch.setattr(AgentRunner, "aclear_pending_truncation", broken_clear)
        await _edit(service, conversation.id, target_id, TURN_4, "q2 edited")
        rows_after_edit = _rows(service, conversation.id)
        assert rows_after_edit == [
            ("user", "q1"),
            ("llm", "A1"),
            ("user", "q2 edited"),
            ("llm", "B2"),
        ]
        assert await _pending(checkpointer, conversation.id) is not None

        events = await _edit(service, conversation.id, target_id, TURN_5, "q2 edited")

        assert events[0]["refused"] == NOTHING_TO_EDIT
        assert _rows(service, conversation.id) == rows_after_edit
        assert await _pending(checkpointer, conversation.id) is None

    async def test_a_regenerate_refused_after_a_repair_says_the_repair_happened(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The entry's repair deleted the named question with the stale rows:
        the refusal must not say 'nothing was changed'."""
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)
        q3_id = _user_row_id(service, conversation.id, "q3")

        events: list = []
        task, _ = _consume(
            service,
            conversation.id,
            ConversationQuery(
                regenerate=True, client_turn_id=TURN_5, regenerate_user_message_id=q3_id
            ),
            events,
        )
        await asyncio.wait_for(task, 10)

        assert events[0]["refused"] == "nothing_to_regenerate"
        assert "finished first" in events[0]["text"]
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_a_retract_after_a_repair_reports_the_change(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The entry's repair deleted the named turn with the stale rows:
        ``removed: false`` would say the conversation did not change."""
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)

        result = await service.retract_turn(conversation.id, TURN_3)

        assert result["removed"] is True
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        assert await _pending(checkpointer, conversation.id) is None

    async def test_a_turn_start_repair_failure_under_a_cancellation_is_recorded(
        self, test_db_session, mock_llm, monkeypatch, engine, caplog
    ):
        """The shielded repair runs to its end when the client leaves; a
        failure the cancellation would hide is recorded (one ERROR), never
        left unretrieved on the task."""
        _answers(monkeypatch)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_fail(self, cid, **kwargs):
            started.set()
            await release.wait()
            raise RuntimeError("the repair broke")

        monkeypatch.setattr(ConversationService, "_settle_pending_truncation", slow_fail)
        events: list = []
        task, holder = _consume(
            service,
            conversation.id,
            ConversationQuery(question="q1", client_turn_id=TURN_1),
            events,
        )
        with caplog.at_level(logging.ERROR):
            await asyncio.wait_for(started.wait(), 10)
            holder["scope"].cancel()
            release.set()
            await asyncio.wait_for(task, 10)

        # The repair ran to its end; its failure was retrieved from the task
        # and recorded once, and nothing was written.
        assert _rows(service, conversation.id) == []
        failures = [
            record
            for record in caplog.records
            if "half-done truncation" in record.getMessage() and record.levelno == logging.ERROR
        ]
        assert len(failures) == 1
        assert any(e["t"] == "done" and e["user_message_id"] is None for e in events)

    async def test_a_cancellation_after_the_section_still_clears_the_key(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """Starlette re-delivers a client's cancellation at every await: the
        key's clear after the section runs to its end all the same, so a
        Stop right after an edit never leaves a stale key."""
        _recording(monkeypatch, "A1", "B1")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await _send(service, conversation.id, "q1", TURN_1)
        target_id = _user_row_id(service, conversation.id, "q1")
        started = asyncio.Event()
        release = asyncio.Event()
        original = AgentRunner.aclear_pending_truncation

        async def slow_clear(self, thread_id, *args, **kwargs):
            started.set()
            await release.wait()
            return await original(self, thread_id, *args, **kwargs)

        monkeypatch.setattr(AgentRunner, "aclear_pending_truncation", slow_clear)
        events: list = []
        task, holder = _consume(
            service, conversation.id, _edit_query(target_id, TURN_4, "q1 edited"), events
        )
        await asyncio.wait_for(started.wait(), 10)
        holder["scope"].cancel()
        release.set()
        await asyncio.wait_for(task, 10)

        assert await _pending(checkpointer, conversation.id) is None
        rows = _rows(service, conversation.id)
        assert rows[0] == ("user", "q1 edited")

    async def test_a_retract_entry_finishes_the_truncation_first(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        _recording(monkeypatch, "A1", "A2", "A3")
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        await self._broken_edit(service, conversation, monkeypatch)

        # Taking back q1 (now the last message of the repaired state) works:
        # the repair ran at the gesture's entry.
        result = await service.retract_turn(conversation.id, TURN_1)

        assert result["removed"] is True
        assert _rows(service, conversation.id) == []
        assert await _pending(checkpointer, conversation.id) is None


# =====================================================================
# The backend stopping after the section's wait (#817)
# =====================================================================


class TestStopAfterTheSectionWait:
    def _fresh_turns(self, monkeypatch) -> ConversationTurns:
        """A registry of this test's own: ``interrupt_turns`` must not mark
        the shared one as stopping for the tests after."""
        fresh = ConversationTurns()
        monkeypatch.setattr(conversation_services, "conversation_turns", fresh)
        return fresh

    async def _stopped_during_the_wait(self, service, conversation_id, payload, fresh) -> list:
        """Run ``payload`` while earlier work keeps its section waiting, stop
        the backend once the gesture is inside that wait, then let the
        section proceed."""
        stuck = fresh.begin(conversation_id, kind="turn")
        in_wait = asyncio.Event()
        original_wait = stuck.wait

        async def waiting():
            # The gesture's section awaits the stuck work's own event.
            in_wait.set()
            return await original_wait()

        stuck.wait = waiting
        events: list = []
        task, _ = _consume(service, conversation_id, payload, events)
        await asyncio.wait_for(in_wait.wait(), 10)
        fresh.interrupt_turns()
        fresh.end(conversation_id, stuck)
        await asyncio.wait_for(task, 10)
        return events

    async def test_an_edit_stopped_during_its_wait_writes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        from src.agents.runner import ERROR_MESSAGE

        _answers(monkeypatch)
        fresh = self._fresh_turns(monkeypatch)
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
        target_id = _user_row_id(service, conversation.id, "q1")

        events = await self._stopped_during_the_wait(
            service, conversation.id, _edit_query(target_id, TURN_4, "q1 edited"), fresh
        )

        assert events[0] == {
            "t": "error",
            "text": ERROR_MESSAGE,
            "request_id": events[0].get("request_id"),
        }
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        assert len(await _thread(checkpointer, conversation.id)) == 2
        assert await _pending(checkpointer, conversation.id) is None

    async def test_a_regenerate_stopped_during_its_wait_writes_nothing(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        from src.agents.runner import ERROR_MESSAGE

        _answers(monkeypatch)
        fresh = self._fresh_turns(monkeypatch)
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
        target_id = _user_row_id(service, conversation.id, "q1")

        events = await self._stopped_during_the_wait(
            service,
            conversation.id,
            ConversationQuery(
                regenerate=True, client_turn_id=TURN_4, regenerate_user_message_id=target_id
            ),
            fresh,
        )

        assert events[0] == {
            "t": "error",
            "text": ERROR_MESSAGE,
            "request_id": events[0].get("request_id"),
        }
        assert events[-1] == {"t": "done", "user_message_id": None, "assistant_message_id": None}
        assert _rows(service, conversation.id) == [("user", "q1"), ("llm", "A1")]
        assert len(await _thread(checkpointer, conversation.id)) == 2


# =====================================================================
# The prune of older checkpoints (#815) and the truncation
# =====================================================================


@pytest.mark.usefixtures("checkpointer_tables")
class TestPruneInteraction:
    async def test_a_prune_batch_overlapping_the_truncation_never_eats_the_key(
        self, test_db_session, mock_llm, monkeypatch, engine, pg_test_cluster
    ):
        """A prune pass really overlapping the edit (its DELETE statements
        slowed on this thread, so the edit's writes queue behind its batches
        on the saver's lock): each batch keeps whatever checkpoint is the
        latest inside its own transaction, so the truncated state and the
        pending key survive, and the edit ends coherent, key cleared."""
        from src.agents.checkpoint import open_checkpointer, read_channel_value
        from src.domains.conversations.checkpoint_prunes import checkpoint_prunes
        from tests.test_checkpoint_prune import _slow_deletes

        _recording(monkeypatch, "A1", "B1")
        async with open_checkpointer(pg_test_cluster.psycopg_url) as checkpointer:
            service = ConversationService(test_db_session, checkpointer)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            await _send(service, conversation.id, "q1", TURN_1)
            # Older checkpoints for the prune to chew on while the edit
            # writes (each empty update is one more checkpoint).
            for _ in range(4):
                await _seed_thread(checkpointer, conversation.id, [])
            target_id = _user_row_id(service, conversation.id, "q1")
            held: dict = {}
            original_truncate = AgentRunner.atruncate_thread

            async def truncate_then_watch_the_prune(runner_self, thread_id, anchor_id, **kwargs):
                removed = await original_truncate(runner_self, thread_id, anchor_id, **kwargs)
                # The key is held; the slowed prune batches run meanwhile.
                await asyncio.sleep(0.8)
                held["key"] = await read_channel_value(
                    checkpointer, thread_id, PENDING_TRUNCATION_KEY
                )
                return removed

            monkeypatch.setattr(AgentRunner, "atruncate_thread", truncate_then_watch_the_prune)

            async with _slow_deletes(pg_test_cluster.psycopg_url, [str(conversation.id)], 0.3):
                checkpoint_prunes.schedule(checkpointer, conversation.id)
                events = await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")
                await settle_checkpoint_prunes()

            # The key survived the batches that ran while the edit held it.
            assert held["key"]["message_id"] == target_id
            assert events[-1]["assistant_message_id"] is not None
            assert _rows(service, conversation.id) == [("user", "q1 edited"), ("llm", "B1")]
            assert _shape(await _thread(checkpointer, conversation.id)) == [
                ("human", "q1 edited"),
                ("ai", "B1"),
            ]
            assert await _pending(checkpointer, conversation.id) is None

    async def test_the_clear_writes_no_checkpoint_and_a_concurrent_write_survives(
        self, test_db_session, mock_llm, monkeypatch, engine, pg_test_cluster
    ):
        """The clear after the edit's commit runs outside the section, where
        another writer (a manual compaction) can write the thread alongside
        it: cleared in place, it creates no checkpoint of its own, so it can
        never make a stale state the latest and lose that writer's."""
        from src.agents.checkpoint import open_checkpointer

        _recording(monkeypatch, "A1", "B1")
        async with open_checkpointer(pg_test_cluster.psycopg_url) as checkpointer:
            service = ConversationService(test_db_session, checkpointer)
            conversation = service.create_conversation(llm_id=mock_llm.id)
            await _send(service, conversation.id, "q1", TURN_1)
            target_id = _user_row_id(service, conversation.id, "q1")
            config = {"configurable": {"thread_id": str(conversation.id)}}
            seen: dict = {}
            original_clear = AgentRunner.aclear_pending_truncation

            async def interleaved_clear(runner_self, thread_id, *args, **kwargs):
                # Another writer lands between the edit's commit and the
                # clear: its checkpoint must stay the latest.
                agent = await _seed_thread(
                    checkpointer, conversation.id, [AIMessage("INTERLEAVED", id="interleaved")]
                )
                del agent
                before = await checkpointer.aget_tuple(config)
                result = await original_clear(runner_self, thread_id, *args, **kwargs)
                after = await checkpointer.aget_tuple(config)
                seen["same_checkpoint"] = (
                    before.config["configurable"]["checkpoint_id"]
                    == after.config["configurable"]["checkpoint_id"]
                )
                return result

            monkeypatch.setattr(AgentRunner, "aclear_pending_truncation", interleaved_clear)
            await _edit(service, conversation.id, target_id, TURN_4, "q1 edited")

            assert seen["same_checkpoint"] is True
            thread = await _thread(checkpointer, conversation.id)
            assert any(m.content == "INTERLEAVED" for m in thread)
            assert await _pending(checkpointer, conversation.id) is None


# =====================================================================
# The rows the API serves (MessageResponse.attachments / mid_turn)
# =====================================================================


@pytest.mark.usefixtures("checkpointer_tables")
class TestTargetedKeyRead:
    async def test_the_key_is_read_without_deserializing_the_thread(
        self, monkeypatch, pg_test_cluster
    ):
        """On the PostgreSQL saver, ``apending_truncation`` reads the key's
        own blob (or its inline cleared value), never the whole checkpoint:
        the full-state read would deserialize the message list on the event
        loop at every fetch and every turn start."""
        import uuid

        from src.agents.checkpoint import open_checkpointer

        async with open_checkpointer(pg_test_cluster.psycopg_url) as checkpointer:
            runner = AgentRunner(checkpointer)
            thread = f"pending-key-{uuid.uuid4()}"
            agent = await _seed_thread(checkpointer, thread, [HumanMessage("q1", id=TURN_1)])
            pending = {"message_id": 7, "client_turn_id": TURN_2, "ceiling": 9}
            await agent.aupdate_state(
                {"configurable": {"thread_id": thread}},
                {PENDING_TRUNCATION_KEY: pending},
                as_node="model",
            )
            agent_runner._NO_PENDING_TRUNCATION.discard(thread)
            original = checkpointer.aget_tuple

            async def no_full_read(*args, **kwargs):
                raise AssertionError("apending_truncation must not load the whole checkpoint")

            monkeypatch.setattr(checkpointer, "aget_tuple", no_full_read)
            assert await runner.apending_truncation(thread) == pending

            # The cleared key is stored inline (None): read back as no key.
            monkeypatch.setattr(checkpointer, "aget_tuple", original)
            await runner.aclear_pending_truncation(thread)
            agent_runner._NO_PENDING_TRUNCATION.discard(thread)
            monkeypatch.setattr(checkpointer, "aget_tuple", no_full_read)
            assert await runner.apending_truncation(thread) is None

    async def test_an_inherited_key_version_reads_the_same_before_and_after_a_prune(
        self, pg_test_cluster
    ):
        """Later checkpoints inherit the key's version without rewriting it:
        the targeted read and the full read agree on a multi-checkpoint
        thread, and still do once a prune (#835) kept only the latest."""
        import uuid

        from src.agents.checkpoint import (
            keep_latest_checkpoint,
            open_checkpointer,
            read_channel_value,
        )

        async with open_checkpointer(pg_test_cluster.psycopg_url) as checkpointer:
            thread = f"pending-inherited-{uuid.uuid4()}"
            config = {"configurable": {"thread_id": thread}}
            agent = await _seed_thread(checkpointer, thread, [HumanMessage("q1", id=TURN_1)])
            pending = {"message_id": 7, "client_turn_id": TURN_2, "ceiling": 9}
            await agent.aupdate_state(config, {PENDING_TRUNCATION_KEY: pending}, as_node="model")
            # Two more checkpoints that do not touch the key: its version is
            # inherited from the older checkpoint.
            await agent.aupdate_state(
                config, {"messages": [AIMessage("a1", id="a1")]}, as_node="model"
            )
            await agent.aupdate_state(
                config, {"messages": [HumanMessage("q2", id=TURN_3)]}, as_node="model"
            )

            async def both_reads():
                targeted = await read_channel_value(checkpointer, thread, PENDING_TRUNCATION_KEY)
                full = await checkpointer.aget_tuple(config)
                return targeted, (full.checkpoint.get("channel_values") or {}).get(
                    PENDING_TRUNCATION_KEY
                )

            targeted, full = await both_reads()
            assert targeted == pending
            assert full == pending

            await keep_latest_checkpoint(checkpointer, thread)

            targeted, full = await both_reads()
            assert targeted == pending
            assert full == pending

    async def test_a_thread_without_a_checkpoint_has_no_key(self, pg_test_cluster):
        import uuid

        from src.agents.checkpoint import open_checkpointer

        async with open_checkpointer(pg_test_cluster.psycopg_url) as checkpointer:
            runner = AgentRunner(checkpointer)
            assert await runner.apending_truncation(f"empty-{uuid.uuid4()}") is None


class TestMessageResponse:
    def test_the_record_and_the_mid_turn_flag_ride_the_response(self):
        from src.domains.conversations.schemas import MessageResponse

        record = {"question": "slipped", "image_paths": [], "attachments": [], "mid_turn": True}
        response = MessageResponse(
            id=1,
            conversation_id=2,
            sender="user",
            content="slipped",
            timestamp="2026-12-13T00:00:00",
            attachments=record,
        )
        assert response.attachments == record
        assert response.mid_turn is True

    def test_an_ordinary_row_is_not_mid_turn(self):
        from src.domains.conversations.schemas import MessageResponse

        response = MessageResponse(
            id=1,
            conversation_id=2,
            sender="user",
            content="hello",
            timestamp="2026-12-13T00:00:00",
        )
        assert response.attachments is None
        assert response.mid_turn is False


def test_edit_conflict_names_its_reason():
    err = edit_conflict(SUMMARIZED_ZONE)
    assert err.status_code == 409
    assert err.detail == {"reason": SUMMARIZED_ZONE}
