"""The queue mirror of a conversation (``conversation_queue``).

The renderer owns the queue of the messages sent while an answer is being
written, and mirrors it here so a reload, a closed window or a quit finds them
again:

* CRUD: ``POST /conversations/{id}/queue`` (idempotent on ``queue_id``),
  ``PATCH`` / ``DELETE /conversations/queue/{queue_id}`` (the delete is
  idempotent), ``GET /conversations/{id}/queue``;
* the hand-off: a query carrying ``queue_id`` deletes the row in the same
  transaction that writes its question; an unknown or consumed one is refused
  before anything is written;
* the settle (``POST /conversations/queue/settle``, the renderer at every boot
  or reload): every queued message becomes a plain sent message, in order, in
  both stores, and nothing runs; never at the backend's own start.

Run against the real throwaway cluster; pk values are never asserted.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
from src.core import config
from src.domains.conversations.queue import ConversationQueueService
from src.domains.conversations.repository import ConversationQueueRepository
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import conversation_turns
from src.engines.base_engine import BaseEngine
from src.entities.ConversationQueueItem import ConversationQueueItem
from src.entities.Message import Message
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_keep import _seed
from tests.test_conversations import _parse_ndjson

pytestmark = pytest.mark.integration

Q1 = "11111111-1111-4111-8111-111111111111"
Q2 = "22222222-2222-4222-8222-222222222222"
Q3 = "33333333-3333-4333-8333-333333333333"
TURN = "6f1c2b9e-0d4a-4e7b-8c3f-2a5d9e1b7c40"


class _FakeEngine(BaseEngine):
    """Engine stub exposing the generation guard without a real model."""


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)


@pytest.fixture
def no_model(monkeypatch):
    """Any model build is a failure: the settle never runs one."""

    def refuse(llm, **kwargs):
        raise AssertionError("no model may be built")

    monkeypatch.setattr(agent_runner, "build_chat_model", refuse)


def _answering(monkeypatch, text="Answer."):
    monkeypatch.setattr(
        agent_runner,
        "build_chat_model",
        lambda llm, **kw: ToolableFakeChatModel(messages=iter([AIMessage(content=text)])),
    )


def _queue_rows(db, conversation_id) -> list:
    return [
        (item.id, item.position, item.question)
        for item in db.query(ConversationQueueItem)
        .filter(ConversationQueueItem.conversation_id == conversation_id)
        .order_by(ConversationQueueItem.position)
        .all()
    ]


def _file_marker(path) -> str:
    """A document's marker as a turn writes it: ``str(Path(...))`` (the
    platform's separators), encoded."""
    return f"[file_path:{ConversationService._encode_marker_path(str(Path(path)))}]"


def _image_marker(path) -> str:
    """An image's marker as a turn writes it: the path as sent, encoded."""
    return f"[image_path:{ConversationService._encode_marker_path(str(path))}]"


def _messages(db, conversation_id) -> list:
    return [
        (m.sender, m.content, m.client_turn_id)
        for m in db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.id)
        .all()
    ]


async def _thread(checkpointer, conversation_id) -> list:
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": str(conversation_id)}})
    return [] if tup is None else tup.checkpoint["channel_values"]["messages"]


def _conversation(client, mock_llm) -> int:
    return client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()["id"]


def _queue(client, conversation_id, queue_id, question="q", **extra):
    return client.post(
        f"/erudi/conversations/{conversation_id}/queue",
        json={"queue_id": queue_id, "question": question, **extra},
    )


# =====================================================================
# CRUD
# =====================================================================


class TestCrud:
    def test_queued_messages_are_listed_in_their_order(self, client, mock_llm):
        conversation_id = _conversation(client, mock_llm)

        first = _queue(client, conversation_id, Q1, "first", image_paths=["/tmp/a.png"])
        second = _queue(client, conversation_id, Q2, "second", attachments=["/tmp/doc.pdf"])

        assert first.status_code == 201
        assert second.status_code == 201
        body = first.json()
        assert body["queue_id"] == Q1
        assert body["conversation_id"] == conversation_id
        assert body["question"] == "first"
        assert body["image_paths"] == ["/tmp/a.png"]
        assert body["attachments"] is None
        listed = client.get(f"/erudi/conversations/{conversation_id}/queue").json()
        assert [(i["queue_id"], i["question"]) for i in listed] == [
            (Q1, "first"),
            (Q2, "second"),
        ]
        assert listed[0]["position"] < listed[1]["position"]

    def test_the_queue_id_is_kept_in_lowercase(self, client, mock_llm):
        conversation_id = _conversation(client, mock_llm)

        response = _queue(client, conversation_id, Q1.upper())

        assert response.json()["queue_id"] == Q1

    def test_posting_the_same_queue_id_again_changes_nothing(
        self, client, mock_llm, test_db_session
    ):
        conversation_id = _conversation(client, mock_llm)

        first = _queue(client, conversation_id, Q1, "first")
        again = _queue(client, conversation_id, Q1, "edited meanwhile")

        assert first.status_code == 201
        assert again.status_code == 200
        assert again.json() == first.json()
        assert _queue_rows(test_db_session, conversation_id) == [(Q1, 1, "first")]

    def test_a_queue_id_of_another_conversation_is_a_409(self, client, mock_llm):
        one = _conversation(client, mock_llm)
        two = _conversation(client, mock_llm)
        _queue(client, one, Q1)

        response = _queue(client, two, Q1)

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "queue_id_in_use"}

    def test_a_queue_id_already_sent_as_a_turn_is_a_409(self, client, mock_llm, test_db_session):
        """A late repeat of a POST must not resurrect a message already sent:
        it would be put back a second time at the next settle."""
        conversation_id = _conversation(client, mock_llm)
        test_db_session.add(
            Message(conversation_id=conversation_id, sender="user", content="q", client_turn_id=Q1)
        )
        test_db_session.commit()

        response = _queue(client, conversation_id, Q1)

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "queue_id_in_use"}
        assert _queue_rows(test_db_session, conversation_id) == []

    def test_an_unknown_conversation_is_a_404(self, client):
        assert _queue(client, 987654, Q1).status_code == 404

    def test_a_conversation_being_deleted_is_a_404(self, client, mock_llm, test_db_session):
        conversation_id = _conversation(client, mock_llm)

        async def queue_while_closing():
            async with conversation_turns.closing(conversation_id):
                return _queue(client, conversation_id, Q1)

        response = asyncio.run(queue_while_closing())

        assert response.status_code == 404
        assert _queue_rows(test_db_session, conversation_id) == []

    def test_an_empty_message_is_refused(self, client, mock_llm):
        conversation_id = _conversation(client, mock_llm)

        assert _queue(client, conversation_id, Q1, "   ").status_code == 422
        assert _queue(client, conversation_id, Q1, "", attachments=["  "]).status_code == 422
        assert _queue(client, conversation_id, Q1, "", image_paths=[""]).status_code == 422
        assert (
            _queue(client, conversation_id, Q2, "", attachments=["/tmp/a.pdf"]).status_code == 201
        )

    def test_the_service_refuses_an_empty_message_too(self, test_db_session, mock_llm):
        from src.core.exceptions import InvalidInputException

        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()

        with pytest.raises(InvalidInputException):
            ConversationQueueService(test_db_session).add(conversation.id, Q1, "", attachments=[""])

    def test_a_conversation_deleted_before_the_insert_is_a_404(
        self, test_db_session, mock_llm, monkeypatch
    ):
        from src.core.exceptions import ConversationNotFoundException

        queue = ConversationQueueService(test_db_session)
        # The lookup saw the conversation; it was gone by the insert.
        monkeypatch.setattr(queue.conversation_repo, "get_conversation_by_id", lambda cid: None)

        with pytest.raises(ConversationNotFoundException):
            queue.add(987654, Q1, "first")

        assert test_db_session.get(ConversationQueueItem, Q1) is None

    def test_an_edit_reads_the_row_locked_and_never_writes_a_taken_row_back(
        self, test_db_session, mock_llm, monkeypatch
    ):
        from src.core.exceptions import QueueItemNotFoundException

        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session)
        queue.add(conversation.id, Q1, "first")
        reads: list = []
        real_get = ConversationQueueRepository.get

        def get(self, queue_id, for_update=False):
            reads.append(for_update)
            if for_update:
                # A hand-off took it while the edit waited for the lock.
                service.queue_repo.consume(conversation.id, queue_id)
                test_db_session.commit()
            return real_get(self, queue_id, for_update=for_update)

        monkeypatch.setattr(ConversationQueueRepository, "get", get)

        with pytest.raises(QueueItemNotFoundException):
            queue.update(Q1, {"question": "edited"})

        assert reads == [True]
        assert test_db_session.get(ConversationQueueItem, Q1) is None

    def test_an_invalid_queue_id_is_refused(self, client, mock_llm):
        conversation_id = _conversation(client, mock_llm)

        assert _queue(client, conversation_id, "erudi-next-request").status_code == 422

    def test_a_queued_message_is_edited_in_place(self, client, mock_llm, test_db_session):
        conversation_id = _conversation(client, mock_llm)
        _queue(client, conversation_id, Q1, "first")
        _queue(client, conversation_id, Q2, "second")

        response = client.patch(
            f"/erudi/conversations/queue/{Q1}",
            json={"question": "first, edited", "attachments": ["/tmp/doc.pdf"]},
        )

        assert response.status_code == 200
        assert response.json()["question"] == "first, edited"
        assert response.json()["attachments"] == ["/tmp/doc.pdf"]
        assert _queue_rows(test_db_session, conversation_id) == [
            (Q1, 1, "first, edited"),
            (Q2, 2, "second"),
        ]

    def test_editing_an_unknown_message_is_a_404(self, client):
        response = client.patch(f"/erudi/conversations/queue/{Q1}", json={"question": "x"})

        assert response.status_code == 404
        assert response.json()["error"]["type"] == "QUEUE_ITEM_NOT_FOUND"

    def test_an_edit_that_empties_the_message_is_refused(self, client, mock_llm, test_db_session):
        conversation_id = _conversation(client, mock_llm)
        _queue(client, conversation_id, Q1, "first")

        response = client.patch(f"/erudi/conversations/queue/{Q1}", json={"question": ""})

        assert response.status_code == 422
        assert _queue_rows(test_db_session, conversation_id) == [(Q1, 1, "first")]

    def test_deleting_is_idempotent(self, client, mock_llm, test_db_session):
        conversation_id = _conversation(client, mock_llm)
        _queue(client, conversation_id, Q1)

        first = client.delete(f"/erudi/conversations/queue/{Q1}")
        again = client.delete(f"/erudi/conversations/queue/{Q1}")

        assert first.status_code == 200
        assert first.json() == {"deleted": True}
        assert again.status_code == 200
        assert again.json() == {"deleted": False}
        assert _queue_rows(test_db_session, conversation_id) == []

    def test_positions_follow_the_largest_one(self, client, mock_llm):
        conversation_id = _conversation(client, mock_llm)
        _queue(client, conversation_id, Q1)
        _queue(client, conversation_id, Q2)
        client.delete(f"/erudi/conversations/queue/{Q1}")

        third = _queue(client, conversation_id, Q3).json()

        assert third["position"] == 3

    async def test_deleting_the_conversation_drops_its_queue(self, test_db_session, mock_llm):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session)
        queue.add(conversation.id, Q1, "first")
        conversation_id = conversation.id

        await service.delete_conversation(conversation_id)

        assert test_db_session.get(ConversationQueueItem, Q1) is None

    async def test_deleting_the_conversation_removes_the_pasted_images_of_its_queue(
        self, test_db_session, mock_llm, tmp_path, monkeypatch
    ):
        import src.domains.conversations.services as conversation_services

        folder = tmp_path / "data" / "pasted-images"
        folder.mkdir(parents=True)
        monkeypatch.setattr(conversation_services, "pasted_images_dir", lambda: folder)
        pasted = folder / "paste-1.png"
        pasted.write_bytes(b"png")
        picked = tmp_path / "holiday.png"
        picked.write_bytes(b"png")
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        ConversationQueueService(test_db_session).add(
            conversation.id, Q1, "look", image_paths=[str(pasted), str(picked)]
        )

        await service.delete_conversation(conversation.id)

        assert not pasted.exists()
        assert picked.exists()

    async def test_a_pasted_image_another_queued_message_holds_is_kept(
        self, test_db_session, mock_llm, tmp_path, monkeypatch
    ):
        import src.domains.conversations.services as conversation_services

        folder = tmp_path / "data" / "pasted-images"
        folder.mkdir(parents=True)
        monkeypatch.setattr(conversation_services, "pasted_images_dir", lambda: folder)
        pasted = folder / "paste-1.png"
        pasted.write_bytes(b"png")
        service = ConversationService(test_db_session, InMemorySaver())
        deleted = service.create_conversation(llm_id=mock_llm.id)
        kept = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session)
        queue.add(deleted.id, Q1, "look", image_paths=[str(pasted)])
        queue.add(kept.id, Q2, "look again", image_paths=[str(pasted)])

        await service.delete_conversation(deleted.id)

        assert pasted.exists()


# =====================================================================
# The hand-off: /query with a queue_id
# =====================================================================


class TestHandOff:
    def test_a_query_consumes_its_queued_message(
        self, client, mock_llm, test_db_session, monkeypatch, engine
    ):
        _answering(monkeypatch)
        conversation_id = _conversation(client, mock_llm)
        _queue(client, conversation_id, Q1, "first")
        _queue(client, conversation_id, Q2, "second")

        response = client.post(
            f"/erudi/conversations/{conversation_id}/query",
            json={"question": "first", "client_turn_id": TURN, "queue_id": Q1},
        )

        assert response.status_code == 200
        events = _parse_ndjson(response.text)
        assert events[0]["t"] == "turn"
        assert _messages(test_db_session, conversation_id) == [
            ("user", "first", TURN),
            ("llm", "Answer.", None),
        ]
        assert _queue_rows(test_db_session, conversation_id) == [(Q2, 2, "second")]

    def test_an_unknown_queue_id_is_a_409_and_writes_nothing(
        self, client, mock_llm, test_db_session, monkeypatch, engine
    ):
        _answering(monkeypatch)
        conversation_id = _conversation(client, mock_llm)

        response = client.post(
            f"/erudi/conversations/{conversation_id}/query",
            json={"question": "q", "queue_id": Q1},
        )

        assert response.status_code == 409
        assert response.json()["error"]["detail"] == {"reason": "queue_item_gone"}
        assert _messages(test_db_session, conversation_id) == []

    def test_a_consumed_queue_id_is_a_409_and_writes_nothing(
        self, client, mock_llm, test_db_session, monkeypatch, engine
    ):
        _answering(monkeypatch)
        conversation_id = _conversation(client, mock_llm)
        _queue(client, conversation_id, Q1, "first")
        url = f"/erudi/conversations/{conversation_id}/query"
        assert client.post(url, json={"question": "first", "queue_id": Q1}).status_code == 200

        again = client.post(url, json={"question": "first", "queue_id": Q1})

        assert again.status_code == 409
        assert again.json()["error"]["detail"] == {"reason": "queue_item_gone"}
        assert [m[0] for m in _messages(test_db_session, conversation_id)] == ["user", "llm"]

    def test_a_queued_message_of_another_conversation_is_refused(
        self, client, mock_llm, test_db_session, engine
    ):
        one = _conversation(client, mock_llm)
        two = _conversation(client, mock_llm)
        _queue(client, one, Q1)

        response = client.post(
            f"/erudi/conversations/{two}/query", json={"question": "q", "queue_id": Q1}
        )

        assert response.status_code == 409
        assert _queue_rows(test_db_session, one) == [(Q1, 1, "q")]

    async def test_a_queued_message_gone_after_the_endpoint_looked_is_refused_in_the_stream(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """The settle (or another send) took the message between the
        endpoint's check and the turn: the stream refuses it, writing
        nothing, the thread untouched."""
        _answering(monkeypatch)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()

        events = _parse_ndjson(
            [
                chunk
                async for chunk in service.query_and_respond_stream(
                    conversation.id, ConversationQuery(question="q", queue_id=Q1)
                )
            ]
        )

        assert [e["t"] for e in events] == ["error", "done"]
        assert events[0]["refused"] == "queue_item_gone"
        assert events[-1]["user_message_id"] is None
        assert events[-1]["assistant_message_id"] is None
        assert _messages(test_db_session, conversation.id) == []
        assert await _thread(checkpointer, conversation.id) == []

    async def test_the_question_and_the_hand_off_are_written_together_or_not_at_all(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        """A failure after the queue row was deleted, before the commit:
        neither the consumption nor the question is written."""
        from src.domains.conversations.repository import MessageRepository

        _answering(monkeypatch)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        ConversationQueueService(test_db_session).add(conversation.id, Q1, "first")

        def failing(self, **kwargs):
            raise RuntimeError("disk gone")

        monkeypatch.setattr(MessageRepository, "create_message", failing)

        events = _parse_ndjson(
            [
                chunk
                async for chunk in service.query_and_respond_stream(
                    conversation.id, ConversationQuery(question="first", queue_id=Q1)
                )
            ]
        )

        assert [e["t"] for e in events] == ["error", "done"]
        assert events[-1]["user_message_id"] is None
        assert _messages(test_db_session, conversation.id) == []
        assert _queue_rows(test_db_session, conversation.id) == [(Q1, 1, "first")]

    def test_the_queue_row_is_deleted_before_the_question_is_inserted(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """The settle locks the queue rows before it writes any message: the
        hand-off takes the same order, so the two never wait in a cycle."""
        from src.domains.conversations.repository import MessageRepository

        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        ConversationQueueService(test_db_session).add(conversation.id, Q1, "first")
        calls: list = []
        real_consume = ConversationQueueRepository.consume
        real_create = MessageRepository.create_message

        def consume(self, *args):
            calls.append("consume")
            return real_consume(self, *args)

        def create(self, **kwargs):
            calls.append("insert")
            return real_create(self, **kwargs)

        monkeypatch.setattr(ConversationQueueRepository, "consume", consume)
        monkeypatch.setattr(MessageRepository, "create_message", create)

        service._persist_user_message(conversation.id, "first", TURN, Q1)

        assert calls == ["consume", "insert"]
        assert _messages(test_db_session, conversation.id) == [("user", "first", TURN)]
        assert _queue_rows(test_db_session, conversation.id) == []


# =====================================================================
# The settle: queued messages become sent messages, nothing runs
# =====================================================================


class TestSettle:
    def test_settling_puts_the_queued_messages_in_their_conversation(
        self, client, mock_llm, test_db_session, tmp_path, no_model
    ):
        image, document, only = tmp_path / "a.png", tmp_path / "doc.pdf", tmp_path / "only.pdf"
        conversation_id = _conversation(client, mock_llm)
        _queue(client, conversation_id, Q1, "first")
        _queue(
            client,
            conversation_id,
            Q2,
            "second",
            image_paths=[str(image)],
            attachments=[str(document)],
        )
        _queue(client, conversation_id, Q3, "", attachments=[str(only)])

        response = client.post("/erudi/conversations/queue/settle")

        assert response.status_code == 200
        assert response.json() == {"dumped": {str(conversation_id): 3}, "failed": []}
        assert _messages(test_db_session, conversation_id) == [
            ("user", "first", Q1),
            ("user", f"second {_image_marker(image)} {_file_marker(document)}", Q2),
            ("user", _file_marker(only), Q3),
        ]
        assert _queue_rows(test_db_session, conversation_id) == []
        # Nothing ran: no title either.
        conversation = client.get(f"/erudi/conversations/{conversation_id}").json()
        assert conversation["name"] == "New Conversation"

    async def test_the_thread_gets_the_plain_questions_with_their_ids(
        self, test_db_session, mock_llm, tmp_path, no_model
    ):
        """The documents are not read: the thread holds the typed text. Every
        row has its question in the thread under the same id; a message
        without text is the names of its attachments there."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")
        queue.add(conversation.id, Q2, "second", attachments=[str(tmp_path / "doc.pdf")])
        queue.add(
            conversation.id,
            Q3,
            "",
            image_paths=[str(tmp_path / "a.png")],
            attachments=[str(tmp_path / "only.pdf")],
        )

        dumped = (await queue.settle()).dumped

        assert dumped == {conversation.id: 3}
        thread = await _thread(checkpointer, conversation.id)
        assert [(m.type, m.content, m.id) for m in thread] == [
            ("human", "first", Q1),
            ("human", "second", Q2),
            ("human", "[Attached files, not read: only.pdf, a.png]", Q3),
        ]
        rows = test_db_session.query(Message).filter(Message.conversation_id == conversation.id)
        assert sorted(m.client_turn_id for m in rows) == sorted(m.id for m in thread)

    async def test_a_folder_with_nothing_left_shows_its_own_path(
        self, test_db_session, mock_llm, tmp_path, no_model
    ):
        """An item whose attachments list no file any more would make an
        empty row (which the table refuses): its own path shows instead, and
        the settle goes on."""
        empty = tmp_path / "empty-folder"
        empty.mkdir()
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "", attachments=[str(empty)])
        queue.add(conversation.id, Q2, "after")

        outcome = await queue.settle()

        assert outcome.dumped == {conversation.id: 2}
        assert outcome.failed == []
        assert _messages(test_db_session, conversation.id) == [
            ("user", _file_marker(empty), Q1),
            ("user", "after", Q2),
        ]
        thread = await _thread(checkpointer, conversation.id)
        assert thread[0].content == "[Attached files, not read: empty-folder]"

    async def test_a_stored_item_with_nothing_is_dropped_with_one_warning(
        self, test_db_session, mock_llm, caplog, no_model
    ):
        """Never through the API (a 422): a row written otherwise."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.add(
            ConversationQueueItem(id=Q1, conversation_id=conversation.id, position=1, question="  ")
        )
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q2, "after")

        with caplog.at_level(logging.WARNING):
            outcome = await queue.settle()

        assert outcome.dumped == {conversation.id: 1}
        assert _messages(test_db_session, conversation.id) == [("user", "after", Q2)]
        assert _queue_rows(test_db_session, conversation.id) == []
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "empty queued message" in warnings[0].getMessage()

    async def test_the_questions_follow_the_existing_exchanges(
        self, test_db_session, mock_llm, no_model
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.add_all(
            [
                Message(conversation_id=conversation.id, sender="user", content="q0"),
                Message(conversation_id=conversation.id, sender="llm", content="a0"),
            ]
        )
        test_db_session.commit()
        await _seed(
            checkpointer,
            str(conversation.id),
            [HumanMessage("q0", id="h0"), AIMessage("a0", id="a0")],
        )
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")
        queue.add(conversation.id, Q2, "second")

        await queue.settle()

        thread = await _thread(checkpointer, conversation.id)
        assert [(m.type, m.content) for m in thread] == [
            ("human", "q0"),
            ("ai", "a0"),
            ("human", "first"),
            ("human", "second"),
        ]
        assert [m[1] for m in _messages(test_db_session, conversation.id)] == [
            "q0",
            "a0",
            "first",
            "second",
        ]

    async def test_settling_twice_dumps_nothing_the_second_time(
        self, test_db_session, mock_llm, no_model
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")

        assert (await queue.settle()).dumped == {conversation.id: 1}
        assert (await queue.settle()).dumped == {}

        assert len(_messages(test_db_session, conversation.id)) == 1
        assert len(await _thread(checkpointer, conversation.id)) == 1

    def _two_conversations(self, test_db_session, mock_llm, checkpointer):
        service = ConversationService(test_db_session, checkpointer)
        failing = service.create_conversation(llm_id=mock_llm.id)
        other = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(failing.id, Q1, "first")
        queue.add(failing.id, Q2, "second")
        queue.add(other.id, Q3, "elsewhere")
        return queue, failing.id, other.id

    async def test_rows_that_cannot_be_written_take_the_thread_back(
        self, test_db_session, mock_llm, monkeypatch, caplog, no_model
    ):
        """The thread is written first, then the rows: when the rows fail,
        the questions just appended are removed from the thread, the
        messages stay queued, one ERROR names the conversation, and the
        other conversations are settled all the same."""
        checkpointer = InMemorySaver()
        queue, failing_id, other_id = self._two_conversations(
            test_db_session, mock_llm, checkpointer
        )
        real_write = ConversationQueueService._write

        def write(self, conversation_id, plan):
            if conversation_id == failing_id:
                raise RuntimeError("disk gone")
            return real_write(self, conversation_id, plan)

        monkeypatch.setattr(ConversationQueueService, "_write", write)
        with caplog.at_level(logging.ERROR):
            outcome = await queue.settle()

        assert outcome.dumped == {other_id: 1}
        assert outcome.failed == [failing_id]
        assert _messages(test_db_session, failing_id) == []
        assert [r[0] for r in _queue_rows(test_db_session, failing_id)] == [Q1, Q2]
        assert await _thread(checkpointer, failing_id) == []
        assert [m.id for m in await _thread(checkpointer, other_id)] == [Q3]
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert f"conversation {failing_id}" in errors[0]

        monkeypatch.setattr(ConversationQueueService, "_write", real_write)
        assert (await queue.settle()).dumped == {failing_id: 2}
        thread = await _thread(checkpointer, failing_id)
        assert [(m.content, m.id) for m in thread] == [("first", Q1), ("second", Q2)]

    async def test_a_thread_that_cannot_be_written_writes_no_row(
        self, test_db_session, mock_llm, monkeypatch, no_model
    ):
        checkpointer = InMemorySaver()
        queue, failing_id, other_id = self._two_conversations(
            test_db_session, mock_llm, checkpointer
        )
        real_append = agent_runner.AgentRunner.aappend_questions

        async def append(self, thread_id, questions):
            if thread_id == str(failing_id):
                raise RuntimeError("checkpointer gone")
            return await real_append(self, thread_id, questions)

        monkeypatch.setattr(agent_runner.AgentRunner, "aappend_questions", append)

        outcome = await queue.settle()

        assert outcome.dumped == {other_id: 1}
        assert outcome.failed == [failing_id]
        assert _messages(test_db_session, failing_id) == []
        assert [r[0] for r in _queue_rows(test_db_session, failing_id)] == [Q1, Q2]
        assert await _thread(checkpointer, failing_id) == []

    async def test_a_thread_left_ahead_is_repaired_by_the_next_settle(
        self, test_db_session, mock_llm, monkeypatch, caplog, no_model
    ):
        """The rows fail and the questions cannot be taken back either (one
        more ERROR): the messages stay queued, and the next settle writes
        the same ids again -- replaced in place in the thread, never twice."""
        checkpointer = InMemorySaver()
        queue, failing_id, _other_id = self._two_conversations(
            test_db_session, mock_llm, checkpointer
        )
        real_write = ConversationQueueService._write

        def write(self, conversation_id, plan):
            raise RuntimeError("disk gone")

        async def remove(self, thread_id, ids):
            raise RuntimeError("checkpointer gone")

        monkeypatch.setattr(ConversationQueueService, "_write", write)
        monkeypatch.setattr(agent_runner.AgentRunner, "aremove_questions", remove)
        with caplog.at_level(logging.ERROR):
            outcome = await queue.settle()

        assert failing_id in outcome.failed
        assert [m.id for m in await _thread(checkpointer, failing_id)] == [Q1, Q2]
        assert any(
            "could not be taken back" in r.getMessage()
            for r in caplog.records
            if r.levelno == logging.ERROR
        )

        monkeypatch.setattr(ConversationQueueService, "_write", real_write)
        assert (await queue.settle()).dumped[failing_id] == 2
        thread = await _thread(checkpointer, failing_id)
        assert [(m.content, m.id) for m in thread] == [("first", Q1), ("second", Q2)]
        assert [m[2] for m in _messages(test_db_session, failing_id)] == [Q1, Q2]

    async def test_without_a_checkpointer_the_settle_warns_once(
        self, test_db_session, mock_llm, caplog, no_model
    ):
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session)
        queue.add(conversation.id, Q1, "first")

        with caplog.at_level(logging.WARNING):
            outcome = await queue.settle()

        assert outcome.dumped == {conversation.id: 1}
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "checkpointer" in warnings[0]

    async def test_a_queued_message_already_sent_is_not_put_back_twice(
        self, test_db_session, mock_llm, no_model
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")
        queue.add(conversation.id, Q2, "second")
        test_db_session.add(
            Message(conversation_id=conversation.id, sender="user", content="x", client_turn_id=Q1)
        )
        test_db_session.commit()

        assert (await queue.settle()).dumped == {conversation.id: 1}

        assert _messages(test_db_session, conversation.id) == [
            ("user", "x", Q1),
            ("user", "second", Q2),
        ]
        assert _queue_rows(test_db_session, conversation.id) == []
        assert [m.id for m in await _thread(checkpointer, conversation.id)] == [Q2]

    async def test_an_ephemeral_conversation_s_queue_is_dropped_not_dumped(
        self, test_db_session, mock_llm, no_model
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id, ephemeral=True)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")

        assert (await queue.settle()).dumped == {}

        assert _messages(test_db_session, conversation.id) == []
        assert _queue_rows(test_db_session, conversation.id) == []
        assert await _thread(checkpointer, conversation.id) == []

    async def test_a_conversation_being_deleted_is_left_to_its_delete(
        self, test_db_session, mock_llm, no_model
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")

        async with conversation_turns.closing(conversation.id):
            assert (await queue.settle()).dumped == {}

        assert _messages(test_db_session, conversation.id) == []

    async def test_the_settle_waits_for_the_conversation_s_turn_in_flight(
        self, test_db_session, mock_llm, no_model
    ):
        """A reload stops the turn being answered; it writes its stopped
        answer after the stream ended, and the put-back messages land after
        it, never above it."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "queued")
        turn = conversation_turns.begin(conversation.id)

        settle = asyncio.create_task(queue.settle())
        await asyncio.sleep(0.1)
        assert not settle.done()
        assert _messages(test_db_session, conversation.id) == []
        test_db_session.add_all(
            [
                Message(conversation_id=conversation.id, sender="user", content="asked"),
                Message(conversation_id=conversation.id, sender="llm", content="stopped"),
            ]
        )
        test_db_session.commit()
        conversation_turns.end(conversation.id, turn)
        await asyncio.wait_for(settle, 5)

        assert [m[1] for m in _messages(test_db_session, conversation.id)] == [
            "asked",
            "stopped",
            "queued",
        ]

    async def test_the_settle_waits_sixty_seconds_for_open_turns(self):
        """Longer than a new turn's 15 s: a stopped turn closes its thread
        (bounded at 10 s) and writes its answer before the settle lands."""
        from src.domains.conversations import queue as queue_module
        from src.domains.conversations.turns import OPEN_WORK_WAIT_S

        assert queue_module.SETTLE_OPEN_WORK_WAIT_S == 60.0
        assert queue_module.SETTLE_OPEN_WORK_WAIT_S > OPEN_WORK_WAIT_S

    async def test_the_waits_of_several_conversations_do_not_add_up(
        self, test_db_session, mock_llm, monkeypatch, caplog, no_model
    ):
        """Two conversations, each with a turn that never ends: the settle
        waits for both at once (the second wait starts before the first one
        ends), one WARNING each, then writes."""
        from src.domains.conversations import queue as queue_module

        monkeypatch.setattr(queue_module, "SETTLE_OPEN_WORK_WAIT_S", 0.5)
        waits: list = []
        real_wait = conversation_turns._wait_bounded

        async def wait(conversation_id, earlier, timeout, turns_outcome):
            waits.append(("start", timeout))
            await real_wait(conversation_id, earlier, timeout, turns_outcome)
            waits.append(("end", timeout))

        monkeypatch.setattr(conversation_turns, "_wait_bounded", wait)
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        one = service.create_conversation(llm_id=mock_llm.id)
        two = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(one.id, Q1, "first")
        queue.add(two.id, Q2, "second")
        turns = [conversation_turns.begin(one.id), conversation_turns.begin(two.id)]
        try:
            with caplog.at_level(logging.WARNING):
                outcome = await queue.settle()
        finally:
            conversation_turns.end(one.id, turns[0])
            conversation_turns.end(two.id, turns[1])

        assert outcome.dumped == {one.id: 1, two.id: 1}
        assert waits == [("start", 0.5), ("start", 0.5), ("end", 0.5), ("end", 0.5)]
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2
        assert all("the settle of its queued messages goes on" in w for w in warnings)

    async def test_the_settle_runs_in_an_exclusive_section(
        self, test_db_session, mock_llm, monkeypatch, no_model
    ):
        """Like a take-back: a turn, a title or a compaction registered
        after it waits for it."""
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")
        kinds: list = []
        real = ConversationQueueService._settle_conversation

        async def settle_conversation(self, conversation_id):
            kinds.extend(conversation_turns._open.get(conversation_id, {}).values())
            return await real(self, conversation_id)

        monkeypatch.setattr(ConversationQueueService, "_settle_conversation", settle_conversation)

        await queue.settle()

        assert kinds == ["exclusive"]

    async def test_a_query_sent_after_the_settle_is_answered_after_the_settled_messages(
        self, test_db_session, mock_llm, monkeypatch, engine
    ):
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        queue = ConversationQueueService(test_db_session, checkpointer)
        queue.add(conversation.id, Q1, "first")
        queue.add(conversation.id, Q2, "second")
        await queue.settle()
        seen: list = []

        class _Capturing(ToolableFakeChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                seen.append([(m.type, m.content) for m in messages if m.type != "system"])
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        monkeypatch.setattr(
            agent_runner,
            "build_chat_model",
            lambda llm, **kw: _Capturing(messages=iter([AIMessage(content="Both.")])),
        )

        _ = [
            chunk
            async for chunk in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="third")
            )
        ]

        assert seen[-1] == [("human", "first"), ("human", "second"), ("human", "third")]
        assert [m[1] for m in _messages(test_db_session, conversation.id)] == [
            "first",
            "second",
            "third",
            "Both.",
        ]


# =====================================================================
# The backend's own start never settles
# =====================================================================


class TestBackendStart:
    async def test_the_startup_sweep_leaves_the_queue_alone(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """The Settings engine switch restarts the backend while the window
        lives: its queue must be found intact, never put back."""
        from src.domains.conversations import ephemeral
        from tests.test_ephemeral_conversations import _Unclosable

        async def no_orphans(db, checkpointer):
            return 0

        monkeypatch.setattr(ephemeral, "purge_orphan_threads", no_orphans)
        monkeypatch.setattr(ephemeral, "SessionLocal", lambda: _Unclosable(test_db_session))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        test_db_session.commit()
        ConversationQueueService(test_db_session).add(conversation.id, Q1, "first")

        await ephemeral.sweep_at_start(InMemorySaver())

        assert _queue_rows(test_db_session, conversation.id) == [(Q1, 1, "first")]
        assert _messages(test_db_session, conversation.id) == []

    @pytest.mark.unit
    async def test_the_lifespan_never_settles(self, monkeypatch):
        from fastapi import FastAPI

        from src.core import api
        from tests.test_lifespan_phases import _FakeCheckpointerCM, _FakeEngine, _no_sweep

        settled: list = []

        async def settle(self):
            settled.append(True)
            return {}

        async def _fake_populate():
            return {}

        handle = SimpleNamespace(
            sqlalchemy_url="postgresql+psycopg://x/erudi",
            psycopg_url="postgresql://x/erudi",
        )
        monkeypatch.setattr(ConversationQueueService, "settle", settle)
        monkeypatch.setattr(api, "start_postgres", lambda *_: handle)
        monkeypatch.setattr(api, "stop_postgres", lambda *_: None)
        monkeypatch.setattr(api, "init_database", lambda *_: None)
        monkeypatch.setattr(api, "run_migrations", lambda *_: None)
        monkeypatch.setattr(api, "init_kb_store", lambda *_: None)
        monkeypatch.setattr(api, "close_kb_store", lambda *_a, **_k: None)
        monkeypatch.setattr(api, "open_checkpointer", lambda *_: _FakeCheckpointerCM())
        monkeypatch.setattr(api, "sweep_at_start", _no_sweep)
        monkeypatch.setattr(api, "purge_at_shutdown", _no_sweep)
        monkeypatch.setattr(api, "startup_populate_database", _fake_populate)
        monkeypatch.setattr(api, "BaseEngine", SimpleNamespace(get_engine=lambda: _FakeEngine()))
        monkeypatch.setattr(config, "LLM_Engine", None, raising=False)

        async with api.lifespan(FastAPI()):
            pass

        assert settled == []
