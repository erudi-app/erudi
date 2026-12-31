"""Messages slipped into an answer: the conversation's queue and rows (#798).

A message sent while an answer is written slips in at the answer's next tool
boundary: it leaves the queue and becomes a user row of the conversation in
one transaction (its record, its notices in its trace, its ``queue_id`` as
its turn name), then a user message of its own in the thread, and the stream
names it (``user_injected``). Only the messages sent while THIS answer is
written slip in, in the order sent: what was queued when the turn's question
was committed stays its own turn, and nothing overtakes it. The take locks
each queue row and stops at the first one edited or removed since it was
read; a lock or a connection busy past its wait takes nothing, in silence,
and the next boundary tries again.

Run against the real throwaway cluster: the turn's tests on the test
session's connection (the drain's sessions join it), the lock and pool tests
on rows committed for real and deleted afterwards.
"""

from __future__ import annotations

import asyncio
import uuid
import logging
import threading
import time
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from pydantic import Field
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
from src.agents.kb_mode import TurnPlan
from src.agents.tools import calculator
from src.core import config
from src.database import core
from src.domains.conversations.attachments import AttachmentKeeper, attachments_folder
from src.domains.conversations.mid_turn import ConversationMidTurn
from src.domains.conversations.queue import ConversationQueueService
from src.domains.conversations.regenerate import question_record
from src.domains.conversations.repository import ConversationQueueRepository
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from src.domains.conversations.turns import TurnStop
from src.entities.Conversation import Conversation
from src.entities.ConversationQueueItem import ConversationQueueItem
from src.launcher.postgres_settings import DRAIN_POOL_TIMEOUT_SECONDS
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_keep import _WindowEngine
from tests.test_conversations import _parse_ndjson
from tests.test_turn_lifecycle import TURN_1, TURN_2, _thread, settle_checkpoint_prunes

pytestmark = pytest.mark.integration

CALL = {"name": "calculator", "args": {"expression": "6*7"}, "id": "abcdefghi"}
G1 = "11111111-1111-4111-8111-111111111111"
G2 = "22222222-2222-4222-8222-222222222222"
G0 = "00000000-0000-4000-8000-000000000000"


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    _WindowEngine.window = None
    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    yield
    _WindowEngine._last_used = None


@pytest.fixture
def drain(test_db_session, monkeypatch):
    """The drain's sessions, on the test session's connection: each joins
    its transaction as a savepoint, so what it commits is the test's."""
    factory = sessionmaker(
        bind=test_db_session.connection(), join_transaction_mode="create_savepoint"
    )
    monkeypatch.setattr(core, "drain_session_factory", lambda: factory)
    return factory


@pytest.fixture
def tools_turn(monkeypatch):
    """Turns that carry the calculator, on a model without vision."""

    def plan(llm, **kwargs):
        return TurnPlan(
            system_prompt="s",
            tools=[calculator],
            kb_context_block=None,
            kb_language_line="",
            context=None,
        )

    monkeypatch.setattr(conversation_services, "plan_turn", plan)
    monkeypatch.setattr(conversation_services, "detect_supports_vision", lambda link: False)


class _Scripted(ToolableFakeChatModel):
    """Answers each call from ``messages``; runs ``hooks[i]`` (a callable)
    before the i-th call -- what the renderer does meanwhile; records every
    request."""

    hooks: dict = Field(default_factory=dict)
    requests: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        index = len(self.requests)
        self.requests.append(list(messages))
        hook = self.hooks.get(index)
        if hook is not None:
            hook()
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _model(monkeypatch, replies, hooks=None):
    model = _Scripted(messages=iter(replies), hooks=hooks or {})
    monkeypatch.setattr(agent_runner, "build_chat_model", lambda llm, **kw: model)
    return model


def _tool_then(answer="Done."):
    return [AIMessage("", tool_calls=[CALL]), AIMessage(answer)]


async def _send(service, conversation_id, question="q", **payload):
    events = _parse_ndjson(
        [
            chunk
            async for chunk in service.query_and_respond_stream(
                conversation_id,
                ConversationQuery(question=question, client_turn_id=TURN_1, **payload),
            )
        ]
    )
    await settle_checkpoint_prunes()
    return events


def _rows(service, conversation_id):
    return service.message_repo.get_messages_by_conversation(conversation_id)


def _queued(test_db_session, conversation_id) -> list:
    return [i.id for i in ConversationQueueRepository(test_db_session).list_for(conversation_id)]


def _setup(test_db_session, mock_llm, checkpointer=None):
    from langgraph.checkpoint.memory import InMemorySaver

    checkpointer = checkpointer or InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id)
    queue = ConversationQueueService(test_db_session, checkpointer)
    return service, conversation, queue, checkpointer


# =====================================================================
# A message sent while the answer is written
# =====================================================================


async def test_a_message_sent_during_the_answer_slips_in_as_an_ordinary_row(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn
):
    service, conversation, queue, checkpointer = _setup(test_db_session, mock_llm)
    model = _model(
        monkeypatch,
        _tool_then(),
        {0: lambda: queue.add(conversation.id, G1, "and also 2+2?")},
    )

    events = await _send(service, conversation.id)

    rows = _rows(service, conversation.id)
    assert [(r.sender, r.content) for r in rows] == [
        ("user", "q"),
        ("user", "and also 2+2?"),
        ("llm", "Done."),
    ]
    slipped = rows[1]
    assert slipped.client_turn_id == G1
    assert slipped.attachments == question_record("and also 2+2?", 0, [], [])
    assert slipped.trace is None
    # Nothing marks it: its record is a send's, and the answer's trace does
    # not carry the event.
    assert not any(e.get("t") == "user_injected" for e in rows[2].trace or [])
    (injected,) = [e for e in events if e["t"] == "user_injected"]
    assert injected["items"] == [
        {
            "queue_id": G1,
            "user_message_id": slipped.id,
            "content": "and also 2+2?",
            "notices": [],
        }
    ]
    assert _queued(test_db_session, conversation.id) == []
    assert [m.type for m in model.requests[1] if m.type != "system"] == [
        "human",
        "ai",
        "tool",
        "human",
    ]
    thread = await _thread(checkpointer, conversation.id)
    assert [m.id for m in thread][3] == G1
    done = events[-1]
    assert done["user_message_id"] == rows[0].id and done["assistant_message_id"] == rows[2].id


async def test_two_messages_slip_in_as_two_rows_in_the_order_sent(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn
):
    service, conversation, queue, checkpointer = _setup(test_db_session, mock_llm)

    def send_two():
        queue.add(conversation.id, G1, "first")
        queue.add(conversation.id, G2, "second")

    _model(monkeypatch, _tool_then(), {0: send_two})

    events = await _send(service, conversation.id)

    rows = _rows(service, conversation.id)
    assert [r.content for r in rows] == ["q", "first", "second", "Done."]
    assert [r.client_turn_id for r in rows[1:3]] == [G1, G2]
    (injected,) = [e for e in events if e["t"] == "user_injected"]
    assert [i["user_message_id"] for i in injected["items"]] == [rows[1].id, rows[2].id]
    assert [m.id for m in await _thread(checkpointer, conversation.id)][3:5] == [G1, G2]


async def test_a_message_queued_before_the_turn_stays_its_own_turn(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn
):
    """Queued before the question was committed (behind another
    conversation's answer): never slipped in, and the one sent during the
    answer waits behind it."""
    service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    queue.add(conversation.id, G0, "sent before")
    model = _model(
        monkeypatch, _tool_then(), {0: lambda: queue.add(conversation.id, G1, "sent during")}
    )

    events = await _send(service, conversation.id)

    assert not any(e["t"] == "user_injected" for e in events)
    assert [r.content for r in _rows(service, conversation.id)] == ["q", "Done."]
    assert _queued(test_db_session, conversation.id) == [G0, G1]
    assert model.requests[1][-1].type == "tool"


async def test_the_turn_that_sends_a_queued_message_takes_only_what_follows_it(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn
):
    """The hand-off consumes its own queued message; one sent during its
    answer slips in."""
    service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    queue.add(conversation.id, G0, "q")
    _model(monkeypatch, _tool_then(), {0: lambda: queue.add(conversation.id, G1, "during")})

    await _send(service, conversation.id, queue_id=G0)

    assert [r.content for r in _rows(service, conversation.id)] == ["q", "during", "Done."]
    assert _queued(test_db_session, conversation.id) == []


async def test_a_turn_without_a_tool_step_leaves_the_queue_alone(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn
):
    service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    _model(
        monkeypatch,
        [AIMessage("Answer.")],
        {0: lambda: queue.add(conversation.id, G1, "next")},
    )

    events = await _send(service, conversation.id)

    assert not any(e["t"] == "user_injected" for e in events)
    assert _queued(test_db_session, conversation.id) == [G1]


async def test_a_regenerated_answer_takes_only_what_is_sent_during_it(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn
):
    service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    _model(monkeypatch, [AIMessage("First.")])
    await _send(service, conversation.id)
    question = _rows(service, conversation.id)[0]
    queue.add(conversation.id, G0, "before the regenerate")
    _model(monkeypatch, _tool_then(), {0: lambda: queue.add(conversation.id, G1, "during")})

    events = _parse_ndjson(
        [
            chunk
            async for chunk in service.query_and_respond_stream(
                conversation.id,
                ConversationQuery(
                    question="",
                    regenerate=True,
                    regenerate_user_message_id=question.id,
                    client_turn_id=TURN_2,
                ),
            )
        ]
    )
    await settle_checkpoint_prunes()

    assert not any(e["t"] == "user_injected" for e in events)
    assert _queued(test_db_session, conversation.id) == [G0, G1]


async def test_what_the_model_will_not_get_is_noticed_on_the_slipped_row(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn, tmp_path
):
    """An image on a model without vision, a document gone: the notices of
    a send, in the row's trace and on the event."""
    from PIL import Image

    image = tmp_path / "photo.png"
    Image.new("RGB", (4, 4), "red").save(image)
    gone = str(tmp_path / "gone.txt")
    service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    model = _model(
        monkeypatch,
        _tool_then(),
        {
            0: lambda: queue.add(
                conversation.id, G1, "look", image_paths=[str(image)], attachments=[gone]
            )
        },
    )

    events = await _send(service, conversation.id)

    notices = [
        {"kind": "images_ignored", "params": {}},
        {
            "kind": "attachments_unreadable",
            "params": {"files": [{"name": "gone.txt", "reason": "missing"}]},
        },
    ]
    slipped = _rows(service, conversation.id)[1]
    assert slipped.trace == [{"t": "notice", **notice} for notice in notices]
    assert slipped.content.startswith("look [image_path:")
    # The image is the conversation's copy; the document that is gone, its path.
    folder = attachments_folder(
        service.conversation_repo.get_conversation_by_id(conversation.id).workdir_id
    )
    assert slipped.attachments["image_paths"] == [str(folder / "photo.png")]
    assert slipped.attachments["attachments"] == [gone]
    (injected,) = [e for e in events if e["t"] == "user_injected"]
    assert injected["items"][0]["notices"] == notices
    assert injected["items"][0]["content"] == slipped.content
    # The model got the image's marker (no vision), its words after the
    # unreadable document's absence.
    sent = model.requests[1][-1]
    assert "look" in str(sent.content)


# =====================================================================
# The source: what it reads, what it takes
# =====================================================================


def _source(conversation_id, factory, queued_before=frozenset(), stop=None):
    return ConversationMidTurn(
        conversation_id,
        queued_before,
        stop or TurnStop(),
        False,
        sessions=factory,
        keeper=AttachmentKeeper(str(uuid.uuid4()), ephemeral=False),
    )


async def test_nothing_is_read_once_the_backend_is_stopping(test_db_session, mock_llm, drain):
    _service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    queue.add(conversation.id, G1, "late")

    assert await _source(conversation.id, drain, stop=TurnStop(requested=True)).read() == []
    assert [c.queue_id for c in await _source(conversation.id, drain).read()] == [G1]


async def test_a_message_edited_since_it_was_read_is_not_taken_nor_what_follows(
    test_db_session, mock_llm, drain
):
    service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    queue.add(conversation.id, G1, "first")
    queue.add(conversation.id, G2, "second")
    source = _source(conversation.id, drain)
    candidates = await source.read()

    queue.update(G1, {"question": "first, edited"})
    assert await source.take(candidates) == []

    assert _queued(test_db_session, conversation.id) == [G1, G2]
    assert _rows(service, conversation.id) == []


async def test_the_take_stops_at_the_first_message_removed_since(test_db_session, mock_llm, drain):
    service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    for queue_id, question in ((G0, "a"), (G1, "b"), (G2, "c")):
        queue.add(conversation.id, queue_id, question)
    source = _source(conversation.id, drain)
    candidates = await source.read()

    assert queue.remove(G1) is True
    taken = await source.take(candidates)

    assert [m.queue_id for m in taken] == [G0]
    assert [r.content for r in _rows(service, conversation.id)] == ["a"]
    assert _queued(test_db_session, conversation.id) == [G2]
    # A DELETE after the take finds nothing: the message slipped in.
    assert queue.remove(G0) is False


# =====================================================================
# Locks and the connection: rows committed for real
# =====================================================================


@pytest.fixture
def committed(test_db_engine):
    """A conversation and its queued message committed for real (the lock
    and the pool are tested across connections), deleted afterwards."""
    sessions = sessionmaker(bind=test_db_engine)
    with sessions() as db:
        conversation = Conversation(name="drain lock test")
        db.add(conversation)
        db.flush()
        ConversationQueueRepository(db).add(conversation.id, G1, "slip me")
        db.commit()
        conversation_id = conversation.id
    yield SimpleNamespace(conversation_id=conversation_id, sessions=sessions)
    with sessions() as db:
        db.query(Conversation).filter(Conversation.id == conversation_id).delete()
        db.commit()


def _queued_committed(committed) -> list:
    with committed.sessions() as db:
        return [i.id for i in ConversationQueueRepository(db).list_for(committed.conversation_id)]


async def test_a_row_lock_held_past_the_wait_skips_the_boundary_in_silence(
    committed, test_db_engine, caplog
):
    source = _source(committed.conversation_id, committed.sessions)
    candidates = await source.read()
    holder = test_db_engine.connect()
    transaction = holder.begin()
    holder.execute(text("SELECT id FROM conversation_queue WHERE id = :id FOR UPDATE"), {"id": G1})
    try:
        started = time.monotonic()
        with caplog.at_level(logging.INFO):
            assert await source.take(candidates) == []
        waited = time.monotonic() - started
    finally:
        transaction.rollback()
        holder.close()

    assert DRAIN_POOL_TIMEOUT_SECONDS - 0.5 <= waited < DRAIN_POOL_TIMEOUT_SECONDS + 3
    assert _queued_committed(committed) == [G1]
    (record,) = [r for r in caplog.records if "skipped" in r.getMessage()]
    assert record.levelno == logging.INFO and record.getMessage().isascii()
    # The next boundary takes it.
    taken = await source.take(await source.read())
    assert [m.queue_id for m in taken] == [G1]
    assert _queued_committed(committed) == []


async def test_a_busy_connection_skips_the_boundary_in_silence(committed, pg_test_cluster, caplog):
    engine = create_engine(
        pg_test_cluster.sqlalchemy_url,
        pool_size=1,
        max_overflow=0,
        pool_timeout=DRAIN_POOL_TIMEOUT_SECONDS,
    )
    source = _source(committed.conversation_id, sessionmaker(bind=engine))
    try:
        candidates = await _source(committed.conversation_id, committed.sessions).read()
        held = engine.connect()
        try:
            with caplog.at_level(logging.INFO):
                assert await source.take(candidates) == []
                assert await source.read() == []
        finally:
            held.close()
        assert [m.queue_id for m in await source.take(candidates)] == [G1]
    finally:
        engine.dispose()

    skipped = [r for r in caplog.records if "skipped" in r.getMessage()]
    assert len(skipped) == 2 and all(r.levelno == logging.INFO for r in skipped)


async def test_a_delete_during_the_take_waits_for_it_and_finds_the_message_gone(
    committed, monkeypatch
):
    """The renderer's DELETE (Stop, a click) and the take serialize on the
    queue row's lock: whichever is second finds the outcome of the first."""
    source = _source(committed.conversation_id, committed.sessions)
    candidates = await source.read()
    locked = threading.Event()
    proceed = threading.Event()
    original = ConversationQueueRepository.take_unchanged

    def pausing(self, *args, **kwargs):
        outcome = original(self, *args, **kwargs)
        locked.set()
        proceed.wait(10)
        return outcome

    monkeypatch.setattr(ConversationQueueRepository, "take_unchanged", pausing)
    take = asyncio.create_task(source.take(candidates))
    assert await asyncio.to_thread(locked.wait, 10)

    def delete():
        with committed.sessions() as db:
            return ConversationQueueService(db).remove(G1)

    deleting = asyncio.create_task(asyncio.to_thread(delete))
    await asyncio.sleep(0.3)
    assert not deleting.done()
    proceed.set()

    assert [m.queue_id for m in await take] == [G1]
    assert await deleting is False
    with committed.sessions() as db:
        assert db.get(ConversationQueueItem, G1) is None


async def test_a_skill_named_in_a_message_that_slips_in_goes_with_it(
    test_db_session, mock_llm, drain
):
    """#542: the model reads the skill, the row holds what was typed."""
    _service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    queue.add(conversation.id, G0, "/skill-creator for my reports")

    (candidate,) = await _source(conversation.id, drain).read()

    assert candidate.content.startswith("[Skill the user chose: skill-creator]")
    assert candidate.content.endswith("\n\n/skill-creator for my reports")
    assert candidate.facts.content == "/skill-creator for my reports"


async def test_a_message_that_cannot_be_prepared_waits_for_its_own_turn(
    test_db_session, mock_llm, drain, monkeypatch, caplog
):
    _service, conversation, queue, _ = _setup(test_db_session, mock_llm)
    queue.add(conversation.id, G0, "fine")
    queue.add(conversation.id, G1, "breaks")
    queue.add(conversation.id, G2, "after it")
    real = conversation_services.build_user_message

    def failing(text, images):
        if "breaks" in text:
            raise RuntimeError("cannot build")
        return real(text, images)

    monkeypatch.setattr(conversation_services, "build_user_message", failing)

    source = _source(conversation.id, drain)
    with caplog.at_level(logging.DEBUG):
        candidates = await source.read()
        # The next boundary tries it again, and says nothing more of it.
        again = await source.read()

    assert [c.queue_id for c in candidates] == [G0]
    assert [c.queue_id for c in again] == [G0]
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and warnings[0].exc_info is not None
    assert "could not be prepared" in warnings[0].getMessage()


async def test_an_ephemeral_conversation_s_message_slips_in_and_its_queue_goes_with_it(
    test_db_session, mock_llm, monkeypatch, drain, tools_turn
):
    """Its queue is mirrored like any other: a message sent during its
    answer slips in, and what is still queued goes with the conversation."""
    from langgraph.checkpoint.memory import InMemorySaver

    checkpointer = InMemorySaver()
    service = ConversationService(test_db_session, checkpointer)
    conversation = service.create_conversation(llm_id=mock_llm.id, ephemeral=True)
    queue = ConversationQueueService(test_db_session, checkpointer)

    def sent_meanwhile():
        queue.add(conversation.id, G1, "slips in")

    _model(monkeypatch, _tool_then(), {0: sent_meanwhile})
    await _send(service, conversation.id)
    queue.add(conversation.id, G2, "still queued")

    assert [r.content for r in _rows(service, conversation.id)] == ["q", "slips in", "Done."]
    await service.delete_conversation(conversation.id)
    assert test_db_session.get(ConversationQueueItem, G2) is None
