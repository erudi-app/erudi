"""Comprehensive tests for conversations domain (chat management).

Tests cover:
- Repository layer (conversations and messages CRUD)
- Service layer (chat logic, streaming, title generation with mocked engine)
- Endpoint layer (REST API with streaming responses)

All LLM_Engine operations are mocked for fast, isolated testing.
"""

import json

import pytest
from unittest.mock import patch
from fastapi import status

from tests._helpers import ToolableFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as agent_runner
from src.core import config
from src.engines.base_engine import BaseEngine
from src.domains.conversations.repository import ConversationRepository, MessageRepository
from src.domains.conversations.services import (
    ConversationService,
    _sanitize_title,
    _cap_trace,
    _ndjson,
    TRACE_MAX_BYTES,
)
from src.utils.kb_utils import KbExcerpt
from src.agents.answer_notices import notice_text
from src.agents.curated_turns import curated_text
from src.agents.runner import ERROR_SENTINEL
from src.domains.conversations.attachments import attachments_folder
from src.domains.conversations.schemas import ConversationQuery

# ERROR sentinel (hardcoded on purpose: the tests pin the wire/DB contract, not
# the constant's name).
_SENTINEL = "[ERROR_MESSAGE_SYSTEM]"


def _parse_ndjson(body):
    """Parse an NDJSON stream body (a str or a list of yielded chunks) into a
    list of event dicts. Each non-empty line must be a complete JSON object."""
    if isinstance(body, (list, tuple)):
        body = "".join(body)
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def _is_done(event):
    """The terminal ``done`` event: the ids of the turn's two rows (each null
    when that row was not written), nothing else."""
    return event.get("t") == "done" and set(event) == {
        "t",
        "user_message_id",
        "assistant_message_id",
    }


def _after_turn(events):
    """The events after the leading ``turn`` event (the question is
    persisted), which every turn that persisted its question opens with."""
    assert events[0]["t"] == "turn"
    return events[1:]


def _answer_text(body):
    """Concatenate the ``answer`` event text from an NDJSON stream body."""
    return "".join(e["text"] for e in _parse_ndjson(body) if e.get("t") == "answer")


class _FakeEngine(BaseEngine):
    """Engine stub exposing generation_guard without spawning a real model.

    Inherits the ``BaseEngine.model_supports_vision`` default, so
    ``detect_supports_vision`` resolves to ``None`` (unknown capability).
    """


# Exact user-facing line prepended when the current turn carries images but the
# model is not positively vision-capable (#212). Hardcoded on purpose: the test
# pins the wire/persistence contract, not the constant's name.
_VISION_NOTICE = "*This model doesn't support images — your image was ignored.*\n\n"


def _long_text(n):
    """Return exactly ``n`` characters of space-separated words, ending on a letter."""
    return ("lorem ipsum dolor " * (n // 18 + 1))[: n - 1] + "x"


def _fake_chat_model(*texts):
    """Return a ``build_chat_model`` replacement yielding a scripted fake model.

    ``GenericFakeChatModel`` streams the content word-by-word, so assertions
    compare the concatenated stream (the text/plain wire contract), not the
    original token list.
    """
    msgs = [AIMessage(content=t) for t in texts]
    return lambda llm, **kw: ToolableFakeChatModel(messages=iter(msgs))


# ============ Repository Tests ============


class TestConversationRepository:
    """Test suite for ConversationRepository database operations."""

    def test_create_conversation(self, test_db_session, mock_llm):
        """Test conversation creation in database.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        repo = ConversationRepository(test_db_session)

        conversation = repo.create_conversation(
            llm_id=mock_llm.id, name="Test Chat", temperature=0.7, top_p=0.9, max_tokens=1024
        )

        assert conversation.id is not None
        assert conversation.name == "Test Chat"
        assert conversation.llm_id == mock_llm.id
        assert conversation.temperature == 0.7
        assert conversation.top_p == 0.9
        assert conversation.max_tokens == 1024

    def test_get_all_conversations(self, test_db_session, mock_llm):
        """Test retrieving all conversations.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        repo = ConversationRepository(test_db_session)

        # Create multiple conversations
        repo.create_conversation(
            llm_id=mock_llm.id, name="Chat 1", temperature=0.5, top_p=0.8, max_tokens=512
        )
        repo.create_conversation(
            llm_id=mock_llm.id, name="Chat 2", temperature=0.7, top_p=0.9, max_tokens=1024
        )

        conversations = repo.get_all_conversations()

        assert len(conversations) == 2
        assert conversations[0].name == "Chat 1"
        assert conversations[1].name == "Chat 2"

    def test_get_conversation_by_id(self, test_db_session, mock_llm):
        """Test retrieving specific conversation by ID.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        repo = ConversationRepository(test_db_session)

        created = repo.create_conversation(
            llm_id=mock_llm.id, name="Test", temperature=0.5, top_p=0.8, max_tokens=512
        )
        retrieved = repo.get_conversation_by_id(created.id)

        assert retrieved.id == created.id
        assert retrieved.name == "Test"

    def test_get_conversation_by_id_not_found(self, test_db_session):
        """Test 404 error when conversation doesn't exist.

        Args:
            test_db_session: Database session fixture.
        """
        repo = ConversationRepository(test_db_session)

        with pytest.raises(Exception) as exc_info:
            repo.get_conversation_by_id(999)

        assert exc_info.value.status_code == status.HTTP_404_NOT_FOUND

    def test_update_conversation(self, test_db_session, mock_llm):
        """Test updating conversation properties.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        repo = ConversationRepository(test_db_session)

        conversation = repo.create_conversation(
            llm_id=mock_llm.id, name="Original", temperature=0.5, top_p=0.8, max_tokens=512
        )

        updated = repo.update_conversation(
            conversation_id=conversation.id, name="Updated", temperature=0.9
        )

        assert updated.name == "Updated"
        assert updated.temperature == 0.9
        assert updated.top_p == 0.8  # Unchanged

    def test_delete_conversation(self, test_db_session, mock_llm):
        """Test conversation deletion.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        repo = ConversationRepository(test_db_session)

        conversation = repo.create_conversation(
            llm_id=mock_llm.id, name="To Delete", temperature=0.5, top_p=0.8, max_tokens=512
        )

        repo.delete_conversation(conversation.id)

        with pytest.raises(Exception):
            repo.get_conversation_by_id(conversation.id)


class TestMessageRepository:
    """Test suite for MessageRepository database operations."""

    def test_create_message(self, test_db_session, mock_llm):
        """Test message creation in database.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        conv_repo = ConversationRepository(test_db_session)
        msg_repo = MessageRepository(test_db_session)

        conversation = conv_repo.create_conversation(
            llm_id=mock_llm.id, name="Test", temperature=0.5, top_p=0.8, max_tokens=512
        )

        message = msg_repo.create_message(
            conversation_id=conversation.id, sender="user", content="Hello AI"
        )

        assert message.id is not None
        assert message.conversation_id == conversation.id
        assert message.sender == "user"
        assert message.content == "Hello AI"
        assert message.starred == 0

    def test_get_messages_by_conversation_id(self, test_db_session, mock_llm):
        """Test retrieving all messages for a conversation.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        conv_repo = ConversationRepository(test_db_session)
        msg_repo = MessageRepository(test_db_session)

        conversation = conv_repo.create_conversation(
            llm_id=mock_llm.id, name="Test", temperature=0.5, top_p=0.8, max_tokens=512
        )

        msg_repo.create_message(conversation.id, "Question 1", "user")
        msg_repo.create_message(conversation.id, "Answer 1", "llm")
        msg_repo.create_message(conversation.id, "Question 2", "user")

        messages = msg_repo.get_messages_by_conversation(conversation.id)

        assert len(messages) == 3
        assert messages[0].sender == "user"
        assert messages[1].sender == "llm"
        assert messages[2].content == "Question 2"

    def test_star_message(self, test_db_session, mock_llm):
        """Test starring/bookmarking a message.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        conv_repo = ConversationRepository(test_db_session)
        msg_repo = MessageRepository(test_db_session)

        conversation = conv_repo.create_conversation(
            llm_id=mock_llm.id, name="Test", temperature=0.5, top_p=0.8, max_tokens=512
        )
        message = msg_repo.create_message(conversation.id, "Important answer", "llm")

        msg_repo.star_message(message.id)
        test_db_session.refresh(message)

        assert message.starred == 1

    def test_unstar_message(self, test_db_session, mock_llm):
        """Test unstarring a message.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        conv_repo = ConversationRepository(test_db_session)
        msg_repo = MessageRepository(test_db_session)

        conversation = conv_repo.create_conversation(
            llm_id=mock_llm.id, name="Test", temperature=0.5, top_p=0.8, max_tokens=512
        )
        message = msg_repo.create_message(conversation.id, "Answer", "llm")

        # Star then unstar
        msg_repo.star_message(message.id)
        msg_repo.unstar_message(message.id)
        test_db_session.refresh(message)

        assert message.starred == 0


# ============ Service Tests ============


class TestConversationService:
    """Test suite for ConversationService business logic with mocked engine."""

    def test_create_conversation_service(self, test_db_session, mock_llm):
        """Test conversation creation via service layer.

        Args:
            test_db_session: Database session fixture.
            mock_llm: LLM entity fixture.
        """
        service = ConversationService(test_db_session)

        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.6, top_p=0.85, max_tokens=2048
        )

        assert conversation.name  # Auto-generated
        assert conversation.llm_id == mock_llm.id
        assert conversation.llm_id == mock_llm.id

    async def test_delete_conversation_service(self, test_db_session, mock_llm):
        """Test conversation deletion via service (now async; purges checkpointer)."""
        service = ConversationService(test_db_session)

        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.5, top_p=0.8, max_tokens=512
        )

        await service.delete_conversation(conversation.id)

        # Verify deleted
        with pytest.raises(Exception):
            service.conversation_repo.get_conversation_by_id(conversation.id)

    async def test_generate_title_stream(self, test_db_session, mock_llm, monkeypatch):
        """Title generation streams via a stateless one-shot model."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("AI Basics"))
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.5, top_p=0.8, max_tokens=512
        )

        result = [t async for t in service.generate_title_stream(conversation.id, "What is AI?")]

        assert "".join(result) == "AI Basics"
        updated_conv = service.conversation_repo.get_conversation_by_id(conversation.id)
        assert updated_conv.name == "AI Basics"

    async def test_a_title_never_replaces_a_name_the_user_gave_meanwhile(
        self, test_db_session, mock_llm, monkeypatch
    ):
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(llm_id=mock_llm.id)

        async def oneshot(**_kwargs):
            conversation.name = "My own name"
            test_db_session.commit()
            yield "Made Up Title"

        monkeypatch.setattr(service.runner, "astream_oneshot", oneshot)
        question = "Explain volcanoes to me"
        shown = [t async for t in service.generate_title_stream(conversation.id, question)]
        # Nor is it shown in the sidebar.
        assert shown == []
        test_db_session.refresh(conversation)
        assert conversation.name == "My own name"

    async def test_generate_title_prompt_instructs_conversation_language(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """The title prompt tells the model to title in the USER's language.

        Without the instruction, French conversations get English titles
        ("Pomme Count", "Aster X2 Max Capacity") — #303. The capturing fake
        records the exact messages sent to the model so the assertion pins the
        prompt content, not the sanitized output.
        """
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        captured = {}

        class _CapturingFake(ToolableFakeChatModel):
            def _stream(self, messages, stop=None, run_manager=None, **kwargs):
                captured["messages"] = messages
                return super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)

        monkeypatch.setattr(
            agent_runner,
            "build_chat_model",
            lambda llm, **kw: _CapturingFake(
                messages=iter([AIMessage(content="Compte De Pommes")])
            ),
        )
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.5, top_p=0.8, max_tokens=512
        )

        async for _ in service.generate_title_stream(
            conversation.id, "Combien de pommes me reste-t-il ?"
        ):
            pass

        prompt = "\n".join(str(m.content) for m in captured["messages"])
        assert "same language as the user's message" in prompt

    async def test_generate_title_stream_empty_question(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """Empty question short-circuits to the default title (no streaming)."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.5, top_p=0.8, max_tokens=512
        )

        async for _ in service.generate_title_stream(conversation.id, ""):
            pass

        updated_conv = service.conversation_repo.get_conversation_by_id(conversation.id)
        assert updated_conv.name == "New Conversation"

    async def test_generate_title_strips_inline_thinking(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#266: a thinking model's inline <think>...</think> block never reaches
        the persisted title; only the answer text does."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(
            agent_runner, "build_chat_model", _fake_chat_model("<think>hmm</think>AI Basics")
        )
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.5, top_p=0.8, max_tokens=512
        )

        result = [t async for t in service.generate_title_stream(conversation.id, "What is AI?")]

        assert "".join(result) == "AI Basics"
        updated_conv = service.conversation_repo.get_conversation_by_id(conversation.id)
        assert updated_conv.name == "AI Basics"

    async def test_generate_title_unclosed_think_falls_back_to_default(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#266: a thinking model that burns the whole token budget inside an
        unclosed <think> must NOT persist the literal tag as the title."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(
            agent_runner, "build_chat_model", _fake_chat_model("<think>planning a title")
        )
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.5, top_p=0.8, max_tokens=512
        )

        async for _ in service.generate_title_stream(conversation.id, "What is AI?"):
            pass

        updated_conv = service.conversation_repo.get_conversation_by_id(conversation.id)
        assert updated_conv.name == "New Conversation"

    async def test_generate_title_sanitizes_junk_to_default(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """A junk title (markdown fence repetition from a tiny model) is sanitized
        away, so the conversation keeps the default name instead of '```json…'."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(
            agent_runner, "build_chat_model", _fake_chat_model("```json\n```json\n```json")
        )
        service = ConversationService(test_db_session)
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.5, top_p=0.8, max_tokens=512
        )

        async for _ in service.generate_title_stream(
            conversation.id, "Remember this word: SUN. Reply OK."
        ):
            pass

        updated_conv = service.conversation_repo.get_conversation_by_id(conversation.id)
        assert updated_conv.name == "New Conversation"

    async def test_query_and_respond_stream(self, test_db_session, mock_llm, monkeypatch):
        """Query streams the agent response (raw text) and persists both messages."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(
            agent_runner, "build_chat_model", _fake_chat_model("Decorators are functions.")
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(
            question="Explain Python decorators",
            temperature=0.7,
        )

        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "Decorators are functions."
        # NDJSON framing: every line parses, and the terminal event is `done`.
        events = _parse_ndjson(result)
        assert _is_done(events[-1])

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert len(messages) == 2
        assert messages[0].sender == "user"
        assert messages[0].content == "Explain Python decorators"
        assert messages[1].sender == "llm"
        assert messages[1].content == "Decorators are functions."
        # No thinking/tools this turn -> no trace persisted.
        assert messages[1].trace is None

    async def test_query_stream_persists_assistant_before_done_event(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#303: the ``done`` event is the client's signal to refetch messages.
        The assistant row must therefore be committed BEFORE ``done`` is
        yielded — otherwise the refetch races the insert, returns rows without
        the answer, and the frontend's list replacement erases the streamed
        bubble (observed live: fetch_messages 200 at t+7ms vs threadpool
        persist still in flight)."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("The answer."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="A question", temperature=0.7)

        messages_at_done = None
        agen = service.query_and_respond_stream(conversation.id, payload)
        async for chunk in agen:
            events = _parse_ndjson(chunk)
            if any(e.get("t") == "done" for e in events):
                # The client acts HERE (refetch on ``done``), not after the
                # generator's finally block has run.
                messages_at_done = service.message_repo.get_messages_by_conversation(
                    conversation.id
                )
                break
        await agen.aclose()

        assert messages_at_done is not None, "stream never yielded a done event"
        senders = [m.sender for m in messages_at_done]
        assert senders == [
            "user",
            "llm",
        ], f"assistant row missing when done was emitted (got {senders})"
        assert messages_at_done[1].content == "The answer."

    async def test_query_stream_with_images_multimodal_and_placeholder(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """An attached image rides the model call as multimodal content, but the
        DB stores only a short ``[image]`` placeholder (never the base64).
        Vision detection is pinned to True: this test covers the VLM
        pass-through path, not the #212 strip/notice."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("A red square."))
        monkeypatch.setattr("src.domains.conversations.services.sees_images", lambda llm: True)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        data_url = "data:image/png;base64," + "A" * 4000  # large: must NOT be persisted
        payload = ConversationQuery(question="What is this?", images=[data_url])

        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]
        assert _answer_text(result) == "A red square."

        # The model received multimodal content carrying the image.
        um = captured["user_message"]
        assert isinstance(um, list)
        assert any(p.get("type") == "image_url" and p["image_url"]["url"] == data_url for p in um)

        # The persisted user message is a short placeholder, not the base64.
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[0].sender == "user"
        assert messages[0].content == "What is this? [image]"
        assert "base64" not in messages[0].content
        assert len(messages[0].content) < 100

    async def test_query_stream_unknown_vision_prepends_notice(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """Current-turn images + unknown vision capability (None): the stream
        starts with the italic notice and the notice is persisted with the
        assistant message (#212)."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("A red square."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="What is this?", images=["data:image/png;base64,AAA"])
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == _VISION_NOTICE + "A red square."

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].sender == "llm"
        assert messages[1].content == _VISION_NOTICE + "A red square."

    async def test_query_stream_no_images_no_notice(self, test_db_session, mock_llm, monkeypatch):
        """No images this turn: no notice, even with unknown vision capability."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Hello."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="Say hello")
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "Hello."
        assert not _answer_text(result).startswith(_VISION_NOTICE)

    async def test_query_stream_vision_true_no_notice(self, test_db_session, mock_llm, monkeypatch):
        """Images + a positively vision-capable model: no notice."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("A red square."))
        monkeypatch.setattr("src.domains.conversations.services.sees_images", lambda llm: True)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="What is this?", images=["data:image/png;base64,AAA"])
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "A red square."

    async def test_query_stream_history_images_do_not_trigger_notice(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """Turn 1 carries an image (notice fires); turn 2 is text-only: the
        notice must NOT reappear — only CURRENT-turn images count (#212)."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        # One iterator SHARED across turns (``_fake_chat_model`` would restart
        # from the first message on the second ``build_chat_model`` call).
        msgs = iter([AIMessage(content="A red square."), AIMessage(content="It was red.")])
        monkeypatch.setattr(
            agent_runner,
            "build_chat_model",
            lambda llm, **kw: ToolableFakeChatModel(messages=msgs),
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        turn1 = ConversationQuery(question="What is this?", images=["data:image/png;base64,AAA"])
        result1 = [t async for t in service.query_and_respond_stream(conversation.id, turn1)]
        assert _answer_text(result1).startswith(_VISION_NOTICE)

        turn2 = ConversationQuery(question="What color was it?")
        result2 = [t async for t in service.query_and_respond_stream(conversation.id, turn2)]
        assert _answer_text(result2) == "It was red."

    def test_user_display_content_placeholder(self):
        assert ConversationService._user_display_content("hi", None) == "hi"
        assert ConversationService._user_display_content("hi", ["x"]) == "hi [image]"
        assert ConversationService._user_display_content("", ["x", "y"]) == "[image] [image]"

    def test_user_display_content_records_attached_documents(self):
        """#492 - a document attachment persists as a compact [file_path:...]
        marker, so a reloaded conversation shows what was attached without
        re-storing the extracted text."""
        assert (
            ConversationService._user_display_content("hi", None, None, ["/docs/report.pdf"])
            == "hi [file_path:/docs/report.pdf]"
        )
        assert (
            ConversationService._user_display_content("", None, None, ["/a.txt", "/b.md"])
            == "[file_path:/a.txt] [file_path:/b.md]"
        )
        # Images and documents coexist on the same turn.
        assert (
            ConversationService._user_display_content("hi", ["x"], ["/p.png"], ["/a.txt"])
            == "hi [image_path:/p.png] [file_path:/a.txt]"
        )

    def test_marker_paths_encode_the_closing_bracket(self):
        """A real path can hold ``]`` and ``%``. Markers are parsed on the
        frontend with a bracket-delimited regex, so both are percent-encoded
        here (``%`` first, so decoding is unambiguous) and the marker stays a
        single unambiguous token."""
        content = ConversationService._user_display_content(
            "look",
            ["x"],
            ["/docs/[2026] 100%/photo.png"],
            ["/docs/[2026] 100%/report.pdf"],
        )
        assert content == (
            "look [image_path:/docs/[2026%5D 100%25/photo.png] "
            "[file_path:/docs/[2026%5D 100%25/report.pdf]"
        )
        # Nothing between the marker prefix and its closing bracket can end it
        # early any more.
        assert content.count("]") == 2

    async def test_query_stream_injects_attachment_blocks_and_marker(
        self, test_db_session, mock_llm, monkeypatch, tmp_path
    ):
        """#492 - the model turn carries the delimited attachment block ahead of
        the question, and the persisted user message carries only the marker."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("It is a report."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        doc = tmp_path / "report.txt"
        doc.write_text("Revenue grew by twelve percent.", encoding="utf-8")

        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        payload = ConversationQuery(question="What does it say?", attachments=[str(doc)])
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "It is a report."
        user_message = captured["user_message"]
        assert "[Attached file: report.txt]" in user_message
        assert "Revenue grew by twelve percent." in user_message
        assert "[End of attached file]" in user_message
        # The question stays last, after the attachment blocks.
        assert user_message.index("[End of attached file]") < user_message.index(
            "What does it say?"
        )

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[0].sender == "user"
        folder = attachments_folder(
            service.conversation_repo.get_conversation_by_id(conversation.id).workdir_id
        )
        assert messages[0].content == f"What does it say? [file_path:{folder / 'report.txt'}]"
        # The extracted text is NOT persisted as visible content.
        assert "Revenue grew" not in messages[0].content

    async def test_query_stream_reports_an_unreadable_attachment(
        self, test_db_session, mock_llm, monkeypatch, tmp_path
    ):
        """#492 - a file the reader cannot parse is named in the answer instead
        of failing the turn."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Answer."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        bad = tmp_path / "archive.zip"
        bad.write_bytes(b"PK\x03\x04")

        payload = ConversationQuery(question="Read this", attachments=[str(bad)])
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        answer = _answer_text(result)
        assert "archive.zip" in answer
        assert answer.endswith("Answer.")

    async def test_query_stream_persists_the_unreadable_attachment_notice(
        self, test_db_session, mock_llm, monkeypatch, tmp_path
    ):
        """#764 - the note naming a scan is persisted with its kind and files,
        what the interface translates it from; the English line stays in the
        content."""
        from pypdf import PdfWriter

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Answer."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        scan = tmp_path / "scan.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with scan.open("wb") as handle:
            writer.write(handle)

        payload = ConversationQuery(question="Read this", attachments=[str(scan)])
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        notice_events = [e for e in _parse_ndjson(result) if e.get("notice")]
        assert [e["notice"]["kind"] for e in notice_events] == ["attachments_unreadable"]
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        [notice] = [e for e in messages[1].trace if e["t"] == "notice"]
        assert notice["kind"] == "attachments_unreadable"
        assert notice["params"] == {"files": [{"name": "scan.pdf", "reason": "pending_vision"}]}
        assert f"*{notice_text(notice['kind'], notice['params'])}*" in messages[1].content
        assert messages[1].content.endswith("Answer.")

    async def test_query_stream_persists_the_truncated_attachment_notice(
        self, test_db_session, mock_llm, monkeypatch, tmp_path
    ):
        """#764 - a file shortened to fit is named in a note of its own kind."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Answer."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        huge = tmp_path / "big.txt"
        huge.write_text("A" * 30_000, encoding="utf-8")

        payload = ConversationQuery(question="Read this", attachments=[str(huge)])
        [_ async for _ in service.query_and_respond_stream(conversation.id, payload)]

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        [notice] = [e for e in messages[1].trace if e["t"] == "notice"]
        assert notice["kind"] == "attachments_truncated"
        assert notice["params"] == {"files": ["big.txt"]}
        assert f"*{notice_text(notice['kind'], notice['params'])}*" in messages[1].content

    async def test_query_stream_persists_the_images_ignored_notice(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#764 - the images note is persisted with its kind too."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("A red square."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="What is this?", images=["data:image/png;base64,AAA"])
        [_ async for _ in service.query_and_respond_stream(conversation.id, payload)]

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].trace == [{"t": "notice", "kind": "images_ignored", "params": {}}]
        assert messages[1].content.startswith(_VISION_NOTICE)

    async def test_a_failed_turn_keeps_its_notices(self, test_db_session, mock_llm, monkeypatch):
        """#764 - the red line of a failed turn follows the notes that opened
        it: the persisted trace keeps their kinds, what they are translated
        from, beside the cause of the failure."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)

        def _boom(llm, **kw):
            raise RuntimeError("model load failed")

        monkeypatch.setattr(agent_runner, "build_chat_model", _boom)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=512
        )

        payload = ConversationQuery(question="What is this?", images=["data:image/png;base64,AAA"])
        [_ async for _ in service.query_and_respond_stream(conversation.id, payload)]

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert ERROR_SENTINEL in messages[1].content
        assert messages[1].content.startswith(_VISION_NOTICE)
        assert [e["t"] for e in messages[1].trace] == ["notice", "error_detail"]
        assert messages[1].trace[0] == {"t": "notice", "kind": "images_ignored", "params": {}}

    async def test_query_and_respond_stream_with_context(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """Query with prior messages persists a 4th message (2 prior + user + llm)."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(
            agent_runner, "build_chat_model", _fake_chat_model("Python is versatile.")
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        service.message_repo.create_message(conversation.id, "What is Python?", "user")
        service.message_repo.create_message(conversation.id, "Python is a language.", "llm")

        payload = ConversationQuery(
            question="Tell me more",
            temperature=0.7,
        )

        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "Python is versatile."

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert len(messages) == 4

    async def test_query_and_respond_stream_with_kb(
        self, test_db_session, mock_llm_with_kb, monkeypatch
    ):
        """A KB-attached assistant retrieves chunks per question and injects
        them into the system prompt."""
        llm, _kb = mock_llm_with_kb
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("27 jours."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        payload = ConversationQuery(question="Combien de jours de congés payés ?")
        with patch("src.domains.conversations.services.retrieve_kb_excerpts") as mock_kb:
            mock_kb.return_value = [
                KbExcerpt(
                    source_file="convention.pdf",
                    text="Chaque employé dispose de 27 jours de congés payés par an.",
                )
            ]
            result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "27 jours."
        mock_kb.assert_called_once()
        # param_size=7 → medium tier → its KB token budget reaches retrieval.
        assert mock_kb.call_args.kwargs["token_budget"] == 1000
        # #129: the KB system prompt composes the tier persona with an
        # appended excerpts contract, and the per-turn block carries the
        # excerpts + grounding reminder to the runner's request-time
        # middleware.
        prompt = captured["system_prompt"]
        assert "You are Erudi" in prompt
        assert "excerpts from the user's documents" in prompt
        block = captured["kb_context_block"]
        assert "[Document: convention.pdf]" in block
        assert "27 jours de congés payés" in block
        # FR question → localized scaffolding (English structural strings
        # around the question feed the English drift — eval runs 3-5).
        assert "Si les extraits ci-dessus sont pertinents" in block

    async def test_query_stream_kb_retrieval_failure_degrades_gracefully(
        self, test_db_session, mock_llm_with_kb, monkeypatch
    ):
        """A broken vector store must not sink the conversation: the stream
        continues without KB context instead of erroring out."""
        llm, _kb = mock_llm_with_kb
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(
            agent_runner, "build_chat_model", _fake_chat_model("Réponse sans contexte.")
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="Une question quelconque ?")
        with patch("src.domains.conversations.services.retrieve_kb_excerpts") as mock_kb:
            mock_kb.side_effect = RuntimeError("vector store unreachable")
            result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "Réponse sans contexte."

    async def test_query_stream_agentic_mode_offers_kb_tool(
        self, test_db_session, mock_llm_with_kb, monkeypatch
    ):
        """A tool-capable model gets the KB as a TOOL (agentic), not a systematic
        injection: the runner receives search_knowledge_base + a TurnToolContext
        and NO kb_context_block, and there is no up-front retrieval."""
        llm, kb = mock_llm_with_kb
        llm.supports_tools = True
        test_db_session.commit()
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        # Agentic KB is opt-in (#288); this test asserts the tool path.
        monkeypatch.setattr(config, "KB_AGENTIC_MODE", True)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("ok"))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        payload = ConversationQuery(question="Que dit le contrat ?")
        with patch("src.domains.conversations.services.retrieve_kb_excerpts") as mock_kb:
            result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _answer_text(result) == "ok"
        # Agentic mode does NOT retrieve up front — the model decides via the tool.
        mock_kb.assert_not_called()
        tool_names = [getattr(t, "name", None) for t in captured["tools"]]
        assert "search_knowledge_base" in tool_names
        assert captured["kb_context_block"] is None
        assert captured["context"] is not None and captured["context"].kb_id == kb.id

    async def test_query_stream_empty_after_a_tool_persists_the_curated_line(
        self, test_db_session, mock_llm_with_kb, monkeypatch
    ):
        """#90/#84: agentic KB path — the model calls search_knowledge_base, the
        tool returns grounded text, then the model emits an EMPTY final answer
        (the Gemma pattern), and another when asked again. The turn must NOT
        crash the empty-content guard in ``_persist_assistant_message``: the
        curated line is streamed and persisted, and the excerpts stay in the
        trace, never the answer."""
        llm, _kb = mock_llm_with_kb
        llm.supports_tools = True
        test_db_session.commit()
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        # Agentic KB is opt-in (#288); this test exercises the tool path.
        monkeypatch.setattr(config, "KB_AGENTIC_MODE", True)

        tool_call = AIMessage(
            content="",
            tool_calls=[
                {"name": "search_knowledge_base", "args": {"query": "preavis"}, "id": "k1"}
            ],
        )
        # Successful tool call, then an EMPTY final answer, twice.
        msgs = iter([tool_call, AIMessage(content=""), AIMessage(content="")])
        monkeypatch.setattr(
            agent_runner, "build_chat_model", lambda llm, **kw: ToolableFakeChatModel(messages=msgs)
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="Quel est le preavis ?")
        with patch("src.agents.tools.retrieve_kb_excerpts") as mock_kb:
            mock_kb.return_value = [
                KbExcerpt(source_file="contrat.pdf", text="Le preavis est de 90 jours.")
            ]
            result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        events = _parse_ndjson(result)
        # The line lands as answer text (#90) and no error event is emitted.
        line = curated_text("empty_answer_after_tools")
        assert _answer_text(result) == line
        assert not any(e.get("t") == "error" for e in events)
        # The tool step is captured in the wire trace (and persisted, below).
        assert any(e.get("t") == "tool_result" for e in events)

        # No crash: the user message + the curated line are persisted.
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert len(messages) == 2
        assert messages[1].sender == "llm"
        assert messages[1].content == line
        # The tool activity is persisted as a replayable trace on the assistant turn.
        assert messages[1].trace is not None
        assert any("90 jours" in e.get("text", "") for e in messages[1].trace)
        assert [e["kind"] for e in messages[1].trace if e["t"] == "curated_error"] == [
            "empty_answer_after_tools"
        ]

    async def test_query_stream_retracted_narration_is_stored_as_reasoning(
        self, test_db_session, mock_llm_with_kb, monkeypatch
    ):
        """#297: the narration a tool-calling hop streams goes out live as
        answer, then the retraction moves it: the wire carries the
        ``answer_retracted`` event, and the stored row holds the final answer
        alone, the narration as a ``thinking`` event of its trace, before the
        tool call -- never the event itself."""
        llm, _kb = mock_llm_with_kb
        llm.supports_tools = True
        test_db_session.commit()
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(config, "KB_AGENTIC_MODE", True)
        narration = "Probablement 30 jours, je verifie."
        tool_call = AIMessage(
            content=narration,
            tool_calls=[
                {"name": "search_knowledge_base", "args": {"query": "preavis"}, "id": "k1"}
            ],
        )
        msgs = iter([tool_call, AIMessage(content="Le preavis est de 90 jours.")])
        monkeypatch.setattr(
            agent_runner, "build_chat_model", lambda llm, **kw: ToolableFakeChatModel(messages=msgs)
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="Quel est le preavis ?")
        with patch("src.agents.tools.retrieve_kb_excerpts") as mock_kb:
            mock_kb.return_value = [
                KbExcerpt(source_file="contrat.pdf", text="Le preavis est de 90 jours.")
            ]
            result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        events = _parse_ndjson(result)
        assert {"t": "answer_retracted", "text": narration} in events
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == "Le preavis est de 90 jours."
        kinds = [e.get("t") for e in messages[1].trace]
        assert "answer_retracted" not in kinds
        assert {"t": "thinking", "text": narration} in messages[1].trace
        assert kinds.index("thinking") < kinds.index("tool_call")

    async def test_delete_conversation_purges_checkpointer_thread(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """IT4 (BLOCKER B3): deleting a conversation purges its checkpointer thread,
        not just the DB rows. SQLite reuses autoincrement ids, so a stale thread
        would otherwise leak a deleted conversation's agent context into a new one.
        """
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("An answer."))
        checkpointer = InMemorySaver()
        service = ConversationService(test_db_session, checkpointer)
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=512
        )

        payload = ConversationQuery(question="Hello there", temperature=0.7)
        async for _ in service.query_and_respond_stream(conversation.id, payload):
            pass

        cfg = {"configurable": {"thread_id": str(conversation.id)}}
        assert await checkpointer.aget_tuple(cfg) is not None  # thread created by the turn

        await service.delete_conversation(conversation.id)

        assert await checkpointer.aget_tuple(cfg) is None  # B3: thread purged

    async def test_query_failure_persists_sentinel_without_traceback(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """IT9 (G1): a generation failure persists an llm message carrying the error
        sentinel and NO traceback / internal detail (no info leak), so the UI can
        render an error turn while the user message stays persisted.
        """
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)

        def _boom(llm, **kw):
            raise RuntimeError("model load failed: /secret/leak/path")

        monkeypatch.setattr(agent_runner, "build_chat_model", _boom)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=512
        )

        payload = ConversationQuery(question="Trigger failure", temperature=0.7)
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        # On the wire the sentinel is mapped to an `error` event (not an answer).
        events = _parse_ndjson(result)
        assert any(e.get("t") == "error" and _SENTINEL in e["text"] for e in events)
        assert _answer_text(result) == ""
        assert _is_done(events[-1])
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        # user message persisted up-front + the llm error message
        assert len(messages) == 2
        assert messages[0].sender == "user"
        assert messages[1].sender == "llm"
        # DB persistence UNCHANGED (#225-D4): the assistant content still carries
        # the sentinel string, and an error turn persists no trace.
        assert _SENTINEL in messages[1].content
        assert "Traceback" not in messages[1].content
        assert "/secret/leak/path" not in messages[1].content
        # The only trace an unexpected failure keeps is its cleaned cause (#615).
        assert [e["t"] for e in messages[1].trace] == ["error_detail"]
        assert messages[1].trace[0]["text"] == "model load failed: path"

    async def test_query_stream_persists_thinking_trace(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """A thinking model's ``<think>`` reasoning streams as ``thinking`` events
        and is persisted as the assistant turn's replayable trace; the answer text
        stays clean and is stored as the message content (#90)."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(
            agent_runner,
            "build_chat_model",
            _fake_chat_model("<think>reasoning here</think>The answer."),
        )
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        payload = ConversationQuery(question="Think then answer")
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        events = _parse_ndjson(result)
        assert _is_done(events[-1])
        # Thinking surfaced on the wire; the answer is clean (no <think> leakage).
        assert any(e["t"] == "thinking" for e in events)
        assert _answer_text(result) == "The answer."
        assert "<think>" not in _answer_text(result)

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == "The answer."
        # Trace persisted: the ordered thinking events, replayable on reload.
        assert messages[1].trace is not None
        assert all(e["t"] == "thinking" for e in messages[1].trace)
        assert "".join(e["text"] for e in messages[1].trace) == "reasoning here"

    async def test_memory_warning_reaches_the_wire_but_never_the_trace(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """1.1.2: the runner's ``memory_warning`` event is forwarded as an
        NDJSON line but NOT persisted with the assistant turn -- it is a
        statement about NOW (this machine, this load); an old conversation
        reopened on a bigger machine must not replay it."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        warning = {"t": "memory_warning", "reason": "bound", "footprint_bytes": 4096}

        async def fake_stream(**kwargs):
            yield {"t": "thinking", "text": "hm"}
            yield {"t": "answer", "text": "The answer."}
            yield dict(warning)

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        payload = ConversationQuery(question="Long conversation")
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        events = _parse_ndjson(result)
        assert warning in events  # forwarded to the wire, fields intact
        assert _is_done(events[-1])

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == "The answer."
        # The trace persists the thinking event but NEVER the memory warning.
        assert messages[1].trace is not None
        assert not any(e.get("t") == "memory_warning" for e in messages[1].trace)

    @pytest.mark.parametrize("reason", ["memory", "idle", "manual"])
    async def test_memory_reload_reaches_the_wire_but_never_the_trace(
        self, test_db_session, mock_llm, monkeypatch, reason
    ):
        """The memory brake (``memory``), the idle delay (``idle``) or the
        user's Unload button (``manual``) unloaded the model: the reload is
        announced on the wire as is, before the answer, and never persisted
        -- it describes this machine at that moment, not the conversation."""
        reload_event = {"t": "memory_reload", "reason": reason}
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        async def fake_stream(**kwargs):
            yield reload_event
            yield {"t": "thinking", "text": "hm"}
            yield {"t": "answer", "text": "Back."}

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        payload = ConversationQuery(question="Still there?")
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        events = _parse_ndjson(result)
        assert _after_turn(events)[0] == reload_event
        assert _is_done(events[-1])
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == "Back."
        assert messages[1].trace is not None
        assert not any(e.get("t") == "memory_reload" for e in messages[1].trace)

    @pytest.mark.parametrize("prior_turns,announces", [(0, False), (1, True)])
    async def test_only_a_conversation_with_turns_announces_an_idle_reload(
        self, test_db_session, mock_llm, monkeypatch, prior_turns, announces
    ):
        """A new conversation shows the first-reply hint, so the runner is told
        not to announce an idle reload there (it still consumes the record)."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        for _ in range(prior_turns):
            service.message_repo.create_message(
                conversation_id=conversation.id, content="earlier", sender="user"
            )
        seen = {}

        async def fake_stream(**kwargs):
            seen.update(kwargs)
            yield {"t": "answer", "text": "ok"}

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        payload = ConversationQuery(question="Hello")
        [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert seen["announce_idle_reload"] is announces

    async def test_a_compaction_start_is_wire_only_and_its_done_is_persisted(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#614: ``start`` is a statement about the turn in flight (wire only);
        ``done`` marks where the summary took over, replayed on reload."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        done = {
            "t": "compaction",
            "phase": "done",
            "summarized": 12,
            "reason": "length",
            "summary": "Ada lives in Lyon.",
        }

        async def fake_stream(**kwargs):
            yield {"t": "compaction", "phase": "start"}
            yield dict(done)
            yield {"t": "answer", "text": "Sure."}

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        payload = ConversationQuery(question="Go on")
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        events = _parse_ndjson(result)
        assert _after_turn(events)[:2] == [{"t": "compaction", "phase": "start"}, done]
        assert _is_done(events[-1])
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == "Sure."
        assert messages[1].trace == [done]

    async def test_an_error_turn_keeps_its_compaction_in_the_trace(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """The compaction is checkpointed even when the model call then fails:
        the error turn persists the compaction (and nothing else of its
        trace), so the marker survives a reload."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        done = {
            "t": "compaction",
            "phase": "done",
            "summarized": 3,
            "reason": "memory",
            "summary": "S.",
        }

        async def fake_stream(**kwargs):
            yield {"t": "compaction", "phase": "start"}
            yield dict(done)
            yield {"t": "thinking", "text": "hm"}
            yield {"t": "answer", "text": f"{_SENTINEL} The model failed."}

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        payload = ConversationQuery(question="Go on")
        result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert any(e["t"] == "error" for e in _parse_ndjson(result))
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content.startswith(_SENTINEL)
        assert messages[1].trace == [done]

    async def test_a_generic_failure_event_carries_its_detail_and_persists_it(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#615: the wire error event carries the detail and the request id; the
        failed message's trace keeps ``error_detail`` next to its compactions."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        done = {
            "t": "compaction",
            "phase": "done",
            "summarized": 3,
            "reason": "memory",
            "summary": "S.",
        }

        async def fake_stream(**kwargs):
            yield dict(done)
            yield {"t": "thinking", "text": "hm"}
            yield {
                "t": "answer",
                "text": agent_runner.ERROR_MESSAGE,
                "detail": "boom",
                "request_id": "be-abc12345",
            }

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        result = [
            t
            async for t in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="Go on")
            )
        ]

        error = next(e for e in _parse_ndjson(result) if e["t"] == "error")
        assert error["text"] == agent_runner.ERROR_MESSAGE
        assert error["detail"] == "boom" and error["request_id"] == "be-abc12345"
        assert "curated" not in error
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].trace == [
            done,
            {"t": "error_detail", "text": "boom", "request_id": "be-abc12345"},
        ]

    async def test_a_curated_failure_is_flagged_and_has_no_detail(
        self, test_db_session, mock_llm, monkeypatch
    ):
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        async def fake_stream(**kwargs):
            yield {
                "t": "answer",
                "text": f"{_SENTINEL} The conversation no longer fits.",
                "curated": True,
            }

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        result = [
            t
            async for t in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="Go on")
            )
        ]

        error = next(e for e in _parse_ndjson(result) if e["t"] == "error")
        assert error["curated"] is True
        assert "detail" not in error and "request_id" not in error
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].trace is None

    async def test_a_curated_failure_carries_and_persists_its_kind_and_numbers(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#690.2: the English line is stored as the content (what an older
        client shows, what the model saw), the trace keeps ``curated_error``
        so the interface translates it at display."""
        from src.agents.curated_turns import curated_answer

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        event = curated_answer("memory_overflow", prompt_tokens=13531, context_tokens=8584)

        async def fake_stream(**kwargs):
            yield {"t": "thinking", "text": "hm"}
            yield dict(event)

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        result = [
            t
            async for t in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="Go on")
            )
        ]

        error = next(e for e in _parse_ndjson(result) if e["t"] == "error")
        assert error["text"] == event["text"]
        assert error["curated"] is True
        assert error["curated_error"] == event["curated_error"]
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == event["text"]
        assert messages[1].trace == [
            {
                "t": "curated_error",
                "kind": "memory_overflow",
                "params": {"prompt_tokens": 13531, "context_tokens": 8584},
                "text": event["text"].removeprefix(f"{_SENTINEL} "),
            }
        ]

    async def test_an_empty_answer_line_keeps_its_trace_and_its_kind(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#690.2: the empty-answer line is a normal answer (its reasoning
        is kept); its kind rides the answer event and the trace."""
        from src.agents.curated_turns import curated_answer

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        event = curated_answer("empty_answer_length")

        async def fake_stream(**kwargs):
            yield {"t": "thinking", "text": "hm"}
            yield dict(event)

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        result = [
            t
            async for t in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="Go on")
            )
        ]

        events = _parse_ndjson(result)
        assert not any(e["t"] == "error" for e in events)
        answer = next(e for e in events if e["t"] == "answer")
        assert answer["curated_error"] == event["curated_error"]
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == event["text"]
        assert messages[1].trace == [
            {"t": "thinking", "text": "hm"},
            {
                "t": "curated_error",
                "kind": "empty_answer_length",
                "params": {},
                "text": event["text"],
            },
        ]

    async def test_a_failure_after_partial_text_ends_red_and_keeps_the_text(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """The last-resort handler: text already streamed stays, the turn ends
        with the generic headline and its Details."""
        from src.core.request_context import request_id_var

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        async def fake_stream(**kwargs):
            yield {"t": "answer", "text": "Half an answer"}
            raise ValueError("kaput at /home/jane/work/state.db")

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        token = request_id_var.set("be-feed0001")
        try:
            result = [
                t
                async for t in service.query_and_respond_stream(
                    conversation.id, ConversationQuery(question="Go on")
                )
            ]
        finally:
            request_id_var.reset(token)

        events = _parse_ndjson(result)
        error = next(e for e in events if e["t"] == "error")
        assert error["text"] == agent_runner.ERROR_MESSAGE
        assert error["detail"] == "kaput at state.db"
        assert error["request_id"] == "be-feed0001"
        assert _is_done(events[-1])
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == f"Half an answer\n\n{agent_runner.ERROR_MESSAGE}"
        assert messages[1].trace == [
            {"t": "error_detail", "text": "kaput at state.db", "request_id": "be-feed0001"}
        ]

    @pytest.mark.parametrize("raise_after", [True, False])
    async def test_the_red_line_follows_a_notice_after_one_blank_line(
        self, test_db_session, mock_llm, monkeypatch, raise_after
    ):
        """A notice already ends with a blank line: the failure adds none."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        async def fake_stream(**kwargs):
            yield {"t": "answer", "text": "*A notice.*\n\n"}
            if raise_after:
                raise ValueError("kaput")
            yield {"t": "answer", "text": agent_runner.ERROR_MESSAGE}

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        [
            t
            async for t in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="Go on")
            )
        ]

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == f"*A notice.*\n\n{agent_runner.ERROR_MESSAGE}"

    async def test_a_failure_before_any_text_ends_red_with_its_detail(
        self, test_db_session, mock_llm, monkeypatch
    ):
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        async def fake_stream(**kwargs):
            raise ValueError("Message content too long (max 32K chars)")
            yield  # pragma: no cover - makes this an async generator

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        result = [
            t
            async for t in service.query_and_respond_stream(
                conversation.id, ConversationQuery(question="Go on")
            )
        ]

        error = next(e for e in _parse_ndjson(result) if e["t"] == "error")
        assert error["detail"] == "Message content too long (max 32K chars)"
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].content == agent_runner.ERROR_MESSAGE
        assert messages[1].trace[0]["t"] == "error_detail"

    async def test_an_error_turn_without_a_compaction_persists_no_trace(
        self, test_db_session, mock_llm, monkeypatch
    ):
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )

        async def fake_stream(**kwargs):
            yield {"t": "thinking", "text": "hm"}
            yield {"t": "answer", "text": f"{_SENTINEL} The model failed."}

        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        payload = ConversationQuery(question="Go on")
        [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert messages[1].trace is None

    async def test_query_stream_stores_an_answer_beyond_32k_chars(
        self, test_db_session, mock_llm, monkeypatch, caplog
    ):
        """#643: a long answer streams, is stored whole, and logs no failure."""
        answer = _long_text(78_762)
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model(answer))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        payload = ConversationQuery(question="Write a lot", temperature=0.7)

        with caplog.at_level("ERROR"):
            result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _is_done(_parse_ndjson(result)[-1])
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.sender for m in messages] == ["user", "llm"]
        assert messages[1].content == answer
        assert not [r for r in caplog.records if "Query streaming failed" in r.getMessage()]

    async def test_query_stream_stores_a_question_beyond_32k_chars(
        self, test_db_session, mock_llm, monkeypatch, caplog
    ):
        """#643: a long question is stored whole and the turn completes."""
        question = _long_text(40_000)
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Noted."))
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(
            llm_id=mock_llm.id, temperature=0.7, top_p=0.9, max_tokens=1024
        )
        payload = ConversationQuery(question=question, temperature=0.7)

        with caplog.at_level("ERROR"):
            result = [t async for t in service.query_and_respond_stream(conversation.id, payload)]

        assert _is_done(_parse_ndjson(result)[-1])
        assert _answer_text(result) == "Noted."
        messages = service.message_repo.get_messages_by_conversation(conversation.id)
        assert [m.sender for m in messages] == ["user", "llm"]
        assert messages[0].content == question
        assert messages[1].content == "Noted."
        assert not [r for r in caplog.records if r.levelname == "ERROR"]

    @pytest.mark.parametrize("model_type", ["mistral", "qwen"])
    def test_title_prompt_embeds_only_the_head_of_a_long_question(
        self, test_db_session, model_type
    ):
        """A 10k-char first message contributes only its first 2000 chars."""
        service = ConversationService(test_db_session, InMemorySaver())
        question = "a" * 2000 + "TAIL_MARKER" + "b" * 7989

        prompt = service._build_title_prompt_text(question, model_type)

        assert "a" * 2000 in prompt
        assert "a" * 2001 not in prompt
        assert "TAIL_MARKER" not in prompt
        assert "b" * 10 not in prompt


class TestTraceHelpers:
    """Unit tests for the NDJSON framing + trace-cap helpers (#90)."""

    def test_ndjson_is_one_ascii_line(self):
        line = _ndjson({"t": "thinking", "text": "café"})
        assert line.endswith("\n")
        assert line.count("\n") == 1
        # ensure_ascii (default): non-ASCII is escaped on the wire but round-trips.
        assert "caf\\u00e9" in line
        assert json.loads(line) == {"t": "thinking", "text": "café"}

    def test_cap_trace_empty_is_none(self):
        assert _cap_trace([]) is None

    def test_cap_trace_small_is_unchanged(self):
        events = [
            {"t": "thinking", "text": "a"},
            {"t": "tool_result", "name": "x", "text": "y"},
        ]
        assert _cap_trace(events) == events

    def test_cap_trace_drops_oldest_and_marks_truncated(self):
        big = "x" * 1000
        events = [{"t": "thinking", "text": f"{i}-{big}"} for i in range(50)]

        capped = _cap_trace(events)

        assert len(json.dumps(capped)) <= TRACE_MAX_BYTES
        assert capped[0] == {"t": "truncated"}
        assert capped[-1] == events[-1]  # newest survives
        assert events[0] not in capped  # oldest dropped

    def test_cap_trace_pins_compaction_events(self):
        """#614: a reasoning turn emits one event per token, so the oldest --
        a compaction announced at the first hop -- would be the first dropped.
        Compaction events are pinned ahead of the truncated marker."""
        big = "x" * 1000
        done = {
            "t": "compaction",
            "phase": "done",
            "summarized": 8,
            "reason": "length",
            "summary": "s" * 4000,
        }
        second = {**done, "summarized": 2, "summary": "t" * 100}
        events = (
            [done]
            + [{"t": "thinking", "text": f"{i}-{big}"} for i in range(50)]
            + [second]
            + [{"t": "thinking", "text": "last"}]
        )

        capped = _cap_trace(events)

        assert len(json.dumps(capped)) <= TRACE_MAX_BYTES
        assert capped[:3] == [done, second, {"t": "truncated"}]
        assert capped[-1] == events[-1]
        assert events[1] not in capped

    def test_cap_trace_pins_the_error_detail(self):
        """#615: the failed turn's cause is the last thing a cap may drop."""
        detail = {"t": "error_detail", "text": "boom", "request_id": "be-1"}
        events = [detail] + [{"t": "thinking", "text": "x" * 1000} for _ in range(50)]

        capped = _cap_trace(events)

        assert len(json.dumps(capped)) <= TRACE_MAX_BYTES
        assert capped[0] == detail
        assert capped[1] == {"t": "truncated"}

    def test_cap_trace_pins_the_curated_error(self):
        """#690.2: a long reasoning turn ending on a curated line keeps the
        kind the interface translates it from."""
        curated = {"t": "curated_error", "kind": "empty_answer_length", "params": {}}
        events = [{"t": "thinking", "text": "x" * 1000} for _ in range(50)] + [curated]

        capped = _cap_trace(events)

        assert len(json.dumps(capped)) <= TRACE_MAX_BYTES
        assert capped[0] == curated
        assert capped[1] == {"t": "truncated"}

    def test_cap_trace_pins_the_answer_notices(self):
        """#764: the notes that open an answer keep the kind the interface
        translates them from, however long the reasoning that follows."""
        notice = {
            "t": "notice",
            "kind": "attachments_unreadable",
            "params": {"files": [{"name": "scan.pdf", "reason": "pending_vision"}]},
        }
        events = [notice] + [{"t": "thinking", "text": "x" * 1000} for _ in range(50)]

        capped = _cap_trace(events)

        assert len(json.dumps(capped)) <= TRACE_MAX_BYTES
        assert capped[0] == notice
        assert capped[1] == {"t": "truncated"}

    def test_cap_trace_marks_nothing_when_only_compactions_overflow(self):
        """Compactions alone over the cap are kept whole; nothing was elided,
        so no truncated marker."""
        first = {"t": "compaction", "phase": "done", "summary": "a" * 20_000}
        second = {"t": "compaction", "phase": "done", "summary": "b" * 20_000}

        assert _cap_trace([first, second]) == [first, second]

    def test_cap_trace_marks_truncated_only_when_a_step_was_dropped(self):
        step = {"t": "thinking", "text": "hm"}
        small_first = {"t": "compaction", "phase": "done", "summary": "a" * 10_000}
        small_second = {"t": "compaction", "phase": "done", "summary": "b" * 10_000}
        big_first = {"t": "compaction", "phase": "done", "summary": "a" * 20_000}
        big_second = {"t": "compaction", "phase": "done", "summary": "b" * 20_000}

        # Fits: unchanged, in its own order.
        assert _cap_trace([small_first, step, small_second]) == [small_first, step, small_second]
        # Over the cap: the step goes, the compactions stay in order, marked.
        assert _cap_trace([big_first, step, big_second]) == [
            big_first,
            big_second,
            {"t": "truncated"},
        ]

    def test_cap_trace_keeps_compaction_events_alone_when_nothing_else_fits(self):
        done = {"t": "compaction", "phase": "done", "summary": "s" * 40_000}
        events = [done, {"t": "thinking", "text": "x" * 1000}]

        assert _cap_trace(events) == [done, {"t": "truncated"}]


# ============ Endpoint Tests ============


class TestConversationEndpoints:
    """Test suite for conversation REST API endpoints with mocked engine."""

    def test_create_conversation_endpoint(self, client, mock_llm):
        """Test conversation creation via REST API.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
        """
        payload = {"llm_id": mock_llm.id, "temperature": 0.7, "top_p": 0.9, "max_tokens": 1024}

        response = client.post("/erudi/conversations/", json=payload)

        assert response.status_code == status.HTTP_201_CREATED
        data = response.json()
        assert data["name"] == "New Conversation"  # Default name when not specified
        assert data["llm_id"] == mock_llm.id

    def test_get_all_conversations_endpoint(self, client, mock_llm):
        """Test retrieving all conversations via REST API.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
        """
        # Create conversations
        client.post("/erudi/conversations/", json={"llm_id": mock_llm.id})
        client.post("/erudi/conversations/", json={"llm_id": mock_llm.id})

        response = client.get("/erudi/conversations/")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert len(data) == 2

    def test_get_conversation_by_id_endpoint(self, client, mock_llm):
        """Test retrieving specific conversation via REST API.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
        """
        create_response = client.post("/erudi/conversations/", json={"llm_id": mock_llm.id})
        conversation_id = create_response.json()["id"]

        response = client.get(f"/erudi/conversations/{conversation_id}")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["id"] == conversation_id
        assert data["name"] == "New Conversation"  # Default name when not specified

    def test_update_conversation_endpoint(self, client, mock_llm):
        """Test updating conversation via REST API.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
        """
        create_response = client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "name": "Original"}
        )
        conversation_id = create_response.json()["id"]

        update_payload = {"name": "Updated Name", "temperature": 0.9}
        response = client.patch(f"/erudi/conversations/{conversation_id}", json=update_payload)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["name"] == "Updated Name"
        assert data["temperature"] == 0.9

    def test_delete_conversation_endpoint(self, client, mock_llm):
        """Test deleting conversation via REST API.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
        """
        create_response = client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "name": "To Delete"}
        )
        conversation_id = create_response.json()["id"]

        response = client.delete(f"/erudi/conversations/{conversation_id}")

        assert response.status_code == status.HTTP_200_OK

        # Verify deleted
        get_response = client.get(f"/erudi/conversations/{conversation_id}")
        assert get_response.status_code == status.HTTP_404_NOT_FOUND

    def test_query_endpoint_streaming(self, client, mock_llm):
        """Test streaming query endpoint with mocked engine.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
        """
        create_response = client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "name": "Stream Test"}
        )
        conversation_id = create_response.json()["id"]

        query_payload = {"question": "What is Python?", "temperature": 0.7}

        # Patch model construction; the client fixture already set a real engine
        # (for generation_guard) and an in-memory checkpointer on app.state.
        with patch.object(agent_runner, "build_chat_model", _fake_chat_model("Python is awesome.")):
            response = client.post(
                f"/erudi/conversations/{conversation_id}/query", json=query_payload
            )

        assert response.status_code == status.HTTP_200_OK
        # NDJSON wire contract (#90): one event per line, `done` last.
        assert response.headers["content-type"].startswith("application/x-ndjson")
        assert _answer_text(response.text) == "Python is awesome."
        assert _is_done(_parse_ndjson(response.text)[-1])

    def test_generate_title_endpoint(self, client, mock_llm):
        """Test title generation endpoint with mocked engine.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
        """
        create_response = client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "name": "New"}
        )
        conversation_id = create_response.json()["id"]

        title_payload = {"question": "What is machine learning?"}

        with patch.object(agent_runner, "build_chat_model", _fake_chat_model("ML Intro")):
            response = client.post(
                f"/erudi/conversations/{conversation_id}/generate_title", json=title_payload
            )

        assert response.status_code == status.HTTP_200_OK
        assert response.text == "ML Intro"

    def test_get_messages_endpoint(self, client, mock_llm, test_db_session):
        """Test retrieving messages for a conversation.

        Args:
            client: FastAPI test client.
            mock_llm: LLM entity fixture.
            test_db_session: Database session fixture.
        """
        from src.domains.conversations.repository import MessageRepository

        create_response = client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "name": "Message Test"}
        )
        conversation_id = create_response.json()["id"]

        # Add messages directly
        msg_repo = MessageRepository(test_db_session)
        msg_repo.create_message(conversation_id, "Hello", "user")
        msg_repo.create_message(conversation_id, "Hi there", "llm")

        response = client.get(f"/erudi/conversations/{conversation_id}/fetch_messages")

        assert response.status_code == status.HTTP_200_OK
        messages = response.json()
        assert len(messages) == 2
        assert messages[0]["content"] == "Hello"
        assert messages[1]["content"] == "Hi there"

    @staticmethod
    def _seed_zone_rows(client, mock_llm, test_db_session, marker: dict) -> int:
        """Two exchanges, the second answer carrying ``marker``."""
        turn_1 = "7a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
        turn_2 = "8b2c3d4e-5f6a-4b7c-9d8e-0f1a2b3c4d5e"
        create_response = client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "name": "Zone"}
        )
        conversation_id = create_response.json()["id"]
        repo = MessageRepository(test_db_session)
        repo.create_message(
            conversation_id=conversation_id, content="q1", sender="user", client_turn_id=turn_1
        )
        repo.create_message(conversation_id=conversation_id, content="a1", sender="llm")
        repo.create_message(
            conversation_id=conversation_id, content="q2", sender="user", client_turn_id=turn_2
        )
        repo.create_message(
            conversation_id=conversation_id, content="a2", sender="llm", trace=[marker]
        )
        test_db_session.commit()
        return conversation_id

    _ZONE_MARKER = {"t": "compaction", "phase": "done", "summarized": 2, "reason": "length"}

    def test_fetch_messages_says_which_rows_are_summarized(self, client, mock_llm, test_db_session):
        """``summarized``: whether the row sits above the conversation's
        summarized-zone boundary (``truncation.in_summarized_zone`` -- the
        rule that refuses editing, regenerating and taking back there), what
        an interface hides those gestures by without re-reading the markers.
        An answer takes its question's value: the gesture an answer offers
        (regenerating it) is decided on its question."""
        turn_2 = "8b2c3d4e-5f6a-4b7c-9d8e-0f1a2b3c4d5e"
        conversation_id = self._seed_zone_rows(
            client, mock_llm, test_db_session, {**self._ZONE_MARKER, "kept_from": turn_2}
        )

        response = client.get(f"/erudi/conversations/{conversation_id}/fetch_messages")

        assert response.status_code == status.HTTP_200_OK
        flags = [(m["content"], m["summarized"]) for m in response.json()]
        assert flags == [("q1", True), ("a1", True), ("q2", False), ("a2", False)]

    @pytest.mark.parametrize(
        "marker",
        [
            pytest.param({**_ZONE_MARKER, "manual": True}, id="compact-separator"),
            pytest.param(_ZONE_MARKER, id="marker-stored-by-1.4"),
        ],
    )
    def test_the_answer_of_an_unresolved_marker_takes_its_questions_value(
        self, client, mock_llm, test_db_session, marker
    ):
        """A ``/compact`` separator or a 1.4.x marker bounds the zone at its
        own row: its question is frozen, so regenerating that answer is
        refused -- the answer must say ``summarized`` like its question,
        although its own id is not below the boundary."""
        conversation_id = self._seed_zone_rows(client, mock_llm, test_db_session, marker)

        response = client.get(f"/erudi/conversations/{conversation_id}/fetch_messages")

        assert response.status_code == status.HTTP_200_OK
        flags = [(m["content"], m["summarized"]) for m in response.json()]
        assert flags == [("q1", True), ("a1", True), ("q2", True), ("a2", True)]

    def test_the_conversation_read_carries_the_same_summarized_flags(
        self, client, mock_llm, test_db_session
    ):
        """``GET /conversations/{id}`` serves the same messages as
        ``fetch_messages``: its ``summarized`` comes from the same rule,
        evaluated once per read."""
        turn_2 = "8b2c3d4e-5f6a-4b7c-9d8e-0f1a2b3c4d5e"
        conversation_id = self._seed_zone_rows(
            client, mock_llm, test_db_session, {**self._ZONE_MARKER, "kept_from": turn_2}
        )

        response = client.get(f"/erudi/conversations/{conversation_id}")

        assert response.status_code == status.HTTP_200_OK
        flags = [(m["content"], m["summarized"]) for m in response.json()["messages"]]
        assert flags == [("q1", True), ("a1", True), ("q2", False), ("a2", False)]

    def test_get_messages_endpoint_returns_a_100k_char_message_intact(
        self, client, mock_llm, test_db_session
    ):
        """#643: the response model no longer rejects a long stored message."""
        content = _long_text(100_000)
        create_response = client.post(
            "/erudi/conversations/", json={"llm_id": mock_llm.id, "name": "Long"}
        )
        conversation_id = create_response.json()["id"]
        MessageRepository(test_db_session).create_message(conversation_id, content, "llm")

        response = client.get(f"/erudi/conversations/{conversation_id}/fetch_messages")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()[0]["content"] == content


class TestMessageEntityContent:
    """Message.validate_content: non-empty, no length cap (#643)."""

    @pytest.mark.parametrize("content", ["", "   ", "\n\t "])
    def test_empty_or_blank_content_is_rejected(self, content):
        from src.entities.Message import Message

        with pytest.raises(ValueError):
            Message(conversation_id=1, sender="user", content=content)

    def test_content_beyond_32k_chars_is_accepted(self):
        from src.entities.Message import Message

        content = _long_text(100_000)
        assert Message(conversation_id=1, sender="user", content=content).content == content


class TestTitleSanitization:
    """Unit tests for _sanitize_title (strip markdown noise / repetition / caps)."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("```json\n```json\n```json\n```json", ""),  # fenced repetition -> empty
            ("Paris, City of Light", "Paris, City of Light"),
            ('"Pizza Recipe"', "Pizza Recipe"),  # wrapping quotes stripped
            ("json json json", ""),  # dedupe -> 'json' -> rejected
            ("# Google Founding Team", "Google Founding Team"),  # heading marker stripped
            ("```\ntext\n```", ""),  # fence + generic noise -> empty
            ("", ""),
        ],
    )
    def test_sanitize_title(self, raw, expected):
        assert _sanitize_title(raw) == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Titre : Volcan 300 Mots", "Volcan 300 Mots"),
            ("Title: Pizza Recipe", "Pizza Recipe"),
            ("**Titre :** Les Volcans", "Les Volcans"),
            ("Titre proposé : Les Volcans", "Les Volcans"),
            ("Título: Receta De Pizza", "Receta De Pizza"),
            ("标题：宇宙起源", "宇宙起源"),
            ("建议标题：宇宙起源", "宇宙起源"),
            ("Suggested title: Pizza Recipe", "Pizza Recipe"),
            ("Título sugerido: Receta De Pizza", "Receta De Pizza"),
            ("Titre :", ""),
            ("« Les Volcans »", "Les Volcans"),
            ("《宇宙起源》", "宇宙起源"),
            ("「宇宙起源」", "宇宙起源"),
        ],
    )
    def test_sanitize_title_drops_a_leading_label(self, raw, expected):
        assert _sanitize_title(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            # The word is part of the title: no colon right after the label,
            # a lead word that is not a label's, or the label inside a word.
            "Titre du Dossier 58213",
            "Paris: City of Light",
            "Title IX: Sports Equity",
            "The Title Fight: Ali vs Frazier",
            "Job Title: Resume Tips",
            "Subtitle: Learning French",
        ],
    )
    def test_sanitize_title_keeps_a_title_that_holds_the_word(self, raw):
        assert _sanitize_title(raw) == raw

    def test_sanitize_title_caps_word_count(self):
        assert (
            _sanitize_title("one two three four five six seven eight")
            == "one two three four five six"
        )
