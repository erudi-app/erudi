"""Comprehensive tests for arena domain (stateless LLM queries).

Tests cover:
- Service layer (business logic with a fake chat model)
- Endpoint layer (REST API with streaming)

Generation goes through the shared AgentRunner (stateless: no checkpointer),
so the fake chat model is injected by patching ``build_chat_model``.
"""

import json
import logging

import pytest

from unittest.mock import patch
from fastapi import status

from tests._helpers import ToolableFakeChatModel
from langchain_core.messages import AIMessage

import src.agents.runner as agent_runner
from src.core import config
from src.database.generation_hints import FALLBACK_MAX_TOKENS
from src.engines.base_engine import BaseEngine
from src.agents.answer_notices import notice_text
from src.agents.runner import ERROR_SENTINEL
from src.domains.arena.services import ArenaService
from src.domains.arena.schemas import ArenaQueryPayload
from src.utils.kb_utils import KbExcerpt


class _FakeEngine(BaseEngine):
    """Engine stub exposing generation_guard without spawning a real model.

    Inherits the ``BaseEngine.model_supports_vision`` default, so
    ``detect_supports_vision`` resolves to ``None`` (unknown capability).
    """


# Exact user-facing line prepended when the current turn carries images but the
# model is not positively vision-capable (#212). Hardcoded on purpose: the test
# pins the wire contract, not the constant's name.
_VISION_NOTICE = "*This model doesn't support images — your image was ignored.*\n\n"


def _arena_events(body):
    """The Arena's NDJSON stream (a str or the yielded lines) as event dicts."""
    if isinstance(body, (list, tuple)):
        body = "".join(body)
    return [json.loads(line) for line in body.splitlines() if line.strip()]


def _arena_text(body):
    """The answer text an Arena stream carries."""
    return "".join(e["text"] for e in _arena_events(body) if e["t"] == "answer")


def _fake_chat_model(*texts):
    """Return a build_chat_model replacement yielding a scripted fake model."""
    msgs = [AIMessage(content=t) for t in texts]
    return lambda llm, **kw: ToolableFakeChatModel(messages=iter(msgs))


# ============ Service Tests ============


class TestArenaService:
    """Test suite for ArenaService business logic (fake chat model)."""

    def test_payload_attachment_only_is_valid(self):
        # A document-only ask ("what does this say?") is a valid turn (#492).
        payload = ArenaQueryPayload(question="  ", attachments=["/docs/report.pdf"])
        assert payload.question == ""
        assert payload.attachments == ["/docs/report.pdf"]

    async def test_query_llm_stream_injects_attachment_blocks(
        self, test_db_session, mock_llm, monkeypatch, tmp_path
    ):
        """#492 - the arena shares the conversation resolver: the model turn
        carries the delimited attachment block ahead of the question."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("It is a report."))
        service = ArenaService(test_db_session)

        doc = tmp_path / "report.txt"
        doc.write_text("Revenue grew by twelve percent.", encoding="utf-8")

        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        payload = ArenaQueryPayload(question="What does it say?", attachments=[str(doc)])
        result = [t async for t in service.query_llm_stream(mock_llm.id, payload)]

        assert _arena_text(result) == "It is a report."
        user_message = captured["user_message"]
        assert "[Attached file: report.txt]" in user_message
        assert "Revenue grew by twelve percent." in user_message
        assert user_message.index("[End of attached file]") < user_message.index(
            "What does it say?"
        )

    async def test_a_tool_a_global_rule_refuses_is_not_offered_in_the_arena(
        self, test_db_session, mock_llm_with_kb, monkeypatch
    ):
        """#902: the Arena cannot show an approval card, so Ask and the modes
        do not apply there; a Refuse rule does: the refused tool is not
        offered (the web search refused turns the panel's search off)."""
        from src.domains.permissions.repository import PermissionRepository
        from src.domains.user_settings.repository import User_Settings_Repository

        llm, _kb = mock_llm_with_kb
        llm.supports_tools = True
        repo = User_Settings_Repository(test_db_session)
        repo.set_web_search_enabled(repo.get_or_create(), True)
        PermissionRepository(test_db_session).set_rule(None, "calculator", "refuse")
        PermissionRepository(test_db_session).set_rule(None, "web_search", "refuse")
        PermissionRepository(test_db_session).set_rule(None, "knowledge_base", "ask")
        test_db_session.commit()
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(config, "KB_AGENTIC_MODE", True)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Answer."))
        service = ArenaService(test_db_session)
        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        result = [
            t async for t in service.query_llm_stream(llm.id, ArenaQueryPayload(question="Hi"))
        ]

        assert _arena_text(result) == "Answer."
        assert [t.name for t in captured["tools"]] == ["search_knowledge_base"]
        assert captured.get("permissions") is None

    @pytest.mark.parametrize("rule, retrieved", [("refuse", False), ("ask", True)])
    async def test_a_refuse_rule_on_the_knowledge_base_stops_its_systematic_retrieval(
        self, test_db_session, mock_llm_with_kb, monkeypatch, rule, retrieved
    ):
        """#902 (S6): a panel on the systematic path reads the knowledge base
        with no tool call; a global Refuse rule stops it, Ask keeps it."""
        from src.domains.permissions.repository import PermissionRepository

        llm, _kb = mock_llm_with_kb
        PermissionRepository(test_db_session).set_rule(None, "knowledge_base", rule)
        test_db_session.commit()
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(config, "KB_AGENTIC_MODE", False)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Answer."))
        service = ArenaService(test_db_session)
        calls: list = []
        monkeypatch.setattr(service, "_retrieve_kb_excerpts", lambda *a, **k: calls.append(a) or [])

        result = [
            t async for t in service.query_llm_stream(llm.id, ArenaQueryPayload(question="Hi"))
        ]

        assert _arena_text(result) == "Answer."
        assert bool(calls) is retrieved

    async def test_query_llm_stream_carries_the_notice_kinds(
        self, test_db_session, mock_llm, monkeypatch, tmp_path
    ):
        """#764 - the panel's notes carry the kind they are translated from:
        the images note, an unreadable file and a shortened one, in order."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Answer."))
        service = ArenaService(test_db_session)
        bad = tmp_path / "archive.zip"
        bad.write_bytes(b"PK\x03\x04")
        huge = tmp_path / "big.txt"
        huge.write_text("A" * 30_000, encoding="utf-8")

        payload = ArenaQueryPayload(
            question="Read this",
            images=["data:image/png;base64,AAA"],
            attachments=[str(bad), str(huge)],
        )
        result = [t async for t in service.query_llm_stream(mock_llm.id, payload)]

        notices = [e["notice"] for e in _arena_events(result) if e.get("notice")]
        assert [n["kind"] for n in notices] == [
            "images_ignored",
            "attachments_unreadable",
            "attachments_truncated",
        ]
        assert notices[1]["params"] == {"files": [{"name": "archive.zip", "reason": "unsupported"}]}
        assert notices[2]["params"] == {"files": ["big.txt"]}
        text = _arena_text(result)
        assert all(f"*{notice_text(n['kind'], n['params'])}*" in text for n in notices)
        assert text.endswith("Answer.")

    async def test_query_llm_stream_with_images_multimodal(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """Attached images ride the model call as multimodal content (#136 C).
        Vision detection is pinned to True: this test covers the VLM
        pass-through path, not the #212 strip/notice."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("A red square."))
        monkeypatch.setattr("src.domains.arena.services.detect_supports_vision", lambda _link: True)
        service = ArenaService(test_db_session)

        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        data_url = "data:image/png;base64," + "A" * 4000
        payload = ArenaQueryPayload(question="What is this?", images=[data_url])

        result = [t async for t in service.query_llm_stream(mock_llm.id, payload)]
        assert _arena_text(result) == "A red square."

        # The model received multimodal content carrying the image.
        um = captured["user_message"]
        assert isinstance(um, list)
        assert any(p.get("type") == "image_url" and p["image_url"]["url"] == data_url for p in um)

    async def test_query_llm_stream_vision_true_no_notice(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """Images + a positively vision-capable model: no notice."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("A red square."))
        monkeypatch.setattr("src.domains.arena.services.detect_supports_vision", lambda _link: True)
        service = ArenaService(test_db_session)

        payload = ArenaQueryPayload(question="What is this?", images=["data:image/png;base64,AAA"])
        result = [t async for t in service.query_llm_stream(mock_llm.id, payload)]

        assert _arena_text(result) == "A red square."

    async def test_query_llm_stream_plain_is_zero_tool(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#129: an arena turn on a model without a KB attached (plain mode)
        reaches the runner with NO tools at all — not even the calculator."""
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Hello."))
        service = ArenaService(test_db_session)

        captured = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)

        payload = ArenaQueryPayload(question="Say hello")
        result = [t async for t in service.query_llm_stream(mock_llm.id, payload)]

        assert _arena_text(result) == "Hello."
        assert captured["tools"] == []

    async def test_query_llm_stream_with_kb(self, test_db_session, mock_llm_with_kb, monkeypatch):
        llm, _kb = mock_llm_with_kb
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _fake_chat_model("Answer from KB."))
        service = ArenaService(test_db_session)
        payload = ArenaQueryPayload(question="What is in the KB?", temperature=0.5)

        with patch("src.domains.arena.services.retrieve_kb_excerpts") as mock_kb:
            mock_kb.return_value = [KbExcerpt(source_file="notes.md", text="Relevant KB context")]
            result = [t async for t in service.query_llm_stream(llm.id, payload)]

        assert _arena_text(result) == "Answer from KB."
        mock_kb.assert_called_once()
        # param_size=7 → medium tier → its KB token budget reaches retrieval.
        assert mock_kb.call_args.kwargs["token_budget"] == 1000

    async def test_query_llm_stream_empty_final_is_asked_for_again(
        self, test_db_session, mock_llm_with_kb, monkeypatch
    ):
        """#90/#84: the arena shares the conversation ``AgentRunner``, so the
        second request after an empty final answer applies here too. A
        tool-capable model calls search_knowledge_base, the tool returns
        grounded text, then the model emits an EMPTY final answer: it is
        asked again, and the excerpts are never the answer."""
        llm, _kb = mock_llm_with_kb
        llm.supports_tools = True
        test_db_session.commit()
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        # Agentic KB is opt-in (#288); this test exercises the tool path.
        monkeypatch.setattr(config, "KB_AGENTIC_MODE", True)

        tool_call = AIMessage(
            content="",
            tool_calls=[{"name": "search_knowledge_base", "args": {"query": "x"}, "id": "k1"}],
        )
        msgs = iter([tool_call, AIMessage(content=""), AIMessage(content="From the notes.")])
        monkeypatch.setattr(
            agent_runner, "build_chat_model", lambda llm, **kw: ToolableFakeChatModel(messages=msgs)
        )
        service = ArenaService(test_db_session)
        payload = ArenaQueryPayload(question="What is in the KB?", temperature=0.5)

        with patch("src.agents.tools.retrieve_kb_excerpts") as mock_kb:
            mock_kb.return_value = [KbExcerpt(source_file="notes.md", text="Relevant KB context")]
            result = [t async for t in service.query_llm_stream(llm.id, payload)]

        streamed = _arena_text(result)
        assert streamed == "From the notes."
        assert ERROR_SENTINEL not in streamed

    async def test_query_llm_stream_forwards_the_retraction_of_narration(
        self, test_db_session, mock_llm_with_kb, monkeypatch, caplog
    ):
        """#297: the arena shares the capture loop, so a panel's narration
        streams live then is retracted: the event reaches the panel, and the
        logged response is the final answer alone."""
        llm, _kb = mock_llm_with_kb
        llm.supports_tools = True
        test_db_session.commit()
        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(config, "KB_AGENTIC_MODE", True)
        tool_call = AIMessage(
            content="Maybe nothing.",
            tool_calls=[{"name": "search_knowledge_base", "args": {"query": "x"}, "id": "k1"}],
        )
        msgs = iter([tool_call, AIMessage(content="From the notes.")])
        monkeypatch.setattr(
            agent_runner, "build_chat_model", lambda llm, **kw: ToolableFakeChatModel(messages=msgs)
        )
        service = ArenaService(test_db_session)
        payload = ArenaQueryPayload(question="What is in the KB?", temperature=0.5)

        with patch("src.agents.tools.retrieve_kb_excerpts") as mock_kb:
            mock_kb.return_value = [KbExcerpt(source_file="notes.md", text="Relevant KB context")]
            with caplog.at_level(logging.INFO, logger="erudi"):
                result = [t async for t in service.query_llm_stream(llm.id, payload)]

        events = [json.loads(line) for line in "".join(result).splitlines() if line.strip()]
        assert {"t": "answer_retracted", "text": "Maybe nothing."} in events
        completed = [
            r.getMessage() for r in caplog.records if "Arena query completed" in r.getMessage()
        ]
        assert completed and "response_chars=15" in completed[0]

    async def test_query_llm_stream_custom_params(self, test_db_session, mock_llm, monkeypatch):
        # Per-request generation params and the custom prompt reach the model.
        captured = {}

        def _capture(llm, **kw):
            captured.update(kw)
            return ToolableFakeChatModel(messages=iter([AIMessage(content="Custom response.")]))

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _capture)
        service = ArenaService(test_db_session)
        sent = {}
        original = service.runner.astream_text

        def spy(**kwargs):
            sent.update(kwargs)
            return original(**kwargs)

        monkeypatch.setattr(service.runner, "astream_text", spy)
        payload = ArenaQueryPayload(
            question="Test custom params",
            temperature=1.5,
            top_p=0.95,
            max_new_tokens=2048,
            custom_prompt="Be concise",
        )

        result = [t async for t in service.query_llm_stream(mock_llm.id, payload)]

        assert _arena_text(result) == "Custom response."
        assert captured["temperature"] == 1.5
        assert captured["top_p"] == 0.95
        # ...except the output budget, which is no longer a per-request param:
        # it is derived from the running context window per model call, and the
        # value handed to the factory is only the fallback for an engine that
        # cannot report one. A number from an old client is ignored.
        assert captured["max_tokens"] == FALLBACK_MAX_TOKENS
        # The panel's custom prompt reaches the system prompt.
        assert "Additional instructions: Be concise" in sent["system_prompt"]

    async def test_query_llm_stream_engine_failure_yields_sentinel(
        self, test_db_session, mock_llm, monkeypatch
    ):
        # Unified error policy: model-load failure yields the sentinel inline
        # (the old code raised, which was lost after the 200 response started).
        def _boom(llm, **kw):
            raise RuntimeError("Model load failed")

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        monkeypatch.setattr(agent_runner, "build_chat_model", _boom)
        service = ArenaService(test_db_session)
        payload = ArenaQueryPayload(question="Trigger error")

        result = [t async for t in service.query_llm_stream(mock_llm.id, payload)]
        (error,) = [e for e in _arena_events(result) if e["t"] == "error"]
        assert error["text"].startswith(ERROR_SENTINEL)
        # The sentinel line never reaches the answer text the panel renders.
        assert ERROR_SENTINEL not in _arena_text(result)

    async def test_query_llm_stream_frames_a_curated_turn_with_its_kind(
        self, test_db_session, mock_llm, monkeypatch
    ):
        """#690.2: the Arena translates a curated turn like a conversation
        does, from its kind and numbers on the error event."""
        from src.agents.curated_turns import curated_answer

        event = curated_answer("context_overflow", prompt_tokens=9030, context_tokens=8192)

        async def fake_stream(**kwargs):
            yield {"t": "answer", "text": "Partial "}
            yield {"t": "thinking", "text": "not for the Arena"}
            # Nor the reload state: the Arena wire carries answers and errors only.
            yield {"t": "memory_reload", "reason": "memory"}
            yield dict(event)

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ArenaService(test_db_session)
        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        result = [
            t async for t in service.query_llm_stream(mock_llm.id, ArenaQueryPayload(question="Go"))
        ]

        events = _arena_events(result)
        assert [e["t"] for e in events] == ["answer", "error"]
        assert events[1]["curated_error"] == {
            "kind": "context_overflow",
            "params": {"prompt_tokens": 9030, "context_tokens": 8192},
            "text": event["text"].removeprefix(f"{ERROR_SENTINEL} "),
        }
        assert events[1]["curated"] is True

    async def test_query_llm_stream_keeps_the_kind_of_an_empty_answer_line(
        self, test_db_session, mock_llm, monkeypatch
    ):
        from src.agents.curated_turns import curated_answer

        event = curated_answer("empty_answer_stop")

        async def fake_stream(**kwargs):
            yield dict(event)

        monkeypatch.setattr(config, "LLM_Engine", _FakeEngine)
        service = ArenaService(test_db_session)
        monkeypatch.setattr(service.runner, "astream_text", fake_stream)

        result = [
            t async for t in service.query_llm_stream(mock_llm.id, ArenaQueryPayload(question="Go"))
        ]

        (answer,) = _arena_events(result)
        assert answer == {
            "t": "answer",
            "text": event["text"],
            "curated_error": {"kind": "empty_answer_stop", "params": {}, "text": event["text"]},
        }


# ============ Endpoint Tests ============


class TestArenaEndpoints:
    """Test suite for arena REST API endpoints (fake chat model)."""

    def test_query_endpoint_success(self, client, test_db_session, mock_llm):
        payload = {
            "question": "What is machine learning?",
            "temperature": 0.7,
            "top_p": 0.9,
            "max_new_tokens": 512,
        }
        with patch.object(
            agent_runner, "build_chat_model", _fake_chat_model("Machine learning is AI.")
        ):
            response = client.post(f"/erudi/arena/{mock_llm.id}/query", json=payload)
        assert response.status_code == status.HTTP_200_OK
        assert response.headers["content-type"].startswith("application/x-ndjson")
        assert _arena_text(response.text) == "Machine learning is AI."

    def test_query_endpoint_invalid_payload(self, client, test_db_session, mock_llm):
        # Each refusal on its own, the rest of the payload valid.
        empty = client.post(f"/erudi/arena/{mock_llm.id}/query", json={"question": ""})
        assert empty.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert "Question cannot be empty" in empty.text
        out_of_range = client.post(
            f"/erudi/arena/{mock_llm.id}/query", json={"question": "q", "temperature": 3.0}
        )
        assert out_of_range.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_query_endpoint_model_not_found(self, client):
        response = client.post("/erudi/arena/999/query", json={"question": "Test question"})
        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_query_endpoint_image_only(self, client, mock_llm):
        # A question-less ask carrying an image streams normally (#136 C).
        # The mock LLM's path resolves to no real model, so vision capability
        # is unknown (None) and the stream starts with the #212 notice.
        payload = {"question": "", "images": ["data:image/png;base64,AAA"]}
        with patch.object(agent_runner, "build_chat_model", _fake_chat_model("A tiny image.")):
            response = client.post(f"/erudi/arena/{mock_llm.id}/query", json=payload)
        assert response.status_code == status.HTTP_200_OK
        assert _arena_text(response.text) == _VISION_NOTICE + "A tiny image."
