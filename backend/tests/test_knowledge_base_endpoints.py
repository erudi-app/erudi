"""Tests for the Knowledge Base REST endpoints.

The service layer is covered by `test_knowledge_base_services.py`; this file
pins the HTTP layer: request validation, the create-vs-update decision tree,
error mapping to the structured exception responses, the embedding-model
gate endpoints (#146), and the background-task wrappers' session handling.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.domains.knowledge_base import endpoints as kb_endpoints
from src.domains.knowledge_base.services import KB_Service


def _payload(**overrides) -> dict:
    body = {
        "paths": ["/tmp/doc1.pdf"],
        "selectedModel": 1,
        "modelName": "Docs Assistant",
        "description": "test corpus",
    }
    body.update(overrides)
    return body


# =====================================================================
# INTEGRATION - embedding-model gate endpoints (#146)
# =====================================================================


@pytest.mark.integration
class TestEmbeddingModelEndpoints:
    def test_download_kicks_off_background_download(self, client, monkeypatch):
        monkeypatch.setattr(
            kb_endpoints,
            "start_embedding_artifact_download",
            lambda: {"status": "downloading"},
        )
        resp = client.post("/erudi/knowledge_base/embedding-model/download")
        assert resp.status_code == 200
        assert resp.json() == {"status": "downloading"}


# =====================================================================
# INTEGRATION - GET /{llm_id}/status
# =====================================================================


@pytest.mark.integration
class TestKbJobStatus:
    def test_returns_service_payload(self, client):
        status = {"status": "processing", "status_updated_at": None, "error_message": None}
        with patch.object(KB_Service, "get_kb_job_status", return_value=status):
            resp = client.get("/erudi/knowledge_base/7/status")
        assert resp.status_code == 200
        assert resp.json()["status"] == "processing"

    def test_unknown_job_maps_to_404(self, client):
        with patch.object(KB_Service, "get_kb_job_status", side_effect=ValueError("no job")):
            resp = client.get("/erudi/knowledge_base/999/status")
        assert resp.status_code == 404

    def test_unexpected_error_is_a_database_error(self, client):
        # The endpoint's own code, not the app-wide INTERNAL_SERVER_ERROR.
        with patch.object(KB_Service, "get_kb_job_status", side_effect=RuntimeError("db down")):
            resp = client.get("/erudi/knowledge_base/7/status")
        assert resp.status_code == 500
        assert resp.json()["error"]["type"] == "DATABASE_ERROR"


# =====================================================================
# INTEGRATION - POST /create
# =====================================================================


@pytest.mark.integration
class TestCreateKnowledgeBase:
    @pytest.fixture(autouse=True)
    def _no_background_ingestion(self, monkeypatch):
        """Replace the queued background tasks so no real ingestion runs."""
        self.creation_calls = []
        self.update_calls = []
        monkeypatch.setattr(
            kb_endpoints,
            "_run_kb_creation_task",
            lambda **kw: self.creation_calls.append(kw),
        )
        monkeypatch.setattr(
            kb_endpoints,
            "_run_kb_update_task",
            lambda **kw: self.update_calls.append(kw),
        )

    def test_empty_paths_rejected(self, client):
        resp = client.post("/erudi/knowledge_base/create", json=_payload(paths=[]))
        assert resp.status_code == 422

    def test_empty_model_name_rejected(self, client):
        resp = client.post("/erudi/knowledge_base/create", json=_payload(modelName=""))
        assert resp.status_code == 422

    def test_missing_base_llm_maps_to_404(self, client):
        resp = client.post("/erudi/knowledge_base/create", json=_payload(selectedModel=987654))
        assert resp.status_code == 404

    def test_creates_new_assistant_for_unattached_base(self, client, mock_llm):
        with patch.object(KB_Service, "create_kb_assistant", return_value=(41, 9)) as create:
            resp = client.post(
                "/erudi/knowledge_base/create",
                json=_payload(selectedModel=mock_llm.id),
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_id"] == 41
        assert "created" in body["msg"]
        create.assert_called_once()
        assert self.creation_calls == [{"kb_job_id": 9, "file_paths": ["/tmp/doc1.pdf"]}]
        assert self.update_calls == []

    def test_updates_existing_kb_for_attached_base(self, client, mock_llm_with_kb):
        llm, _kb = mock_llm_with_kb
        with patch.object(KB_Service, "update_existing_kb", return_value=(llm.id, 12)) as update:
            resp = client.post("/erudi/knowledge_base/create", json=_payload(selectedModel=llm.id))
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_id"] == llm.id
        assert "updated" in body["msg"]
        update.assert_called_once()
        assert self.update_calls == [{"kb_job_id": 12, "file_paths": ["/tmp/doc1.pdf"]}]
        assert self.creation_calls == []

    def test_duplicate_assistant_name_rejected_with_409(self, client, mock_llm, test_db_session):
        """#317: two assistants with the same name are indistinguishable in
        every picker. The create path must refuse a modelName that collides
        with an existing local model's name."""
        from src.entities.Llm import Llm

        test_db_session.add(
            Llm(name="Docs Assistant", local=1, link="test/other/path", type="test")
        )
        test_db_session.commit()

        with patch.object(KB_Service, "create_kb_assistant") as create:
            resp = client.post(
                "/erudi/knowledge_base/create",
                json=_payload(selectedModel=mock_llm.id),
            )

        assert resp.status_code == 409
        assert "Docs Assistant" in resp.json()["error"]["message"]
        create.assert_not_called()
        assert self.creation_calls == []
        assert self.update_calls == []

    def test_duplicate_name_check_is_case_insensitive(self, client, mock_llm, test_db_session):
        from src.entities.Llm import Llm

        test_db_session.add(
            Llm(name="Docs Assistant", local=1, link="test/other/path", type="test")
        )
        test_db_session.commit()

        resp = client.post(
            "/erudi/knowledge_base/create",
            json=_payload(selectedModel=mock_llm.id, modelName="  docs assistant "),
        )

        assert resp.status_code == 409

    def test_name_collision_with_the_base_model_itself_rejected(self, client, mock_llm):
        """An assistant named exactly like its base is just as ambiguous."""
        resp = client.post(
            "/erudi/knowledge_base/create",
            json=_payload(selectedModel=mock_llm.id, modelName=mock_llm.name),
        )
        assert resp.status_code == 409

    def test_update_path_accepts_the_assistant_own_name(self, client, mock_llm_with_kb):
        """Updating an assistant's KB routes by the selected assistant, not the
        name: its own (necessarily existing) name must not be rejected."""
        llm, _kb = mock_llm_with_kb
        with patch.object(KB_Service, "update_existing_kb", return_value=(llm.id, 12)):
            resp = client.post(
                "/erudi/knowledge_base/create",
                json=_payload(selectedModel=llm.id, modelName=llm.name),
            )
        assert resp.status_code == 200
        assert "updated" in resp.json()["msg"]

    def test_service_valueerror_maps_to_404(self, client, mock_llm):
        with patch.object(KB_Service, "create_kb_assistant", side_effect=ValueError("gone")):
            resp = client.post(
                "/erudi/knowledge_base/create",
                json=_payload(selectedModel=mock_llm.id),
            )
        assert resp.status_code == 404

    def test_unexpected_error_is_a_database_error(self, client, mock_llm):
        # The code the creation screen keys its message on (apiErrors.js).
        with patch.object(KB_Service, "create_kb_assistant", side_effect=RuntimeError("io error")):
            resp = client.post(
                "/erudi/knowledge_base/create",
                json=_payload(selectedModel=mock_llm.id),
            )
        assert resp.status_code == 500
        assert resp.json()["error"]["type"] == "DATABASE_ERROR"


# =====================================================================
# UNIT - background task wrappers
# =====================================================================


@pytest.mark.unit
class TestBackgroundTaskWrappers:
    def _fake_session(self, monkeypatch):
        session = MagicMock()
        monkeypatch.setattr(kb_endpoints, "SessionLocal", lambda: session)
        return session

    @pytest.mark.parametrize("task, is_update", [("creation", False), ("update", True)])
    def test_a_task_runs_its_job_and_closes_its_session(self, monkeypatch, task, is_update):
        session = self._fake_session(monkeypatch)
        with patch.object(KB_Service, "process_and_index_documents") as proc:
            getattr(kb_endpoints, f"_run_kb_{task}_task")(kb_job_id=3, file_paths=["/tmp/a.txt"])
        proc.assert_called_once_with(
            db=session, kb_job_id=3, file_paths=["/tmp/a.txt"], is_update=is_update
        )
        session.close.assert_called_once()

    @pytest.mark.parametrize("task", ["creation", "update"])
    def test_a_failing_task_is_swallowed_and_closes_its_session(self, monkeypatch, task):
        session = self._fake_session(monkeypatch)
        with patch.object(
            KB_Service,
            "process_and_index_documents",
            side_effect=RuntimeError("ingestion blew up"),
        ):
            getattr(kb_endpoints, f"_run_kb_{task}_task")(kb_job_id=5, file_paths=["/tmp/c.txt"])
        session.close.assert_called_once()
