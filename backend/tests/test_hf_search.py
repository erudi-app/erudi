"""Live-HF search service + by-link download endpoint (#122 follow-up).

The search box queries HF directly, filtered to runnable chat/vision models in the
active engine format, and a chosen hit downloads by repo id without being persisted
into the curated catalog. HF is mocked — no network.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock

import pytest
from fastapi import status

from src.domains.llms import hf_search
from src.entities.Llm import Llm


def _hit(mid, downloads=1000, pipeline_tag="text-generation", tags=None, total=None):
    st = SimpleNamespace(total=total) if total else None
    return SimpleNamespace(
        id=mid,
        downloads=downloads,
        likes=3,
        gated=False,
        pipeline_tag=pipeline_tag,
        tags=tags or [],
        safetensors=st,
    )


class _Engine:
    FORMAT_TAG = "mlx"

    @staticmethod
    def is_runnable(link):
        return True


@pytest.mark.unit
class TestSearchHuggingface:
    def test_empty_query_returns_empty(self):
        assert hf_search.search_huggingface("") == []
        assert hf_search.search_huggingface("   ") == []

    def test_result_shape_and_category(self, monkeypatch):
        monkeypatch.setattr(hf_search.config, "LLM_Engine", _Engine, raising=False)
        api = SimpleNamespace(
            list_models=lambda **k: [
                _hit("mlx-community/Qwen2.5-Coder-7B-Instruct-4bit", total=7_600_000_000),
            ]
        )
        monkeypatch.setattr(hf_search.config, "get_hf_api", lambda: api)

        (r,) = hf_search.search_huggingface("coder", limit=5)
        assert r["category"] == "code"
        assert r["param_size"] == 7.6
        assert r["quantized"] is True
        assert r["link"].endswith("Qwen2.5-Coder-7B-Instruct-4bit")

    def test_search_failure_returns_empty(self, monkeypatch):
        monkeypatch.setattr(hf_search.config, "LLM_Engine", _Engine, raising=False)

        def boom(**k):
            raise RuntimeError("HF down")

        monkeypatch.setattr(
            hf_search.config, "get_hf_api", lambda: SimpleNamespace(list_models=boom)
        )
        assert hf_search.search_huggingface("qwen") == []

    def test_passes_short_retry_budget_to_list_models(self, monkeypatch):
        """Interactive search must fail fast, not run the bulk-resync ladder (#210)."""
        monkeypatch.setattr(hf_search.config, "LLM_Engine", _Engine, raising=False)
        seen = {}

        def capture(**k):
            seen.update(k)
            return []

        monkeypatch.setattr(
            hf_search.config, "get_hf_api", lambda: SimpleNamespace(list_models=capture)
        )
        hf_search.search_huggingface("qwen")
        assert seen["_max_retries"] == hf_search._SEARCH_MAX_RETRIES
        assert seen["_max_backoff"] == hf_search._SEARCH_MAX_BACKOFF
        assert hf_search._SEARCH_MAX_RETRIES <= 3
        assert hf_search._SEARCH_MAX_BACKOFF <= 10


@pytest.mark.unit
class TestHFDownloadEndpoint:
    @patch("src.domains.llms.endpoints.download_llm")
    @patch("pathlib.Path.exists")
    def test_download_by_link_starts_job(self, mock_exists, mock_download, client, test_db_session):
        mock_exists.return_value = False
        mock_download.return_value = AsyncMock()

        before = test_db_session.query(Llm).count()
        resp = client.post(
            "/erudi/llms/download/huggingface",
            json={
                "link": "mlx-community/Some-Model-4bit",
                "name": "Some Model",
                "param_size": 7.0,
                "quantized": True,
                "category": "general",
            },
        )
        assert resp.status_code == status.HTTP_200_OK
        body = resp.json()
        assert body["remote_model_link"] == "mlx-community/Some-Model-4bit"
        # A local=2 placeholder was created (download target), distinct from the catalog.
        assert test_db_session.query(Llm).count() == before + 1

    def test_finished_download_names_its_hub_repository(
        self, monkeypatch, client, test_db_session, tmp_path
    ):
        """The installed row says which Hub repository it came from (#348).

        Its ``link`` becomes the local folder, so the ``Model ID:`` metadata
        line is what joins it back to that repository's search card, the way a
        catalog download keeps the line it copies from its catalog row."""
        from src.domains.llms import endpoints
        from src.domains.llms import repository as llm_repository

        repo = "mlx-community/Some-Model-4bit"

        async def fake_download(*, final_save_dir, **_):
            Path(final_save_dir).mkdir(parents=True)
            (Path(final_save_dir) / "model.safetensors").write_bytes(b"\x00" * 16)

        class _Unclosed:
            """The test session, kept open past the task's ``close()``."""

            def __getattr__(self, name):
                return getattr(test_db_session, name)

            def close(self):
                pass

        monkeypatch.setattr(endpoints.config, "LLM_DIR", tmp_path)
        monkeypatch.setattr(endpoints, "download_llm", fake_download)
        monkeypatch.setattr(endpoints, "SessionLocal", _Unclosed)
        monkeypatch.setattr(endpoints, "_assert_downloaded_artifact_ok", lambda *a: None)
        monkeypatch.setattr(endpoints, "_capture_hints_for_download", lambda *a: None)
        for name in ("detect_supports_tools", "detect_wire_tools", "detect_supports_vision"):
            monkeypatch.setattr(llm_repository, name, lambda link: None)

        resp = client.post(
            "/erudi/llms/download/huggingface",
            json={"link": repo, "name": "Some Model", "published_at": "2026-03-04T10:00:00+00:00"},
        )
        assert resp.status_code == status.HTTP_200_OK
        model_id = resp.json()["local_model_id"]

        installed = {row["id"]: row for row in client.get("/erudi/llms/local").json()}
        row = installed[model_id]
        assert row["link"] == str(tmp_path / str(model_id))
        lines = row["model_metadata"].split("\n")
        assert f"Model ID: {repo}" in lines
        # The date of the search hit is kept beside it (#561).
        assert "Created: 2026-03-04T10:00:00+00:00" in lines
