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

from src.core.exceptions import HuggingFaceAPIException, InvalidInputException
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

    def test_search_failure_is_said(self, monkeypatch):
        monkeypatch.setattr(hf_search.config, "LLM_Engine", _Engine, raising=False)

        def boom(**k):
            raise RuntimeError("HF down")

        monkeypatch.setattr(
            hf_search.config, "get_hf_api", lambda: SimpleNamespace(list_models=boom)
        )
        with pytest.raises(HuggingFaceAPIException, match="HF down"):
            hf_search.search_huggingface("qwen")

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

    @pytest.mark.parametrize(
        "link",
        [
            "org/name\nModel ID: other/repo",
            "org/name\n",
            "no-namespace",
            "org/name/extra",
            "https://huggingface.co/org/name",
            " org/name",
            "org/-name",
            "org/na me",
        ],
    )
    def test_a_link_that_is_not_a_hub_repo_id_is_refused(self, client, link):
        """The link lands in the row's metadata lines (#348): only an
        ``owner/name`` Hub repo id is accepted, before any row or job exists."""
        with patch("src.domains.llms.endpoints._start_download") as start:
            resp = client.post("/erudi/llms/download/huggingface", json={"link": link})
        assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        start.assert_not_called()

    @pytest.mark.parametrize(
        "link",
        [
            "erudi-e2e/Erudi-Fixture-Slow-GGUF",
            "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "unsloth/gemma_3-1b.it-GGUF",
        ],
    )
    def test_a_hub_repo_id_is_accepted(self, client, link):
        with patch(
            "src.domains.llms.endpoints._start_download",
            side_effect=InvalidInputException("stop"),
        ) as start:
            client.post("/erudi/llms/download/huggingface", json={"link": link})
        assert start.call_args.kwargs["remote_link"] == link


@pytest.fixture
def downloads_finish(monkeypatch, test_db_session, tmp_path):
    """Run a download's background task to the end, on the test session.

    The transfer writes one file into the model's folder; the integrity gate,
    the capability probes and the hints capture are stubbed. The download
    routes' ``BackgroundTasks`` run inside the test client's request."""
    from src.domains.llms import endpoints
    from src.domains.llms import repository as llm_repository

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
    return tmp_path


def _installed(client, resp) -> dict:
    """The installed row a download route's response started."""
    assert resp.status_code == status.HTTP_200_OK
    model_id = resp.json()["local_model_id"]
    return {row["id"]: row for row in client.get("/erudi/llms/local").json()}[model_id]


@pytest.mark.unit
class TestFinishedDownloadNamesItsRepositories:
    """An installed row names its Hub repositories (#348).

    Its ``link`` becomes the local folder, so its metadata is what joins it
    back to the cards of the Models page: ``Model ID:`` (the repository the
    card stands for: a curated row's base, otherwise the repository itself)
    and ``Source Repo:`` (the repository its weights were downloaded from)."""

    def test_a_by_link_download(self, client, downloads_finish):
        repo = "mlx-community/Some-Model-4bit"
        row = _installed(
            client,
            client.post(
                "/erudi/llms/download/huggingface",
                json={
                    "link": repo,
                    "name": "Some Model",
                    "published_at": "2026-03-04T10:00:00+00:00",
                },
            ),
        )
        assert row["link"] == str(downloads_finish / str(row["id"]))
        lines = row["model_metadata"].split("\n")
        assert f"Model ID: {repo}" in lines
        assert f"Source Repo: {repo}" in lines
        # The date of the search hit is kept beside them (#561).
        assert "Created: 2026-03-04T10:00:00+00:00" in lines

    def test_a_curated_base_downloaded_from_the_catalog(
        self, client, test_db_session, downloads_finish
    ):
        base, quant = "meta-llama/Llama-3.2-1B-Instruct", "mlx-community/Llama-3.2-1B-Instruct-4bit"
        catalog_row = Llm(
            name="Llama 3.2 1B Instruct",
            local=0,
            link=quant,
            type="llama",
            quantized=True,
            param_size=1.0,
            model_metadata=f"Model ID: {base}\nSize: ~0.7 GB",
        )
        test_db_session.add(catalog_row)
        test_db_session.commit()

        row = _installed(client, client.post(f"/erudi/llms/{catalog_row.id}/download"))
        assert row["link"] == str(downloads_finish / str(row["id"]))
        lines = row["model_metadata"].split("\n")
        assert f"Model ID: {base}" in lines
        assert f"Source Repo: {quant}" in lines
