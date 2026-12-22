"""A broken metadata formatter must not seed a fake catalog row (#354).

``format_model_info_metadata`` used to swallow every exception and RETURN the
string ``"Error formatting metadata: ..."``. Both catalog builders stored that
string as ``model_metadata``, so a broken row looked populated, the error was
frozen into the bundled snapshot, and nothing in the logs pointed at the model.

Now the formatter propagates, and the per-model failure paths that already
exist in ``build_base_models`` / ``build_derived_models`` log the repo id and
skip the model. No network anywhere in this file.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from huggingface_hub import ModelInfo

from src.database import seed as seed_mod
from src.database.seed import Model_Config, Model_Seeder, Search_Config
from src.engines.cpu_engine import CPU_Engine
from src.utils.hf_model_metadata import format_model_info_metadata

ERROR_PREFIX = "Error formatting metadata"


class _BrokenInfo(ModelInfo):
    """A Hub payload whose ``sha`` blows up when the formatter reads it."""

    @property
    def sha(self):
        raise RuntimeError("hub payload broken")

    @sha.setter
    def sha(self, value):
        pass


def _healthy_info(model_id: str) -> Mock:
    info = Mock()
    info.id = model_id
    info.author = model_id.split("/")[0]
    info.sha = "abc123"
    info.downloads = 1000
    info.likes = 50
    info.tags = ["gguf", "conversational"]
    info.created_at = info.last_modified = None
    info.library_name = info.pipeline_tag = None
    info.private = info.gated = False
    return info


class _Size:
    size_bytes = None

    def to_string(self):
        return "1 GB"


def _seeder(monkeypatch, hf_api) -> Model_Seeder:
    monkeypatch.setattr(seed_mod.config, "LLM_Engine", CPU_Engine)
    monkeypatch.setattr(seed_mod, "get_disk_size_after_quant", lambda *a, **k: _Size())
    monkeypatch.setattr(seed_mod, "capture_generation_hints", lambda *a, **k: None)
    monkeypatch.setattr(
        seed_mod,
        "resolve_quant",
        lambda link, tag, api: f"quanter/{link.split('/')[-1]}-GGUF",
    )
    seeder = Model_Seeder(db=None, hf_api=hf_api)
    monkeypatch.setattr(
        seeder,
        "discover_instruct_models",
        lambda org, model_type: [
            Model_Config("Broken-7B", "org/broken-7b", model_type),
            Model_Config("Test-7B", "org/test-7b", model_type),
        ],
    )
    return seeder


# =====================================================================
# UNIT - the formatter no longer launders its own failure into a string
# =====================================================================


@pytest.mark.unit
def test_formatter_propagates_instead_of_returning_an_error_string():
    with pytest.raises(RuntimeError, match="hub payload broken"):
        format_model_info_metadata(_BrokenInfo(id="org/test-7b"))


@pytest.mark.unit
def test_formatter_healthy_payload_is_unchanged():
    out = format_model_info_metadata(_healthy_info("org/test-7b"), _Size(), True)
    assert out.startswith("Model ID: org/test-7b")
    assert "Author: org" in out
    assert "Size: 1 GB" in out
    assert ERROR_PREFIX not in out


# =====================================================================
# UNIT - base catalog: broken model skipped and logged, healthy one seeded
# =====================================================================


@pytest.mark.unit
def test_base_catalog_skips_a_broken_model_logs_its_repo_and_seeds_the_rest(monkeypatch, caplog):
    def model_info(link):
        return _BrokenInfo(id=link) if "broken" in link else _healthy_info(link)

    seeder = _seeder(monkeypatch, SimpleNamespace(model_info=model_info))
    with caplog.at_level(logging.WARNING, logger="erudi"):
        rows = seeder.build_base_models([("org", "test", "test")])

    # The catalog goes on without the broken model, and only without it.
    assert [r.link for r in rows] == ["quanter/test-7b-GGUF"]
    assert rows[0].model_metadata.startswith("Model ID: org/test-7b")
    assert ERROR_PREFIX not in rows[0].model_metadata
    # A skipped row is a WARNING, with the traceback attached so the broken
    # payload can be traced.
    assert any(
        r.levelno == logging.WARNING
        and "org/broken-7b" in r.message
        and "hub payload broken" in r.message
        and r.exc_info
        for r in caplog.records
    )


# =====================================================================
# UNIT - derived catalog: same contract on the community path
# =====================================================================


def _hit(model_id: str, cls=ModelInfo) -> ModelInfo:
    return cls(
        id=model_id,
        pipeline_tag="text-generation",
        tags=["gguf", "text-generation", "conversational"],
        downloads=123456,
        likes=789,
    )


@pytest.mark.unit
class TestDerivedCatalog:
    def _seeder(self, monkeypatch, hits):
        monkeypatch.setattr(seed_mod.config, "LLM_Engine", CPU_Engine)
        monkeypatch.setattr(seed_mod, "get_disk_size_after_quant", lambda *a, **k: _Size())
        monkeypatch.setattr(seed_mod, "capture_generation_hints", lambda *a, **k: None)
        api = SimpleNamespace(
            list_models=lambda **kw: list(hits),
            # Every repo lists one loadable quant, so the GGUF file check passes.
            model_info=lambda repo_id, **kw: SimpleNamespace(
                siblings=[SimpleNamespace(rfilename="model-Q4_K_M.gguf")]
            ),
        )
        return Model_Seeder(db=None, hf_api=api)

    def test_a_broken_model_is_skipped_and_logged_and_the_rest_seeded(self, monkeypatch, caplog):
        seeder = self._seeder(
            monkeypatch,
            [_hit("bartowski/Broken-8B-GGUF", _BrokenInfo), _hit("bartowski/Qwen3-8B-GGUF")],
        )
        with caplog.at_level(logging.WARNING, logger="erudi"):
            rows = seeder.build_derived_models(
                [Search_Config(search_term="", model_type="community", default_param_size=7.0)]
            )

        assert [r.link for r in rows] == ["bartowski/Qwen3-8B-GGUF"]
        assert rows[0].model_metadata.startswith("Model ID: bartowski/Qwen3-8B-GGUF")
        assert ERROR_PREFIX not in rows[0].model_metadata
        assert any(
            r.levelno >= logging.WARNING
            and "bartowski/Broken-8B-GGUF" in r.message
            and "hub payload broken" in r.message
            for r in caplog.records
        )
