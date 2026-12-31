"""Integrity validation of downloaded artifacts + precise load errors (#88).

Covers three seams, all CPU-only so CI (which runs the CPU engine) exercises
them end to end:

1. The pure validators in ``src.engines.integrity`` (GGUF magic/size, HF/MLX
   snapshot essential-file set) with ``tmp_path`` artifacts.
2. ``CPU_Engine.validate_local_artifact`` -- the GGUF gate wired into both the
   download-completion path and the pre-spawn load path.
3. ``endpoints._assert_downloaded_artifact_ok`` -- the failure path cleans up
   the artifacts and raises (so the job finalizes failed, never local=1).
4. ``runner._construction_error_message`` -- an EngineException raised in the
   load path reaches the chat user as its specific message (no traceback).

No network, no subprocess spawn: every artifact is a handful of bytes on disk.
"""

from __future__ import annotations

import json

import pytest

from src.core import config
from src.core.exceptions import EngineException
from src.engines import integrity
from src.engines.cpu_engine import CPU_Engine
from src.engines.mlx_engine import MLX_Engine
from src.utils.hf_model_metadata import measure_dir_size_gb
from tests._helpers import FakeDownloadQuery, is_mlx_platform
from tests._inference_mock import MAKE_FIXTURE_GGUF, load

pytestmark = pytest.mark.unit


# A minimal-but-valid GGUF payload: magic + some padding so size > 0.
_VALID_GGUF = integrity.GGUF_MAGIC + b"\x00" * 64


def _write_gguf_dir(tmp_path, name="model-q4_k_m.gguf", data=_VALID_GGUF):
    """Create a model directory holding a single .gguf and return the dir."""
    d = tmp_path / "mdl"
    d.mkdir(exist_ok=True)
    (d / name).write_bytes(data)
    return d


def _write_snapshot(tmp_path, *, config_json=True, tokenizer=True, weights=True):
    """Create an HF/MLX snapshot directory with a selectable essential set."""
    d = tmp_path / "snap"
    d.mkdir(exist_ok=True)
    if config_json:
        (d / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    if tokenizer:
        (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    if weights:
        (d / "model.safetensors").write_bytes(b"\x00" * 128)
    return d


# =====================================================================
# UNIT -- pure GGUF file validator
# =====================================================================


class TestValidateGgufFile:
    def test_empty_file_raises_empty(self, tmp_path):
        f = tmp_path / "empty.gguf"
        f.write_bytes(b"")
        with pytest.raises(EngineException, match="empty"):
            integrity.validate_gguf_file(f)

    def test_shorter_than_magic_raises_corrupted(self, tmp_path):
        f = tmp_path / "short.gguf"
        f.write_bytes(b"GG")  # non-empty but < 4 magic bytes
        with pytest.raises(EngineException, match="corrupted"):
            integrity.validate_gguf_file(f)


# =====================================================================
# UNIT -- pure HF/MLX snapshot validator
# =====================================================================


class TestValidateHfSnapshot:
    def test_complete_snapshot_passes(self, tmp_path):
        integrity.validate_hf_snapshot(_write_snapshot(tmp_path))

    def test_missing_dir_raises_folder_missing(self, tmp_path):
        with pytest.raises(EngineException, match="folder is missing"):
            integrity.validate_hf_snapshot(tmp_path / "ghost")

    def test_missing_config_raises(self, tmp_path):
        with pytest.raises(EngineException, match="config.json"):
            integrity.validate_hf_snapshot(_write_snapshot(tmp_path, config_json=False))

    def test_missing_tokenizer_raises(self, tmp_path):
        with pytest.raises(EngineException, match="tokenizer"):
            integrity.validate_hf_snapshot(_write_snapshot(tmp_path, tokenizer=False))

    def test_missing_weights_raises(self, tmp_path):
        with pytest.raises(EngineException, match="weights"):
            integrity.validate_hf_snapshot(_write_snapshot(tmp_path, weights=False))

    def test_empty_config_counts_as_missing(self, tmp_path):
        d = _write_snapshot(tmp_path)
        (d / "config.json").write_text("", encoding="utf-8")  # present but empty
        with pytest.raises(EngineException, match="config.json"):
            integrity.validate_hf_snapshot(d)

    def test_sentencepiece_tokenizer_accepted(self, tmp_path):
        d = _write_snapshot(tmp_path, tokenizer=False)
        (d / "tokenizer.model").write_bytes(b"\x00" * 16)  # spm instead of tokenizer.json
        integrity.validate_hf_snapshot(d)


# =====================================================================
# UNIT -- CPU_Engine.validate_local_artifact (GGUF gate, CI CPU path)
# =====================================================================


class TestCpuEngineValidateArtifact:
    def _engine(self):
        from src.engines.cpu_engine import CPU_Engine

        return CPU_Engine

    def test_valid_dir_passes(self, tmp_path):
        self._engine().validate_local_artifact(_write_gguf_dir(tmp_path))

    def test_valid_single_file_passes(self, tmp_path):
        f = tmp_path / "model-q4_k_m.gguf"
        f.write_bytes(_VALID_GGUF)
        self._engine().validate_local_artifact(f)

    def test_missing_dir_raises(self, tmp_path):
        with pytest.raises(EngineException, match="folder is missing"):
            self._engine().validate_local_artifact(tmp_path / "absent")

    def test_dir_without_gguf_raises(self, tmp_path):
        d = tmp_path / "mdl"
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")
        with pytest.raises(EngineException, match="no GGUF weights file"):
            self._engine().validate_local_artifact(d)

    def test_only_mmproj_gguf_is_not_a_model(self, tmp_path):
        d = tmp_path / "mdl"
        d.mkdir()
        (d / "mmproj-model-f16.gguf").write_bytes(_VALID_GGUF)
        with pytest.raises(EngineException, match="no GGUF weights file"):
            self._engine().validate_local_artifact(d)

    def test_corrupt_gguf_raises(self, tmp_path):
        with pytest.raises(EngineException, match="corrupted"):
            self._engine().validate_local_artifact(
                _write_gguf_dir(tmp_path, data=b"ZZZZ" + b"\x00" * 16)
            )


# =====================================================================
# UNIT -- download-completion gate cleans up and never lets local=1
# =====================================================================


class TestDownloadCompletionGate:
    def _use_cpu_engine(self, monkeypatch):
        from src.engines.cpu_engine import CPU_Engine

        monkeypatch.setattr(config, "LLM_Engine", CPU_Engine)

    def test_valid_artifact_passes_and_keeps_files(self, tmp_path, monkeypatch):
        from src.domains.llms.endpoints import _assert_downloaded_artifact_ok

        self._use_cpu_engine(monkeypatch)
        final_dir = _write_gguf_dir(tmp_path)
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()

        _assert_downloaded_artifact_ok(final_dir, temp_dir)  # no raise

        assert final_dir.exists()  # valid artifact is left in place

    def test_invalid_artifact_raises_and_cleans_up(self, tmp_path, monkeypatch):
        from src.domains.llms.endpoints import _assert_downloaded_artifact_ok

        self._use_cpu_engine(monkeypatch)
        # A "completed" download whose final dir has no usable GGUF.
        final_dir = tmp_path / "final"
        final_dir.mkdir()
        (final_dir / "config.json").write_text("{}", encoding="utf-8")
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()

        with pytest.raises(EngineException, match="incomplete or invalid"):
            _assert_downloaded_artifact_ok(final_dir, temp_dir)

        # Artifacts removed (mirrors delete_llm): both dirs are gone.
        assert not final_dir.exists()
        assert not temp_dir.exists()

    def test_no_engine_validator_is_a_noop(self, tmp_path, monkeypatch):
        from src.domains.llms.endpoints import _assert_downloaded_artifact_ok

        class _NoValidator:
            pass

        monkeypatch.setattr(config, "LLM_Engine", _NoValidator)
        final_dir = tmp_path / "final"
        final_dir.mkdir()
        # Must not raise and must not delete anything when the engine has no gate.
        _assert_downloaded_artifact_ok(final_dir, tmp_path / "temp")
        assert final_dir.exists()


# =====================================================================
# UNIT -- download completion rewrites the displayed size from disk (#220)
# =====================================================================


class TestDownloadCompletionSize:
    """After a (fake) download passes the #88 gate, the model's displayed size is
    the REAL on-disk footprint, not the catalog-time guess. Drives the actual
    ``_run_download_task`` with in-memory rows (SessionLocal is not DB-bound in
    tests) so the exact finalization path is exercised."""

    def test_size_is_measured_before_the_job_goes_terminal(self, tmp_path, monkeypatch):
        """The size rewrite must not sit behind the capability probes (#349).

        The UI refreshes the instant it polls "completed". While the rewrite
        lived after the probes -- which take ~10s on a 7B GGUF, and minutes in
        the #291 case -- the freshly installed card rendered the catalog's
        pre-download guess and only corrected itself on a manual reload.

        Probing is best-effort, so a probe blowing up must not take the measured
        size with it either: that is the same ordering, stated as a failure.
        """
        from src.domains.llms import endpoints
        from src.domains.llms import repository
        from src.engines.cpu_engine import CPU_Engine
        from src.entities.Llm import Llm
        from src.entities.DownloadJob import DownloadJobModel

        monkeypatch.setattr(config, "LLM_Engine", CPU_Engine)

        def _probe_boom(link):
            raise RuntimeError("probe hung and was torn down")

        monkeypatch.setattr(repository, "detect_supports_tools", _probe_boom)
        monkeypatch.setattr(repository, "detect_supports_vision", _probe_boom)
        # The sampling hints are read from the Hub for a fresh download: kept
        # off the network (``org/model`` does not exist there anyway).
        monkeypatch.setattr(endpoints, "_capture_hints_for_download", lambda *_args: None)

        final_dir = _write_gguf_dir(tmp_path)
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()

        llm = Llm(
            name="Model",
            local=2,
            type="qwen",
            param_size=7.0,
            link=str(final_dir),
            model_metadata="Model ID: org/model\nSize: ~40.2 GB\nParameters: 7B",
        )
        job = DownloadJobModel(
            remote_model_id="org/model",
            local_model_id=1,
            remote_model_link="org/model",
            temp_local_model_link=str(temp_dir),
            final_local_model_link=str(final_dir),
            status="pending",  # as _start_download creates it
        )

        # Record the metadata as it stood the moment the job became terminal --
        # that is exactly what the UI's next poll would render.
        seen = {}

        class _FakeSession:
            def query(self, model):
                return FakeDownloadQuery(model, job, llm)

            def commit(self):
                if job.status == "completed" and "at_completion" not in seen:
                    seen["at_completion"] = llm.model_metadata

            def rollback(self):
                pass

            def close(self):
                pass

        monkeypatch.setattr(endpoints, "SessionLocal", lambda: _FakeSession())

        async def _fake_download(*args, **kwargs):
            return None

        monkeypatch.setattr(endpoints, "download_llm", _fake_download)

        endpoints._run_download_task("org/model", 1, temp_dir, final_dir, job_id=1)

        # Finalized ready, the catalog guess replaced by the measured size.
        assert llm.local == 1
        assert job.status == "completed"
        assert "Parameters: 7B" in llm.model_metadata  # other lines preserved
        measured = measure_dir_size_gb(final_dir)
        # The size was already correct at the instant the job went terminal.
        assert f"Disk Size GB: {measured:.2f}" in seen["at_completion"]
        assert "40.2" not in seen["at_completion"]
        # And a failed probe left it correct rather than rolling it back.
        assert f"Disk Size GB: {measured:.2f}" in llm.model_metadata


# =====================================================================
# UNIT -- runner surfaces the specific engine load error to the user
# =====================================================================


class TestConstructionErrorMessage:
    def test_engine_exception_carries_specific_message(self):
        from src.agents.runner import ERROR_SENTINEL, _construction_error_message

        exc = EngineException(
            message=integrity.incomplete_message("the GGUF weights file is corrupted")
        )
        out = _construction_error_message(exc)

        assert out.startswith(ERROR_SENTINEL)
        assert out.isascii()
        assert "corrupted" in out
        # Blames the model, offers the two real remedies, and explicitly does
        # NOT pin it on the network.
        assert "not your connection" in out
        assert "retry the download" in out
        assert "choose another model" in out
        assert "Traceback" not in out  # curated message only, never a stack trace

    def test_generic_exception_uses_generic_message(self):
        from src.agents.runner import ERROR_MESSAGE, _construction_error_message

        assert _construction_error_message(RuntimeError("boom")) == ERROR_MESSAGE


# =====================================================================
# UNIT -- a model that replaces another (assert_complete_artifact, #560)
# =====================================================================


def _index(folder, *shards):
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"w{i}": name for i, name in enumerate(shards)}}),
        encoding="utf-8",
    )


class TestCompleteSnapshot:
    """The download gate asks for one weights file; before the old model is
    deleted, every shard and the architecture count."""

    @pytest.mark.skipif(not is_mlx_platform(), reason="reads the installed mlx-vlm")
    def test_a_whole_snapshot_passes(self, tmp_path):
        folder = _write_snapshot(tmp_path)
        MLX_Engine.assert_complete_artifact(folder)
        shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        for name in shards:
            (folder / name).write_bytes(b"x")
        _index(folder, *shards)
        MLX_Engine.assert_complete_artifact(folder)

    @pytest.mark.parametrize("content", [None, b""])
    def test_a_shard_the_index_names_must_hold_something(self, tmp_path, content):
        folder = _write_snapshot(tmp_path)
        if content is not None:
            (folder / "model-00002-of-00002.safetensors").write_bytes(content)
        _index(folder, "model.safetensors", "model-00002-of-00002.safetensors")
        with pytest.raises(EngineException, match="model-00002-of-00002.safetensors"):
            MLX_Engine.assert_complete_artifact(folder)

    def test_a_missing_part_shows_without_an_index(self, tmp_path):
        folder = _write_snapshot(tmp_path, weights=False)
        (folder / "model-00001-of-00002.safetensors").write_bytes(b"x")
        with pytest.raises(EngineException, match="1 of 2 parts"):
            MLX_Engine.assert_complete_artifact(folder)

    @pytest.mark.parametrize("index", ["{", "[]", '{"weight_map": []}'])
    def test_an_unreadable_index_is_refused(self, tmp_path, index):
        folder = _write_snapshot(tmp_path)
        (folder / "model.safetensors.index.json").write_text(index, encoding="utf-8")
        with pytest.raises(EngineException, match="index"):
            MLX_Engine.assert_complete_artifact(folder)

    @pytest.mark.skipif(not is_mlx_platform(), reason="reads the installed mlx-vlm")
    def test_the_architecture_must_be_one_mlx_vlm_ships(self, tmp_path):
        folder = _write_snapshot(tmp_path)
        for known in ("qwen3", "Gemma3", "kimi_k2", "phi-msft"):  # as is, by case, remapped
            (folder / "config.json").write_text(json.dumps({"model_type": known}))
            MLX_Engine.assert_complete_artifact(folder)
        for unknown in ({"model_type": "no_such_arch"}, {"model_type": "../x"}, {}):
            (folder / "config.json").write_text(json.dumps(unknown))
            with pytest.raises(EngineException, match="architecture"):
                MLX_Engine.assert_complete_artifact(folder)


class TestCompleteGguf:
    def _built(self, tmp_path):
        return load(MAKE_FIXTURE_GGUF).build("template", tmp_path)

    def test_a_whole_gguf_passes(self, tmp_path):
        CPU_Engine.assert_complete_artifact(self._built(tmp_path))

    def test_every_part_of_a_split_must_hold_something(self, tmp_path):
        folder = self._built(tmp_path)
        weights = next(folder.glob("*.gguf"))
        first = weights.rename(folder / "m-Q4_K_M-00001-of-00002.gguf")
        second = folder / "m-Q4_K_M-00002-of-00002.gguf"
        with pytest.raises(EngineException, match="1 of 2 parts"):
            CPU_Engine.assert_complete_artifact(folder)
        second.write_bytes(b"")
        with pytest.raises(EngineException, match="1 of 2 parts"):
            CPU_Engine.assert_complete_artifact(folder)
        second.write_bytes(first.read_bytes())
        CPU_Engine.assert_complete_artifact(folder)

    def test_a_header_that_cannot_be_read_is_refused(self, tmp_path):
        """The download gate reads four bytes of it."""
        folder = _write_gguf_dir(tmp_path)
        CPU_Engine.validate_local_artifact(folder)
        with pytest.raises(EngineException, match="header"):
            CPU_Engine.assert_complete_artifact(folder)
