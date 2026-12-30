"""GGUF weights published as raw byte chunks are never selected, sized or downloaded.

llama.cpp's own split convention is ``<name>-NNNNN-of-MMMMM.gguf``: every part is a
valid GGUF file and the loader stitches them together. Some uploaders instead cut
one big ``.gguf`` into byte-level pieces (``-chunk-001-of-018.gguf``,
``.gguf.part1of2``, ``.gguf.a``, ``.gguf-split-a``). Only the first piece carries a
GGUF header, so nothing can load them until they are concatenated, which Erudi
does not do.

``stevescot1979/DeepSeek-V3.2-MXFP4-GGUF`` is the real case (#524): the resolver
picked it for DeepSeek V3.2, the catalog sized one 21.5 GB chunk of a 366 GB model,
and a download would have fetched that one unloadable chunk. The listing below is
that repo's, as the Hub reports it.

All HuggingFace API calls are faked; no network access occurs.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.core import config
from src.core.exceptions import InvalidInputException
from src.domains.llms import services as llm_services
from src.domains.llms.services import (
    _select_download_files,
    has_downloadable_gguf,
    is_byte_split_gguf,
    pick_best_gguf,
)
from src.utils.hf_model_metadata import _chosen_artifact_bytes

pytestmark = pytest.mark.unit

CHUNK_BYTES = 21_474_836_480

# The Hub listing of stevescot1979/DeepSeek-V3.2-MXFP4-GGUF (name, size in bytes).
DEEPSEEK_V32_BYTE_SPLIT_LISTING = (
    [(".gitattributes", 2_923)]
    + [(f"DeepSeek-V3.2-MXFP4-chunk-{n:03d}-of-018.gguf", CHUNK_BYTES) for n in range(1, 18)]
    + [("DeepSeek-V3.2-MXFP4-chunk-018-of-018.gguf", 1_186_389_088), ("README.md", 3_118)]
)
DEEPSEEK_V32_BYTE_SPLIT_FILES = [name for name, _size in DEEPSEEK_V32_BYTE_SPLIT_LISTING]


class Fake_GGUF_Engine:
    """llama.cpp stand-in (CPU/CUDA): consumes .gguf files."""

    USES_GGUF = True
    FORMAT_TAG = "gguf"

    @classmethod
    def is_runnable(cls, model_link: str) -> bool:
        return True


class TestIsByteSplitGguf:
    @pytest.mark.parametrize(
        "filename",
        [
            "DeepSeek-V3.2-MXFP4-chunk-001-of-018.gguf",
            "sub/dir/model-CHUNK-0001-OF-0003.GGUF",
            "Llama-2-70b-chat-hf.i1-Q6_K.gguf.part1of2",
            "Llama-3.1-70B-Instruct-Q5_K_M.gguf.a",
            "falcon-40b-f16.gguf-split-a",
            "FALCON-40B-F16.GGUF-SPLIT-A",
        ],
    )
    def test_byte_split_conventions_match(self, filename):
        assert is_byte_split_gguf(filename) is True

    @pytest.mark.parametrize(
        "filename",
        [
            "Qwen3.5-122B-A10B-Q4_K_M-00001-of-00003.gguf",
            "zai-org.GLM-5.3-Flash.Q4_K_M.gguf-00001-of-00015.gguf",
            "model-Q4_K_M.gguf",
            "imatrix_unsloth.gguf_file",
            "model.gguf.json",
        ],
    )
    def test_loadable_files_do_not_match(self, filename):
        assert is_byte_split_gguf(filename) is False

    def test_chunk_named_five_digit_pieces_are_read_as_raw_chunks(self):
        # Ambiguous by name alone: raw chunks padded to five digits and a llama.cpp
        # split whose prefix ends in "chunk" look the same. Refusing is the safe
        # side; downloading every piece would only fail when the loader opens them.
        assert is_byte_split_gguf("model-chunk-00001-of-00002.gguf") is True


class TestSelectionSkipsByteSplits:
    def test_repo_with_a_byte_split_and_a_normal_quant_selects_the_normal_one(self):
        file_sizes = {
            "model-Q4_K_M-chunk-001-of-002.gguf": 4_000_000_000,
            "model-Q4_K_M-chunk-002-of-002.gguf": 1_000_000_000,
            "model-Q8_0.gguf": 8_000_000_000,
            "config.json": 2_000,
        }
        files = list(file_sizes)

        assert pick_best_gguf(files) == "model-Q8_0.gguf"
        selection = _select_download_files(files, file_sizes, uses_gguf=True)
        assert selection.best_gguf == "model-Q8_0.gguf"
        assert set(selection.files) == {"model-Q8_0.gguf", "config.json"}

    def test_repo_with_only_byte_splits_selects_nothing(self):
        file_sizes = dict(DEEPSEEK_V32_BYTE_SPLIT_LISTING)

        assert pick_best_gguf(DEEPSEEK_V32_BYTE_SPLIT_FILES) is None
        selection = _select_download_files(
            DEEPSEEK_V32_BYTE_SPLIT_FILES, file_sizes, uses_gguf=True
        )
        assert selection.best_gguf is None
        assert selection.files == []

    def test_byte_split_projector_is_never_selected(self):
        file_sizes = {
            "model-Q4_K_M.gguf": 4_000_000_000,
            "mmproj-model-f16.gguf": 600_000_000,
            "mmproj-model-f32-chunk-001-of-002.gguf": 700_000_000,
            "mmproj-model-f32-chunk-002-of-002.gguf": 500_000_000,
        }
        selection = _select_download_files(list(file_sizes), file_sizes, uses_gguf=True)
        assert selection.mmproj_files == ["mmproj-model-f16.gguf"]

    def test_small_byte_split_piece_is_not_taken_as_an_auxiliary_file(self):
        file_sizes = {
            "model-Q4_K_M.gguf": 400_000_000,
            "tiny-f16.gguf.a": 4_000_000,
            "tiny-f16.gguf.b": 3_000_000,
            "config.json": 2_000,
        }
        selection = _select_download_files(list(file_sizes), file_sizes, uses_gguf=True)
        assert set(selection.files) == {"model-Q4_K_M.gguf", "config.json"}


class TestHasDownloadableGguf:
    def _api(self, files):
        api = MagicMock()
        api.model_info.return_value = SimpleNamespace(
            siblings=[SimpleNamespace(rfilename=name) for name in files]
        )
        return api

    def test_true_for_a_complete_loadable_quant(self):
        api = self._api(["model-Q4_K_M.gguf", "README.md"])
        assert has_downloadable_gguf("org/model-GGUF", api) is True

    def test_false_for_byte_splits_only(self):
        api = self._api(DEEPSEEK_V32_BYTE_SPLIT_FILES)
        assert has_downloadable_gguf("stevescot1979/DeepSeek-V3.2-MXFP4-GGUF", api) is False

    def test_false_for_a_standard_split_with_a_missing_part(self):
        # The downloader refuses this listing too (_assert_split_is_complete).
        api = self._api(["model-q4_k_m-00001-of-00002.gguf"])
        assert has_downloadable_gguf("org/model-GGUF", api) is False

    def test_listing_failure_propagates_to_the_caller(self):
        api = MagicMock()
        api.model_info.side_effect = RuntimeError("hub down")
        with pytest.raises(RuntimeError, match="hub down"):
            has_downloadable_gguf("org/model-GGUF", api)


class TestSizingOfTheDeepSeekByteSplitRepo:
    def test_catalog_size_is_never_one_chunk(self, monkeypatch):
        monkeypatch.setattr(config, "LLM_Engine", Fake_GGUF_Engine)
        repo_info = SimpleNamespace(
            siblings=[
                SimpleNamespace(rfilename=name, size=size)
                for name, size in DEEPSEEK_V32_BYTE_SPLIT_LISTING
            ]
        )

        total = _chosen_artifact_bytes(repo_info)

        # Nothing is selectable, so the size is the whole repository -- the real
        # 366 GB -- and never the first 21.5 GB chunk.
        assert total == sum(size for _name, size in DEEPSEEK_V32_BYTE_SPLIT_LISTING)
        assert total > 360_000_000_000


class _RecordingFs:
    """Fake HfFileSystem that records every transfer request."""

    def __init__(self):
        self.requested = []

    def get_file(self, remote, dest, callback):
        self.requested.append(remote)


class TestDownloadRefusesByteSplits:
    async def test_download_llm_fetches_nothing(self, monkeypatch, tmp_path):
        async def _instant(self, interval=20.0):
            return None

        monkeypatch.setattr(llm_services.DownloadTracker, "monitor_eta", _instant)
        monkeypatch.setattr(config, "LLM_Engine", Fake_GGUF_Engine)
        api = MagicMock()
        api.repo_info.return_value = SimpleNamespace(
            siblings=[
                SimpleNamespace(rfilename=name, size=size)
                for name, size in DEEPSEEK_V32_BYTE_SPLIT_LISTING
            ],
            tags=["gguf"],
            library_name=None,
        )
        api.list_repo_files.return_value = list(DEEPSEEK_V32_BYTE_SPLIT_FILES)
        fs = _RecordingFs()
        monkeypatch.setattr(llm_services, "HfApi", lambda token=None: api)
        monkeypatch.setattr(llm_services, "HfFileSystem", lambda token=None: fs)

        with pytest.raises(InvalidInputException, match="raw chunks"):
            await llm_services.download_llm(
                model_link="stevescot1979/DeepSeek-V3.2-MXFP4-GGUF",
                model_id=1,
                temp_save_dir=str(tmp_path / "temp_1"),
                final_save_dir=str(tmp_path / "1"),
                job_id=None,
            )

        assert fs.requested == []
        assert not any((tmp_path / "temp_1").iterdir())
