"""Tests for download file selection (_select_download_files) and total-size accuracy.

Covers issue #170: for GGUF repos the download total must be computed from the
files actually downloaded (single best quant + mmproj + small aux), not from the
whole repository. The selection logic is a pure helper so it can be tested
without mocking HuggingFace.

All HuggingFace API calls are mocked; no network access occurs.
"""

import json
from pathlib import Path

import pytest
from unittest.mock import patch, MagicMock

from src.core import config
from src.core.exceptions import HuggingFaceAPIException, InvalidInputException
from src.domains.llms.services import _select_download_files, download_llm, gguf_split_siblings


TEN_MB = 10 * 1024 * 1024


class Fake_GGUF_Engine:
    """Minimal engine stand-in: GGUF-based, everything runnable."""

    USES_GGUF = True
    FORMAT_TAG = "gguf"

    @classmethod
    def is_runnable(cls, model_link: str) -> bool:
        return True


class TestSelectDownloadFilesGguf:
    """GGUF repos: only the best quant + mmproj + small aux files are selected."""

    def setup_method(self):
        self.file_sizes = {
            "model-F16.gguf": 8_000_000_000,
            "model-Q8_0.gguf": 3_000_000_000,
            "model-Q4_K_M.gguf": 800_000_000,
            "mmproj-model-f16.gguf": 600_000_000,
            "config.json": 2_000,
            "README.md": 5_000,
            "tokenizer.model": 15 * 1024 * 1024,  # aux >= 10 MB -> excluded
        }
        self.all_repo_files = list(self.file_sizes.keys())

    def test_picks_best_quant_plus_mmproj_plus_small_aux(self):
        """Selection is exactly best gguf + mmproj + aux files under 10 MB."""
        selection = _select_download_files(self.all_repo_files, self.file_sizes, uses_gguf=True)

        assert selection.best_gguf == "model-Q4_K_M.gguf"
        assert selection.mmproj_files == ["mmproj-model-f16.gguf"]
        assert set(selection.small_aux) == {"config.json", "README.md"}
        assert set(selection.files) == {
            "model-Q4_K_M.gguf",
            "mmproj-model-f16.gguf",
            "config.json",
            "README.md",
        }

    async def test_the_download_total_is_the_selection_not_the_repo(self, tmp_path, monkeypatch):
        """#170: the size the progress bar counts against is what download_llm
        fetches (the quant, its projector, the small aux files), not the sum
        of the repository."""
        from types import SimpleNamespace

        from src.domains.llms import services as llm_services

        sizes = self.file_sizes
        api = MagicMock()
        api.repo_info.return_value = SimpleNamespace(
            siblings=[SimpleNamespace(rfilename=f, size=n) for f, n in sizes.items()],
            tags=["gguf"],
            library_name=None,
        )
        api.list_repo_files.return_value = list(sizes)
        requested = []

        class Fs:
            def get_file(self, remote, dest, callback):
                requested.append(remote.removeprefix("org/model-GGUF/"))
                with open(dest, "wb") as handle:
                    handle.write(b"\x00")

        async def no_eta(self, interval=20.0):
            return None

        monkeypatch.setattr(llm_services, "HfApi", lambda token=None: api)
        monkeypatch.setattr(llm_services, "HfFileSystem", lambda token=None: Fs())
        monkeypatch.setattr(llm_services.DownloadTracker, "monitor_eta", no_eta)
        monkeypatch.setattr(config, "LLM_Engine", Fake_GGUF_Engine)
        tracker = llm_services.DownloadTracker()

        await download_llm(
            model_link="org/model-GGUF",
            model_id=1,
            temp_save_dir=str(tmp_path / "temp"),
            final_save_dir=str(tmp_path / "final"),
            tracker=tracker,
        )

        assert sorted(requested) == sorted(
            ["model-Q4_K_M.gguf", "mmproj-model-f16.gguf", "config.json", "README.md"]
        )
        assert tracker.total_bytes == 800_000_000 + 600_000_000 + 2_000 + 5_000

    def test_aux_boundary_10mb_excluded_below_included(self):
        """Aux file of exactly 10 MB is excluded; 10 MB - 1 byte is included."""
        file_sizes = {
            "model-Q4_0.gguf": 500_000_000,
            "at_limit.bin": TEN_MB,
            "under_limit.bin": TEN_MB - 1,
        }
        selection = _select_download_files(list(file_sizes.keys()), file_sizes, uses_gguf=True)

        assert "under_limit.bin" in selection.files
        assert "at_limit.bin" not in selection.files

    def test_no_gguf_returns_empty_selection(self):
        """Contract: with no .gguf in the repo the helper signals it via best_gguf=None."""
        file_sizes = {"config.json": 2_000, "model.safetensors": 4_000_000_000}
        selection = _select_download_files(list(file_sizes.keys()), file_sizes, uses_gguf=True)

        assert selection.best_gguf is None
        assert selection.files == []


class TestGgufSplitSiblings:
    """Split-GGUF quants (e.g. Qwen2.5-7B's Q4_K_M ships as 2 files) must pull
    in every part, not just the one pick_best_gguf named (real QA reproduction:
    downloading only part 1 left a model that llama-server crashes loading,
    with the exact 'failed to open GGUF file …-00002-of-00002.gguf' error)."""

    def test_split_filename_pulls_in_all_parts_in_order(self):
        repo_files = [
            "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",  # deliberately out of order
            "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
            "config.json",
            "README.md",
        ]
        result = gguf_split_siblings("qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf", repo_files)
        assert result == [
            "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
            "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
        ]

    def test_three_way_split_all_included(self):
        repo_files = [f"model-q8_0-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
        result = gguf_split_siblings(repo_files[1], repo_files)
        assert result == repo_files

    def test_different_quant_with_same_part_count_not_conflated(self):
        """Two different split quants sharing -00001-of-00002 must not cross-pollinate."""
        repo_files = [
            "model-q4_k_m-00001-of-00002.gguf",
            "model-q4_k_m-00002-of-00002.gguf",
            "model-q8_0-00001-of-00002.gguf",
            "model-q8_0-00002-of-00002.gguf",
        ]
        result = gguf_split_siblings("model-q4_k_m-00001-of-00002.gguf", repo_files)
        assert result == ["model-q4_k_m-00001-of-00002.gguf", "model-q4_k_m-00002-of-00002.gguf"]

    def test_select_download_files_includes_all_split_parts(self):
        """End-to-end through _select_download_files, not just the helper."""
        file_sizes = {
            "model-q4_k_m-00001-of-00002.gguf": 4_000_000_000,
            "model-q4_k_m-00002-of-00002.gguf": 3_500_000_000,
            "model-f16.gguf": 14_000_000_000,
            "config.json": 2_000,
        }
        all_repo_files = list(file_sizes.keys())
        selection = _select_download_files(all_repo_files, file_sizes, uses_gguf=True)

        assert selection.best_gguf == "model-q4_k_m-00001-of-00002.gguf"
        assert set(selection.files) == {
            "model-q4_k_m-00001-of-00002.gguf",
            "model-q4_k_m-00002-of-00002.gguf",
            "config.json",
        }
        # The total the UI shows must cover both parts, not just part 1 (#170-adjacent).
        selected_total = sum(file_sizes.get(f, 0) for f in selection.files)
        assert selected_total == 4_000_000_000 + 3_500_000_000 + 2_000


class TestIncompleteSplitIsRejected:
    """A split quant whose repo listing is missing a part must not be downloaded.

    `gguf_split_siblings` deliberately never invents a filename, so a listing
    with a hole yields fewer parts than the `-of-MMMMM` suffix promises. Left
    alone that reproduces exactly the failure #360 removed -- a download that
    reports success and leaves a model llama-server cannot load -- only reached
    from a rarer direction. Failing at selection time costs seconds; failing
    after the transfer costs the user a multi-gigabyte download.
    """

    def test_missing_part_raises_and_names_what_is_missing(self):
        file_sizes = {
            "model-q4_k_m-00001-of-00003.gguf": 4_000_000_000,
            "model-q4_k_m-00003-of-00003.gguf": 3_500_000_000,
            "config.json": 2_000,
        }
        with pytest.raises(HuggingFaceAPIException) as excinfo:
            _select_download_files(list(file_sizes.keys()), file_sizes, uses_gguf=True)
        message = str(excinfo.value)
        assert "3" in message  # declares three parts
        assert "2" in message  # part 2 is the one missing

    def test_lone_part_of_a_split_raises(self):
        """The shape `gguf_split_siblings` returns as a bare [chosen] fallback."""
        file_sizes = {"model-q4_k_m-00001-of-00002.gguf": 4_000_000_000}
        with pytest.raises(HuggingFaceAPIException):
            _select_download_files(list(file_sizes.keys()), file_sizes, uses_gguf=True)


class TestSelectDownloadFilesNonGguf:
    """Non-GGUF repos: every repo file with a known size is selected."""

    def test_selects_all_files_present_in_file_sizes(self):
        """All files present in file_sizes are selected; exclusions are respected."""
        all_repo_files = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "config.json",
            "consolidated.safetensors",  # in FILES_TO_EXCLUDE -> absent from file_sizes
        ]
        file_sizes = {
            "model-00001-of-00002.safetensors": 5_000_000_000,
            "model-00002-of-00002.safetensors": 5_000_000_000,
            "config.json": 2_000,
        }
        selection = _select_download_files(all_repo_files, file_sizes, uses_gguf=False)

        assert set(selection.files) == set(file_sizes.keys())
        assert "consolidated.safetensors" not in selection.files


class TestDownloadLlmNoGgufError:
    """A GGUF repo with no .gguf is refused before any transfer (#408)."""

    async def test_download_llm_raises_invalid_input_with_repo_id(self, tmp_path):
        repo_id = "fake-org/fake-gguf-repo"
        sibling = MagicMock()
        sibling.rfilename = "config.json"
        sibling.size = 2_000
        repo_info = MagicMock()
        repo_info.siblings = [sibling]
        repo_info.tags = ["gguf"]

        mock_api = MagicMock()
        mock_api.repo_info.return_value = repo_info
        mock_api.list_repo_files.return_value = ["config.json"]
        fs = MagicMock()

        with (
            patch("src.domains.llms.services.HfApi", return_value=mock_api),
            patch("src.domains.llms.services.HfFileSystem", return_value=fs),
            patch.object(config, "LLM_Engine", Fake_GGUF_Engine),
        ):
            with pytest.raises(InvalidInputException, match=f"{repo_id} has no gguf artefact"):
                await download_llm(
                    model_link=repo_id,
                    model_id=1,
                    temp_save_dir=str(tmp_path / "temp"),
                    final_save_dir=str(tmp_path / "final"),
                    job_id=None,
                )
        fs.get_file.assert_not_called()


# Recorded Hub listings of quant repos that ship draft models (MTP, DFlash,
# DSpark), an imatrix and quants in a sub-folder per quant (#922).
_LISTINGS = json.loads(
    (Path(__file__).parent / "fixtures" / "gguf_repo_listings.json").read_text()
)["listings"]


def _selection(repo):
    sizes = {name: size for name, size in _LISTINGS[repo].items() if size}
    return _select_download_files(list(_LISTINGS[repo]), sizes, uses_gguf=True, log=False)


@pytest.mark.parametrize(
    "repo, model_files",
    [
        # The top-level q4_k_m file is a 240 MB DFlash draft of the model.
        (
            "unsloth/Qwen4-35B-A3B-GGUF",
            [
                "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
            ],
        ),
        # The top-level q8_0 file is a DSpark draft; no quant carries a preferred
        # name, so the first quant in name order stands, all its parts.
        (
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
            [
                f"UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-0000{i}-of-00005.gguf"
                for i in range(1, 6)
            ],
        ),
        # A top-level mtp-*-Q8_0.gguf draft beside the Q8_0 quant's folder.
        (
            "unsloth/Qwen3.8-Flash-Next-GGUF",
            [f"Q8_0/Qwen3.8-Flash-Next-Q8_0-0000{i}-of-00006.gguf" for i in range(1, 7)],
        ),
        (
            "unsloth/MiniMax-M3.1-Flash-GGUF",
            [f"UD-IQ1_M/MiniMax-M3.1-Flash-UD-IQ1_M-0000{i}-of-00004.gguf" for i in range(1, 5)],
        ),
        # A DFlash draft and the vision projectors beside one MXFP4 model.
        ("kernelpool/MiMo-V2.6-Flash-MOPD-MXFP4-GGUF", ["MiMo-V2.6-Flash-MOPD-MXFP4.gguf"]),
        (
            "ggml-org/MiMo-V2.6-Flash-RL-GGUF",
            [f"MiMo-V2.6-Flash-RL-MXFP4-0000{i}-of-00002.gguf" for i in range(1, 3)],
        ),
        ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", ["gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"]),
    ],
)
def test_a_draft_model_is_never_downloaded_as_the_model(repo, model_files):
    selection = _selection(repo)
    gguf = [f for f in selection.files if f.endswith(".gguf") and "mmproj" not in f.lower()]
    assert gguf == model_files
    assert selection.best_gguf == model_files[0]


@pytest.mark.parametrize(
    "repo",
    [
        # Every quant is raw byte pieces: only the imatrix is a .gguf file.
        "mradermacher/Kimi-K2-Base-i1-GGUF",
        # Byte pieces and a DFlash draft.
        "kernelpool/MiMo-V2.6-Pro-MOPD-MXFP4-GGUF",
    ],
)
def test_a_repo_with_only_auxiliary_ggufs_offers_nothing(repo):
    assert _selection(repo).best_gguf is None


def test_the_measured_size_is_the_model_not_a_draft():
    selection = _selection("unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
    sizes = _LISTINGS["unsloth/DeepSeek-V4.1-Flash-1017-GGUF"]
    total = sum(sizes[f] for f in selection.files)
    assert total > 250e9  # five IQ1_M parts, not the 8 GB DSpark draft


def test_a_vision_named_file_is_the_model_only_when_it_is_alone():
    from src.engines.gguf_files import pick_model_gguf

    # Beside a model, <name>-Vision-<precision>.gguf is a projector...
    assert pick_model_gguf(["M-MXFP4.gguf", "M-Vision-Q8_0.gguf"]) == "M-MXFP4.gguf"
    # ...alone (with its mmproj), it is the model.
    assert (
        pick_model_gguf(["erudi-fixture-vision-f16.gguf", "mmproj-erudi-fixture-vision-f16.gguf"])
        == "erudi-fixture-vision-f16.gguf"
    )
