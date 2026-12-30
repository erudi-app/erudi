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
    (Path(__file__).parent / "fixtures" / "gguf_repo_listings.json").read_text(encoding="utf-8")
)["listings"]


def _selection(repo):
    sizes = {name: size for name, size in _LISTINGS[repo].items() if size}
    return _select_download_files(list(_LISTINGS[repo]), sizes, uses_gguf=True, log=False)


def _parts(folder, stem, count):
    return [f"{folder}{stem}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]


# What the download takes from each recorded listing: the model (every part of a
# split) and at most one projector, the one the engine loads.
SELECTIONS = [
    # A 240 MB DFlash draft named ...-Q4_K_M.gguf sits beside the quants.
    (
        "unsloth/Qwen4-35B-A3B-GGUF",
        _parts("UD-Q4_K_M/", "Qwen4-35B-A3B-UD-Q4_K_M", 2),
        "mmproj-F16.gguf",
    ),
    # No Q4_K_M: the Q4 tier's UD-Q4_K_XL, never the first name (UD-IQ1_M), nor
    # the DSpark draft named ...-Q8_0.gguf.
    (
        "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        _parts("UD-Q4_K_XL/", "DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL", 9),
        "mmproj-F16.gguf",
    ),
    (
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        _parts("UD-Q4_K_XL/", "Qwen3.8-Flash-Next-UD-Q4_K_XL", 4),
        "mmproj-F16.gguf",
    ),
    # No F16 projector: BF16.
    (
        "unsloth/MiniMax-M3.1-Flash-GGUF",
        _parts("UD-Q4_K_XL/", "MiniMax-M3.1-Flash-UD-Q4_K_XL", 7),
        "mmproj-BF16.gguf",
    ),
    # MXFP4 is the Q4 tier; the Vision-* files are projectors the download
    # does not know (no mmproj name).
    ("kernelpool/MiMo-V2.6-Flash-MOPD-MXFP4-GGUF", ["MiMo-V2.6-Flash-MOPD-MXFP4.gguf"], None),
    # MXFP4 before Q2_K.
    (
        "ggml-org/MiMo-V2.6-Flash-RL-GGUF",
        _parts("", "MiMo-V2.6-Flash-RL-MXFP4", 2),
        "mmproj-MiMo-V2.6-Flash-RL-BF16.gguf",
    ),
    (
        "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        ["gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"],
        "mmproj-F16.gguf",
    ),
]


@pytest.mark.parametrize("repo, model_files, projector", SELECTIONS)
def test_the_download_takes_the_model_and_one_projector(repo, model_files, projector):
    selection = _selection(repo)
    gguf = [f for f in selection.files if f.endswith(".gguf") and "mmproj" not in f.lower()]
    assert gguf == model_files
    assert selection.best_gguf == model_files[0]
    assert selection.mmproj_files == ([projector] if projector else [])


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
    assert total > 450e9  # nine UD-Q4_K_XL parts, not the 8 GB DSpark draft


def test_a_vision_named_file_is_the_model_only_when_it_is_alone():
    from src.engines.gguf_files import pick_model_gguf

    # Beside a model, <name>-Vision-<precision>.gguf is a projector...
    assert pick_model_gguf(["M-MXFP4.gguf", "M-Vision-Q8_0.gguf"]) == "M-MXFP4.gguf"
    # ...alone (with its mmproj), it is the model.
    assert (
        pick_model_gguf(["erudi-fixture-vision-f16.gguf", "mmproj-erudi-fixture-vision-f16.gguf"])
        == "erudi-fixture-vision-f16.gguf"
    )


@pytest.mark.parametrize(
    "names, chosen",
    [
        # Q4 class first, whatever the dynamic prefix or suffix says.
        (
            ["m-IQ1_M.gguf", "m-Q2_K.gguf", "m-UD-Q4_K_XL.gguf", "m-Q5_K_M.gguf"],
            "m-UD-Q4_K_XL.gguf",
        ),
        (["m-Q4_K_S.gguf", "m-Q4_K_M.gguf"], "m-Q4_K_M.gguf"),
        (["m-Q4_0.gguf", "m-Q5_K_M.gguf"], "m-Q4_0.gguf"),
        # No Q4: Q5, then Q6, then Q8, then 16-bit, before any 3-, 2- or 1-bit quant.
        (["m-IQ2_XXS.gguf", "m-Q3_K_M.gguf", "m-Q5_K_S.gguf"], "m-Q5_K_S.gguf"),
        (["m-IQ1_S.gguf", "m-Q8_0.gguf", "m-Q6_K.gguf"], "m-Q6_K.gguf"),
        (["m-Q2_K.gguf", "m-BF16.gguf"], "m-BF16.gguf"),
        (["m-IQ1_M.gguf", "m-Q2_K_XL.gguf", "m-IQ3_XXS.gguf"], "m-IQ3_XXS.gguf"),
        # A name no tier reads comes after every known quant.
        (["m-exotic.gguf", "m-IQ1_M.gguf"], "m-IQ1_M.gguf"),
    ],
)
def test_the_quant_tiers(names, chosen):
    from src.engines.gguf_files import pick_model_gguf

    assert pick_model_gguf(names) == chosen


def test_the_projector_preference():
    from src.engines.gguf_files import pick_mmproj

    assert (
        pick_mmproj(["mmproj-F32.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"]) == "mmproj-F16.gguf"
    )
    assert pick_mmproj(["mmproj-F32.gguf", "mmproj-BF16.gguf"]) == "mmproj-BF16.gguf"
    assert pick_mmproj(["mmproj-m-Q8_0.gguf", "mmproj-F32.gguf"]) == "mmproj-F32.gguf"
    assert pick_mmproj(["model-Q4_K_M.gguf"]) is None


# Second review: names a word rule must read right (recorded listings).
SELECTIONS_R2 = [
    # -MTP- in the middle marks a full model carrying its MTP layers: kept,
    # the plain checkpoint first at an equal quant.
    (
        "DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF",
        ["Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf"],
        "mmproj-F16.gguf",
    ),
    # Every quant ends in -mtp; the projector is never the model.
    (
        "jegreene/Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-GGUF",
        ["Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp.gguf"],
        "Swift-1.5-Qwen3.8-27B-heretic-mmproj-F16.gguf",
    ),
    # A draft model published as a model of its own.
    (
        "bartowski/alamios_Mistral-Small-3.1-DRAFT-0.5B-GGUF",
        ["alamios_Mistral-Small-3.1-DRAFT-0.5B-Q4_K_M.gguf"],
        None,
    ),
    # Ternary weights no tier reads beside a ranked projector.
    (
        "prism-ml/Ternary-Bonsai-2-2B-gguf",
        ["Ternary-Bonsai-2-2B-Q2_0.gguf"],
        "Ternary-Bonsai-2-2B-mmproj-BF16.gguf",
    ),
    (
        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        ["Ternary-Bonsai-2.5-27B-Q2_0.gguf"],
        "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
    ),
    # Projectors named <name>-mmproj-<precision>, <name>.mmproj-..., ...-BF16-mmproj.
    (
        "internlm/CapRL-Qwen3VL-2B-GGUF",
        ["CapRL-Qwen3VL-2B-Q4_K_M.gguf"],
        "CapRL-Qwen3VL-2B-mmproj-f16.gguf",
    ),
    (
        "saidutta69/MiniCPM-V-4.7-1B-heretic",
        ["MiniCPM-V-4.7-1B-heretic-Q4_K_M.gguf"],
        "MiniCPM-V-4.7-1B-heretic-mmproj-F16.gguf",
    ),
    (
        "concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf",
        ["Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf"],
        "llama-joycaption-beta-one-llava-mmproj-model-f16.gguf",
    ),
    (
        "trjxter/Qwimi3.5-9B-Kimik2.6-Opus-Distill-MTP-GGUF",
        ["Qwen3.5-9B.Q4_K_M.gguf"],
        "Qwen3.5-9B.BF16-mmproj.gguf",
    ),
    # A LoRA folder, drafts/ and DFlash heads beside the model.
    (
        "Abiray/Muse-Glimmer-1.5-30B-GSQ-RCO-Uncensored-abliterated-GGUF",
        ["Muse-Glimmer-1.5-30B-Uncensored-GSQ-RCO-IQ3_S.gguf"],
        None,
    ),
    (
        "Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF",
        ["Muse-Glimmer-1.5-30B-FQ4-G256.gguf"],
        None,
    ),
]


@pytest.mark.parametrize("repo, model_files, projector", SELECTIONS_R2)
def test_the_word_rules_on_recorded_listings(repo, model_files, projector):
    test_the_download_takes_the_model_and_one_projector(repo, model_files, projector)


@pytest.mark.parametrize(
    "repo",
    [
        # Only LoRA adapters and an mtp/ folder of heads.
        "dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA",
        # A control vector.
        "alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction",
    ],
)
def test_a_repo_of_adapters_offers_nothing(repo):
    assert _selection(repo).best_gguf is None


@pytest.mark.parametrize(
    "name",
    [
        "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf",
        "mtp-gemma-4-26B-A4B-it.gguf",
        "drafts/Muse-Glimmer-SoloSpec-F16.gguf",
        "Qwen4-35B-A3B-ik_llama-DFlash2-Q8_0.gguf",
        "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf",
        "Kimi-K2-Base.imatrix.gguf",
        "lora/Muse-Glimmer-1.5-30B-OpenUncensored-LoRA-F16.gguf",
        "unsloth/patch-UD-IQ3_S/DeepSeek-V4.1-Flash-1017-UD-IQ3_S-patch.gguf",
        "Muse-Glimmer-1.5-30B-refusal-direction.gguf",
        "model-control-vector-f16.gguf",
    ],
)
def test_auxiliary_files(name):
    from src.engines.gguf_files import is_auxiliary_gguf

    assert is_auxiliary_gguf(name)


@pytest.mark.parametrize(
    "name",
    [
        "Qwen3.5-9B-NEO-MAX-MTP-Q4_K_M.gguf",
        "Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp.gguf",
        "alamios_Mistral-Small-3.1-DRAFT-0.5B-Q4_K_M.gguf",
    ],
)
def test_full_models_named_with_mtp_or_draft(name):
    from src.engines.gguf_files import is_auxiliary_gguf

    assert not is_auxiliary_gguf(name)


@pytest.mark.parametrize("quant", ["Q4_0_4_4", "Q4_0_4_8", "Q4_0_8_8"])
def test_a_deprecated_arm_repack_is_never_chosen(quant):
    from src.engines.gguf_files import pick_model_gguf

    assert pick_model_gguf([f"m-{quant}.gguf", "m-Q5_K_M.gguf"]) == "m-Q5_K_M.gguf"
    assert pick_model_gguf([f"m-{quant}.gguf"]) is None


def test_a_projector_is_never_the_model():
    from src.engines.gguf_files import pick_model_gguf

    assert pick_model_gguf(["x-mmproj-Q8_0.gguf", "x-PQ2_0.gguf"]) == "x-PQ2_0.gguf"
    assert pick_model_gguf(["x.BF16-mmproj.gguf"]) is None


def test_a_previous_folder_that_cannot_be_removed_stops_the_promotion(tmp_path, monkeypatch):
    """On Windows a locked file survives rmtree(ignore_errors=True), and
    shutil.move would then nest the new download inside the old folder."""
    import shutil

    from src.core.exceptions import FileSystemException
    from src.domains.llms import services

    temp = tmp_path / "temp_42"
    temp.mkdir()
    (temp / "new-Q4_K_M.gguf").write_bytes(b"")
    final = tmp_path / "42"
    final.mkdir()
    (final / "old-Q4_K_M.gguf").write_bytes(b"")
    monkeypatch.setattr(shutil, "rmtree", lambda *_a, **_k: None)  # a locked file stays

    with pytest.raises(FileSystemException):
        services._promote_download(str(temp), str(final))
    assert not (final / "temp_42").exists()
    assert (temp / "new-Q4_K_M.gguf").exists()


def test_a_download_is_promoted_over_the_previous_folder(tmp_path):
    from src.domains.llms import services

    temp = tmp_path / "temp_42"
    temp.mkdir()
    (temp / "new-Q4_K_M.gguf").write_bytes(b"")
    final = tmp_path / "42"
    final.mkdir()
    (final / "old-Q4_K_M.gguf").write_bytes(b"")

    services._promote_download(str(temp), str(final))
    assert sorted(p.name for p in final.iterdir()) == ["new-Q4_K_M.gguf"]
