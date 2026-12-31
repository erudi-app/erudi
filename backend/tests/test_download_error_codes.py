"""A failed download stores a stable ``error_code`` beside its English message (#780).

The download widget shows the user a sentence in the interface language, keyed
on the code; the English ``error_message`` stays for the log and Diagnostics.
The code is derived from the exception where the failure is recorded
(``download_error_code``) and persisted on the job row.

The Hub is faked; the download task, the job row and Postgres are real.
"""

from __future__ import annotations

import errno
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import MagicMock

import httpx2
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from src.core import config
from src.domains.llms import endpoints as llm_endpoints
from src.domains.llms import services as llm_services
from src.domains.llms import model_update
from src.domains.llms.schemas import DownloadJobResponse, DownloadUpdateResponse
from src.domains.llms.download_errors import (
    DOWNLOAD_ERROR_CODES,
    ENVIRONMENTAL_DOWNLOAD_CODES,
    HOSTILE_DOWNLOAD_CODES,
    REFUSED_DOWNLOAD_CODES,
    download_error_code,
)
from tests.test_download_cancel import _RealDownload

URL = "https://huggingface.co/api/models/org/model"

FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "src"


def _js_string_array(path: Path, name: str) -> list[str]:
    source = path.read_text(encoding="utf-8")
    body = re.search(rf"{name} = \[(.*?)\];", source, re.S).group(1)
    return re.findall(r'"([^"]+)"', body)


@pytest.mark.unit
def test_the_interface_knows_every_code_and_which_ones_are_environmental():
    """downloadErrors.js has a sentence for every code and the backend's
    refusals, and bugCounter.js does not count the same environment codes as
    the backend declares."""
    keys = (FRONTEND / "utils" / "downloadErrors.js").read_text(encoding="utf-8")
    for code in DOWNLOAD_ERROR_CODES:
        assert re.search(rf"^\s+{code}: ", keys, re.M), code
    bug_counter = FRONTEND / "utils" / "bugCounter.js"
    assert _js_string_array(bug_counter, "ENVIRONMENTAL_DOWNLOAD_CODES") == list(
        ENVIRONMENTAL_DOWNLOAD_CODES
    )
    # The refusals the interface records at info, the hostile ones at warn,
    # as the backend does.
    errors = FRONTEND / "utils" / "downloadErrors.js"
    assert _js_string_array(errors, "REFUSED_DOWNLOAD_CODES") == list(REFUSED_DOWNLOAD_CODES)
    assert _js_string_array(errors, "HOSTILE_DOWNLOAD_CODES") == list(HOSTILE_DOWNLOAD_CODES)


@pytest.mark.unit
def test_the_interface_knows_every_step_and_refusal_of_a_model_update():
    """modelUpdate.js reads every state of an update and has a sentence for
    every error code; every refusal reason has one there, or reopens the
    confirmation (useModelUpdateQuestion.js)."""
    source = (FRONTEND / "utils" / "modelUpdate.js").read_text(encoding="utf-8")
    fields = DownloadUpdateResponse.model_fields
    codes = get_args(get_args(fields["error_code"].annotation)[0])
    known = re.search(r"UPDATE_ERROR_KEYS = \{(.*?)\};", source, re.S).group(1)
    assert set(re.findall(r"^\s+(\w+): ", known, re.M)) == set(codes)
    for state in get_args(fields["state"].annotation):
        # "pending" is what is left once the others are read.
        assert state == "pending" or f'"{state}"' in source, state

    question = (FRONTEND / "shared" / "hooks" / "useModelUpdateQuestion.js").read_text(
        encoding="utf-8"
    )
    reasons = [getattr(model_update, name) for name in vars(model_update) if "REASON_" in name]
    assert len(reasons) == 5
    for reason in reasons:
        assert f'"{reason}"' in source + question, reason


def _response(status: int) -> httpx2.Response:
    return httpx2.Response(status, request=httpx2.Request("GET", URL))


def _api(files, *, tags=("mlx",), repo_info_error=None):
    api = MagicMock()
    if repo_info_error is not None:
        api.repo_info.side_effect = repo_info_error
    else:
        api.repo_info.return_value = SimpleNamespace(
            siblings=[SimpleNamespace(rfilename=f, size=16) for f in files],
            tags=list(tags),
            library_name=None,
        )
    api.list_repo_files.return_value = list(files)
    return api


class _Fs:
    """A transfer that writes the file, or raises ``error`` on the first one."""

    def __init__(self, error=None):
        self.error = error

    def get_file(self, remote, dest, callback):
        if self.error is not None:
            raise self.error
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"\x00" * 16)
        callback.relative_update(16)


@pytest.fixture
def real_download(monkeypatch, test_db_engine, tmp_path):
    harness = _RealDownload(monkeypatch, test_db_engine, tmp_path)
    yield harness
    harness.drop()


def _hub(monkeypatch, api, fs):
    monkeypatch.setattr(llm_services, "HfApi", lambda token=None: api)
    monkeypatch.setattr(llm_services, "HfFileSystem", lambda token=None: fs)


FILES = ["config.json", "model.safetensors"]

FAILURES = {
    # No network: huggingface_hub's resolver error, renamed by download_llm.
    "offline": lambda: (_api(FILES), _Fs(OSError("[Errno 11001] getaddrinfo failed"))),
    "disk_full": lambda: (
        _api(FILES),
        _Fs(OSError(errno.ENOSPC, "No space left on device")),
    ),
    "gated": lambda: (
        _api(FILES, repo_info_error=GatedRepoError("Access restricted", response=_response(401))),
        _Fs(),
    ),
    "not_found": lambda: (
        _api(
            FILES,
            repo_info_error=RepositoryNotFoundError(
                "Repository not found", response=_response(404)
            ),
        ),
        _Fs(),
    ),
    "rate_limited": lambda: (
        _api(FILES, repo_info_error=HfHubHTTPError("Too many requests", response=_response(429))),
        _Fs(),
    ),
    "hub_unavailable": lambda: (
        _api(FILES, repo_info_error=HfHubHTTPError("Bad gateway", response=_response(502))),
        _Fs(),
    ),
    "no_engine_artifact": lambda: (_api(FILES, tags=("transformers",)), _Fs()),
    "unexpected": lambda: (_api(FILES), _Fs(RuntimeError("something nobody planned for"))),
}


@pytest.mark.integration
class TestAFailedDownloadPersistsItsCode:
    @pytest.mark.parametrize("code", sorted(FAILURES))
    def test_the_job_row_carries_the_code_and_the_english_message(
        self, real_download, monkeypatch, code
    ):
        api, fs = FAILURES[code]()
        _hub(monkeypatch, api, fs)

        real_download.run()

        job = real_download.job()
        assert job.status == "failed"
        assert job.error_code == code
        # The English text stays, for the log and Diagnostics.
        assert job.error_message
        # And the status the widget polls carries it.
        assert DownloadJobResponse.model_validate(job).error_code == code

    def test_a_plain_401_is_gated(self, real_download, monkeypatch):
        error = HfHubHTTPError("Unauthorized", response=_response(401))
        _hub(monkeypatch, _api(FILES, repo_info_error=error), _Fs())

        real_download.run()

        job = real_download.job()
        assert job.error_code == "gated"
        assert "requires HuggingFace authentication" in job.error_message

    def test_a_repository_the_hub_hides_behind_a_401_says_not_found_in_english_too(
        self, real_download, monkeypatch
    ):
        # The Hub answers 401 for a missing or private repository: the code
        # and the English message say the same thing.
        error = RepositoryNotFoundError("Repository Not Found", response=_response(401))
        _hub(monkeypatch, _api(FILES, repo_info_error=error), _Fs())

        real_download.run()

        job = real_download.job()
        assert job.error_code == "not_found"
        assert "was not found on Hugging Face" in job.error_message
        assert "authentication" not in job.error_message

    def test_the_backend_record_names_the_code(self, real_download, monkeypatch, caplog):
        # The interface's bug counter reads it: an offline download is no defect.
        _hub(monkeypatch, _api(FILES), _Fs(OSError("[Errno 11001] getaddrinfo failed")))

        with caplog.at_level("ERROR", logger="erudi"):
            real_download.run()

        (record,) = [r for r in caplog.records if r.levelname == "ERROR"]
        assert f"Download job {real_download.job_id} failed (code=offline)" in record.getMessage()

    def test_a_download_refused_before_any_byte_is_one_info_record(
        self, real_download, monkeypatch, caplog
    ):
        """A quant known not to run on this engine is refused, as the user
        asked to download it: the job fails with its code, and the record is
        INFO without a traceback, never an ERROR that badges the bug icon."""
        monkeypatch.setattr(config.LLM_Engine, "is_runnable", lambda link: False)
        monkeypatch.setattr(config.LLM_Engine, "__name__", "MLX_Engine", raising=False)
        _hub(monkeypatch, _api(FILES), _Fs())

        with caplog.at_level("INFO", logger="erudi"):
            real_download.run()

        job = real_download.job()
        assert job.status == "failed"
        assert job.error_code == "not_runnable"
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
        (record,) = [
            r for r in caplog.records if f"Download job {real_download.job_id}" in r.getMessage()
        ]
        assert record.levelname == "INFO"
        assert f"Download job {real_download.job_id} refused (code=not_runnable)" in (
            record.getMessage()
        )
        assert record.exc_info is None

    def test_a_hostile_file_name_is_one_warning_without_a_traceback(
        self, real_download, monkeypatch, caplog
    ):
        """A listing whose file name would land outside the model folder is
        refused like the others, but said at WARNING: a hostile-input signal
        Diagnostics shows, which the bug counter does not count."""
        _hub(monkeypatch, _api(["config.json", "../outside.safetensors"]), _Fs())

        with caplog.at_level("INFO", logger="erudi"):
            real_download.run()

        job = real_download.job()
        assert job.error_code == "unsafe_file_name"
        (record,) = [
            r for r in caplog.records if f"Download job {real_download.job_id}" in r.getMessage()
        ]
        assert record.levelname == "WARNING"
        assert "refused (code=unsafe_file_name)" in record.getMessage()
        assert record.exc_info is None
        assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []

    def test_an_artifact_that_fails_the_integrity_gate_is_integrity_failed(
        self, real_download, monkeypatch, caplog
    ):
        _hub(monkeypatch, _api(FILES), _Fs())

        with caplog.at_level("INFO", logger="erudi"):
            real_download.run()

        job = real_download.job()
        assert job.status == "failed"
        assert job.error_code == "integrity_failed"
        assert "incomplete or invalid" in job.error_message
        assert len(real_download.gate_calls) == 1
        # A genuine failure is one ERROR with its traceback (the cancel races
        # of test_download_cancel.py hold that a cancel is none).
        (error,) = [r for r in caplog.records if r.levelname == "ERROR"]
        assert f"Download job {real_download.job_id} failed" in error.getMessage()
        assert error.exc_info is not None


@pytest.mark.unit
class TestDownloadErrorCode:
    """The refusals raised before any transfer, classified one by one."""

    def test_every_code_is_declared(self):
        assert set(FAILURES) | {"integrity_failed", "interrupted"} <= set(DOWNLOAD_ERROR_CODES)
        assert set(DOWNLOAD_ERROR_CODES) == set(FAILURES) | {
            "gated",
            "integrity_failed",
            "interrupted",
            "raw_gguf_chunks",
            "incomplete_split",
            "unsafe_file_name",
            "not_runnable",
        }

    def test_raw_gguf_chunks(self, monkeypatch):
        monkeypatch.setattr(
            config, "LLM_Engine", SimpleNamespace(USES_GGUF=True, FORMAT_TAG="gguf")
        )
        with pytest.raises(Exception) as caught:
            llm_services._assert_repo_has_engine_artifact(
                "org/model", None, ["model-Q4_K_M.gguf.part1of2", "model-Q4_K_M.gguf.part2of2"]
            )
        assert download_error_code(caught.value) == "raw_gguf_chunks"

    def test_incomplete_split(self):
        with pytest.raises(Exception) as caught:
            llm_services._assert_split_is_complete(
                "model-Q4_K_M-00001-of-00003.gguf", ["model-Q4_K_M-00001-of-00003.gguf"]
            )
        assert download_error_code(caught.value) == "incomplete_split"

    def test_unsafe_file_name(self, tmp_path):
        with pytest.raises(Exception) as caught:
            llm_services.resolve_member_path(tmp_path, "../outside.gguf")
        assert download_error_code(caught.value) == "unsafe_file_name"

    def test_not_runnable(self, monkeypatch):
        monkeypatch.setattr(
            config,
            "LLM_Engine",
            SimpleNamespace(is_runnable=lambda link: False, __name__="CPU_Engine"),
        )
        with pytest.raises(Exception) as caught:
            llm_services._assert_runnable("org/model")
        assert download_error_code(caught.value) == "not_runnable"

    def test_a_network_error_download_llm_did_not_rename_is_offline(self):
        # The predicate hf_http shares with the embedding download (#747).
        error = httpx2.ConnectError("All connection attempts failed")
        assert download_error_code(error) == "offline"

    def test_a_disk_full_error_wrapped_in_another_is_still_disk_full(self):
        try:
            try:
                raise OSError(errno.ENOSPC, "No space left on device")
            except OSError as inner:
                raise RuntimeError("the transfer failed") from inner
        except RuntimeError as outer:
            assert download_error_code(outer) == "disk_full"

    def test_a_quota_exceeded_is_disk_full(self):
        assert download_error_code(OSError(errno.EDQUOT, "Disk quota exceeded")) == "disk_full"

    def test_a_defect_raised_while_handling_a_network_error_is_not_offline(self):
        # Only an explicit cause counts: a bug in an except block that was
        # handling a ConnectError is a bug, not the network.
        try:
            try:
                raise httpx2.ConnectError("All connection attempts failed")
            except httpx2.ConnectError:
                None.missing  # noqa: B018 - the defect under test
        except AttributeError as defect:
            assert defect.__context__ is not None
            assert download_error_code(defect) == "unexpected"


@pytest.mark.unit
def test_a_failing_classification_still_marks_the_job_failed(monkeypatch, caplog):
    from src.domains.llms import download_errors

    job = SimpleNamespace(status="pending", error_message=None, updated_at=None)
    session = MagicMock()
    session.query.return_value.get.return_value = job
    monkeypatch.setattr(llm_endpoints, "SessionLocal", lambda: session)

    async def broken(**kwargs):
        raise RuntimeError("the download broke")

    def classifier_bug(exc):
        raise TypeError("the classifier broke")

    monkeypatch.setattr(llm_endpoints, "download_llm", broken)
    monkeypatch.setattr(download_errors, "download_error_code", classifier_bug)

    with caplog.at_level("WARNING", logger="erudi"):
        llm_endpoints._run_download_task("org/model", 1, "/tmp/t", "/tmp/f", job_id=9)

    values = session.query.return_value.filter.return_value.update.call_args_list[1].args[0]
    assert values["status"] == "failed"
    assert values["error_code"] == "unexpected"
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert any("Could not derive the code" in r.getMessage() for r in warnings)


@pytest.mark.unit
def test_a_failed_progress_write_records_a_code(monkeypatch):
    """The progress thread's own failure path writes a code too."""
    from src.domains.llms import repository as llm_repo_mod

    dbj = SimpleNamespace(
        status="running",
        error_message=None,
        error_code=None,
        temp_local_model_link="",
        final_local_model_link="",
    )
    session = MagicMock()
    session.query.return_value.get.return_value = dbj
    session.commit.side_effect = [RuntimeError("database went away"), None]
    monkeypatch.setattr(llm_repo_mod, "SessionLocal", lambda: session)
    tracker = SimpleNamespace(
        percent=10.0, total_bytes=16, eta_seconds=1, should_continue=lambda: True
    )
    monkeypatch.setattr(llm_repo_mod.time, "sleep", lambda *_: None)

    llm_repo_mod.update_db_with_progress(tracker, 1, 1)

    assert dbj.status == "failed"
    assert dbj.error_code == "unexpected"
